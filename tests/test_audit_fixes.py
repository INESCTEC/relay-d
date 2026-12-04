"""Regression tests for the December 2026 audit: each failed before its fix (recording, inference safety, conversion,
residual RL, training runs)."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
from collections import deque
from pathlib import Path
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest
import yaml

from helpers import DATA_CONFIG, make_recorder, write_recording
from relay_d.acquisition.qt_app.ui.record.h5_stream_writer import StreamingH5Writer


@pytest.fixture
def settings(settings_file):
    from relay_d.utils import user_settings

    return user_settings.save


def _img(val, shape=(8, 10, 3)):
    return {"type": "image", "encoding": "bgr8", "width": shape[1], "height": shape[0],
            "data": np.full(shape, val, dtype=np.uint8), "header": {"stamp": val, "frame_id": "cam"}}


_RAGGED = {"type": "pose", "position": [0.0, 0.0, 0.0], "orientation": [0.0]}  # cannot be stacked with the next


def _failing_recorder(recorder_cls, tmp_path, streamed=()):
    """A recorder whose Stop fails to save its in-memory samples (ragged poses), as if ``streamed`` were streamed."""
    rec = make_recorder(recorder_cls, tmp_path, [1, 2], {"pose": [_RAGGED, {**_RAGGED, "orientation": [0.0, 1.0]}]})
    rec.h5_file_path = str(tmp_path / "demo.h5")
    rec.is_recording, rec.recording_metadata["start_time"] = True, 0.0
    if streamed:
        rec._stream_writer = types.SimpleNamespace(finish=lambda: (True, set(streamed), None), is_alive=False,
                                                   frame_count=lambda c: 2)
    return rec


# ------------------------------------------------------------------ recording: the streaming writer


def test_a_writer_that_drops_queued_frames_reports_an_error(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        writer = StreamingH5Writer(f, "d", max_queue_bytes=64 * 1024**2)
        write, first = writer._write_item, [True]

        def slow_disk(*a, **k):  # the first frame takes longer than the stall limit, then the disk is back
            if first[0]:
                first[0] = False
                time.sleep(0.6)  # longer than the stall limit, shorter than its last 0.5 s wait
            return write(*a, **k)

        writer._write_item = slow_disk
        for i in range(5):
            writer.enqueue("cam", _img(i + 1))
        ok, _, err = writer.finish(timeout=1.0, stall_timeout=0.3)
        written = f["data/d/cam/images"].shape[0]
    assert written < 5 and not ok and isinstance(err, TimeoutError)  # was ok=True with 1 of 5 frames written


def test_a_writer_that_keeps_up_still_writes_every_frame(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        writer = StreamingH5Writer(f, "d", max_queue_bytes=64 * 1024**2)
        for i in range(5):
            writer.enqueue("cam", _img(i + 1))
        ok, _, err = writer.finish()
        frames = f["data/d/cam/images"][()]
    assert ok and err is None and [int(x.mean()) for x in frames] == [1, 2, 3, 4, 5]


def test_direct_chunk_writes_hold_the_h5py_lock(tmp_path, settings, monkeypatch):
    """The GUI thread opens .h5 files (Review, labels) while the writer stores compressed chunks. write_direct_chunk
    does not take h5py's lock itself: with h5py 3.15 / HDF5 1.14 (the app's Python) unlocked writes broke HDF5's
    state in 3 of 3 runs ("Unspecified error in H5Dwrite_chunk"). Each write must happen inside the lock."""
    from relay_d.acquisition.qt_app.ui.record import h5_stream_writer as hw

    settings({"hdf5_compression": "gzip", "hdf5_compression_level": 1})
    held = threading.local()
    calls = {"locked": 0, "unlocked": 0}

    class SpyLock:  # the real lock, and a record of who holds it
        def __enter__(self):
            hw_phil.__enter__()
            held.on = True

        def __exit__(self, *exc):
            held.on = False
            return hw_phil.__exit__(*exc)

    hw_phil = hw.phil
    monkeypatch.setattr(hw, "phil", SpyLock())
    real = h5py.h5d.DatasetID.write_direct_chunk

    class SpyID:
        def __init__(self, dsid):
            self._id = dsid

        def write_direct_chunk(self, *a, **k):
            calls["locked" if getattr(held, "on", False) else "unlocked"] += 1
            return real(self._id, *a, **k)

    with h5py.File(tmp_path / "rec.h5", "w") as f:
        writer = StreamingH5Writer(f, "d", max_queue_bytes=64 * 1024**2)
        original_write = writer._write_item

        def write_item(container_id, sample, repeat, packed=None):
            state = writer._states.get(container_id)
            if state is not None and not isinstance(state.dataset.id, SpyID):
                ds = state.dataset
                state.dataset = types.SimpleNamespace(id=SpyID(ds.id), resize=ds.resize, compression=ds.compression,
                                                      shuffle=ds.shuffle)
            return original_write(container_id, sample, repeat, packed)

        writer._write_item = write_item
        for i in range(4):
            writer.enqueue("cam", _img(i + 1), repeat=3)
        ok, _, err = writer.finish()
        images = f["data/d/cam/images"][()]
    assert ok and err is None and len(images) == 12 and [int(x.mean()) for x in images[::3]] == [1, 2, 3, 4]
    assert calls == {"locked": 9, "unlocked": 0}  # frames 2-4 (the first creates the dataset): 3 writes each


def test_a_mid_demo_shape_change_holds_the_last_frame_instead_of_black_ones(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        writer = StreamingH5Writer(f, "d", max_queue_bytes=1024**2)
        writer.enqueue("cam", _img(10, (4, 4, 3)))
        writer.enqueue("cam", _img(20, (6, 6, 3)), repeat=2)
        writer.enqueue("cam", _img(30, (4, 4, 3)))
        assert writer.finish()[0]
        images = f["data/d/cam/images"][()]
        assert f["data/d/cam/image_1"].shape == (6, 6, 3)  # the odd frames are still kept
    assert [int(x.mean()) for x in images] == [10, 10, 10, 30]  # was [10, 0, 0, 30]


# ------------------------------------------------------------------ recording: DataRecorder save / retry


def test_a_failed_save_with_streamed_cameras_can_be_retried_and_keeps_the_frames(recorder_cls, tmp_path):
    rec = _failing_recorder(recorder_cls, tmp_path, streamed=["cam"])
    rec.h5_file.close()
    os.remove(tmp_path / "demo.h5")
    rec.h5_file = h5py.File(tmp_path / "demo.h5.partial", "w")  # the demo's file while recording
    rec.h5_file.create_dataset("data/d/cam/images", data=np.full((2, 2, 2, 3), 7, np.uint8))  # streamed meanwhile
    assert rec.stop_recording() is False
    assert rec._unsaved is True  # was False: the next Start erased the joints / TF / timestamps
    rec.recorded_data["pose"] = [_RAGGED, _RAGGED]  # the problem is fixed
    rec.output_directory = str(tmp_path)
    assert rec.retry_save() is True and rec._unsaved is False
    with h5py.File(tmp_path / "demo.h5") as f:
        assert (f["data/d/cam/images"][()] == 7).all()  # the streamed frames survived the retry
        assert "pose" in f["data/d"] and "timestamps" in f["data/d"]


def test_a_failed_save_without_cameras_is_still_retried(recorder_cls, tmp_path):
    rec = _failing_recorder(recorder_cls, tmp_path)
    assert rec.stop_recording() is False and rec._unsaved is True


def test_a_stream_failure_is_not_retried(recorder_cls, tmp_path):
    """Frames are missing: a retry cannot make the demo whole, the .partial is kept for inspection."""
    rec = _failing_recorder(recorder_cls, tmp_path, streamed=["cam"])
    rec._stream_writer.finish = lambda: (False, {"cam"}, TimeoutError("stalled"))
    assert rec.stop_recording() is False and rec._unsaved is False
    assert "stalled" in rec.stop_problem


def test_a_retry_removes_only_its_own_partial_file(recorder_cls, tmp_path):
    other = tmp_path / "other.h5.partial"
    other.write_bytes(b"an earlier demo, kept for inspection")
    rec = _failing_recorder(recorder_cls, tmp_path)
    rec._partial_files.append(str(other))
    assert rec.stop_recording() is False
    rec.recorded_data["pose"] = [_RAGGED, _RAGGED]
    rec.output_directory = str(tmp_path)
    assert rec.retry_save() is True
    assert other.exists() and rec._partial_files == [str(other)]  # was deleted
    assert os.path.exists(rec.retried_file) and not (tmp_path / "demo.h5.partial").exists()


def _startable_recorder(recorder_cls, tmp_path, monkeypatch):
    parser = types.SimpleNamespace(is_loaded=lambda: True, get_current_config_path=lambda: "c.yaml",
                                   get_metadata=lambda: {}, yaml_data={"config": {"recording_frequency": 30}})
    monkeypatch.setattr(sys.modules[recorder_cls.__module__], "StreamBuilder", lambda p: None)
    rec = recorder_cls(parser)
    rec._build_fill_gaps_set, rec._build_modality_lookup = (lambda: set()), (lambda: {})
    rec.output_directory = str(tmp_path)
    session = tmp_path / "s_Recording"
    session.mkdir()
    rec.recorded_data_dir = str(session)
    return rec, session


def test_a_start_with_a_used_name_keeps_the_earlier_partial(recorder_cls, tmp_path, monkeypatch):
    rec, session = _startable_recorder(recorder_cls, tmp_path, monkeypatch)
    (session / "x.h5.partial").write_bytes(b"the earlier demo's frames")
    assert rec.start_recording(types.SimpleNamespace(flush_latest_data=lambda: None), "x") is False
    assert (session / "x.h5.partial").read_bytes() == b"the earlier demo's frames"  # was deleted


def test_a_failed_start_still_removes_the_file_it_created(recorder_cls, tmp_path, monkeypatch):
    rec, session = _startable_recorder(recorder_cls, tmp_path, monkeypatch)
    module = sys.modules[recorder_cls.__module__]
    monkeypatch.setattr(module, "StreamingH5Writer", MagicMock(side_effect=RuntimeError("no writer")))
    assert rec.start_recording(types.SimpleNamespace(flush_latest_data=lambda: None), "y") is False
    assert not (session / "y.h5.partial").exists() and rec.h5_file is None


def test_a_writer_still_stuck_in_the_disk_blocks_the_next_start(recorder_cls, tmp_path, monkeypatch):
    rec, _ = _startable_recorder(recorder_cls, tmp_path, monkeypatch)
    stuck = types.SimpleNamespace(is_alive=True, close_file=MagicMock())
    rec._stalled_writers = [stuck]
    subscribers = types.SimpleNamespace(flush_latest_data=lambda: None)
    assert rec.start_recording(subscribers, "z") is False
    stuck.is_alive = False  # the disk came back: its file is closed, recording can start
    assert rec.start_recording(subscribers, "z") is True
    stuck.close_file.assert_called_once()
    rec.stop_recording_flag = True
    rec.recording_thread.join(5)
    rec.is_recording = False
    rec._stream_writer.finish()
    rec.h5_file.close()


def test_a_streamed_input_that_gets_an_unstreamable_sample_holds_its_last_frame(recorder_cls, monkeypatch, tmp_path):
    """One frame the stream cannot take (not an array) on a streamed camera: was an AttributeError mid-tick, after
    the timestamp was appended, so every later tick of the demo was misaligned."""
    from types import SimpleNamespace

    rec_mod = sys.modules[recorder_cls.__module__]
    enc_mod = sys.modules[recorder_cls.__module__.replace(".data_recorder", ".message_encoding")]
    for name in ("Image", "CompressedImage", "PointCloud2", "JointState", "PoseStamped", "Twist",
                 "TransformStamped", "String", "Float32", "Float64", "Int32", "Bool"):
        setattr(enc_mod, name, type(name, (), {}))
    monkeypatch.setattr(enc_mod, "decode_image",
                        lambda msg, is_depth=False: [[0]] if msg.tag == 99 else np.full((4, 6, 3), msg.tag, np.uint8))
    get = rec_mod.user_settings.get
    monkeypatch.setattr(rec_mod.user_settings, "get", lambda k: 0 if k == "rec_warmup_s" else get(k))

    def stamp(sec):
        return SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=0), frame_id="cam")

    def img(tag, sec):
        m = enc_mod.Image()
        m.tag, m.encoding, m.width, m.height, m.header = tag, "bgr8", 6, 4, stamp(sec)
        return m

    def js(pos, sec):
        m = enc_mod.JointState()
        m.name, m.position, m.velocity, m.effort, m.header = ["j0"], [pos], [], [], stamp(sec)
        return m

    frames = [{"cam": img(11, 1), "arm": js(0.0, 1)}, {"cam": img(99, 2), "arm": js(0.1, 2)},
              {"cam": img(22, 3), "arm": js(0.2, 3)}, {"cam": img(33, 4), "arm": js(0.3, 4)}]
    parser = SimpleNamespace(
        is_loaded=lambda: True, get_current_config_path=lambda: "cfg.yaml", get_metadata=lambda: {},
        yaml_data={"config": {"recording_frequency": 50, "input": {"cam": {"topic": "/cam"}, "arm": {"topic": "/arm"}}}},
        get_input_data=lambda: [], get_streams=lambda: {})
    rec = recorder_cls(parser)
    ticks = {"n": 0}

    def now():
        ticks["n"] += 1
        return SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=1, nanosec=ticks["n"] * 20_000_000))

    rec._clock = SimpleNamespace(now=now)
    rec.output_directory = str(tmp_path)

    class Subs:
        i = 0
        subscribers = {"cam": object(), "arm": object()}
        tf_lookup_containers = {}

        def flush_latest_data(self):
            pass

        def update_tf_lookups(self):
            pass

        def get_content(self):
            return {"cam": None, "arm": None}

        def get_content_and_timestamps(self):
            f = frames[min(self.i, len(frames) - 1)]
            self.i += 1
            if self.i >= len(frames):
                rec.stop_recording_flag = True
            return dict(f), {}

    assert rec.start_recording(Subs(), "demo") is True
    rec.recording_thread.join(timeout=5.0)
    assert rec.stop_recording() is True
    with h5py.File(rec.h5_file_path) as f:
        demo = f["data/demo"]
        n = demo["timestamps"].shape[0]
        assert demo["arm/joint_positions"].shape[0] == n and demo["cam/images"].shape[0] == n
        assert [int(x.mean()) for x in demo["cam/images"][()]][:3] == [11, 11, 22]  # the odd frame held the last one


# ------------------------------------------------------------------ inference


def test_robomimic_frame_stack_keeps_past_frames_from_a_reused_buffer(monkeypatch):
    """The policy worker passes the same shared-memory view every step."""
    for name in ("robomimic", "robomimic.utils", "robomimic.utils.file_utils", "robomimic.utils.obs_utils",
                 "robomimic.utils.torch_utils"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "relay_d.dispatch.robomimic_runner", raising=False)
    from relay_d.dispatch import robomimic_runner as rr

    monkeypatch.setattr(rr, "ObsUtils", types.SimpleNamespace(process_obs=lambda x, obs_key: x))  # low_dim: as is
    runner = rr.RobomimicPolicyRunner.__new__(rr.RobomimicPolicyRunner)
    runner.obs_keys, runner._obs_horizon, runner._obs_history = ["q"], 2, {"q": deque(maxlen=2)}
    given = []
    runner._policy = lambda stacked: (given.append(stacked["q"].copy()), np.zeros(1))[1]
    shared = np.zeros(3, np.float32)
    for v in (1.0, 2.0, 3.0):
        shared[:] = v
        runner.get_action({"q": shared})
    assert given[0].tolist() == [[1.0] * 3, [1.0] * 3]  # the first frame fills the history
    assert given[-1].tolist() == [[2.0] * 3, [3.0] * 3]  # was [[3,3,3],[3,3,3]]
    sys.modules.pop("relay_d.dispatch.robomimic_runner", None)


def _dispatcher(positions):
    from relay_d.dispatch.action_dispatcher import ActionDispatcher

    d = ActionDispatcher.__new__(ActionDispatcher)
    d._state_lock, d.max_state_age, d._clip_logged = threading.Lock(), 10.0, {}
    d._joint_states = {"/joint_states": (positions, time.monotonic())}
    return d


def test_a_nan_measured_position_sends_nothing():
    pytest.importorskip("rclpy")
    d = _dispatcher({"j1": float("nan"), "j2": 0.0})
    cfg = {"joint_names": ["j1", "j2"], "max_step": 0.05}
    assert d._step_limited("arm", cfg, np.array([[3.0, 3.0]])) is None  # was [3.0, 0.05]: j1 unlimited


def test_max_step_still_limits_and_null_joints_stay_free():
    pytest.importorskip("rclpy")
    d = _dispatcher({"j1": 0.0, "j2": 1.0})
    out = d._step_limited("arm", {"joint_names": ["j1", None, "j2"], "max_step": 0.05}, np.array([[3.0, 3.0, 0.0]]))
    assert np.allclose(out, [[0.05, 3.0, 0.95]])


# ------------------------------------------------------------------ conversion


@pytest.fixture
def cli_workspace(tmp_path):
    rec = tmp_path / "rec.h5"
    write_recording(rec, [7, 5])
    cfg = tmp_path / "acquisition_config.yaml"
    cfg.write_text(yaml.safe_dump({"config": DATA_CONFIG}))
    return tmp_path, ["--config", str(cfg), "--format", "robomimic", "--input", str(rec)]


def _resize(tmp_path):
    obs = yaml.safe_load((tmp_path / "out" / "action_dispatcher" / "obs_config.yaml").read_text())
    return obs["config"]["observations"]["agentview_image"].get("resize")


def test_a_second_convert_with_another_image_size_is_refused(cli_workspace):
    from relay_d.acquisition.convert_cli import main

    tmp, base = cli_workspace
    assert main(base + ["--output", str(tmp / "out" / "a.h5"), "--image-size", "16x12"]) == 0
    assert main(base + ["--output", str(tmp / "out" / "b.h5")]) != 0  # was 0, and the resize was dropped
    assert _resize(tmp) == [16, 12] and not (tmp / "out" / "b.h5").exists()


def test_a_second_convert_with_the_same_image_size_is_still_allowed(cli_workspace):
    from relay_d.acquisition.convert_cli import main

    tmp, base = cli_workspace
    assert main(base + ["--output", str(tmp / "out" / "a.h5"), "--image-size", "16x12"]) == 0
    assert main(base + ["--output", str(tmp / "out" / "b.h5"), "--image-size", "16x12"]) == 0
    assert _resize(tmp) == [16, 12]


def _labelled_files(tmp_path):
    from relay_d.acquisition import outcomes as oc

    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    write_recording(a, [6], seed=1)
    write_recording(b, [6, 5], seed=2)
    with h5py.File(a, "a") as f:  # the failed attempt was recorded at another camera resolution
        del f["data/demo_0/camera_rgb/images"]
        f["data/demo_0/camera_rgb/images"] = np.zeros((6, 12, 16, 3), np.uint8)
    oc.set_outcome(str(a), "failure")
    oc.set_outcome(str(b), "success", demo="demo_0")
    oc.set_outcome(str(b), "success", demo="demo_1")
    return [str(a), str(b)]


def _convert(files, out, outcomes):
    from relay_d.acquisition.qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter

    conv = YAMLDrivenConverter(data_config=json.loads(json.dumps(DATA_CONFIG)))
    conv.outcome_filter = outcomes
    return conv, conv.convert_multiple_files("robomimic", files, str(out))


def test_a_demo_left_out_by_its_outcome_does_not_set_the_camera_shape(tmp_path):
    conv, ok = _convert(_labelled_files(tmp_path), tmp_path / "ds.h5", {"success"})
    assert ok and conv.converted_demos == 2  # was 0: both successes skipped for the failure's resolution


def test_converting_every_outcome_still_refuses_mixed_camera_shapes(tmp_path):
    conv, _ = _convert(_labelled_files(tmp_path), tmp_path / "ds.h5", None)
    assert conv.converted_demos == 1 and len(conv.skipped_demos) == 2  # the first demo's shape decides, as before


# ------------------------------------------------------------------ residual RL


def test_state_keys_of_a_dataset_does_not_read_the_camera(tmp_path):
    import tracemalloc

    from relay_d.rl.buffer import state_keys

    with h5py.File(tmp_path / "d.h5", "w") as f:
        f["img"] = np.zeros((20, 360, 640, 3), np.uint8)  # 14 MB
        f["q"] = np.zeros((20, 6), np.float32)
        f["n"] = np.zeros((20,), np.float32)
    with h5py.File(tmp_path / "d.h5", "r") as f:
        tracemalloc.start()
        keys = state_keys(["img", "q", "n"], {k: f[k] for k in ("img", "q", "n")}, per_step=False)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert keys == ["q"] and peak < 2e6  # was the whole camera stream
    assert state_keys(["a", "b"], {"a": [0.1, 0.2], "b": np.zeros((2, 2))}) == ["a"]  # plain values still work


def _episode(path, width):
    with h5py.File(path, "w") as f:
        f.attrs["state_keys"] = ["q"]
        g = f.create_group("data/episode")
        g["state"] = np.zeros((4, width), np.float32)
        g["delta"] = np.zeros((4, 2), np.float32)
        g["rewards"], g["dones"] = np.zeros(4, np.float32), np.zeros(4, np.float32)


def test_the_learner_skips_an_episode_of_another_width_also_after_a_restart(tmp_path):
    import importlib.util

    from relay_d.training import envsetup

    python = sys.executable if importlib.util.find_spec("torch") else envsetup.ready_python("rl")  # the rl environment
    if not python:
        pytest.skip("no Python with torch (relay-d-rl env)")
    online = tmp_path / "episodes"
    online.mkdir()
    _episode(online / "e1.h5", 5)
    _episode(online / "e2.h5", 7)  # the same state keys, another base policy's action width
    cmd = [str(python), "-m", "relay_d.rl.learner", "--actor-dir", str(tmp_path / "actors"), "--max-delta", "0.02",
           "--online", str(online), "--poll", "0.1", "--threads", "1", "--batch", "4"]
    env = {**os.environ, "PYTHONPATH": os.getcwd(), "OMP_NUM_THREADS": "1"}

    def run(versions):
        p = subprocess.run(cmd + ["--max-versions", str(versions)], capture_output=True, text=True, timeout=300, env=env)
        return p.returncode, p.stdout + p.stderr

    code, out = run(1)  # was a ValueError (exit 1) before any actor
    assert code == 0 and "Skipped episode file" in out and "e2.h5" in out, out
    _episode(online / "e3.h5", 5)
    code, out = run(2)  # a restart: resumes, skips e2 again, learns from e3
    assert code == 0 and "Resumed at version 1" in out and "Actor version 2" in out, out


# ------------------------------------------------------------------ training runs


def _group_running(pgid: int) -> bool:
    """A member of group ``pgid`` that is not a zombie: in a container whose PID 1 does not reap (GitHub's
    `container:` jobs), a killed orphan stays a zombie and `os.killpg(pgid, 0)` still succeeds."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _ppid, pgrp = stat.read_text().rsplit(")", 1)[1].split()[:3]
        except (OSError, ValueError):
            continue
        if int(pgrp) == pgid and state not in ("Z", "X"):
            return True
    return False


def test_stop_ends_the_training_when_its_script_is_already_gone(tmp_path):
    from relay_d.training import runs

    run = tmp_path / "learner_x"
    run.mkdir()
    (run / "run.sh").write_text("sleep 300 &\nwait\n")
    p = subprocess.Popen(["bash", str((run / "run.sh").resolve())], start_new_session=True)
    (run / "pid").write_text(str(p.pid))
    time.sleep(0.5)
    os.kill(p.pid, signal.SIGKILL)  # the script dies, the training it started does not
    p.wait()
    try:
        assert runs.stop(run, grace=3) is True
        deadline = time.monotonic() + 2
        while _group_running(p.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _group_running(p.pid)  # was still running
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_stop_leaves_a_process_that_reused_the_pid_alone(tmp_path):
    from relay_d.training import runs

    other = subprocess.Popen(["sleep", "30"], start_new_session=True)  # an unrelated group leader with "our" pid
    run = tmp_path / "old_run"
    run.mkdir()
    (run / "run.sh").write_text("true\n")
    (run / "pid").write_text(str(other.pid))
    try:
        assert runs.stop(run, grace=1) is True
        assert other.poll() is None  # not killed
    finally:
        other.kill()
        other.wait()
