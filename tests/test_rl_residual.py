"""RL step 6 without torch: the buffer (episode files, transitions), the residual node's logic, relay-d-rl learn."""

import json
import threading
import types

import h5py
import numpy as np
import pytest
import yaml

from relay_d.acquisition import outcomes as oc
from relay_d.rl import buffer

from helpers import DATA_CONFIG, write_recording

# --- buffer


def test_state_keys_are_the_vector_observations_sorted():
    live = {"b": np.zeros(3, np.float32), "a": np.zeros(1, np.float64), "cam": np.zeros((4, 4, 3), np.uint8),
            "ids": np.zeros(2, np.int64)}
    assert buffer.state_keys(["cam", "b", "a", "ids"], live) == ["a", "b"]
    whole = {"b": np.zeros((9, 3), np.float32), "cam": np.zeros((9, 4, 4, 3), np.uint8)}
    assert buffer.state_keys(["cam", "b"], whole, per_step=False) == ["b"]


def _episode_inputs(tmp_path, n=20, hz=10, label=("success",)):
    """A recording (timestamps), its one-demo conversion and the residual node's step log, 10 Hz, 4 action columns."""
    rec = tmp_path / "ep.h5"
    write_recording(rec, [n])
    t0 = 1_000_000_000_000
    rec_t = t0 + (np.arange(n) * 1e9 / hz).astype(np.int64)
    with h5py.File(rec, "a") as f:
        f["data/demo_0/timestamps"] = rec_t
    if label:
        oc.set_outcome(str(rec), *label)
    ds = tmp_path / "ds.h5"
    actions = np.arange(n * 4, dtype=np.float32).reshape(n, 4)
    with h5py.File(ds, "w") as f:
        g = f.create_group("data/demo_0")
        g["actions"] = actions
        g["rewards"] = np.r_[np.zeros(n - 1), 1.0].astype(np.float32)
        g["dones"] = np.r_[np.zeros(n - 1), 1.0].astype(np.float32)
    # the actor ran a bit before and after the recording, 5 ms off the samples
    t = t0 + (np.arange(-3, n + 3) * 1e9 / hz).astype(np.int64) + 5_000_000
    k = len(t)
    seg = tmp_path / "segment.npz"
    np.savez(seg, t_ns=t, state=np.ones((k, 6), np.float32), a_base=np.full((k, 4), 0.5, np.float32),
             delta=np.full((k, 4), 0.01, np.float32), version=np.r_[np.ones(k - 1), 2].astype(np.int64),
             state_keys=np.array(["joints", "z"]), explore=np.array(True))
    return str(seg), str(ds), str(rec), actions


def test_an_episode_pairs_actor_steps_with_the_recorded_actions(tmp_path):
    seg, ds, rec, actions = _episode_inputs(tmp_path)
    out = str(tmp_path / "episode.h5")
    n = buffer.build_episode(seg, ds, rec, out, label={"outcome": "success", "end_reason": "success",
                                                       "interventions": [[0.5, 1.0]]}, max_gap_s=0.02)
    assert n == 20  # the steps outside the recording are dropped
    with h5py.File(out, "r") as f:
        g = f["data/episode"]
        np.testing.assert_allclose(g["delta"][()], actions - 0.5)  # what was done - a_base, not what was asked
        np.testing.assert_allclose(g["delta_cmd"][()], 0.01)
        assert g["rewards"][-1] == 1.0 and g["dones"][-1] == 1.0 and not g["rewards"][:-1].any()
        assert g["intervention"][()].tolist() == [0.0] * 5 + [1.0] * 5 + [0.0] * 10  # 0.5 s .. 1.0 s
        assert (g.attrs["actor_version"], bool(g.attrs["explore"]), g.attrs["outcome"]) == (2, True, "success")
        assert list(f.attrs["state_keys"]) == ["joints", "z"]


def test_an_episode_without_matching_steps_is_refused(tmp_path):
    seg, ds, rec, _ = _episode_inputs(tmp_path)
    data = dict(np.load(seg))
    data["t_ns"] = data["t_ns"] + 3600 * 10**9  # an hour later: nothing overlaps
    np.savez(seg, **data)
    with pytest.raises(buffer.BufferError, match="inside the recording"):
        buffer.build_episode(seg, ds, rec, str(tmp_path / "e.h5"))
    assert not (tmp_path / "e.h5").exists()


def _file(path, keys, states, deltas, reward=1.0, done=1.0):
    with h5py.File(path, "w") as f:
        f.attrs["state_keys"] = keys
        for i, (s, d) in enumerate(zip(states, deltas, strict=True)):
            g = f.create_group(f"data/demo_{i}")
            g["state"], g["delta"] = np.asarray(s, np.float32), np.asarray(d, np.float32)
            g["rewards"] = np.r_[np.zeros(len(s) - 1), reward].astype(np.float32)
            g["dones"] = np.r_[np.zeros(len(s) - 1), done].astype(np.float32)
    return str(path)


def test_transitions_for_sac(tmp_path):
    a = _file(tmp_path / "a.h5", ["x"], [[[0.0], [1.0], [2.0]]], [[[0.01], [0.05], [-0.5]]])
    b = _file(tmp_path / "b.h5", ["x"], [[[5.0], [6.0]]], [[[0.0], [0.02]]], reward=0.0, done=0.0)
    t = buffer.transitions([a, b], max_delta=0.02)
    assert t["state"][:, 0].tolist() == [0, 1, 2, 5, 6]
    assert t["next_state"][:, 0].tolist() == [1, 2, 2, 6, 6]  # the last step of a demo is its own next state
    assert t["action"][:, 0].tolist() == pytest.approx([0.5, 1.0, -1.0, 0.0, 1.0])  # delta / max_delta, clipped
    assert t["reward"].tolist() == [0, 0, 1, 0, 0] and t["done"].tolist() == [0, 0, 1, 0, 0]
    assert buffer.transitions([], 0.02)["state"].shape == (0,)


def test_transitions_refuse_mixed_states_and_old_prepare_files(tmp_path):
    a = _file(tmp_path / "a.h5", ["x"], [[[0.0]]], [[[0.0]]])
    b = _file(tmp_path / "b.h5", ["y"], [[[0.0]]], [[[0.0]]])
    with pytest.raises(buffer.BufferError, match="differs"):
        buffer.transitions([a, b], 0.02)
    with h5py.File(tmp_path / "old.h5", "w") as f:
        f.create_group("data")
    with pytest.raises(buffer.BufferError, match="no state_keys"):
        buffer.transitions([str(tmp_path / "old.h5")], 0.02)


def test_a_recording_is_converted_with_its_config(tmp_path):
    rec = tmp_path / "rec.h5"
    write_recording(rec, [8])
    oc.set_outcome(str(rec), "failure", "timeout")
    cfg = tmp_path / "acq.yaml"
    cfg.write_text(yaml.safe_dump({"config": DATA_CONFIG}))
    out = buffer.convert_recording(str(rec), str(cfg))
    with h5py.File(out, "r") as f:
        g = f["data/demo_0"]
        assert g["actions"].shape == (8, 4) and g["rewards"][-1] == 0.0 and g["dones"][-1] == 0.0  # truncated


# --- the residual node (its logic, without ROS)


class _Model:
    obs_keys, action_dim, chunk_steps = ["joints", "cam"], 2, 0

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def get_action(self, obs):
        return np.array([1.0, 2.0], np.float32)


class _Actor:
    def __init__(self):
        self.resets, self.seen = 0, []

    def reset(self):
        self.resets += 1

    def get_action(self, obs):
        self.seen.append(obs)
        return np.array([0.01, -0.02, 3.0], np.float32)  # delta + version


def _session(tmp_path):
    from relay_d.rl.residual_node import ResidualSession

    s = ResidualSession.__new__(ResidualSession)  # no ROS: the attributes InferenceSession / ResidualSession use
    s.model, s.actor, s._chunked, s.log_dir = _Model(), _Actor(), False, str(tmp_path)
    clock = types.SimpleNamespace(t=10**18)
    s.obs_node = types.SimpleNamespace(get_clock=lambda: types.SimpleNamespace(
        now=lambda: types.SimpleNamespace(nanoseconds=clock.t)))
    s._init_episode_log()
    s.clock = clock
    return s


OBS = {"joints": np.array([0.1, 0.2], np.float32), "cam": np.zeros((2, 2, 3), np.uint8)}


def test_the_residual_adds_the_actors_delta_and_logs_what_it_saw(tmp_path):
    s = _session(tmp_path)
    req = types.SimpleNamespace
    assert s._on_start(req(data=False), req()).message == "evaluate"
    a = s.predict(dict(OBS))
    assert a.tolist() == pytest.approx([1.01, 1.98])
    assert (s.model.resets, s.actor.resets) == (1, 1)  # reset at the first tick of the episode
    seen = s.actor.seen[-1]
    assert seen["state"].tolist() == pytest.approx([0.1, 0.2, 1.0, 2.0]) and seen["explore"].tolist() == [0.0]
    s.clock.t += 33_000_000
    s.predict(dict(OBS))
    assert s.model.resets == 1  # not again during the episode
    res = s._on_end(req(data=True), req())
    assert res.success
    log = np.load(res.message)
    assert log["t_ns"].tolist() == [10**18, 10**18 + 33_000_000] and log["version"].tolist() == [3, 3]
    assert log["delta"][0].tolist() == pytest.approx([0.01, -0.02]) and log["a_base"][0].tolist() == [1.0, 2.0]
    assert list(log["state_keys"]) == ["joints"] and not bool(log["explore"])


def test_ending_an_episode_without_steps_says_so(tmp_path):
    s = _session(tmp_path)
    res = s._on_end(types.SimpleNamespace(data=True), types.SimpleNamespace())
    assert not res.success and "no steps" in res.message


def test_steps_before_the_episode_start_are_not_kept(tmp_path):
    s = _session(tmp_path)
    s.predict(dict(OBS))  # between episodes: logged ...
    s._on_start(types.SimpleNamespace(data=True), types.SimpleNamespace())
    s.predict(dict(OBS))  # ... and dropped when the next episode starts
    log = np.load(s._on_end(types.SimpleNamespace(data=True), types.SimpleNamespace()).message)
    assert len(log["t_ns"]) == 1 and bool(log["explore"])


def test_the_start_service_is_safe_from_another_thread(tmp_path):
    s = _session(tmp_path)
    stop = threading.Event()

    def ros():
        while not stop.is_set():
            s._on_start(types.SimpleNamespace(data=True), types.SimpleNamespace())

    th = threading.Thread(target=ros)
    th.start()
    try:
        for _ in range(300):
            s.predict(dict(OBS))
    finally:
        stop.set()
        th.join()
    assert s.model.resets == s.actor.resets >= 1


# --- relay-d-rl learn


def test_learn_starts_the_learner_as_a_run(tmp_path, monkeypatch, capsys):
    from relay_d.rl import cli
    from relay_d.training import launcher

    for name in ("acq.yaml", "model.pth", "obs.yaml", "demos.prepare.h5"):
        (tmp_path / name).write_text("x")
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump({
        "task": "ram", "instruction": "x", "acquisition_config": "acq.yaml",
        "base_policy": {"checkpoint": "model.pth", "obs_config": "obs.yaml"},
        "episode": {"max_seconds": 10, "start_joints": [0.0] * 6},
        "residual": {"max_delta": 0.02, "folder": "rl", "offline": ["demos.prepare.h5"], "python": "model.pth"}}))
    started = {}

    def start_job(base, kind, make_argv, meta=None, terminal=True):
        started.update(base=base, kind=kind, argv=make_argv(tmp_path), meta=meta, terminal=terminal)
        return tmp_path / "training_runs" / "learner_1"

    monkeypatch.setattr(launcher, "start_job", start_job)
    assert cli.main(["learn", "--task", str(task), "--pretrain", "50"]) == 0
    argv = started["argv"]
    assert started["base"] == str(tmp_path / "rl") and started["kind"] == "learner" and not started["terminal"]
    assert argv[0] == "env" and argv[1].startswith("PYTHONPATH=") and "OMP_NUM_THREADS=4" in argv
    py = argv.index(str(tmp_path / "model.pth"))
    assert argv[py - 3:py] == ["nice", "-n", "10"]  # below the robot's inference
    assert argv[py + 1:py + 3] == ["-m", "relay_d.rl.learner"] and argv[argv.index("--pretrain") + 1] == "50"
    assert argv[argv.index("--online") + 1] == str(tmp_path / "rl" / "episodes")
    assert argv[-1] == str(tmp_path / "demos.prepare.h5") and "relay-d-train --folder" in capsys.readouterr().out
    no_residual = yaml.safe_load(task.read_text())
    del no_residual["residual"]
    task.write_text(yaml.safe_dump(no_residual))
    assert cli.main(["learn", "--task", str(task)]) == 1
    json.dumps(started["meta"])  # run.json must be able to hold it


def test_learn_refuses_a_task_without_residual_or_broken_and_starts_nothing(tmp_path, monkeypatch, capsys):
    from relay_d.rl import cli
    from relay_d.training import launcher

    monkeypatch.setattr(launcher, "start_job", lambda *a, **k: pytest.fail("nothing must start"))
    for name in ("acq.yaml", "model.pth", "obs.yaml"):
        (tmp_path / name).write_text("x")
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump({
        "task": "ram", "instruction": "x", "acquisition_config": "acq.yaml",
        "base_policy": {"checkpoint": "model.pth", "obs_config": "obs.yaml"},
        "episode": {"max_seconds": 10, "start_joints": [0.0] * 6}}))
    assert cli.main(["learn", "--task", str(task)]) == 1
    err = capsys.readouterr().err
    assert "refused" in err and "residual" in err
    task.write_text("task: ram\ntypo_key: 1\n")
    assert cli.main(["learn", "--task", str(task)]) == 1
    assert "refused" in capsys.readouterr().err


# --- review findings


def test_the_label_given_decides_reward_and_done(tmp_path):
    """If writing the label into the recording failed, the conversion saw an unlabelled demo (= success):
    the episode must still reach the learner as what it was."""
    seg, ds, rec, _ = _episode_inputs(tmp_path, label=None)  # the recording has no label
    out = str(tmp_path / "e.h5")
    buffer.build_episode(seg, ds, rec, out, label={"outcome": "failure", "end_reason": "timeout"}, max_gap_s=0.02)
    with h5py.File(out, "r") as f:
        g = f["data/episode"]
        assert g["rewards"][-1] == 0.0 and g["dones"][-1] == 0.0  # a timeout: reward 0, not terminal


def test_a_step_is_logged_at_its_observation_time_not_after_inference(tmp_path):
    s = _session(tmp_path)
    s._on_start(types.SimpleNamespace(data=True), types.SimpleNamespace())
    slow = s.actor.get_action

    def actor_takes_40_ms(obs):
        s.clock.t += 40_000_000
        return slow(obs)

    s.actor.get_action = actor_takes_40_ms
    t0 = s.clock.t
    s.predict(dict(OBS))
    log = np.load(s._on_end(types.SimpleNamespace(data=True), types.SimpleNamespace()).message)
    assert log["t_ns"].tolist() == [t0]  # paired with the sample of its observation, not one sample later


def test_state_keys_of_files():
    assert buffer.state_keys_of([]) is None


def test_converted_demos_keep_the_recording_name_not_a_local_path(tmp_path):
    from relay_d.acquisition.qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter

    write_recording(tmp_path / "rec.h5", [4])
    conv = YAMLDrivenConverter(data_config=json.loads(json.dumps(DATA_CONFIG)))
    assert conv.convert_multiple_files("robomimic", [str(tmp_path / "rec.h5")], str(tmp_path / "ds.h5"))
    with h5py.File(tmp_path / "ds.h5", "r") as f:
        assert f["data/demo_0"].attrs["source_file"] == "rec.h5"


def test_the_residual_node_passes_state_keys_and_rate_on(monkeypatch, tmp_path):
    """A LeRobot policy trained on another PC: without these the state order and rate fall back to guesses."""
    from relay_d.dispatch import inference_node
    from relay_d.rl import residual_node

    seen = {}

    class FakeSession:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def run(self, **kwargs):
            seen.update(kwargs)
            return True

        def close(self):
            pass

    monkeypatch.setattr(residual_node, "ResidualSession", FakeSession)
    monkeypatch.setattr(inference_node, "signals_run_the_safe_stop", lambda: None)
    assert residual_node.main(["--checkpoint", "c", "--obs-config", "o", "--action-config", "a", "--actor-dir", "d",
                               "--max-delta", "0.01,4", "--log-dir", str(tmp_path),
                               "--state-keys", "robot_joint_pos, robot_gripper_pos", "--hz", "30"]) == 0
    assert seen["state_keys"] == ["robot_joint_pos", "robot_gripper_pos"] and seen["hz"] == 30.0
    assert seen["max_delta"] == [0.01, 4.0]  # one per action column: rad for a joint, 0..255 units for a gripper
