"""relay_d.rl (step 3): report on recordings, prepare = policy replayed over a converted dataset, relay-d-rl CLI."""

import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

from relay_d.acquisition import outcomes as oc
from relay_d.acquisition.qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter
from relay_d.rl import prepare as rp
from relay_d.rl import report
from relay_d.rl.cli import main

from helpers import DATA_CONFIG, write_recording

FPS = 10


def _recording(path, n=40, pause=None, label=None, **extras):
    """One demo at 10 Hz whose streams move every step, except a still stretch pause=(start, length)."""
    write_recording(path, [n])
    t = np.arange(n, dtype=np.float64)
    if pause:
        s, length = pause
        t[s:s + length] = t[s]
        t[s + length:] -= length - 1
    with h5py.File(path, "a") as f:
        demo = f["data/demo_0"]
        del demo["streams/robot_joint_pos"]
        demo["streams/robot_joint_pos"] = np.stack([t, -t, 2 * t, t], axis=1).astype(np.float32)
        del demo["streams/eef_translation"]
        demo["streams/eef_translation"] = np.stack([t, t, t], axis=1).astype(np.float32) / 10
        demo.create_group("metadata").attrs.update({"recording_frequency": FPS, "total_samples": n, "duration": n / FPS})
    if label:
        oc.set_outcome(str(path), *label, **extras)
    return str(path)


# --- report


@pytest.fixture
def recordings(tmp_path):
    a, b = "/runs/a/model_epoch_50.pth", "/runs/b/model_epoch_100.pth"
    _recording(tmp_path / "a1.h5", label=("success",), source="operator_key", checkpoint=a, peak_tcp_force_n=12.0)
    _recording(tmp_path / "a2.h5", label=("failure",), checkpoint=a, peak_tcp_force_n=30.5)
    _recording(tmp_path / "a3.h5", label=("failure", "safety_stop"), checkpoint=a, safety_events=["safety_stop: x"])
    _recording(tmp_path / "b1.h5", label=("success",), checkpoint=b)
    _recording(tmp_path / "b2.h5", label=("success",), checkpoint=b)
    _recording(tmp_path / "b3.h5", checkpoint=None)  # recorded, never labelled: no checkpoint known either
    _recording(tmp_path / "h1.h5", n=50, pause=(20, 15), label=("success",))  # a person: 15 equal samples = 1.4 s standing still
    _recording(tmp_path / "h2.h5", n=200, label=("success",))  # 20 s: far longer than the others
    return tmp_path, a, b


def test_success_rate_per_checkpoint(recordings):
    folder, a, b = recordings
    rep = report.build([str(folder)])
    ca, cb = rep["by_checkpoint"][a], rep["by_checkpoint"][b]
    assert (ca["total"], ca["success"], ca["failed"], ca["stopped"], ca["success_rate"]) == (3, 1, 1, 1, 0.333)
    assert ca["max_peak_tcp_force_n"] == 30.5 and ca["safety_stops"] == 1
    assert (cb["total"], cb["success_rate"], cb["mean_success_duration_s"]) == (2, 1.0, 4.0)
    assert rep["without_checkpoint"] == {"total": 3, "success": 2, "failed": 0, "stopped": 0, "unlabelled": 1}


def test_rl_episodes_per_actor_version_with_evaluation_apart(tmp_path):
    ck = "/runs/act/pretrained_model"
    for i, outcome in enumerate(["success", "failure", "failure"]):  # the policy alone
        _recording(tmp_path / f"d{i}.h5", label=(outcome,), checkpoint=ck, mode="delta0")
    _recording(tmp_path / "r1.h5", label=("failure",), checkpoint=ck, mode="residual", actor_version=1, explore=True)
    _recording(tmp_path / "r2.h5", label=("success",), checkpoint=ck, mode="residual", actor_version=3, explore=True)
    _recording(tmp_path / "r3.h5", label=("success",), checkpoint=ck, mode="residual", actor_version=3, explore=False)
    _recording(tmp_path / "r4.h5", label=("failure", "timeout"), checkpoint=ck, mode="residual", actor_version=3,
               explore=False)
    _recording(tmp_path / "x.h5", label=("success",), checkpoint=ck)  # a deploy attempt: no mode, not an RL episode
    rep = report.build([str(tmp_path)])
    got = [(g["mode"], g["actor_version"], g["explore"], g["total"], g["success_rate"]) for g in rep["rl"]]
    assert got == [("delta0", None, None, 3, 0.333), ("residual", 1, True, 1, 0.0),
                   ("residual", 3, False, 2, 0.5),  # a timeout counts as a labelled attempt, as per checkpoint
                   ("residual", 3, True, 1, 1.0)]
    assert rep["by_checkpoint"][ck]["total"] == 8  # the per-checkpoint view still mixes them all
    text = report.format_text(rep)
    assert "policy alone (delta0): 3 episodes" in text and "actor 3, EVALUATION: 2 episodes" in text


def test_the_summary_gives_each_measured_actor_a_rate_and_a_verdict(tmp_path):
    ck = "/runs/act/pretrained_model"
    for i in range(10):  # the policy alone: 3 of 10
        _recording(tmp_path / f"d{i}.h5", label=("success" if i < 3 else "failure",), checkpoint=ck, mode="delta0")
    for i in range(15):  # actor 40 measured with --evaluate: 14 of 15
        _recording(tmp_path / f"a{i}.h5", label=("success" if i else "failure",), checkpoint=ck, mode="residual",
                   actor_version=40, explore=False)
    for v in (5, 10):  # training session: one evaluation episode per version, too few to measure
        _recording(tmp_path / f"t{v}.h5", label=("success",), checkpoint=ck, mode="residual", actor_version=v,
                   explore=False)
    _recording(tmp_path / "x.h5", label=("success",), checkpoint=ck, mode="residual", actor_version=40, explore=True)
    rep = report.build([str(tmp_path)])
    (s,) = rep["rl_summary"]
    assert (s["policy_alone"]["episodes"], s["policy_alone"]["success_rate"]) == (10, 0.3)
    (a,) = s["actors"]  # versions 5 and 10 left out; the exploring episode does not count
    assert (a["actor_version"], a["episodes"], a["success"]) == (40, 15, 14)
    assert a["verdict"] == "better than the policy alone"
    text = report.format_text(rep)
    assert "policy alone:      3 of 10 = 30%  (likely between 11% and 60%)" in text
    assert "residual actor 40: 14 of 15 = 93%" in text and "-> better than the policy alone" in text
    assert report.wilson(0, 0) is None and report.wilson(6, 10) == [0.313, 0.832]
    assert report._verdict([0.5, 0.9], [0.3, 0.8]).startswith("not clearly different")
    assert report._verdict([0.1, 0.3], [0.5, 0.9]) == "worse than the policy alone"


def test_without_a_measured_actor_the_summary_says_how_to_measure_one(tmp_path):
    ck = "/runs/act/pretrained_model"
    _recording(tmp_path / "d.h5", label=("success",), checkpoint=ck, mode="delta0")
    _recording(tmp_path / "t.h5", label=("success",), checkpoint=ck, mode="residual", actor_version=5, explore=False)
    assert "no actor measured yet (rl_session.py --evaluate, >= 5 episodes)" in report.format_text(report.build([str(tmp_path)]))


def test_suspicious_demos(recordings):
    folder, *_ = recordings
    issues = {r["file"].rsplit("/", 1)[1]: r["issues"] for r in report.build([str(folder)])["demos"]}
    assert issues["h1.h5"] == ["pause 1.4 s at 40%"]
    assert len(issues["h2.h5"]) == 1 and issues["h2.h5"][0].startswith("long: 20.0 s (5.0x")
    assert not any(v for k, v in issues.items() if k not in ("h1.h5", "h2.h5"))


def test_idle_at_the_start_or_end_is_not_a_pause(tmp_path):
    path = _recording(tmp_path / "idle.h5", n=40, pause=(0, 15))
    assert report.build([path])["demos"][0]["issues"] == []
    path = _recording(tmp_path / "idle_end.h5", n=40, pause=(25, 15))
    assert report.build([path])["demos"][0]["issues"] == []


def test_a_file_that_cannot_be_read_is_reported_not_dropped(tmp_path):
    (tmp_path / "broken.h5").write_bytes(b"not hdf5")
    rep = report.build([str(tmp_path)])
    assert rep["unreadable"] == [str(tmp_path / "broken.h5")] and "Could not read" in report.format_text(rep)


def test_report_text_and_json(recordings, capsys):
    folder, a, _ = recordings
    assert main(["report", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "a/model_epoch_50.pth: 3 attempts, 1 success, 1 failed, 1 stopped, 0 unlabelled -> 33%" in out
    assert "Suspicious demos: 2 of 8" in out and "h1.h5::demo_0 [success]: pause 1.4 s at 40%" in out
    assert main(["report", str(folder), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["by_checkpoint"][a]["success"] == 1 and data["disagreement"] is None


def test_report_usage_errors(tmp_path):
    assert main(["report", str(tmp_path / "nowhere")]) == 2
    with pytest.raises(SystemExit) as e:
        main(["report"])
    assert e.value.code == 2


# --- prepare


FAKE_WORKER = """
import os
import numpy as np
from relay_d.dispatch import lerobot_runner, policy_worker


class FakePolicy:
    def __init__(self, checkpoint, device="cpu", state_keys=None, fallback_state_keys=None, task=None):
        self.obs_keys = os.environ.get("FAKE_OBS_KEYS", "robot_joint_pos,agentview_image").split(",")
        self.action_dim, self.fps, self.chunk_steps = int(os.environ.get("FAKE_ACTION_DIM", "4")), 10.0, 1
        self.resets = 0

    def reset(self):
        self.resets += 1

    def get_action(self, obs):
        # what it saw + how many resets: shows the order of the steps and a reset per demo
        return (obs["robot_joint_pos"][: self.action_dim] + 100.0 * self.resets).astype(np.float32)

    def get_action_chunk(self, obs):
        return self.get_action(obs)[None]


lerobot_runner.LeRobotPolicyRunner = FakePolicy

if __name__ == "__main__":
    policy_worker.main()
"""


@pytest.fixture
def fake_runner(tmp_path, monkeypatch):
    (tmp_path / "fake_rl_worker.py").write_text(FAKE_WORKER)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    from relay_d.dispatch.remote_runner import SubprocessPolicyRunner

    def make(checkpoint, device):
        return SubprocessPolicyRunner(backend="lerobot", checkpoint=checkpoint, device=device,
                                      python_executable=sys.executable, worker_module="fake_rl_worker")
    return make


@pytest.fixture
def dataset(tmp_path):
    recs = [_recording(tmp_path / "r1.h5", n=12, label=("success",)),
            _recording(tmp_path / "r2.h5", n=9, label=("failure", "timeout"))]
    out = tmp_path / "ds.h5"
    assert YAMLDrivenConverter(data_config=json.loads(json.dumps(DATA_CONFIG))).convert_multiple_files(
        "robomimic", recs, str(out))
    return str(out)


def test_prepare_replays_the_policy_from_a_reset_per_demo(dataset, fake_runner):
    out = rp.prepare(dataset, "/fake/ckpt", runner_factory=fake_runner, progress=lambda m: None)
    with h5py.File(dataset, "r") as src, h5py.File(out, "r") as f:
        assert f.attrs["checkpoint"] == "/fake/ckpt" and list(f.attrs["obs_keys"]) == ["robot_joint_pos", "agentview_image"]
        for i, name in enumerate(["demo_0", "demo_1"]):
            obs, actions = src[f"data/{name}/obs/robot_joint_pos"][()], src[f"data/{name}/actions"][()]
            g = f[f"data/{name}"]
            np.testing.assert_allclose(g["a_base"][()], obs + 100.0 * (i + 1))  # reset before each demo, in order
            np.testing.assert_allclose(g["delta"][()], actions - g["a_base"][()])
            np.testing.assert_array_equal(g["dones"][()], src[f"data/{name}/dones"][()])
        assert f["data/demo_1"].attrs["outcome"] == "failure" and f["data/demo_1"].attrs["end_reason"] == "timeout"
        assert f["data/demo_0"].attrs["source_file"].endswith("r1.h5")


def test_disagreement_summary(dataset, fake_runner):
    out = rp.prepare(dataset, "/fake/ckpt", runner_factory=fake_runner, progress=lambda m: None)
    d = rp.disagreement(out)
    assert len(d["per_tenth"]) == rp.TIME_BINS and len(d["per_column"]) == 4
    assert [x["outcome"] for x in d["demos"]] == ["failure", "success"]  # 2 resets -> larger delta first
    # own units: action = next sample (+1, the last step repeats: +0), a_base = sample + 100 per reset so far
    assert d["per_column"][0] == pytest.approx((11 * 99 + 100 + 8 * 199 + 200) / 21, abs=1e-3)
    assert 0 < d["demos"][1]["mean"] < d["demos"][0]["mean"]  # fractions of each column's range


def test_disagreement_is_not_drowned_by_a_column_with_big_units(tmp_path):
    """A 0..255 gripper off by 50 and a joint off by 0.5 rad (of a 1 rad range) weigh the same per step."""
    out = tmp_path / "p.h5"
    actions = np.stack([np.linspace(0, 1, 11), np.linspace(0, 255, 11)], axis=1).astype(np.float32)
    with h5py.File(out, "w") as f:
        g = f.create_group("data/demo_0")
        g["delta"] = np.tile([[0.0, 51.0]], (11, 1)).astype(np.float32)  # gripper off by 20% of its range
        g["a_base"] = actions - g["delta"][()]
    assert rp.disagreement(str(out))["demos"][0]["mean"] == pytest.approx(0.1)  # (0% + 20%) / 2 columns


@pytest.mark.parametrize("env, message", [
    ({"FAKE_OBS_KEYS": "robot_joint_pos,nope"}, "does not have"),
    ({"FAKE_ACTION_DIM": "3"}, "action layout"),
])
def test_prepare_refuses_a_policy_that_does_not_fit_and_writes_nothing(dataset, fake_runner, monkeypatch, env, message):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(rp.PrepareError, match=message):
        rp.prepare(dataset, "/fake/ckpt", runner_factory=fake_runner, progress=lambda m: None)
    folder = dataset.rsplit("/", 1)[0]
    assert not [p for p in os.listdir(folder) if "prepare" in p]


def test_prepare_refuses_recordings_and_existing_output(tmp_path, dataset, fake_runner):
    rec = _recording(tmp_path / "raw.h5")
    with pytest.raises(rp.PrepareError, match="not a converted"):
        rp.prepare(rec, "/fake/ckpt", runner_factory=fake_runner)
    out = rp.prepare(dataset, "/fake/ckpt", runner_factory=fake_runner, progress=lambda m: None)
    with pytest.raises(rp.PrepareError, match="already exists"):
        rp.prepare(dataset, "/fake/ckpt", output=out, runner_factory=fake_runner)


def test_report_with_a_prepare_file(recordings, dataset, fake_runner, capsys):
    folder, *_ = recordings
    out = rp.prepare(dataset, "/fake/ckpt", runner_factory=fake_runner, progress=lambda m: None)
    assert main(["report", str(folder), "--prepared", out]) == 0
    text = capsys.readouterr().out
    assert "Policy vs recordings" in text and "% of each action's range" in text and "r2.h5 [failure]" in text


def test_cli_prepare_refusal_exits_1(tmp_path, capsys):
    rec = _recording(tmp_path / "raw.h5")
    assert main(["prepare", "--dataset", rec, "--checkpoint", "/x.pth"]) == 1
    assert "not a converted" in capsys.readouterr().err


def test_rl_package_needs_neither_ros_nor_torch():
    code = ("import sys; import relay_d.rl.cli, relay_d.rl.report, relay_d.rl.prepare, relay_d.rl.config, relay_d.rl.episode; "
            "print([m for m in sys.modules if m.split('.')[0] in ('rclpy', 'torch', 'PyQt5')])")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip() == "[]", res.stderr


def test_cli_env_status_and_start(tmp_path, monkeypatch, capsys, settings_file):
    from relay_d.training import envsetup

    monkeypatch.setenv("RELAYD_ENVS_DIR", str(tmp_path))
    started = []
    monkeypatch.setattr(envsetup, "start", lambda fmt, terminal=True: started.append((fmt, terminal)))
    assert main(["env", "--status"]) == 0 and started == []
    assert "rl environment: missing; RL runs with " + sys.executable in capsys.readouterr().out
    assert main(["env"]) == 0 and started == [("rl", False)]


def test_the_obs_config_next_to_the_dataset_gives_the_fallback_state_order(tmp_path):
    import yaml

    (tmp_path / "action_dispatcher").mkdir()
    (tmp_path / "action_dispatcher" / "obs_config.yaml").write_text(yaml.safe_dump({"config": {"observations": {
        "joints": ["joint_states.position[:]"], "cam": {"source": "image_oak"}, "eef": ["tf.x", "tf.y"]}}},
        sort_keys=False))
    assert rp.obs_config_state_order(str(tmp_path / "ds.h5")) == ["joints", "eef"]  # file order, cameras out
    assert rp.obs_config_state_order(str(tmp_path / "elsewhere" / "ds.h5")) is None


def test_prepare_hands_the_state_order_to_the_policy(dataset, monkeypatch):
    seen = {}

    def runner(checkpoint, device, **kwargs):
        seen.update(kwargs)
        raise rp.PrepareError("stop here")

    monkeypatch.setattr(rp, "default_runner", runner)
    with pytest.raises(rp.PrepareError, match="stop here"):
        rp.prepare(dataset, "/fake/ckpt", policy_state_keys=["robot_joint_pos", "robot_gripper_pos"])
    assert seen["state_keys"] == ["robot_joint_pos", "robot_gripper_pos"]


def test_prepare_reads_a_lerobot_dataset_like_its_robomimic_twin(tmp_path, fake_runner):
    """The same recordings converted both ways prepare to the same a_base / delta / rewards: no second conversion is
    needed for a LeRobot policy. Cameras come out of the videos BGR, as from robomimic (the runner flips them)."""
    pytest.importorskip("av")
    from relay_d.rl import lerobot_episodes

    recs = [_recording(tmp_path / "r1.h5", n=12, label=("success",)),
            _recording(tmp_path / "r2.h5", n=9, label=("failure", "timeout"))]
    for r in recs:  # a plain colour per channel, to see the channel order survive the video
        with h5py.File(r, "a") as f:
            f["data/demo_0/camera_rgb/images"][...] = np.array([200, 100, 30], np.uint8)
    both = {}
    for fmt, out in (("robomimic", tmp_path / "ds.h5"), ("lerobot", tmp_path / "ds_lerobot")):
        assert YAMLDrivenConverter(data_config=json.loads(json.dumps(DATA_CONFIG))).convert_multiple_files(
            fmt, recs, str(out))
        both[fmt] = rp.prepare(str(out), "/fake/ckpt", runner_factory=fake_runner, progress=lambda m: None)
    assert both["lerobot"] == str(tmp_path / "ds_lerobot.prepare.h5")
    with h5py.File(both["robomimic"], "r") as rob, h5py.File(both["lerobot"], "r") as ler:
        assert list(ler.attrs["state_keys"]) == list(rob.attrs["state_keys"])
        for demo, episode in (("demo_0", "episode_0"), ("demo_1", "episode_1")):
            for k in ("a_base", "delta", "rewards", "dones", "state"):
                np.testing.assert_allclose(ler[f"data/{episode}/{k}"][()], rob[f"data/{demo}/{k}"][()], atol=1e-5)
    frames = next(lerobot_episodes.episodes(tmp_path / "ds_lerobot", ["agentview_image"]))[1]["agentview_image"]
    with h5py.File(tmp_path / "ds.h5", "r") as rob:
        assert frames.shape == rob["data/demo_0/obs/agentview_image"].shape
        np.testing.assert_allclose(frames.mean(axis=(0, 1, 2)), rob["data/demo_0/obs/agentview_image"][()].mean(axis=(0, 1, 2)),
                                   atol=6)  # lossy video, same channel order
