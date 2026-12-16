"""RL on the GPU by default: the residual node's base policy, relay-d-rl learn / prepare and the RL page take the
infer_device setting (cuda) like lfd-inference-node; the learner falls back to the CPU where CUDA is missing.
On the CPU a 320x180 camera policy took 27 ms a step (p95 39 ms): with the learner beside it, the robot's 30 Hz
loop fell to 17-20 Hz in simulation."""

import importlib.util
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest
import yaml


def _task(tmp_path):
    for name in ("acq.yaml", "model.pth", "obs.yaml", "demos.prepare.h5"):
        (tmp_path / name).write_text("x")
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump({
        "task": "ram", "instruction": "x", "acquisition_config": "acq.yaml",
        "base_policy": {"checkpoint": "model.pth", "obs_config": "obs.yaml"},
        "episode": {"max_seconds": 10, "start_joints": [0.0] * 6},
        "residual": {"max_delta": 0.02, "folder": "rl", "offline": ["demos.prepare.h5"], "python": "model.pth"}}))
    return task


@pytest.mark.parametrize("setting, flag, expected", [
    (None, [], "cuda"),  # the default: off the CPU the robot's loop needs (was cpu)
    ("cpu", [], "cpu"),  # a machine set up for the CPU
    (None, ["--device", "cpu"], "cpu"),  # the flag wins
])
def test_learn_takes_the_infer_device_setting(tmp_path, monkeypatch, settings_file, setting, flag, expected):
    from relay_d.rl import cli
    from relay_d.training import launcher
    from relay_d.utils import user_settings

    if setting:
        user_settings.save({"infer_device": setting})
    started = {}
    monkeypatch.setattr(launcher, "start_job", lambda base, kind, make_argv, meta=None, terminal=True:
                        started.update(argv=make_argv(tmp_path)) or tmp_path / "training_runs" / "learner_1")
    assert cli.main(["learn", "--task", str(_task(tmp_path)), *flag]) == 0
    argv = started["argv"]
    assert argv[argv.index("--device") + 1] == expected


def test_prepare_takes_the_infer_device_setting(tmp_path, monkeypatch, settings_file):
    from relay_d.rl import cli, prepare

    got = {}
    monkeypatch.setattr(prepare, "prepare", lambda dataset, checkpoint, output, device, progress=None, **kw:
                        got.update(device=device) or "out.prepare.h5")
    assert cli.main(["prepare", "--dataset", "d.h5", "--checkpoint", "m.pth"]) == 0 and got["device"] == "cuda"
    assert cli.main(["prepare", "--dataset", "d.h5", "--checkpoint", "m.pth", "--device", "cpu"]) == 0
    assert got["device"] == "cpu"


def test_the_residual_node_leaves_the_base_policy_device_to_the_setting(monkeypatch):
    """No --device (rl_session.py passes none): InferenceSession takes infer_device, as lfd-inference-node does."""
    pytest.importorskip("rclpy")
    from relay_d.dispatch import inference_node
    from relay_d.rl import residual_node

    got = {}

    class Session:
        def __init__(self, **kwargs):
            got.update(kwargs)

        def run(self, parent_pid=None, hz=None):
            return True

        def close(self):
            pass

    monkeypatch.setattr(inference_node, "signals_run_the_safe_stop", lambda: None)
    monkeypatch.setattr(residual_node, "ResidualSession", Session)
    args = ["--checkpoint", "m.pth", "--obs-config", "o.yaml", "--action-config", "a.yaml", "--actor-dir", "actors",
            "--max-delta", "0.02", "--log-dir", "steps"]
    assert residual_node.main(args) == 0 and got["device"] is None  # was "cpu"
    assert residual_node.main(args + ["--device", "cpu"]) == 0 and got["device"] == "cpu"


def test_the_learner_falls_back_to_the_cpu_without_cuda(tmp_path):
    from relay_d.training import envsetup

    python = sys.executable if importlib.util.find_spec("torch") else envsetup.ready_python("rl")
    if not python:
        pytest.skip("no Python with torch (relay-d-rl env)")
    online = tmp_path / "episodes"
    online.mkdir()
    with h5py.File(online / "e1.h5", "w") as f:
        f.attrs["state_keys"] = ["q"]
        g = f.create_group("data/episode")
        g["state"], g["delta"] = np.zeros((4, 5), np.float32), np.zeros((4, 2), np.float32)
        g["rewards"], g["dones"] = np.zeros(4, np.float32), np.zeros(4, np.float32)
    p = subprocess.run([str(python), "-m", "relay_d.rl.learner", "--actor-dir", str(tmp_path / "actors"),
                        "--max-delta", "0.02", "--online", str(online), "--max-versions", "1", "--poll", "0.1",
                        "--threads", "1", "--batch", "4", "--device", "cuda"],
                       capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONPATH": os.getcwd(), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})
    out = p.stdout + p.stderr
    assert p.returncode == 0 and "learning on the CPU" in out and "Actor version 1" in out, out
