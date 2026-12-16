"""The success classifier (relay_d.rl.success): which frames it learns from, the logistic regression, and, in the rl
environment (torch), the frozen ResNet18 + the live worker."""

import os
import subprocess

import h5py
import numpy as np
import pytest

from relay_d.acquisition.outcomes import set_outcome
from relay_d.rl import success
from relay_d.training import envsetup

TORCH_PY = envsetup.ready_python("rl") or envsetup.ready_python("robomimic")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BGR_RED, BGR_BLUE = (0, 0, 220), (220, 0, 0)  # as an OAK records them (bgr8)


def _episode(path, colour, label=None, n=6):
    with h5py.File(path, "w") as f:
        g = f.create_group("data/demo_0/image_oak_rgb")
        g.attrs["image_encoding"] = "bgr8"
        frames = np.zeros((n, 48, 64, 3), np.uint8)
        frames[:] = np.array(colour, np.uint8)
        frames[:, :8] = 128  # something that is the same in every episode
        g["images"] = frames
        f.create_group("data/demo_0/metadata").attrs.update({"total_samples": n})
    if label:
        set_outcome(str(path), *label, source="operator_key")
    return str(path)


def test_it_learns_from_the_end_of_finished_episodes_only(tmp_path):
    _episode(tmp_path / "ok.h5", BGR_RED, ("success", "success"))
    _episode(tmp_path / "bad.h5", BGR_BLUE, ("failure", "failure"))
    _episode(tmp_path / "demo.h5", BGR_RED)  # unlabelled teleop demo: a success
    _episode(tmp_path / "late.h5", BGR_BLUE, ("failure", "timeout"))  # stopped before the end: says nothing
    frames, labels, groups, encoding = success.last_frames([str(tmp_path)], "image_oak_rgb", last=2)
    assert encoding == "bgr8" and len(frames) == 6 and frames[0].shape == (48, 64, 3)
    by_file = {os.path.basename(g.split("::")[0]): y for g, y in zip(groups, labels)}
    assert by_file == {"ok.h5": 1, "bad.h5": 0, "demo.h5": 1}
    with pytest.raises(ValueError, match="no finished episode"):
        success.last_frames([str(tmp_path)], "image_d415_color")


def test_the_logistic_regression_separates_and_is_checked_on_held_out_episodes():
    rng = np.random.default_rng(0)
    labels = np.array([1] * 30 + [0] * 10)
    features = rng.normal(size=(40, 512)).astype(np.float32)
    features[:, :40] += (2 * labels - 1)[:, None]  # what the scene shows moves many image features a little
    model = success.fit(features, labels)
    assert ((success.predict(model, features) >= 0.5) == labels).mean() == 1.0
    groups = [f"ep{i // 2}" for i in range(40)]  # two frames per episode
    assert success.cross_validate(features, labels, groups) >= 0.9
    noise = rng.normal(size=(40, 512)).astype(np.float32)
    assert success.cross_validate(noise, labels, groups) < 0.9  # nothing to learn: not a perfect score


@pytest.mark.skipif(TORCH_PY is None, reason="no Python with torch (relay-d-rl env)")
def test_train_then_the_live_worker_labels_new_frames(tmp_path):
    folder = tmp_path / "attempts"
    folder.mkdir()
    for i in range(6):
        _episode(folder / f"ok{i}.h5", BGR_RED, ("success", "success"))
        _episode(folder / f"bad{i}.h5", BGR_BLUE, ("failure", "failure"))
    model = tmp_path / "success"
    env = {**os.environ, "PYTHONPATH": ROOT}
    res = subprocess.run([TORCH_PY, "-m", "relay_d.rl.success", str(folder), "--camera", "image_oak_rgb",
                          "--output", str(model)], capture_output=True, text=True, timeout=300, env=env)
    assert res.returncode == 0 and "6 successful + 6 failed" in res.stdout and "accuracy 100%" in res.stdout, \
        res.stdout + res.stderr[-2000:]
    from relay_d.dispatch.remote_runner import SubprocessPolicyRunner

    runner = SubprocessPolicyRunner(backend="relay_d.rl.success:SuccessWorker", checkpoint=str(model) + ".npz",
                                    python_executable=TORCH_PY, env="rl")
    try:
        frame = np.zeros((72, 96, 3), np.uint8)  # another size than in training: the encoder resizes
        frame[:] = BGR_RED
        frame[:, :12] = 128
        p_red = float(runner.get_action({"image": frame})[0])
        frame[:] = BGR_BLUE
        p_blue = float(runner.get_action({"image": frame})[0])
    finally:
        runner.close()
    assert p_red > 0.8 and p_blue < 0.2, (p_red, p_blue)
