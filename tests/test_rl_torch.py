"""RL step 6 with torch: SAC, the residual actor runner, the learner. Run in the rl environment (or robomimic's, which
also has torch); skipped without one, so not in CI."""

import os
import subprocess
import textwrap

import h5py
import numpy as np
import pytest

from relay_d.training import envsetup

TORCH_PY = envsetup.ready_python("rl") or envsetup.ready_python("robomimic")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(TORCH_PY is None, reason="no Python with torch (relay-d-rl env)")


def _run(code, timeout=600):
    res = subprocess.run([TORCH_PY, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=timeout,
                         env={**os.environ, "PYTHONPATH": ROOT})
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    return res.stdout


def test_sac_starts_at_zero_and_learns_a_one_step_task():
    out = _run("""
        import numpy as np, torch
        from relay_d.rl.sac import SAC
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        sac = SAC(3, 2)
        s = torch.zeros(1, 3)
        assert sac.actor(s, explore=False)[0].abs().max().item() == 0.0  # mean 0: delta 0 before learning
        sac.set_state_stats(np.zeros(3), np.zeros(3))  # a column constant in the demos: std floor + clip
        assert sac.actor.normalise(torch.full((1, 3), 5.0)).abs().max().item() == 10.0
        # one step, done: the reward is best at action (0.6, -0.6)
        for i in range(1500):
            state = rng.normal(size=(128, 3)).astype(np.float32)
            a = rng.uniform(-1, 1, size=(128, 2)).astype(np.float32)
            r = (1 - ((a - [0.6, -0.6]) ** 2).sum(1)).astype(np.float32)
            loss = sac.update({"state": state, "action": a, "reward": r, "next_state": state,
                               "done": np.ones(128, np.float32)})
        mean = sac.actor(torch.as_tensor(rng.normal(size=(64, 3)), dtype=torch.float32), explore=False)[0].mean(0)
        print("MEAN", mean.tolist(), loss)
        assert mean[0] > 0.3 and mean[1] < -0.3, mean
    """)
    assert "MEAN" in out


def test_the_actor_runner_loads_the_newest_version_and_stays_within_max_delta(tmp_path):
    _run(f"""
        import numpy as np, torch
        from relay_d.rl.actor_worker import ResidualActor
        from relay_d.rl.sac import SAC, save_actor, latest_version
        folder = {str(tmp_path / 'actors')!r}
        actor = ResidualActor(folder, action_dim=2, max_delta=0.05)
        obs = {{"state": np.ones(3, np.float32), "explore": np.array([1.0], np.float32)}}
        assert actor.get_action(obs).tolist() == [0.0, 0.0, 0.0] and actor.obs_keys == ["state", "explore"]
        sac = SAC(3, 2)
        with torch.no_grad():
            sac.actor.body[-1].bias[:2] = 5.0  # a mean far beyond the bound
        save_actor(folder, sac.actor, 1, {{"max_delta": 0.05}})
        assert actor.get_action(obs)[-1] == 0.0  # loaded at reset only
        actor.reset()
        a = actor.get_action(obs)
        assert a[-1] == 1.0 and (np.abs(a[:2]) <= 0.05 + 1e-6).all() and a[0] > 0.04, a
        obs["explore"][:] = 0.0
        assert actor.get_action(obs).tolist() == actor.get_action(obs).tolist()  # evaluation: the mean
        save_actor(folder, sac.actor, 2, {{}})
        actor.reset()
        assert actor.get_action(obs)[-1] == 2.0 and latest_version(folder)["version"] == 2
    """)


def _data(path, n_demos=2, steps=30, state_keys=("x", "y")):
    rng = np.random.default_rng(1)
    with h5py.File(path, "w") as f:
        f.attrs["state_keys"] = list(state_keys)
        for i in range(n_demos):
            g = f.create_group(f"data/demo_{i}")
            g["state"] = rng.normal(size=(steps, 4)).astype(np.float32)
            g["delta"] = rng.normal(scale=0.01, size=(steps, 2)).astype(np.float32)
            g["rewards"] = np.r_[np.zeros(steps - 1), 1].astype(np.float32)
            g["dones"] = np.r_[np.zeros(steps - 1), 1].astype(np.float32)
    return str(path)


def test_the_learner_pretrains_on_demos_then_learns_from_episodes_and_resumes(tmp_path):
    demos = _data(tmp_path / "demos.prepare.h5")
    online, actors = tmp_path / "episodes", tmp_path / "actors"
    online.mkdir()
    cmd = [TORCH_PY, "-m", "relay_d.rl.learner", "--actor-dir", str(actors), "--max-delta", "0.02", "--offline", demos,
           "--online", str(online), "--pretrain", "20", "--utd", "1", "--batch", "16", "--poll", "0.1"]
    env = {**os.environ, "PYTHONPATH": ROOT}
    res = subprocess.run(cmd + ["--max-versions", "1"], capture_output=True, text=True, timeout=300, env=env)
    assert res.returncode == 0 and "Actor version 1: pre-trained on 1 demo file(s)" in res.stdout, res.stderr[-2000:]
    _data(online / "ep_1.h5", n_demos=1, steps=10)
    res = subprocess.run(cmd + ["--max-versions", "2"], capture_output=True, text=True, timeout=300, env=env)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "Resumed at version 1" in res.stdout and "Actor version 2: +1 episode(s), 10 steps" in res.stdout
    assert sorted(os.listdir(actors)) == ["actor_00001.pt", "actor_00002.pt", "latest.json", "learner.pt"]


def test_a_bad_episode_file_is_skipped_and_the_learner_goes_on(tmp_path):
    demos = _data(tmp_path / "demos.prepare.h5")
    online, actors = tmp_path / "episodes", tmp_path / "actors"
    online.mkdir()
    (online / "broken.h5").write_bytes(b"not hdf5")
    _data(online / "other_state.h5", n_demos=1, steps=5, state_keys=("x", "z"))  # another obs config
    _data(online / "good.h5", n_demos=1, steps=10)
    cmd = [TORCH_PY, "-m", "relay_d.rl.learner", "--actor-dir", str(actors), "--max-delta", "0.02", "--offline", demos,
           "--online", str(online), "--pretrain", "5", "--utd", "1", "--batch", "16", "--poll", "0.1", "--max-versions", "2"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env={**os.environ, "PYTHONPATH": ROOT})
    assert res.returncode == 0, res.stderr[-2000:]
    assert "Skipped episode file" in res.stdout and "broken.h5" in res.stdout and "is not the demos'" in res.stdout
    assert "Actor version 2: +1 episode(s), 10 steps" in res.stdout
