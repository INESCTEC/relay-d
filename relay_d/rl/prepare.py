"""Replay a trained policy over a converted dataset (a robomimic .h5 or a LeRobot folder): what the policy would have
done at every recorded step. A LeRobot dataset gives the policy its own state order and the decoded video frames it
was trained on (relay_d.rl.lerobot_episodes); prefer the very dataset the policy was trained on.

For each demo, in order and from a reset policy (RNNs and action queues are stateful), the policy gets the demo's
observations exactly as it was trained on them, and its action is stored next to the recorded one:
    a_base[t] = policy(obs[t])          delta[t] = action[t] - a_base[t]
action[t] is what the robot (or the person driving it) really did next (Relay-D's actions are the measured next
state), so delta is the correction RL starts from, and |delta| shows where the policy disagrees with the recordings.

The output (``<dataset>.prepare.h5``) has, per demo: a_base, delta, rewards, dones (from the dataset, i.e. from the
outcome labels), state (what the residual actor sees: the vector observations + a_base, relay_d.rl.buffer) and the
source / outcome attributes the converter wrote. It is also the residual learner's offline (demo) data. Root attributes say which checkpoint and
dataset it was made from. A sampling policy (GMM, diffusion) gives one sample per step: a_base is not reproducible.
"""

import os
from contextlib import contextmanager
from datetime import datetime
from typing import Callable, Dict, List, Optional

import h5py
import numpy as np

from relay_d.rl.buffer import state_keys
from relay_d.utils.coloring_logger import logger

KEPT_ATTRS = ("source_file", "source_demo", "outcome", "end_reason")
TIME_BINS = 10  # disagreement per tenth of an episode


class PrepareError(ValueError):
    """The inputs cannot be prepared; the message says why. Nothing was written."""


def demo_order(f: h5py.File) -> List[str]:
    return sorted(f["data"], key=lambda n: int(n.rsplit("_", 1)[1]) if n.rsplit("_", 1)[-1].isdigit() else n)


def _check_dataset(path: str) -> None:
    from relay_d.rl.lerobot_episodes import is_lerobot_dataset

    if is_lerobot_dataset(path):
        return
    if not os.path.isfile(path):
        raise PrepareError(f"{path}: no such file (a robomimic .h5 or a LeRobot dataset folder)")
    try:
        with h5py.File(path, "r") as f:
            if "mask" not in f or "data" not in f:
                raise PrepareError(f"{path} is not a converted dataset (relay-d-convert: a robomimic .h5 or a LeRobot folder)")
    except OSError as e:
        raise PrepareError(f"{path} could not be read: {e}") from e


@contextmanager
def _demos(dataset: str):
    """(obs of the first demo for checks, a function obs_keys -> iterator of (name, obs, actions, rewards, dones,
    attrs)) for a robomimic .h5 or a LeRobot dataset folder."""
    from relay_d.rl import lerobot_episodes

    if lerobot_episodes.is_lerobot_dataset(dataset):
        def lerobot(obs_keys):
            for name, obs, actions, rewards, dones in lerobot_episodes.episodes(dataset, obs_keys):
                yield name, obs, actions, rewards, dones, {}

        yield lerobot_episodes.obs_spec(dataset), lerobot
        return
    with h5py.File(dataset, "r") as src:
        names = demo_order(src)

        def robomimic(obs_keys):
            for name in names:
                demo = src["data"][name]
                yield (name, {k: demo["obs"][k] for k in obs_keys}, demo["actions"][()], demo["rewards"][()],
                       demo["dones"][()], {k: demo.attrs[k] for k in KEPT_ATTRS if k in demo.attrs})

        yield src["data"][names[0]]["obs"], robomimic


def obs_config_state_order(dataset: str) -> Optional[List[str]]:
    """The vector observations of the obs_config.yaml written next to a converted dataset, in its order (the camera
    ones have a ``source:``): what live inference falls back on for a LeRobot policy's state when the policy's training
    dataset has moved (train_config.json still names its old place)."""
    import yaml

    path = os.path.join(os.path.dirname(os.path.abspath(dataset)), "action_dispatcher", "obs_config.yaml")
    try:
        with open(path) as f:
            observations = (yaml.safe_load(f) or {}).get("config", {}).get("observations") or {}
    except (OSError, yaml.YAMLError):
        return None
    return [k for k, v in observations.items() if not (isinstance(v, dict) and "source" in v)] or None


def default_runner(checkpoint: str, device: str = "cpu", python: Optional[str] = None,
                   fallback_state_keys: Optional[List[str]] = None, state_keys: Optional[List[str]] = None):
    """The policy in its own worker process (its venv), as lfd-inference-node runs it."""
    from relay_d.dispatch.api import detect_backend
    from relay_d.dispatch.remote_runner import SubprocessPolicyRunner

    kwargs = {"python_executable": python} if python else {}
    return SubprocessPolicyRunner(backend=detect_backend(checkpoint), checkpoint=checkpoint, device=device,
                                  fallback_state_keys=fallback_state_keys, state_keys=state_keys, **kwargs)


def prepare(dataset: str, checkpoint: str, output: Optional[str] = None, device: str = "cpu",
            runner_factory: Optional[Callable] = None, progress: Callable[[str], None] = logger.info,
            policy_state_keys: Optional[List[str]] = None) -> str:
    """Write the prepare file and return its path. Raises PrepareError before writing when the inputs do not fit."""
    _check_dataset(dataset)
    output = output or os.path.splitext(dataset.rstrip(os.sep))[0] + ".prepare.h5"  # a LeRobot folder: next to it
    if os.path.exists(output):
        raise PrepareError(f"{output} already exists; not overwriting it")
    from relay_d.rl import lerobot_episodes

    if policy_state_keys is None and lerobot_episodes.is_lerobot_dataset(dataset):
        policy_state_keys = lerobot_episodes.state_order(dataset)  # the dataset the policy was trained on, in its order
    runner = (runner_factory(checkpoint, device) if runner_factory else
              default_runner(checkpoint, device, fallback_state_keys=obs_config_state_order(dataset),
                             state_keys=policy_state_keys))
    partial = output + ".partial"
    try:
        with _demos(dataset) as (first_obs, demos):
            missing = [k for k in runner.obs_keys if k not in first_obs]
            if missing:
                raise PrepareError(f"the policy reads {missing}, which the dataset does not have "
                                   f"(it has {sorted(first_obs)}): convert the recordings with the policy's config")
            keys = state_keys(runner.obs_keys, first_obs, per_step=False)
            with h5py.File(partial, "w") as out:
                out.attrs.update({"checkpoint": os.path.abspath(checkpoint), "dataset": os.path.abspath(dataset),
                                  "created": datetime.now().isoformat(timespec="seconds"),
                                  "obs_keys": list(runner.obs_keys), "state_keys": keys})
                for i, (name, obs, actions, rewards, dones, attrs) in enumerate(demos(runner.obs_keys)):
                    runner.reset()
                    a_base = np.stack([np.asarray(runner.get_action({k: v[t] for k, v in obs.items()}), np.float32)
                                       for t in range(len(actions))])
                    if a_base.shape != actions.shape:
                        raise PrepareError(f"the policy outputs {a_base.shape[1:]} per step, the dataset's actions are "
                                           f"{actions.shape[1:]}: not the same action layout")
                    g = out.create_group(f"data/{name}")
                    g["a_base"], g["delta"] = a_base, (actions - a_base).astype(np.float32)
                    g["rewards"], g["dones"] = rewards, dones
                    g["state"] = np.concatenate([np.asarray(obs[k]).reshape(len(actions), -1) for k in keys] + [a_base],
                                                axis=1).astype(np.float32)
                    g.attrs.update(attrs)
                    progress(f"{name}: {len(actions)} steps, mean |delta| {float(np.abs(g['delta'][()]).mean()):.4f} "
                             f"({i + 1})")
        os.replace(partial, output)
    except BaseException:
        if os.path.exists(partial):
            os.remove(partial)
        raise
    finally:
        runner.close()
    return output


def disagreement(prepared: str) -> Dict:
    """Where the policy disagrees with the recordings. Columns have different units (rad, a 0..255 gripper), so the
    per-step score is |delta| as a fraction of each column's range in the recorded actions, averaged over columns:
    per tenth of an episode and per demo (largest first). ``per_column`` stays in each column's own units."""
    with h5py.File(prepared, "r") as f:
        names = demo_order(f)
        deltas = [np.abs(f["data"][n]["delta"][()]) for n in names]
        actions = np.concatenate([f["data"][n]["a_base"][()] + f["data"][n]["delta"][()] for n in names])
        span = np.ptp(actions, axis=0)
        span[span == 0] = 1.0  # a constant column: score in its own units
        per_bin, bin_counts, demos = np.zeros(TIME_BINS), np.zeros(TIME_BINS), []
        for name, d in zip(names, deltas, strict=True):
            n = len(d)
            step = (d / span).mean(axis=1)
            bins = np.minimum((np.arange(n) * TIME_BINS) // max(n, 1), TIME_BINS - 1)
            np.add.at(per_bin, bins, step)
            np.add.at(bin_counts, bins, 1)
            g = f["data"][name]
            demos.append({"demo": name, "steps": n, "mean": float(step.mean()), "max": float(step.max()),
                          "outcome": str(g.attrs.get("outcome", "unlabelled")),
                          "source": os.path.basename(str(g.attrs.get("source_file", ""))) or None})
        return {
            "checkpoint": str(f.attrs.get("checkpoint", "")),
            "per_column": np.concatenate(deltas).mean(axis=0).round(6).tolist(),
            "per_tenth": (per_bin / np.maximum(bin_counts, 1)).round(6).tolist(),
            "demos": sorted(demos, key=lambda x: x["mean"], reverse=True),
        }
