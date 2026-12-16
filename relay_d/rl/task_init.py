"""relay-d-rl task: write a task.yaml from a converted dataset and the policy trained on it.

Everything is read from what relay-d-convert left next to the dataset and from the demos themselves:
  acquisition_config      <dataset folder>/acquisition_config.yaml (the config that recorded the demos)
  base_policy.obs_config  <dataset folder>/action_dispatcher/obs_config.yaml
  episode.start_joints    median first joint state of the demos, in the robot's joint order (obs_config joint_names)
  episode.max_seconds     2x the longest demo, rounded up to 5 s
  episode.end             a one-value stream every demo raises then ends low (a gripper that grasps and lets go):
                          the episode looks finished once it is back below the midpoint for 1 s
  residual                folder <dataset folder>/rl, offline = the prepare file (made here when missing),
                          max_delta auto
safety and reward are left for you (commented): a force limit needs the robot, a classifier needs labelled attempts.
"""

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from relay_d.rl.prepare import PrepareError, _demos

END_HOLD_S = 1.0


def _rel(path: str, start: str) -> str:
    """Relative to the task.yaml when close by (the files move together), else absolute with ~."""
    rel = os.path.relpath(os.path.abspath(path), os.path.dirname(os.path.abspath(start)))
    if rel.split(os.sep).count("..") <= 4:
        return rel
    home = os.path.expanduser("~")
    path = os.path.abspath(path)
    return "~" + path[len(home):] if path.startswith(home + os.sep) else path


def _joint_stream(obs_config: dict) -> Tuple[Optional[str], List[str], List[str]]:
    """(stream with every joint position, its recorded order, the robot's order) from obs_config.yaml."""
    cfg = obs_config.get("config", {})
    for name, spec in (cfg.get("input") or {}).items():
        if isinstance(spec, dict) and spec.get("joint_order"):
            for key, specs in (cfg.get("observations") or {}).items():
                if specs == [f"{name}.position[:]"]:
                    return key, list(spec["joint_order"]), list(spec.get("joint_names") or spec["joint_order"])
    return None, [], []


def end_rule(series: Dict[str, List[np.ndarray]]) -> Optional[dict]:
    """The one-value stream that every demo takes high and ends low, with the widest gap: {stream, rises_above,
    falls_below, for_s}, or None when no stream does that (the episode then ends by key / timeout only)."""
    best = None
    for key, demos in series.items():
        if not demos or any(d.ndim != 1 or len(d) < 2 for d in demos):
            continue
        high = min(float(d.max()) for d in demos)  # every demo got at least this high
        low = max(float(d[-1]) for d in demos)  # and ended at most this low
        span = float(np.ptp(np.concatenate(demos)))
        if span > 0 and high > low and (best is None or (high - low) / span > best[0]):
            mid = round((high + low) / 2, 3)
            best = ((high - low) / span, {"stream": key, "rises_above": mid, "falls_below": mid, "for_s": END_HOLD_S})
    return None if best is None else best[1]


def _prepared(dataset: str, checkpoint: str, device: str, progress) -> str:
    """The dataset's prepare file for this checkpoint: the existing one, or a new one."""
    import h5py

    from relay_d.rl import prepare

    path = os.path.splitext(dataset.rstrip(os.sep))[0] + ".prepare.h5"
    if os.path.exists(path):
        with h5py.File(path, "r") as f:
            made_with = str(f.attrs.get("checkpoint", ""))
        if os.path.abspath(made_with) != os.path.abspath(checkpoint):
            raise PrepareError(f"{path} was made with {made_with}, not {checkpoint}: move it away (or pass --prepared)")
        progress(f"Using {path} (same checkpoint)")
        return path
    return prepare.prepare(dataset, checkpoint, path, device, progress=progress)


def make_task(dataset: str, checkpoint: str, output: Optional[str] = None, task: Optional[str] = None,
              instruction: Optional[str] = None, prepared: Optional[str] = None, device: str = "cuda",
              progress=print) -> str:
    """Write the task.yaml and return its path. Raises PrepareError when something it needs is missing."""
    from relay_d.rl.config import TaskConfigError, load_task

    dataset = os.path.abspath(dataset.rstrip(os.sep))
    folder = os.path.dirname(dataset)
    acquisition = os.path.join(folder, "acquisition_config.yaml")
    obs_config = os.path.join(folder, "action_dispatcher", "obs_config.yaml")
    for path in (dataset, acquisition, obs_config, checkpoint):
        if not os.path.exists(path):
            raise PrepareError(f"{path} not found (relay-d-convert writes the configs next to the dataset)")
    output = os.path.abspath(output or os.path.join(folder, "task.yaml"))
    if os.path.exists(output):
        raise PrepareError(f"{output} already exists; not overwriting it")
    with open(obs_config) as f:
        obs = yaml.safe_load(f) or {}
    with open(acquisition) as f:
        rate = float((yaml.safe_load(f) or {}).get("config", {}).get("recording_frequency") or 0)
    if rate <= 0:
        raise PrepareError(f"{acquisition}: no config.recording_frequency (needed for the demos' durations)")
    joints_key, recorded, robot = _joint_stream(obs)
    if joints_key is None:
        raise PrepareError(f"{obs_config}: no observation is a joint input's position[:] (needed for start_joints)")
    vector_keys = [k for k, v in (obs.get("config", {}).get("observations") or {}).items()
                   if not (isinstance(v, dict) and "source" in v)]

    starts, lengths, series = [], [], {k: [] for k in vector_keys if k != joints_key}
    with _demos(dataset) as (_first, demos):
        for _name, o, actions, *_ in demos(vector_keys):
            lengths.append(len(actions))
            starts.append(np.asarray(o[joints_key][0], float))
            for k in series:
                series[k].append(np.asarray(o[k], float).reshape(len(actions), -1).squeeze(1)
                                 if np.size(o[k]) == len(actions) else np.zeros((0, 2)))  # only one-value streams
    if not lengths:
        raise PrepareError(f"{dataset}: no demos")
    start = np.median(np.stack(starts), axis=0)
    start = [round(float(start[recorded.index(j)]), 4) for j in robot]
    max_seconds = 5 * math.ceil(2 * max(lengths) / rate / 5)
    end = end_rule(series)
    prepared = os.path.abspath(prepared) if prepared else _prepared(dataset, checkpoint, device, progress)

    name = task or os.path.splitext(os.path.basename(dataset))[0]
    data = {
        "task": name,
        "instruction": instruction or name.replace("_", " "),
        "acquisition_config": _rel(acquisition, output),
        "base_policy": {"checkpoint": _rel(checkpoint, output), "obs_config": _rel(obs_config, output)},
        "episode": {"max_seconds": max_seconds, "start_joints": start, **({"end": end} if end else {})},
        "residual": {"folder": _rel(os.path.join(folder, "rl"), output), "offline": [_rel(prepared, output)],
                     "eval_every": 5},
    }
    text = (f"# Written by relay-d-rl task from {len(lengths)} demos of {dataset} (see relay_d/rl/task_init.py).\n"
            "# Review it before the arm moves. Paths are relative to this file.\n"
            + yaml.safe_dump(data, sort_keys=False, default_flow_style=None)
            + "# episode.start_joints: the demos' median start, robot joint order. episode.end: the episode looks\n"
              "#   finished (the arm stops, you label it) once `stream` went above rises_above, then stayed below\n"
              "#   falls_below for for_s seconds; delete it to end episodes by key only.\n"
              "# residual.max_delta: auto (2% of each action column's range in the demos).\n"
              "# safety:\n#   max_tcp_force_n: 0        # N, 0 = off: measure your task's contact force first\n"
              "# reward:                     # once there are labelled attempts (relay-d-rl success-train)\n"
              "#   success_model: success.npz\n")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w") as f:
        f.write(text)
    try:
        load_task(output)
    except TaskConfigError as e:  # our own output must load: keep it to look at, but say so
        raise PrepareError(f"wrote {output}, but it does not load: {e}") from e
    progress(f"start_joints {start} ({', '.join(robot)}); max_seconds {max_seconds}; "
             + (f"ends when {end['stream']} rises above then falls below {end['falls_below']:g}" if end
                else "no end rule found (episodes end by key / timeout)"))
    return output
