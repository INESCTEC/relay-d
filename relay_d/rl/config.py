"""task.yaml: everything specific to one task, so the RL code needs nothing new per task.

    task: ram_removal                                  # name, used in labels and reports
    instruction: "remove the RAM stick from the motherboard"
    acquisition_config: ../relay_d/acquisition_config.yaml    # paths: relative to this file, ~ allowed
    base_policy:
      checkpoint: ~/robot_data/ram_removal/runs/.../model.pth # robomimic .pth or LeRobot pretrained_model
      obs_config: ~/robot_data/ram_removal/.../obs_config.yaml
    episode:
      max_seconds: 20                                  # then it ends as a timeout (stopped, not terminal)
      start_joints: [1.75, -1.78, -0.10, -1.54, -1.57, -0.11]   # each episode starts here (robot's joint order)
    safety:                                            # handed to the robot's executor; 0 / absent = off
      max_tcp_force_n: 35
      workspace_min: [-0.70, -0.40, 0.02]              # both or neither
      workspace_max: [-0.30, 0.40, 0.40]

    residual:                                          # optional: RL on top (without it, the policy runs unchanged)
      max_delta: 0.02                                  # largest correction per action column (rad, gripper units...)
      folder: ~/robot_data/ram_removal/rl              # actors/, steps/, episodes/, training_runs/ (the learner)
      offline: [~/robot_data/ram_removal/datasets/demos.prepare.h5]   # the demos (relay-d-rl prepare)
      eval_every: 5                                    # every 5th episode: the actor's mean, no exploration
      python: ~/.relayd/envs/rl/bin/python             # optional: Python with torch (default: the rl environment)

``reward`` and ``rl`` are reserved (accepted, not read yet). Any other key is an error: a typo must fail before the
arm moves, not be ignored.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

SECTIONS = {"task", "instruction", "acquisition_config", "base_policy", "episode", "safety", "residual"}
RESERVED = {"reward", "rl"}


class TaskConfigError(ValueError):
    """task.yaml cannot be used; the message names the file and the key."""


@dataclass(frozen=True)
class Residual:
    max_delta: float
    folder: str
    offline: List[str]
    eval_every: int = 5
    python: Optional[str] = None

    def path(self, name: str) -> str:
        """actors / steps / episodes inside ``folder``."""
        return os.path.join(self.folder, name)


@dataclass(frozen=True)
class TaskConfig:
    path: str
    task: str
    instruction: str
    acquisition_config: str
    checkpoint: str
    obs_config: str
    max_seconds: float
    start_joints: List[float]
    max_tcp_force_n: float = 0.0
    workspace_min: Optional[List[float]] = None
    workspace_max: Optional[List[float]] = None
    residual: Optional[Residual] = None
    reserved: Dict[str, Any] = field(default_factory=dict)

    def executor_parameters(self) -> Dict[str, Any]:
        """The ROS parameters the robot's executor needs for this task (home pose + safety)."""
        params: Dict[str, Any] = {"home_joints": list(self.start_joints), "max_tcp_force": self.max_tcp_force_n}
        if self.workspace_min is not None:
            params.update(workspace_min=list(self.workspace_min), workspace_max=list(self.workspace_max))
        return params


def _fail(path: str, key: str, message: str):
    raise TaskConfigError(f"{path}: {key}: {message}")


def _section(path: str, data: dict, key: str) -> dict:
    value = data.get(key)
    if not isinstance(value, dict):
        _fail(path, key, "missing, or not a mapping")
    return value


def _text(path: str, value, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(path, key, "missing, or not text")
    return value.strip()


def _number(path: str, value, key: str, minimum: float = 0.0, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, key, f"must be a number, not {value!r}")
    if value < minimum or (strict and value == minimum):
        _fail(path, key, f"must be {'>' if strict else '>='} {minimum}, not {value}")
    return float(value)


def _numbers(path: str, value, key: str, length: Optional[int] = None) -> List[float]:
    if not isinstance(value, list) or not value or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                       for v in value):
        _fail(path, key, f"must be a list of numbers, not {value!r}")
    if length is not None and len(value) != length:
        _fail(path, key, f"needs {length} values, not {len(value)}")
    return [float(v) for v in value]


def _file(path: str, value, key: str, check: bool) -> str:
    resolved = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)),
                                             os.path.expanduser(_text(path, value, key))))
    if check and not os.path.exists(resolved):
        _fail(path, key, f"{resolved} does not exist")
    return resolved


def load_task(path: str, check_files: bool = True) -> TaskConfig:
    """Read and check a task.yaml. ``check_files``: the acquisition config, checkpoint and obs config must exist."""
    path = os.fspath(path)
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except OSError as e:
        raise TaskConfigError(f"{path}: cannot be read ({e})") from e
    except yaml.YAMLError as e:
        raise TaskConfigError(f"{path}: not valid YAML ({e})") from e
    if not isinstance(data, dict):
        raise TaskConfigError(f"{path}: not a mapping of keys")
    if unknown := sorted(set(data) - SECTIONS - RESERVED):
        raise TaskConfigError(f"{path}: unknown key(s) {', '.join(unknown)} (known: {', '.join(sorted(SECTIONS | RESERVED))})")

    policy, episode = _section(path, data, "base_policy"), _section(path, data, "episode")
    safety = data.get("safety") or {}
    if not isinstance(safety, dict):
        _fail(path, "safety", "not a mapping")
    for name, section, known in (("base_policy", policy, {"checkpoint", "obs_config"}),
                                 ("episode", episode, {"max_seconds", "start_joints"}),
                                 ("safety", safety, {"max_tcp_force_n", "workspace_min", "workspace_max"})):
        if extra := sorted(set(section) - known):
            _fail(path, name, f"unknown key(s) {', '.join(extra)} (known: {', '.join(sorted(known))})")
    residual = None
    if data.get("residual") is not None:
        r = _section(path, data, "residual")
        if extra := sorted(set(r) - {"max_delta", "folder", "offline", "eval_every", "python"}):
            _fail(path, "residual", f"unknown key(s) {', '.join(extra)}")
        offline = r.get("offline") or []
        if not isinstance(offline, list):
            _fail(path, "residual.offline", "must be a list of prepare files")
        eval_every = r.get("eval_every", 5)
        if isinstance(eval_every, bool) or not isinstance(eval_every, int) or eval_every < 1:
            _fail(path, "residual.eval_every", f"must be a whole number >= 1, not {eval_every!r}")
        residual = Residual(
            max_delta=_number(path, r.get("max_delta"), "residual.max_delta", 0.0, strict=True),
            folder=_file(path, r.get("folder"), "residual.folder", False),
            offline=[_file(path, f, "residual.offline", check_files) for f in offline],
            eval_every=eval_every,
            python=_file(path, r["python"], "residual.python", check_files) if r.get("python") else None,
        )
    if ("workspace_min" in safety) != ("workspace_max" in safety):
        _fail(path, "safety", "workspace_min and workspace_max: both or neither")
    lo = _numbers(path, safety["workspace_min"], "safety.workspace_min", 3) if "workspace_min" in safety else None
    hi = _numbers(path, safety["workspace_max"], "safety.workspace_max", 3) if "workspace_max" in safety else None
    if lo is not None and any(a >= b for a, b in zip(lo, hi, strict=True)):
        _fail(path, "safety", f"workspace_min {lo} must be below workspace_max {hi}")

    return TaskConfig(
        path=os.path.abspath(path),
        task=_text(path, data.get("task"), "task"),
        instruction=_text(path, data.get("instruction"), "instruction"),
        acquisition_config=_file(path, data.get("acquisition_config"), "acquisition_config", check_files),
        checkpoint=_file(path, policy.get("checkpoint"), "base_policy.checkpoint", check_files),
        obs_config=_file(path, policy.get("obs_config"), "base_policy.obs_config", check_files),
        max_seconds=_number(path, episode.get("max_seconds"), "episode.max_seconds", 0.0, strict=True),
        start_joints=_numbers(path, episode.get("start_joints"), "episode.start_joints"),
        max_tcp_force_n=_number(path, safety.get("max_tcp_force_n", 0.0), "safety.max_tcp_force_n"),
        workspace_min=lo,
        workspace_max=hi,
        residual=residual,
        reserved={k: data[k] for k in RESERVED if k in data},
    )
