"""Transitions for the residual learner, from demos (prepare files) and from RL episodes (residual node + recording).

One file format for both (``data/<demo>/...`` + root attr ``state_keys``):
    state    (N, S)  what the actor sees: the base policy's vector observations (state_keys order) + a_base
    a_base   (N, A)  the base policy's action
    delta    (N, A)  what the arm did minus a_base: the recorded action (Relay-D: the measured next state) - a_base
    rewards, dones (N,)  from the outcome label (last step); a stop before the end is not done
An episode file also keeps delta_cmd (what the actor asked) and intervention (1 while a person drove).
Only numpy / h5py: the ROS side builds the files, the learner (rl environment) reads them.
"""

import os
import tempfile
from typing import Dict, Iterable, List, Optional

import h5py
import numpy as np


class BufferError(ValueError):
    pass


def state_keys(obs_keys: Iterable[str], sample: Dict[str, np.ndarray], per_step: bool = True) -> List[str]:
    """The vector observations among ``obs_keys``, sorted: images and point clouds are left to the base policy.
    ``per_step``: ``sample`` holds one step (live); else whole demos (N, ...) from a dataset."""
    keys = []
    for k in obs_keys:
        a = sample[k]  # dtype / ndim only: np.asarray on a dataset would read a whole camera stream
        a = a if hasattr(a, "dtype") and hasattr(a, "ndim") else np.asarray(a)
        if a.dtype.kind == "f" and a.ndim == (1 if per_step else 2):
            keys.append(k)
    return sorted(keys)


def _nearest(times: np.ndarray, t: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(times, t), 1, len(times) - 1)
    return np.where(np.abs(times[i - 1] - t) <= np.abs(times[i] - t), i - 1, i)


def build_episode(segment: str, dataset: str, recording: str, out: str, label: Optional[Dict] = None,
                  max_gap_s: float = 0.1) -> int:
    """One episode file from the residual node's step log (``segment``, .npz) and the episode's recording converted
    to robomimic (``dataset``, one demo; ``recording`` gives its timestamps). Each actor step is paired with the
    recorded sample nearest in time (steps with no sample within ``max_gap_s`` are dropped). Returns the steps kept."""
    seg = np.load(segment)
    with h5py.File(recording, "r") as f:
        demo = next(iter(f["data"]))
        rec_t = f["data"][demo]["timestamps"][()].astype(np.int64)
    with h5py.File(dataset, "r") as f:
        g = f["data"][next(iter(f["data"]))]
        actions, reward, done = g["actions"][()], float(g["rewards"][-1]), float(g["dones"][-1])
    if label and label.get("outcome"):  # the label decides: if writing it into the recording failed, the conversion
        from relay_d.acquisition.outcomes import Outcome  # saw an unlabelled demo, i.e. a success

        o = Outcome(label["outcome"], label.get("end_reason") or label["outcome"])
        reward, done = o.reward, float(o.terminal)
    if len(actions) != len(rec_t):
        raise BufferError(f"{dataset}: {len(actions)} actions for {len(rec_t)} recorded samples")
    t = seg["t_ns"].astype(np.int64)
    k = _nearest(rec_t, t)
    keep = np.abs(rec_t[k] - t) <= max_gap_s * 1e9
    if keep.sum() < 2:
        raise BufferError(f"{segment}: only {int(keep.sum())} actor steps fall inside the recording")
    k, a_base = k[keep], seg["a_base"][keep]
    n = int(keep.sum())
    rewards, dones = np.zeros(n, np.float32), np.zeros(n, np.float32)
    rewards[-1], dones[-1] = reward, done
    since = (t[keep] - rec_t[0]) / 1e9
    intervention = np.zeros(n, np.float32)
    for start, end in (label or {}).get("interventions", []):
        intervention[(since >= start) & (since <= end)] = 1
    partial = out + ".partial"
    with h5py.File(partial, "w") as f:
        f.attrs["state_keys"] = [str(x) for x in seg["state_keys"]]
        g = f.create_group("data/episode")
        g["state"], g["a_base"] = seg["state"][keep].astype(np.float32), a_base.astype(np.float32)
        g["delta"] = (actions[k] - a_base).astype(np.float32)
        g["delta_cmd"] = seg["delta"][keep].astype(np.float32)
        g["rewards"], g["dones"], g["intervention"] = rewards, dones, intervention
        g.attrs.update({"actor_version": int(seg["version"].max()), "explore": bool(seg["explore"]),
                        "source_file": os.path.abspath(recording), "outcome": (label or {}).get("outcome", "unlabelled"),
                        "end_reason": (label or {}).get("end_reason") or ""})
    os.replace(partial, out)
    return n


def convert_recording(recording: str, acquisition_config: str) -> str:
    """The recording as a one-demo robomimic dataset (a temporary file), with the converter the demos went through."""
    from relay_d.acquisition.qt_app.ui.postprocess.offline_config import load_conversion_config
    from relay_d.acquisition.qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter

    parser, options = load_conversion_config(acquisition_config, None)
    conv = YAMLDrivenConverter(data_config=parser.yaml_data["config"])
    conv.options = options
    out = os.path.join(tempfile.mkdtemp(prefix="relayd_rl_"), "episode.h5")
    if not conv.convert_multiple_files("robomimic", [recording], out):
        raise BufferError(f"{recording} could not be converted: {conv.last_error}")
    return out


def state_keys_of(paths: Iterable[str]) -> Optional[List[str]]:
    """The state_keys the files share (None for no files); BufferError if they differ or one has none."""
    keys = None
    for path in paths:
        with h5py.File(path, "r") as f:
            if "state_keys" not in f.attrs:
                raise BufferError(f"{path}: no state_keys (a prepare file from before RL step 6? run prepare again)")
            k = [str(x) for x in f.attrs["state_keys"]]
        if keys is not None and k != keys:
            raise BufferError(f"{path}: state {k} differs from {keys} in the other files")
        keys = k
    return keys


def transitions(paths: Iterable[str], max_delta) -> Dict[str, np.ndarray]:
    """All transitions of the given files (episode or prepare files), for SAC: state, action (delta / max_delta,
    clipped to [-1, 1]), reward, next_state, done. The last step of a demo is its own next state."""
    out = {k: [] for k in ("state", "action", "reward", "next_state", "done")}
    keys = None
    for path in paths:
        with h5py.File(path, "r") as f:
            if "state_keys" not in f.attrs:
                raise BufferError(f"{path}: no state_keys (a prepare file from before RL step 6? run prepare again)")
            k = [str(x) for x in f.attrs["state_keys"]]
            if keys is not None and k != keys:
                raise BufferError(f"{path}: state {k} differs from {keys} in the other files")
            keys = k
            for name in f["data"]:
                g = f["data"][name]
                s = g["state"][()]
                out["state"].append(s)
                out["next_state"].append(np.concatenate([s[1:], s[-1:]]))
                out["action"].append(np.clip(g["delta"][()] / np.asarray(max_delta, np.float32), -1, 1))
                out["reward"].append(g["rewards"][()])
                out["done"].append(g["dones"][()])
    if keys is None:
        return {k: np.zeros((0,), np.float32) for k in out}
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}
