"""Episodes of a LeRobot dataset (v3, as Relay-D writes it) in the shape relay_d.rl.prepare replays: per episode the
observations by Relay-D name (state split back into its parts, cameras decoded from the videos), actions, rewards, dones.

Cameras come out BGR, as in a robomimic conversion and as live frames reach the policy runner (it flips them to the
RGB the policy was trained on). The frames are the decoded video the policy was trained on, not the raw recording.
Needs pyarrow and PyAV (both installed with Relay-D's LeRobot support).
"""

import json
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np

from relay_d.dispatch.lerobot_runner import IMAGE_PREFIX, STATE, state_layout_from_names


def is_lerobot_dataset(path) -> bool:
    return (Path(path) / "meta" / "info.json").is_file()


def state_order(path) -> List[str]:
    """The observations that form observation.state, in the order the policy was trained on."""
    return [k for k, _ in _layout(_info(path))]


def obs_spec(path) -> Dict[str, np.ndarray]:
    """One empty (0, ...) array per observation: names, dtypes and shapes without reading any episode."""
    info = _info(path)
    spec = {k: np.empty((0, w), np.float32) for k, w in _layout(info)}
    for feat, f in info["features"].items():
        if feat.startswith(IMAGE_PREFIX) and f.get("dtype") in ("video", "image"):
            spec[feat[len(IMAGE_PREFIX):]] = np.empty((0, *f["shape"][:2], 3), np.uint8)
    return spec


def episodes(path, obs_keys: List[str]) -> Iterator[Tuple[str, Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]]:
    """(name, {obs: (N, ...)}, actions, rewards, dones) per episode, in order; cameras only for those in ``obs_keys``.
    Without next.reward / next.done (an unlabelled dataset) every episode counts as a success: 1 at the last step."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(path)
    info = _info(root)
    layout = _layout(info)
    cols = [STATE, "action"] + [c for c in ("next.reward", "next.done") if c in info["features"]]
    data = pa.concat_tables([pq.read_table(f, columns=cols) for f in sorted(root.glob("data/chunk-*/file-*.parquet"))])
    eps = pa.concat_tables([pq.read_table(f) for f in sorted(root.glob("meta/episodes/chunk-*/file-*.parquet"))])
    eps = sorted(eps.to_pylist(), key=lambda e: e["episode_index"])
    cams = [k for k in obs_keys if IMAGE_PREFIX + k in info["features"]]
    readers = {k: _VideoReader(root, info, IMAGE_PREFIX + k) for k in cams}
    try:
        for ep in eps:
            rows = data.slice(ep["dataset_from_index"], ep["length"])
            state = np.asarray(rows.column(STATE).to_pylist(), np.float32).reshape(ep["length"], -1)
            obs, at = {}, 0
            for key, width in layout:
                obs[key], at = state[:, at:at + width], at + width
            for k in cams:
                obs[k] = readers[k].frames(ep, ep["length"])
            actions = np.asarray(rows.column("action").to_pylist(), np.float32).reshape(ep["length"], -1)
            if "next.reward" in rows.column_names:
                rewards = np.asarray(rows.column("next.reward").to_pylist(), np.float32).reshape(-1)
                dones = np.asarray(rows.column("next.done").to_pylist(), np.float32).reshape(-1)
            else:
                rewards = np.zeros(ep["length"], np.float32)
                rewards[-1] = 1.0
                dones = rewards.copy()
            yield f"episode_{ep['episode_index']}", obs, actions, rewards, dones
    finally:
        for r in readers.values():
            r.close()


class _VideoReader:
    """Decodes one camera's video files front to back: episodes are read in order, so no seeking."""

    def __init__(self, root: Path, info: dict, feature: str):
        self.root, self.info, self.feature = root, info, feature
        self._file, self._container, self._frames = None, None, None

    def frames(self, ep: dict, n: int) -> np.ndarray:
        k = f"videos/{self.feature}"
        where = (ep[f"{k}/chunk_index"], ep[f"{k}/file_index"])
        if where != self._file:
            self._open(where)
        start = ep[f"{k}/from_timestamp"] - 0.5 / self.info["fps"]  # frame times are rounded: half a frame of slack
        out = []
        for frame in self._frames:
            if frame.time is not None and frame.time < start:
                continue
            out.append(frame.to_ndarray(format="rgb24")[..., ::-1])  # BGR, as robomimic and live frames
            if len(out) == n:
                break
        if len(out) != n:
            raise ValueError(f"{self.feature}: episode {ep['episode_index']} has {n} frames, the video {len(out)}")
        return np.ascontiguousarray(np.stack(out))

    def _open(self, where) -> None:
        import av

        self.close()
        chunk, file = where
        path = self.root / self.info["video_path"].format(video_key=self.feature, chunk_index=chunk, file_index=file)
        self._file, self._container = where, av.open(str(path))
        self._frames = self._container.decode(video=0)

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
        self._file, self._container, self._frames = None, None, None


def _info(path) -> dict:
    return json.loads((Path(path) / "meta" / "info.json").read_text())


def _layout(info: dict) -> List[Tuple[str, int]]:
    return state_layout_from_names(info["features"][STATE]["names"])
