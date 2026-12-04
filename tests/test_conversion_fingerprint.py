"""Conversion output pinned: unlabelled recordings must convert exactly as before outcome labels existed.

The fingerprint (a hash of every dataset, attribute and table column) was recorded with the converter as it was
before outcome labels. Attributes added since then (NEW_ATTRS) are ignored; everything else must match.
Regenerate only on purpose: RELAYD_UPDATE_FINGERPRINT=1 pytest tests/test_conversion_fingerprint.py
"""

import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from relay_d.acquisition.qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter

from helpers import DATA_CONFIG, LENGTHS, write_recording

EXPECTED = Path(__file__).parent / "data" / "conversion_fingerprint.json"
NEW_ATTRS = {"source_file", "source_demo", "outcome", "end_reason"}  # added by outcome labels: not pinned


def _digest(value) -> str:
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            value = np.round(value.astype(np.float64), 6)  # stats: last-digit noise across numpy builds
        body = f"{value.dtype.str}{value.shape}".encode() + np.ascontiguousarray(value).tobytes()
    else:
        body = json.dumps(value, sort_keys=True, default=str).encode()
    return hashlib.sha256(body).hexdigest()[:16]


def _attrs(obj) -> dict:
    return {k: _digest(np.asarray(v) if isinstance(v, np.ndarray) else (v.decode() if isinstance(v, bytes) else v))
            for k, v in sorted(obj.attrs.items()) if k not in NEW_ATTRS}


def robomimic_fingerprint(path) -> dict:
    out = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            entry = {"attrs": _attrs(obj)}
            if isinstance(obj, h5py.Dataset):
                # train/valid membership is a random split: pin its size, and the union below
                entry["data"] = len(obj) if name.startswith("mask/") else _digest(obj[()])
            out[name] = entry
        out["/"] = {"attrs": _attrs(f)}
        f.visititems(visit)
        if "mask" in f:
            out["mask union"] = sorted(n.decode() for k in f["mask"] for n in f["mask"][k][()])
    return out


def lerobot_fingerprint(root: Path) -> dict:
    import pyarrow.parquet as pq

    out = {}
    for p in sorted(root.rglob("*.parquet")):
        table = pq.read_table(p)
        cols = {}
        for name in table.column_names:
            values = table[name].to_pylist()
            try:
                cols[name] = _digest(np.asarray(values, dtype=np.float64))
            except (TypeError, ValueError):  # strings, lists of strings, nested
                cols[name] = _digest(values)
        out[str(p.relative_to(root))] = cols
    info = json.loads((root / "meta/info.json").read_text())
    out["meta/info.json"] = _digest(info)
    out["videos"] = sorted(str(p.relative_to(root)) for p in root.rglob("*.mp4"))  # encoder bytes are not pinned
    return out


def _recordings(tmp_path):
    rec = tmp_path / "rec"
    rec.mkdir()
    write_recording(rec / "rec_1.h5", LENGTHS, seed=1)
    write_recording(rec / "rec_2.h5", [6], seed=2)
    return sorted(str(p) for p in rec.glob("*.h5"))


def _converter():
    return YAMLDrivenConverter(data_config=json.loads(json.dumps(DATA_CONFIG)))


def _check(key, actual):
    data = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    if os.environ.get("RELAYD_UPDATE_FINGERPRINT"):
        data[key] = actual
        EXPECTED.parent.mkdir(exist_ok=True)
        EXPECTED.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        return
    assert key in data, f"no recorded fingerprint for {key}: run with RELAYD_UPDATE_FINGERPRINT=1 once"
    expected = data[key]
    differs = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
    assert not differs, f"{key}: conversion output changed in {differs[:10]}"


def test_unlabelled_robomimic_conversion_is_unchanged(tmp_path):
    out = tmp_path / "ds.h5"
    assert _converter().convert_multiple_files("robomimic", _recordings(tmp_path), str(out))
    _check("robomimic", robomimic_fingerprint(out))


def test_unlabelled_lerobot_conversion_is_unchanged(tmp_path):
    pytest.importorskip("av")
    out = tmp_path / "lerobot"
    assert _converter().convert_multiple_files("lerobot", _recordings(tmp_path), str(out))
    _check("lerobot", lerobot_fingerprint(out))
