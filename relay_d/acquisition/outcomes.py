"""Outcome labels of recorded demos: success / failure, stored inside the recording.

A label lives in the attributes of ``data/<demo>/metadata``, the group where the recorder already writes its
metadata, so it travels with the file when demos are moved or merged. Only h5py: no ROS, no Qt (the CLI, the GUI
and the converters all use it).

    outcome         "success" | "failure"            (absent = unlabelled: converted as today, as a success)
    end_reason      success -> "success"; failure -> "failure" (terminal) or "timeout" / "operator_stop" /
                    "safety_stop" (truncated: the task could have gone on)
    outcome_source  who decided: a person ("operator_key", "gui", "cli"), the episode loop ("episode": a timeout or
                    safety stop it saw), or a check ("classifier", "physical_check")
    outcome_time    ISO time of the label
    outcome_extras  JSON object: anything else (peak force, checkpoint, notes, ...)

An automatic label never replaces one set by a person or by the episode loop unless forced.
"""

import csv
import io
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np

SUCCESS, FAILURE = "success", "failure"
END_REASONS = {SUCCESS: ("success",), FAILURE: ("failure", "timeout", "operator_stop", "safety_stop")}
TERMINAL_REASONS = ("success", "failure")
HUMAN_SOURCES = ("operator_key", "gui", "cli")
FACT_SOURCES = ("episode",)  # the episode loop recorded how it ended (timeout, safety stop): a fact, not a guess
AUTO_SOURCES = ("classifier", "physical_check")
PROTECTED_SOURCES = HUMAN_SOURCES + FACT_SOURCES  # an automatic label never replaces these unless forced
UNLABELLED_CHOICES = (SUCCESS, FAILURE, "exclude")  # what a conversion counts an unlabelled demo as
_KEYS = ("outcome", "end_reason", "outcome_source", "outcome_time", "outcome_extras")


class OutcomeError(ValueError):
    """A label that cannot be read or written; the message says why. Nothing was written."""


@dataclass(frozen=True)
class Outcome:
    outcome: Optional[str] = None  # None = unlabelled
    end_reason: Optional[str] = None
    source: Optional[str] = None
    time: Optional[str] = None
    extras: Dict = field(default_factory=dict)

    @property
    def labelled(self) -> bool:
        return self.outcome is not None

    @property
    def terminal(self) -> bool:
        """Did the episode really end? Unlabelled demos count as finished successes (today's conversion)."""
        return self.end_reason in TERMINAL_REASONS if self.labelled else True

    @property
    def reward(self) -> float:
        """Reward of the last step: 1 for a success, and for an unlabelled demo (as before labels existed)."""
        return 0.0 if self.outcome == FAILURE else 1.0


def _text(value):
    return value.decode() if isinstance(value, bytes) else value


def outcome_of_group(demo_group: h5py.Group) -> Outcome:
    """The label of an open ``data/<demo>`` group (unlabelled when there is none)."""
    meta = demo_group.get("metadata")
    attrs = meta.attrs if isinstance(meta, h5py.Group) else {}
    if "outcome" not in attrs:
        return Outcome()
    try:
        extras = json.loads(_text(attrs.get("outcome_extras", "{}")) or "{}")
    except ValueError:
        extras = {}
    return Outcome(_text(attrs["outcome"]), _text(attrs.get("end_reason")), _text(attrs.get("outcome_source")),
                   _text(attrs.get("outcome_time")), extras)


def demo_names(f: h5py.File) -> List[str]:
    """Demo groups directly under /data, as the converter finds them."""
    data = f.get("data")
    return sorted(k for k in data.keys() if isinstance(data[k], h5py.Group)) if isinstance(data, h5py.Group) else []


def _pick_demo(path: str, f: h5py.File, demo: Optional[str]) -> str:
    names = demo_names(f)
    if demo is not None:
        if demo not in names:
            raise OutcomeError(f"{path}: no demo '{demo}' (it has {', '.join(names) or 'none'})")
        return demo
    if len(names) != 1:
        raise OutcomeError(f"{path} holds {len(names)} demos ({', '.join(names) or 'none'}): name one (file::demo)")
    return names[0]


def _check_recording(path: str) -> None:
    if path.endswith(".partial"):
        raise OutcomeError(f"{path} is still being written: label it after the recording is saved")
    if not path.endswith(".h5"):
        raise OutcomeError(f"{path}: not a recording (.h5)")
    if not os.path.isfile(path):
        raise OutcomeError(f"{path}: no such file")


def _open(path: str, mode: str) -> h5py.File:
    try:
        return h5py.File(path, mode)
    except OSError as e:  # HDF5 file locking, permissions, not HDF5
        raise OutcomeError(f"{path} could not be opened ({'in use elsewhere? ' if mode != 'r' else ''}{e})") from e


def read_outcome(path: str, demo: Optional[str] = None) -> Outcome:
    _check_recording(path)
    with _open(path, "r") as f:
        return outcome_of_group(f["data"][_pick_demo(path, f, demo)])


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON-serialisable")


def _validate(outcome: Optional[str], end_reason: Optional[str], source: str) -> Optional[str]:
    if source not in PROTECTED_SOURCES + AUTO_SOURCES:
        raise OutcomeError(f"source must be one of {', '.join(PROTECTED_SOURCES + AUTO_SOURCES)}, not '{source}'")
    if outcome is None:
        return None
    if outcome not in END_REASONS:
        raise OutcomeError(f"outcome must be 'success' or 'failure', not '{outcome}'")
    end_reason = end_reason or outcome
    if end_reason not in END_REASONS[outcome]:
        raise OutcomeError(f"a {outcome} ends with {' / '.join(END_REASONS[outcome])}, not '{end_reason}'")
    return end_reason


def set_outcome(path: str, outcome: Optional[str], end_reason: Optional[str] = None, source: str = "cli",
                demo: Optional[str] = None, force: bool = False, **extras) -> Outcome:
    """Label one demo of a saved recording (``outcome=None`` removes the label). Everything is checked before the
    file is opened for writing; only attributes of ``data/<demo>/metadata`` change, never the recorded data."""
    path = os.fspath(path)
    end_reason = _validate(outcome, end_reason, source)
    try:
        extras_json = json.dumps(extras, default=_jsonable, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as e:
        raise OutcomeError(f"extras: {e}") from e
    _check_recording(path)
    with _open(path, "r") as f:
        if "mask" in f:
            raise OutcomeError(f"{path} is a converted dataset: label the recordings it came from")
        name = _pick_demo(path, f, demo)
        old = outcome_of_group(f["data"][name])
    if old.labelled and old.source in PROTECTED_SOURCES and source in AUTO_SOURCES and not force:
        raise OutcomeError(f"{path}::{name} was labelled '{old.outcome}' by {old.source}: "
                           f"an automatic label ({source}) does not replace it unless forced")
    new = Outcome(outcome, end_reason, source if outcome else None,
                  datetime.now().isoformat(timespec="seconds") if outcome else None,
                  json.loads(extras_json) if outcome else {})  # as stored: numpy values become plain ones
    with _open(path, "r+") as f:
        group = f["data"][name]
        meta = group["metadata"] if isinstance(group.get("metadata"), h5py.Group) else group.create_group("metadata")
        for key in _KEYS:
            if key in meta.attrs:
                del meta.attrs[key]
        if outcome is not None:
            meta.attrs["outcome"] = outcome
            meta.attrs["end_reason"] = end_reason
            meta.attrs["outcome_source"] = source
            meta.attrs["outcome_time"] = new.time
            meta.attrs["outcome_extras"] = extras_json
    return new


def _h5_files(paths: Iterable[str]) -> List[str]:
    found = []
    for p in paths:
        p = os.fspath(p)
        if os.path.isdir(p):
            found += [os.path.join(root, n) for root, _, names in os.walk(p) for n in names if n.endswith(".h5")]
        else:
            found.append(p)
    return sorted(dict.fromkeys(found))


def list_outcomes(paths: Iterable[str]) -> Tuple[List[Tuple[str, str, Outcome]], List[str]]:
    """((file, demo, outcome) of every demo in the recordings under ``paths``, files that could not be read).
    Converted datasets are left out."""
    rows, unreadable = [], []
    for path in _h5_files(paths):
        try:
            with h5py.File(path, "r") as f:
                if "mask" in f:
                    continue
                rows += [(path, name, outcome_of_group(f["data"][name])) for name in demo_names(f)]
        except OSError:
            unreadable.append(path)
    return rows, unreadable


def export(rows: List[Tuple[str, str, Outcome]], fmt: str = "json") -> str:
    """The labels as JSON (a list of objects) or CSV (extras as a JSON column)."""
    records = [{"file": path, "demo": demo, "outcome": o.outcome or "unlabelled", "end_reason": o.end_reason,
                "source": o.source, "time": o.time, "extras": o.extras} for path, demo, o in rows]
    if fmt == "json":
        return json.dumps(records, indent=1, ensure_ascii=False) + "\n"
    if fmt != "csv":
        raise OutcomeError(f"format must be json or csv, not '{fmt}'")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]) if records else
                            ["file", "demo", "outcome", "end_reason", "source", "time", "extras"])
    writer.writeheader()
    for r in records:
        writer.writerow({**r, "extras": json.dumps(r["extras"], ensure_ascii=False, sort_keys=True)})
    return out.getvalue()


def counts(rows: List[Tuple[str, str, Outcome]]) -> Dict[str, int]:
    """Demos per outcome ("success", "failure", "unlabelled")."""
    result = {SUCCESS: 0, FAILURE: 0, "unlabelled": 0}
    for _, _, o in rows:
        result[o.outcome or "unlabelled"] += 1
    return result
