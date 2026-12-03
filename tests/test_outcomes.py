"""Outcome labels on recorded demos (relay_d.acquisition.outcomes): stored in the recording, never touching its data."""

import hashlib
import json
import subprocess
import sys

import h5py
import numpy as np
import pytest

from relay_d.acquisition import outcomes as oc
from relay_d.acquisition.qt_app.ui.review.demo_validator import DemoValidator

from helpers import wait_until, write_recording


@pytest.fixture
def rec(tmp_path):
    path = tmp_path / "rec.h5"
    write_recording(path, [5])
    return str(path)


@pytest.fixture
def rec2(tmp_path):
    path = tmp_path / "rec2.h5"
    write_recording(path, [5, 4])
    return str(path)


def _content_hash(path):
    """Every dataset and every attribute except the label's own."""
    h = hashlib.sha256()
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            h.update(name.encode())
            for k in sorted(obj.attrs):
                if k not in oc._KEYS:
                    h.update(f"{k}={obj.attrs[k]!r}".encode())
            if isinstance(obj, h5py.Dataset):
                h.update(np.ascontiguousarray(obj[()]).tobytes())
        f.visititems(visit)
    return h.hexdigest()


def test_round_trip_with_extras(rec):
    written = oc.set_outcome(rec, "failure", "safety_stop", "operator_key", peak_tcp_force_n=np.float32(41.5),
                             events=np.array([1, 2]), notes="RAM ficou presa no latch")
    read = oc.read_outcome(rec)
    assert read == written
    assert (read.outcome, read.end_reason, read.source) == ("failure", "safety_stop", "operator_key")
    assert read.extras == {"peak_tcp_force_n": 41.5, "events": [1, 2], "notes": "RAM ficou presa no latch"}
    assert read.time and not read.terminal and read.reward == 0.0


def test_end_reason_defaults_to_the_outcome(rec):
    assert oc.set_outcome(rec, "success").end_reason == "success"
    assert oc.set_outcome(rec, "failure").end_reason == "failure"
    assert oc.read_outcome(rec).terminal


@pytest.mark.parametrize("args", [
    ("ok", None, "cli"), ("success", "timeout", "cli"), ("failure", "crashed", "cli"), ("success", None, "me"),
])
def test_invalid_labels_are_refused_and_the_file_is_untouched(rec, args):
    before = open(rec, "rb").read()
    with pytest.raises(oc.OutcomeError):
        oc.set_outcome(rec, *args)
    assert open(rec, "rb").read() == before


def test_unserialisable_extras_are_refused_before_writing(rec):
    before = open(rec, "rb").read()
    with pytest.raises(oc.OutcomeError):
        oc.set_outcome(rec, "success", thing=object())
    assert open(rec, "rb").read() == before


def test_a_recording_without_metadata_is_unlabelled_and_gets_the_group(rec):
    o = oc.read_outcome(rec)
    assert not o.labelled and o.terminal and o.reward == 1.0  # converted as today
    oc.set_outcome(rec, "success")
    with h5py.File(rec, "r") as f:
        assert f["data/demo_0/metadata"].attrs["outcome"] == "success"


def test_labelling_keeps_existing_metadata(rec):
    with h5py.File(rec, "a") as f:
        f["data/demo_0"].create_group("metadata").attrs["recording_frequency"] = 30
    oc.set_outcome(rec, "success")
    with h5py.File(rec, "r") as f:
        assert f["data/demo_0/metadata"].attrs["recording_frequency"] == 30


def test_each_demo_of_a_file_has_its_own_label(rec2):
    with pytest.raises(oc.OutcomeError, match="2 demos"):
        oc.set_outcome(rec2, "success")
    with pytest.raises(oc.OutcomeError, match="no demo"):
        oc.set_outcome(rec2, "success", demo="demo_9")
    oc.set_outcome(rec2, "success", demo="demo_0")
    oc.set_outcome(rec2, "failure", demo="demo_1")
    assert [oc.read_outcome(rec2, d).outcome for d in ("demo_0", "demo_1")] == ["success", "failure"]


def test_removing_a_label(rec):
    oc.set_outcome(rec, "failure", notes="x")
    oc.set_outcome(rec, None)
    with h5py.File(rec, "r") as f:
        assert not set(oc._KEYS) & set(f["data/demo_0/metadata"].attrs)
    assert not oc.read_outcome(rec).labelled


def test_an_automatic_label_never_replaces_a_human_one_unless_forced(rec):
    oc.set_outcome(rec, "failure", source="gui")
    with pytest.raises(oc.OutcomeError, match="gui"):
        oc.set_outcome(rec, "success", source="classifier")
    assert oc.read_outcome(rec).outcome == "failure"
    oc.set_outcome(rec, "success", source="classifier", force=True)
    assert oc.read_outcome(rec).source == "classifier"
    oc.set_outcome(rec, "failure", source="cli")  # a person may always change it
    oc.set_outcome(rec, "success", source="gui")
    assert oc.read_outcome(rec).outcome == "success"


def test_partial_missing_and_converted_files_are_refused(tmp_path, rec):
    partial = tmp_path / "x.h5.partial"
    write_recording(partial, [3])
    for bad in (str(partial), str(tmp_path / "missing.h5")):
        with pytest.raises(oc.OutcomeError):
            oc.set_outcome(bad, "success")
    with h5py.File(rec, "a") as f:
        f.create_group("mask")
    with pytest.raises(oc.OutcomeError, match="converted"):
        oc.set_outcome(rec, "success")


def test_a_file_open_in_another_process_gives_a_clear_error(rec):
    holder = subprocess.Popen(
        [sys.executable, "-c", f"import h5py,sys,time; f=h5py.File({rec!r},'r'); print('open', flush=True); time.sleep(30)"],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "open"
        with pytest.raises(oc.OutcomeError, match="in use"):
            oc.set_outcome(rec, "success")
    finally:
        holder.kill()
        holder.wait()
    assert not oc.read_outcome(rec).labelled
    oc.set_outcome(rec, "success")  # released: works
    assert wait_until(lambda: oc.read_outcome(rec).outcome == "success")


def test_a_file_open_in_this_process_gives_a_clear_error(rec):
    with h5py.File(rec, "r"):
        with pytest.raises(oc.OutcomeError, match="in use"):
            oc.set_outcome(rec, "success")


def test_the_recorded_data_and_its_check_are_untouched(rec):
    with h5py.File(rec, "a") as f:
        f["data/demo_0"].create_group("metadata").attrs["recording_frequency"] = 10
    before, check_before = _content_hash(rec), DemoValidator().validate(rec).overall_status
    oc.set_outcome(rec, "failure", "timeout", peak_tcp_force_n=3.0)
    assert _content_hash(rec) == before
    assert DemoValidator().validate(rec).overall_status == check_before


def test_list_counts_and_export(tmp_path, rec, rec2):
    sub = tmp_path / "s" / "t"
    sub.mkdir(parents=True)
    write_recording(sub / "deep.h5", [3])
    (tmp_path / "broken.h5").write_text("not hdf5")
    converted = tmp_path / "ds.h5"
    with h5py.File(converted, "w") as f:
        f.create_group("mask")
        f.create_group("data/demo_0")
    oc.set_outcome(rec2, "success", demo="demo_0", notes="boa")
    oc.set_outcome(str(sub / "deep.h5"), "failure", "operator_stop")
    rows, unreadable = oc.list_outcomes([str(tmp_path)])
    assert unreadable == [str(tmp_path / "broken.h5")]
    assert [(p.rsplit("/", 1)[1], d) for p, d, _ in rows] == [
        ("rec.h5", "demo_0"), ("rec2.h5", "demo_0"), ("rec2.h5", "demo_1"), ("deep.h5", "demo_0")]
    assert oc.counts(rows) == {"success": 1, "failure": 1, "unlabelled": 2}
    records = json.loads(oc.export(rows, "json"))
    assert records[1] == {**records[1], "outcome": "success", "end_reason": "success", "extras": {"notes": "boa"}}
    assert records[0]["outcome"] == "unlabelled" and records[0]["extras"] == {}
    lines = oc.export(rows, "csv").splitlines()
    assert lines[0] == "file,demo,outcome,end_reason,source,time,extras" and len(lines) == 5
    assert oc.export([], "csv").splitlines() == ["file,demo,outcome,end_reason,source,time,extras"]
    with pytest.raises(oc.OutcomeError):
        oc.export(rows, "xml")


def test_a_timeout_recorded_by_the_episode_loop_is_protected_too(rec):
    oc.set_outcome(rec, "failure", "timeout", source="episode")
    with pytest.raises(oc.OutcomeError, match="episode"):
        oc.set_outcome(rec, "success", source="classifier")
    oc.set_outcome(rec, "success", source="gui")  # a person may still change it
