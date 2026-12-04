"""relay-d-label: set / list / export, file::demo, exit codes."""

import json
import subprocess
import sys

import pytest

from relay_d.acquisition import outcomes as oc
from relay_d.acquisition.label_cli import main

from helpers import write_recording


@pytest.fixture
def folder(tmp_path):
    write_recording(tmp_path / "one.h5", [4])
    write_recording(tmp_path / "two.h5", [3, 5])
    return tmp_path


def test_set_and_list(folder, capsys):
    one, two = str(folder / "one.h5"), str(folder / "two.h5")
    assert main(["set", one, "--outcome", "success"]) == 0
    assert main(["set", f"{two}::demo_1", "--outcome", "failure", "--reason", "safety_stop", "--note", "força alta"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{one}: success", f"{two}::demo_1: failure (safety_stop)"]
    o = oc.read_outcome(two, "demo_1")
    assert (o.source, o.extras) == ("cli", {"notes": "força alta"})
    assert main(["list", str(folder)]) == 0
    out = capsys.readouterr().out
    assert f"{two}::demo_1  failure     safety_stop  cli" in out
    assert out.rstrip().endswith("3 demos: 1 success, 1 failure, 1 unlabelled")


def test_remove_a_label(folder):
    one = str(folder / "one.h5")
    main(["set", one, "--outcome", "failure"])
    assert main(["set", one, "--outcome", "none"]) == 0 and not oc.read_outcome(one).labelled


def test_refusals_exit_1_and_write_nothing(folder, capsys):
    two = str(folder / "two.h5")
    before = (folder / "two.h5").read_bytes()
    assert main(["set", two, "--outcome", "success"]) == 1  # two demos: which one?
    assert "file::demo" in capsys.readouterr().err
    assert main(["set", f"{two}::demo_0", "--outcome", "success", "--reason", "timeout"]) == 1
    assert main(["set", str(folder / "missing.h5"), "--outcome", "success"]) == 1
    assert (folder / "two.h5").read_bytes() == before


def test_a_person_s_label_needs_force_from_a_script(folder):
    one = str(folder / "one.h5")
    main(["set", one, "--outcome", "failure"])
    assert main(["set", one, "--outcome", "success", "--source", "classifier"]) == 1
    assert main(["set", one, "--outcome", "success", "--source", "classifier", "--force"]) == 0


@pytest.mark.parametrize("argv", [
    ["set", "x.h5", "--outcome", "great"], ["set", "x.h5"], ["export", "x", "--format", "xml"], [],
])
def test_usage_errors_exit_2(argv):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2


def test_usage_errors_without_argparse_exit_2(folder, capsys):
    assert main(["set", str(folder / "one.h5"), "--outcome", "none", "--note", "x"]) == 2
    assert main(["list", str(folder / "nowhere")]) == 2


def test_export_json_and_csv(folder, capsys):
    main(["set", str(folder / "one.h5"), "--outcome", "success"])
    capsys.readouterr()
    assert main(["export", str(folder)]) == 0
    records = json.loads(capsys.readouterr().out)
    assert [(r["demo"], r["outcome"]) for r in records] == [("demo_0", "success"), ("demo_0", "unlabelled"), ("demo_1", "unlabelled")]
    out = folder / "labels.csv"
    assert main(["export", str(folder), "--format", "csv", "--output", str(out)]) == 0
    assert out.read_text().splitlines()[0] == "file,demo,outcome,end_reason,source,time,extras"


def test_runs_as_a_module():
    res = subprocess.run([sys.executable, "-m", "relay_d.acquisition.label_cli", "--help"], capture_output=True, text=True)
    assert res.returncode == 0 and "relay-d-label set rec.h5 --outcome success" in res.stdout
