"""Conversion with outcome labels: rewards / dones, the outcome filter, unlabelled demos, traceability."""

import json

import h5py
import pytest
import yaml

from relay_d.acquisition import outcomes as oc
from relay_d.acquisition.convert_cli import main
from relay_d.acquisition.qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter

from helpers import DATA_CONFIG, write_recording


@pytest.fixture
def recs(tmp_path):
    """a.h5: demo_0 success, demo_1 failure (timeout); b.h5: failure (terminal); c.h5: unlabelled."""
    d = tmp_path / "rec"
    d.mkdir()
    write_recording(d / "a.h5", [5, 4], seed=1)
    write_recording(d / "b.h5", [6], seed=2)
    write_recording(d / "c.h5", [3], seed=3)
    oc.set_outcome(str(d / "a.h5"), "success", demo="demo_0")
    oc.set_outcome(str(d / "a.h5"), "failure", "timeout", demo="demo_1")
    oc.set_outcome(str(d / "b.h5"), "failure")
    return [str(d / n) for n in ("a.h5", "b.h5", "c.h5")]


def _convert(files, out, outcomes=None, unlabelled_as="success", fmt="robomimic"):
    conv = YAMLDrivenConverter(data_config=json.loads(json.dumps(DATA_CONFIG)))
    conv.outcome_filter, conv.unlabelled_as = outcomes, unlabelled_as
    return conv, conv.convert_multiple_files(fmt, files, str(out))


def _demos(path):
    with h5py.File(path, "r") as f:
        return {f"data/{k}": (f[f"data/{k}/rewards"][()], f[f"data/{k}/dones"][()], dict(f[f"data/{k}"].attrs))
                for k in sorted(f["data"], key=lambda n: int(n.split("_")[1]))}


def test_rewards_and_dones_follow_the_label(recs, tmp_path):
    conv, ok = _convert(recs, tmp_path / "ds.h5")
    assert ok and conv.converted_demos == 4 and not conv.excluded_demos
    got = {(a["source_file"].rsplit("/", 1)[1], a["source_demo"]): (r, d, a["outcome"], a["end_reason"])
           for r, d, a in _demos(tmp_path / "ds.h5").values()}
    expected = {  # (last reward, last done, outcome, end_reason)
        ("a.h5", "demo_0"): (1.0, 1.0, "success", "success"),
        ("a.h5", "demo_1"): (0.0, 0.0, "failure", "timeout"),  # truncated: not terminal
        ("b.h5", "demo_0"): (0.0, 1.0, "failure", "failure"),
        ("c.h5", "demo_0"): (1.0, 1.0, "unlabelled", ""),  # as before labels
    }
    assert set(got) == set(expected)
    for key, (r, d, outcome, reason) in got.items():
        assert (r[-1], d[-1], outcome, reason) == expected[key], key
        assert not r[:-1].any() and not d[:-1].any()  # only the last step


def test_only_successes_for_filtered_bc(recs, tmp_path):
    conv, ok = _convert(recs, tmp_path / "ds.h5", outcomes={"success"})
    assert ok and conv.converted_demos == 2  # a::demo_0 and the unlabelled c (counts as success)
    assert sorted(x.rsplit("/", 1)[1] for x in conv.excluded_demos) == ["a.h5::demo_1", "b.h5::demo_0"]
    assert not conv.skipped_demos  # excluded on purpose is not a failure
    assert "2 excluded by outcome" in conv.conversion_summary() and "skipped" not in conv.conversion_summary()
    with h5py.File(tmp_path / "ds.h5", "r") as f:
        assert f["data"].attrs["total"] == 2
        assert sorted(n.decode() for k in f["mask"] for n in f["mask"][k][()]) == ["demo_0", "demo_1"]


@pytest.mark.parametrize("unlabelled_as, kept, c_reward", [("success", 4, 1.0), ("failure", 4, 0.0), ("exclude", 3, None)])
def test_what_an_unlabelled_demo_counts_as(recs, tmp_path, unlabelled_as, kept, c_reward):
    conv, ok = _convert(recs, tmp_path / "ds.h5", unlabelled_as=unlabelled_as)
    assert ok and conv.converted_demos == kept
    c = [(r, d) for r, d, a in _demos(tmp_path / "ds.h5").values() if a["source_file"].endswith("c.h5")]
    assert (c[0][0][-1] if c else None) == c_reward
    if c:
        assert c[0][1][-1] == 1.0  # an unlabelled demo ended: terminal either way


def test_a_filter_that_keeps_nothing_says_so(tmp_path):
    rec = tmp_path / "f.h5"
    write_recording(rec, [4])
    oc.set_outcome(str(rec), "failure")
    conv, ok = _convert([str(rec)], tmp_path / "ds.h5", outcomes={"success"})
    assert not ok and "No demo has the selected outcome" in conv.last_error
    assert not (tmp_path / "ds.h5").exists() and not (tmp_path / "ds.h5.partial").exists()


@pytest.mark.parametrize("attr, value", [("unlabelled_as", "maybe"), ("outcome_filter", {"great"})])
def test_bad_outcome_choices_stop_before_writing(recs, tmp_path, attr, value):
    conv = YAMLDrivenConverter(data_config=json.loads(json.dumps(DATA_CONFIG)))
    setattr(conv, attr, value)
    assert not conv.convert_multiple_files("robomimic", recs, str(tmp_path / "ds.h5"))
    assert conv.last_error and not (tmp_path / "ds.h5").exists()


def test_the_lerobot_conversion_uses_the_same_filter(recs, tmp_path):
    pytest.importorskip("av")
    out = tmp_path / "lr"
    conv, ok = _convert(recs, out, outcomes={"failure"}, fmt="lerobot")
    assert ok and conv.converted_demos == 2 and len(conv.excluded_demos) == 2
    assert json.loads((out / "meta/info.json").read_text())["total_episodes"] == 2
    conv, ok = _convert(recs, tmp_path / "lr2", outcomes={"success"}, unlabelled_as="exclude", fmt="lerobot")
    assert ok and conv.converted_demos == 1


def test_lerobot_keeps_nothing_with_a_clear_reason(tmp_path):
    pytest.importorskip("av")
    rec = tmp_path / "f.h5"
    write_recording(rec, [4])
    oc.set_outcome(str(rec), "failure")
    conv, ok = _convert([str(rec)], tmp_path / "lr", outcomes={"success"}, fmt="lerobot")
    assert not ok and "No demo has the selected outcome" in conv.last_error


# --- relay-d-convert


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "acquisition_config.yaml"
    path.write_text(yaml.safe_dump({"config": DATA_CONFIG}))
    return str(path)


def test_cli_outcome_options(recs, cfg, tmp_path, capsys):
    out = tmp_path / "out" / "ds.h5"
    assert main(["--config", cfg, "--format", "robomimic", "--input", *recs, "--output", str(out),
                 "--outcomes", "success", "--unlabelled-as", "exclude"]) == 0
    assert "Converted 1 of 1 demos; 3 excluded by outcome (outcomes: success; unlabelled: exclude)" in capsys.readouterr().out
    with h5py.File(out, "r") as f:
        assert f["data"].attrs["total"] == 1 and f["data/demo_0"].attrs["source_demo"] == "demo_0"


def test_cli_check_shows_outcomes_and_exclusions(recs, cfg, capsys):
    assert main(["--config", cfg, "--format", "robomimic", "--input", *recs, "--check", "--outcomes", "success"]) == 0
    out = capsys.readouterr().out
    assert "[success]" in out and "excluded: outcome failure not selected" in out
    assert "2 of 4 demos would be converted (2 excluded by outcome)" in out
    assert "reward 1 = success, done 0 = stopped before the end" in out  # the preview no longer says "always 1"


@pytest.mark.parametrize("args", [["--outcomes", "great"], ["--outcomes", ","], ["--unlabelled-as", "maybe"]])
def test_cli_bad_outcome_options_exit_2(recs, cfg, args):
    with pytest.raises(SystemExit) as e:
        main(["--config", cfg, "--format", "robomimic", "--input", *recs, "--check", *args])
    assert e.value.code == 2


# --- LeRobot next.reward / next.done


def _lerobot(recs, out, **kw):
    pytest.importorskip("av")
    import pyarrow.parquet as pq

    conv, ok = _convert(recs, out, fmt="lerobot", **kw)
    assert ok, conv.last_error
    info = json.loads((out / "meta/info.json").read_text())
    data = pq.read_table(out / "data/chunk-000/file-000.parquet").to_pydict()
    return info, data, json.loads((out / "meta/stats.json").read_text())


def test_lerobot_reward_and_done_columns_follow_the_labels(recs, tmp_path):
    info, data, stats = _lerobot(recs, tmp_path / "lr")
    assert info["features"]["next.reward"] == {"dtype": "float32", "shape": [1], "names": None}  # as lerobot_eval
    assert info["features"]["next.done"] == {"dtype": "bool", "shape": [1], "names": None}
    by_episode = {}
    for ep, r, d in zip(data["episode_index"], data["next.reward"], data["next.done"], strict=True):
        by_episode.setdefault(ep, []).append((r, d))
    # episodes in conversion order: a::demo_0 success, a::demo_1 timeout, b failure, c unlabelled
    last = [steps[-1] for _, steps in sorted(by_episode.items())]
    assert last == [(1.0, True), (0.0, False), (0.0, True), (1.0, True)]
    assert all(r == 0.0 and d is False for steps in by_episode.values() for r, d in steps[:-1])
    assert stats["next.reward"]["max"] == [1.0] and stats["next.done"]["min"] == [0.0]


def test_lerobot_has_no_reward_columns_without_labels(tmp_path):
    rec = tmp_path / "u.h5"
    write_recording(rec, [4])
    info, data, _ = _lerobot([str(rec)], tmp_path / "lr")
    assert "next.reward" not in info["features"] and "next.reward" not in data  # the dataset of before
    info, data, _ = _lerobot([str(rec)], tmp_path / "lr2", unlabelled_as="failure")
    assert data["next.reward"] == [0.0] * 4 and data["next.done"][-1] is True


def test_lerobot_check_preview_lists_the_reward_columns(recs, cfg, capsys):
    assert main(["--config", cfg, "--format", "lerobot", "--input", *recs, "--check"]) == 0
    assert "next.reward, next.done" in capsys.readouterr().out


def test_the_writer_refuses_rewards_it_did_not_announce(tmp_path):
    pytest.importorskip("av")
    import numpy as np
    from relay_d.acquisition.qt_app.ui.postprocess.lerobot_writer import LeRobotDatasetWriter, LeRobotWriterError

    state, action = np.zeros((3, 2), np.float32), np.zeros((3, 1), np.float32)
    with LeRobotDatasetWriter(tmp_path / "a", fps=10) as w:
        with pytest.raises(LeRobotWriterError):
            w.add_episode(state, action, None, "t", reward=np.zeros(3), done=np.zeros(3))
        w.add_episode(state, action, None, "t")
    with LeRobotDatasetWriter(tmp_path / "b", fps=10, with_rewards=True) as w:
        with pytest.raises(LeRobotWriterError):
            w.add_episode(state, action, None, "t")  # announced but missing
        with pytest.raises(LeRobotWriterError):
            w.add_episode(state, action, None, "t", reward=np.zeros(2), done=np.zeros(3))  # wrong length
        w.add_episode(state, action, None, "t", reward=np.zeros(3), done=np.array([0, 0, 1]))
