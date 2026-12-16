"""RL tab: report table, learner start / runs, rl environment (no real learner, no ROS, no environment build)."""

import json
import time
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication, QWidget  # noqa: E402

from relay_d.acquisition import outcomes as oc  # noqa: E402
from relay_d.acquisition.qt_app.ui.rl import rl_page as rp  # noqa: E402
from relay_d.training import envsetup, launcher, runs  # noqa: E402

from helpers import write_recording  # noqa: E402


def _settle(page, seconds=10):
    deadline = time.time() + seconds
    while page._busy and time.time() < deadline:
        QApplication.processEvents()
        time.sleep(0.02)
    QApplication.processEvents()


@pytest.fixture
def page(qapp, tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(envsetup, "default_env_dir", lambda fmt="lerobot": tmp_path / "envs" / fmt)  # never ~/.relayd
    boxes = []
    for name in ("info", "error", "warning"):
        monkeypatch.setattr(rp.CustomMessageBox, name, staticmethod(lambda *a, _n=name, **k: boxes.append((_n, a))))
    monkeypatch.setattr(rp.CustomMessageBox, "question", staticmethod(lambda *a, **k: boxes.append(("question", a)) or False))
    p = rp.RLPage(SimpleNamespace(page_rl=QWidget()))
    p.boxes = boxes
    yield p
    p._timer.stop()


def _task(tmp_path, residual=True):
    for name in ("acq.yaml", "model.pth", "obs.yaml", "demos.prepare.h5"):
        (tmp_path / name).write_text("x")
    data = {"task": "ram", "instruction": "x", "acquisition_config": "acq.yaml",
            "base_policy": {"checkpoint": "model.pth", "obs_config": "obs.yaml"},
            "episode": {"max_seconds": 10, "start_joints": [0.0] * 6}}
    if residual:
        data["residual"] = {"max_delta": 0.02, "folder": "rl", "offline": ["demos.prepare.h5"], "python": "model.pth"}
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def _cells(table, col):
    return [table.item(r, col).text() for r in range(table.rowCount())]


def test_report_fills_the_table_one_row_per_demo(page, tmp_path):
    rec = tmp_path / "recs"
    rec.mkdir()
    write_recording(rec / "a.h5", [12])
    write_recording(rec / "b.h5", [12])
    oc.set_outcome(str(rec / "a.h5"), oc.SUCCESS)
    page.run_report(str(rec))
    _settle(page)
    assert sorted(_cells(page.table_report, 0)) == ["a.h5", "b.h5"]
    assert dict(zip(_cells(page.table_report, 0), _cells(page.table_report, 2))) == {"a.h5": "success", "b.h5": "unlabelled"}
    assert "Suspicious demos" in page.label_report.text()


def test_report_of_an_empty_folder_and_of_a_broken_file(page, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    page.run_report(str(empty))
    _settle(page)
    assert page.table_report.rowCount() == 0 and "No recordings" in page.label_report.text()
    (empty / "broken.h5").write_bytes(b"not hdf5")
    page.run_report(str(empty))
    _settle(page)
    assert "Could not read" in page.label_report.text() and not page.boxes


def test_a_task_without_residual_cannot_start(page, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "start_job", lambda *a, **k: pytest.fail("nothing must start"))
    page.load_task(str(_task(tmp_path, residual=False)))
    assert "Not usable" in page.label_task.text() and not page.btn_start.isEnabled()
    page.start()  # even if clicked: start_learner refuses it again
    _settle(page)
    assert page.boxes and page.boxes[-1][0] == "error"


def test_start_runs_the_learner_with_the_values_on_screen(page, tmp_path, monkeypatch):
    started = []

    def start_job(base, kind, make_argv, meta=None, terminal=True):
        run = tmp_path / "rl" / "training_runs" / "learner_1"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"name": run.name, "command": "x", "started": time.time(), "terminal": None}))
        started.append((base, kind, make_argv(run)))
        return run

    monkeypatch.setattr(launcher, "start_job", start_job)
    page.load_task(str(_task(tmp_path)))
    assert page.btn_start.isEnabled()
    page.combo_device.setCurrentText("cuda")
    page.spin_pretrain.setValue(7)
    page.spin_utd.setValue(3)
    page.start()
    _settle(page)
    (base, kind, argv), = started
    assert base == str(tmp_path / "rl") and kind == "learner"
    assert argv[argv.index("--device") + 1] == "cuda" and argv[argv.index("--pretrain") + 1] == "7"
    assert argv[argv.index("--utd") + 1] == "3"
    assert _cells(page.table, 0) == ["learner_1"]


def test_stop_needs_a_selection_and_stops_the_selected_run(page, tmp_path, monkeypatch):
    run = tmp_path / "rl" / "training_runs" / "learner_1"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"name": run.name, "command": "x", "started": time.time()}))
    stopped = []
    monkeypatch.setattr(runs, "stop", lambda path: stopped.append(path) or True)
    monkeypatch.setattr(rp.user_settings, "get", lambda key: False if key == "confirm_destructive" else None)
    page.load_task(str(_task(tmp_path)))
    page._tick()
    assert _cells(page.table, 1) == [runs.STARTING]
    page.table.setCurrentCell(-1, -1)
    page.stop_run()
    assert not stopped and page.boxes[-1][0] == "info"
    page.table.selectRow(0)
    page.stop_run()
    _settle(page)
    assert stopped == [run]


def test_environment_button_follows_its_state_and_asks_first(page, monkeypatch):
    monkeypatch.setattr(envsetup, "status", lambda env_dir: "ready")
    page._refresh_env()
    assert page.btn_env.text().startswith("Update") and "ready" in page.label_env.text()
    monkeypatch.setattr(envsetup, "status", lambda env_dir: "missing")
    monkeypatch.setattr(envsetup, "start", lambda *a, **k: pytest.fail("not without a yes"))
    page._refresh_env()
    assert page.btn_env.text().startswith("Set up") and page.btn_env.isEnabled()
    page.setup_environment()  # the question answers no
    _settle(page)
    assert page.boxes[-1][0] == "question" and not page._building


def test_the_learner_device_defaults_to_the_infer_device_setting(qapp, settings_file, monkeypatch):
    from relay_d.utils import user_settings

    def device_shown():
        p = rp.RLPage(SimpleNamespace(page_rl=QWidget()))
        p._timer.stop()
        return p.combo_device.currentText()

    assert device_shown() == "cuda"  # was cpu: the learner competed with the robot's loop for the CPU
    user_settings.save({"infer_device": "cpu"})
    assert device_shown() == "cpu"


def test_a_second_learner_on_the_same_folder_is_refused(page, tmp_path, monkeypatch):
    # e.g. the one rl_session.py started: two learners would overwrite each other's actor versions
    run = tmp_path / "rl" / "training_runs" / "learner_1"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"name": run.name, "format": "learner", "command": "x",
                                              "started": time.time()}))
    monkeypatch.setattr(launcher, "start_job", lambda *a, **k: pytest.fail("nothing must start"))
    page.load_task(str(_task(tmp_path)))
    page.start()
    _settle(page)
    assert page.boxes[-1][0] == "error" and "already runs" in page.boxes[-1][1][0]
