"""Outcome labels in the GUI: Review buttons / tags / filter, Post-process choices, the question after Stop."""

import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")
from PyQt5.QtCore import Qt, QTimer  # noqa: E402
from PyQt5.QtGui import QColor  # noqa: E402
from PyQt5.QtWidgets import QApplication, QPushButton, QWidget  # noqa: E402

from relay_d.acquisition import outcomes as oc  # noqa: E402
from relay_d.acquisition.qt_app.ui.postprocess import postprocess_page as pp  # noqa: E402
from relay_d.acquisition.qt_app.ui.review import review_page as rp  # noqa: E402
from relay_d.acquisition.qt_app.utils.custom_message_box import CustomMessageBox  # noqa: E402
from relay_d.utils import user_settings  # noqa: E402

from helpers import write_recording  # noqa: E402


def _demo(path, n=12):
    write_recording(path, [n])
    with h5py.File(path, "a") as f:
        f["data/demo_0/timestamps"] = (1_000_000_000 + (1e9 / 10) * np.arange(n)).astype("int64")


@pytest.fixture
def review(qapp, tmp_path, monkeypatch):
    for name in ("a.h5", "b.h5", "c.h5"):
        _demo(tmp_path / name)
    box = MagicMock()
    monkeypatch.setattr(rp, "CustomMessageBox", box)
    page = rp.ReviewPage(SimpleNamespace(page_review=QWidget()))
    page.session_dir = str(tmp_path)
    page.refresh_demo_list()
    page.box = box
    yield page
    page._close_current_file()


def _select(page, name):
    for row in range(page.list_demos.count()):
        item = page.list_demos.item(row)
        if item.data(Qt.UserRole).endswith(name):
            page.list_demos.setCurrentItem(item)
            return item
    raise AssertionError(name)


def _visible(page):
    return [page.list_demos.item(r).data(Qt.UserRole).rsplit("/", 1)[1]
            for r in range(page.list_demos.count()) if not page.list_demos.item(r).isHidden()]


def test_review_buttons_label_the_selected_demo_while_it_is_shown(review, tmp_path):
    item = _select(review, "a.h5")
    assert review._current_h5 is not None  # the page holds the file open
    color = item.foreground().color().name()
    review.btn_success.click()
    assert oc.read_outcome(str(tmp_path / "a.h5")).outcome == "success"
    assert oc.read_outcome(str(tmp_path / "a.h5")).source == "gui"
    assert item.text().endswith("✔ success") and item.foreground().color().name() == color  # colour = validation
    assert review._current_h5 is not None and review.channel_buttons  # reopened: the view still works
    _select(review, "b.h5")
    review.btn_failure.click()
    review.refresh_demo_list()  # stored in the files: survives a reload
    texts = {review.list_demos.item(r).data(Qt.UserRole).rsplit("/", 1)[1]: review.list_demos.item(r).text()
             for r in range(review.list_demos.count())}
    assert texts["a.h5"].endswith("success") and texts["b.h5"].endswith("✖ failure")
    assert "success" not in texts["c.h5"] and "failure" not in texts["c.h5"]


def test_review_filter_and_clear(review, tmp_path):
    _select(review, "a.h5")
    review.btn_success.click()
    _select(review, "b.h5")
    review.btn_failure.click()
    for index, expected in ((1, ["a.h5"]), (2, ["b.h5"]), (3, ["c.h5"]), (0, ["a.h5", "b.h5", "c.h5"])):
        review.combo_outcome_filter.setCurrentIndex(index)
        assert _visible(review) == expected
    review.combo_outcome_filter.setCurrentIndex(1)
    _select(review, "a.h5")
    review.btn_clear_outcome.click()
    assert not oc.read_outcome(str(tmp_path / "a.h5")).labelled and _visible(review) == []  # filter re-applied


def test_review_without_a_selection_or_with_a_file_locked_elsewhere(review, tmp_path):
    review.list_demos.setCurrentItem(None)
    review.btn_success.click()
    review.box.info.assert_called_once()
    path = str(tmp_path / "a.h5")
    _select(review, "a.h5")
    holder = subprocess.Popen([sys.executable, "-c", f"import h5py,time; f=h5py.File({path!r},'r'); print(1, flush=True); time.sleep(30)"],
                              stdout=subprocess.PIPE, text=True)
    try:
        holder.stdout.readline()
        review.btn_failure.click()
    finally:
        holder.kill()
        holder.wait()
    review.box.error.assert_called_once()
    assert "in use" in review.box.error.call_args[0][0]
    assert not oc.read_outcome(path).labelled and review._current_h5 is not None  # nothing written, view back


def test_review_label_buttons_are_locked_during_playback(review):
    review._set_playback_controls_locked(True)
    assert not any(b.isEnabled() for b in (review.btn_success, review.btn_failure, review.btn_clear_outcome))
    review._set_playback_controls_locked(False)
    assert all(b.isEnabled() for b in (review.btn_success, review.btn_failure, review.btn_clear_outcome))


# --- Post-process


@pytest.fixture
def post(monkeypatch, qapp):
    from helpers import load_main_window_ui
    from relay_d.acquisition.qt_app.ui.config.yaml_parser import YamlParser

    window = load_main_window_ui()
    p = pp.PostProcessPage(window, YamlParser())
    p._window = window
    p.yaml_converter.data_config = {"output": {"streams": {"x": {}}}, "actions_to_extract": ["x"]}
    p.output_format = "robomimic"
    return p


def _wait(qapp, cond, timeout=5.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert cond()


def test_postprocess_outcome_choices_reach_the_converter_copies(post, qapp, monkeypatch):
    assert (post.yaml_converter.outcome_filter, post.yaml_converter.unlabelled_as) == (None, "success")  # as before
    seen = []

    def precheck(self, fmt, files):
        seen.append((self.outcome_filter, self.unlabelled_as))
        return {"format": fmt, "error": None, "total": 2, "converted": 1, "output": [], "demos": [
            {"file": "/r/a.h5", "demo": "demo_0", "samples": 9, "rate_hz": None, "recorded_with": None,
             "recorded_hz": None, "ok": True, "reason": "", "excluded": False, "outcome": "success"},
            {"file": "/r/b.h5", "demo": "demo_0", "samples": 9, "rate_hz": None, "recorded_with": None,
             "recorded_hz": None, "ok": False, "reason": "excluded: outcome failure not selected",
             "excluded": True, "outcome": "failure"}]}

    monkeypatch.setattr(pp.YAMLDrivenConverter, "precheck", precheck)
    post.set_files(["/r/a.h5", "/r/b.h5"])
    post.combo_outcomes.setCurrentIndex(1)
    post.combo_unlabelled.setCurrentIndex(2)
    _wait(qapp, lambda: seen and seen[-1] == ({"success"}, "exclude") and post._report is not None)
    t = post.table_precheck
    assert t.item(0, 4).text() == "✔ converts  [success]"
    assert t.item(1, 4).text() == "excluded: outcome failure not selected  [failure]"
    assert t.item(1, 4).foreground().color() == QColor(pp._EXCLUDED_COLOR)  # grey: a choice, not an error
    assert post.btn_convert.text() == "Convert 1 demo"


# --- the question after Stop (Record page)


def _click_later(text):
    def click():
        dlg = QApplication.activeModalWidget()
        if dlg is None:
            return QTimer.singleShot(20, click)
        if text is None:
            dlg.reject()
        else:
            next(b for b in dlg.findChildren(QPushButton) if b.text() == text).click()
    QTimer.singleShot(20, click)


@pytest.mark.parametrize("text", ["Success", "Failure", "Later", None])
def test_choose_returns_the_button_clicked(qapp, text):
    _click_later(text)
    assert CustomMessageBox.choose("Did it work?", ["Success", "Failure", "Later"]) == text


@pytest.fixture
def recorder_env(qapp, monkeypatch, tmp_path, settings_file):
    from test_recording_controller import env as env_fixture

    env = env_fixture.__wrapped__(qapp, monkeypatch)
    path = tmp_path / "my_demo_1.h5"
    write_recording(path, [5])
    env.recorder.h5_file_path = str(path)
    env.path = str(path)
    return env


@pytest.mark.parametrize("ask, answer, expected", [
    (False, "Success", None),  # the default: no question, as before
    (True, "Success", "success"), (True, "Failure", "failure"), (True, "Later", None), (True, None, None),
])
def test_after_stop_the_outcome_question(recorder_env, ask, answer, expected):
    user_settings.save({**user_settings.values(), "record_ask_outcome": ask})
    recorder_env.box.choose.return_value = answer
    recorder_env.ctrl.start_recording()
    assert recorder_env.ctrl.stop_recording() is True
    assert recorder_env.box.choose.called is ask
    label = oc.read_outcome(recorder_env.path)
    assert label.outcome == expected and (label.source == "gui" if expected else True)


def test_a_label_that_cannot_be_saved_after_stop_is_reported(recorder_env):
    user_settings.save({**user_settings.values(), "record_ask_outcome": True})
    recorder_env.box.choose.return_value = "Success"
    recorder_env.recorder.h5_file_path = recorder_env.path + ".partial"  # e.g. not on disk under its final name
    recorder_env.ctrl.start_recording()
    recorder_env.ctrl.stop_recording()
    recorder_env.box.error.assert_called_once()
