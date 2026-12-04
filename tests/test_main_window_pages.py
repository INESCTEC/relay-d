"""The main window's .ui and app.py agree: every menu button and page they name exists (no window, no ROS)."""

import os
import re

import pytest

pytest.importorskip("PyQt5")
from helpers import load_main_window_ui  # noqa: E402

import relay_d.acquisition.qt_app as qt_app  # noqa: E402

PAGES = ["start", "data", "import", "settings", "review", "train", "run", "help", "rl"]
BUTTONS = ["start", "data_post_process", "import", "settings", "review", "train", "run", "help", "rl"]


@pytest.fixture(scope="module")
def window(qapp):
    return load_main_window_ui()


def _app_source():
    with open(os.path.join(os.path.dirname(qt_app.__file__), "app.py")) as f:
        return f.read()


def test_the_ui_has_every_page_and_menu_button(window):
    for name in PAGES:
        page = getattr(window, f"page_{name}")
        assert window.stackedWidget.indexOf(page) >= 0, name
    for name in BUTTONS:
        assert hasattr(window, f"btn_{name}"), name


def test_every_button_and_page_app_py_names_exists_in_the_ui(window):
    src = _app_source()
    buttons = set(re.findall(r'"(btn_\w+)"', src))
    assert {f"btn_{b}" for b in BUTTONS} - {"btn_help"} <= buttons  # all wired (help is connected on its own)
    for name in buttons:
        assert hasattr(window, name), name
    mapped = dict(re.findall(r'"(btn_\w+)": self\.(page_\w+)', src))
    assert mapped["btn_rl"] == "page_rl"
    for page in mapped.values():
        assert hasattr(window, page), page


def test_every_button_icon_exists_and_no_two_buttons_share_one(window):
    ui = os.path.join(os.path.dirname(qt_app.__file__), "ui", "containers", "mainWindow.ui")
    with open(ui) as f:
        icons = re.findall(r"<normaloff>([^<]+\.png)</normaloff>", f.read())
    for icon in icons:
        assert os.path.exists(os.path.join(os.path.dirname(ui), icon)), icon
    assert len(icons) == len(set(icons)) == len(BUTTONS) + 2  # the menu + Start / Stop Record
    for name in BUTTONS:
        assert not getattr(window, f"btn_{name}").icon().isNull(), name
