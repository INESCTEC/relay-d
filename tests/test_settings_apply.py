"""Start-up and live-change decisions of the app (the window itself needs ROS, these functions do not)."""

import pytest

import os
import re

from relay_d.acquisition.qt_app.settings_apply import live_changes, startup_page, theme_stylesheet
from relay_d.utils import user_settings


@pytest.mark.parametrize("setting, environ, expected", [
    (7, {}, "7"),
    (0, {}, "0"),  # 0 is a real domain
    (-1, {}, None),  # -1: leave the environment alone
    (7, {"ROS_DOMAIN_ID": "3"}, "3"),  # the environment wins
])
def test_ros_domain_id_only_when_set_and_not_in_the_environment(monkeypatch, setting, environ, expected):
    monkeypatch.setattr(user_settings, "get", lambda key, default=None: setting if key == "ros_domain_id" else default)
    user_settings.apply_ros_domain(environ)
    assert environ.get("ROS_DOMAIN_ID") == expected


def test_startup_page_falls_back_to_help():
    assert startup_page({"startup_page": "review"}) == "review"
    assert startup_page({"startup_page": "help"}) == "help"
    assert startup_page({"startup_page": "nonsense"}) == "help"
    assert startup_page({}) == "help"


def test_live_changes_lists_only_what_differs():
    assert live_changes({"theme": "dark", "ros_spin_ms": 10}, "light", 10) == {"theme": "dark"}
    assert live_changes({"theme": "light", "ros_spin_ms": 25}, "light", 10) == {"spin_ms": 25}
    assert live_changes({"theme": "light", "ros_spin_ms": 10}, "light", 10) == {}
    assert live_changes({}, "light", 10) == {}


def test_only_the_record_page_needs_a_config():
    from relay_d.acquisition.qt_app.settings_apply import needs_config

    assert needs_config("start", False) and not needs_config("start", True)
    assert not any(needs_config(p, False) for p in ("data", "import", "review", "train", "settings", "help"))


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_theme_icons_resolve_to_existing_files(theme):
    qss = theme_stylesheet(os.path.join("relay_d", "acquisition", "qt_app", "ui", "styles", f"relayd_{theme}.qss"))
    urls = re.findall(r"url\(([^)]+)\)", qss)
    assert "@ICONS@" not in qss and urls
    assert all(os.path.isfile(u) for u in urls), urls


def test_every_menu_page_can_be_the_startup_page_and_the_setting_offers_exactly_those():
    from relay_d.acquisition.qt_app.settings_apply import _PAGES

    for page in _PAGES:
        assert startup_page({"startup_page": page}) == page
    assert {"start", "data", "review", "train", "rl", "import", "settings"} <= set(_PAGES)  # none lost
    choices = next(s.choices for s in user_settings.SETTINGS if s.key == "startup_page")
    assert set(choices) == set(_PAGES) | {"help"}
