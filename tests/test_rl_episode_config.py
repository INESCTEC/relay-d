"""relay_d.rl step 4: task.yaml (config.py) and the episode loop (episode.py), no robot."""

import pytest
import yaml

from relay_d.rl.config import TaskConfigError, load_task
from relay_d.rl.episode import EpisodeError, EpisodeLoop, Phase

# --- task.yaml


@pytest.fixture
def task_dir(tmp_path):
    (tmp_path / "relay_d").mkdir()
    (tmp_path / "relay_d" / "acq.yaml").write_text("config: {}\n")
    (tmp_path / "model.pth").write_bytes(b"x")
    (tmp_path / "obs.yaml").write_text("{}\n")
    return tmp_path


def _task(tmp_path, **changes):
    data = {
        "task": "ram_removal", "instruction": "remove the RAM stick",
        "acquisition_config": "relay_d/acq.yaml",
        "base_policy": {"checkpoint": "model.pth", "obs_config": "obs.yaml"},
        "episode": {"max_seconds": 20, "start_joints": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]},
        "safety": {"max_tcp_force_n": 35, "workspace_min": [-0.7, -0.4, 0.02], "workspace_max": [-0.3, 0.4, 0.4]},
    }
    for key, value in changes.items():
        section, _, sub = key.partition("__")
        if value is ...:
            (data[section].pop(sub) if sub else data.pop(section))
        elif sub:
            data[section][sub] = value
        else:
            data[section] = value
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_a_valid_task(task_dir):
    t = load_task(_task(task_dir, rl={"utd_ratio": 4}))
    assert (t.task, t.max_seconds, t.max_tcp_force_n) == ("ram_removal", 20.0, 35.0)
    assert t.acquisition_config == str(task_dir / "relay_d" / "acq.yaml")  # relative to the task file
    assert t.checkpoint == str(task_dir / "model.pth") and t.reserved == {"rl": {"utd_ratio": 4}}
    assert t.executor_parameters() == {"home_joints": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0], "max_tcp_force": 35.0,
                                       "workspace_min": [-0.7, -0.4, 0.02], "workspace_max": [-0.3, 0.4, 0.4]}


def test_safety_is_optional(task_dir):
    t = load_task(_task(task_dir, safety=...))
    assert t.executor_parameters() == {"home_joints": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0], "max_tcp_force": 0.0}


def test_home_paths_are_expanded(task_dir, monkeypatch):
    monkeypatch.setenv("HOME", str(task_dir))
    assert load_task(_task(task_dir, base_policy__checkpoint="~/model.pth")).checkpoint == str(task_dir / "model.pth")


@pytest.mark.parametrize("changes, message", [
    ({"tsak": "x"}, "unknown key"),
    ({"episode__max_secs": 3}, "episode: unknown key"),
    ({"task": ...}, "task: missing"),
    ({"episode__max_seconds": 0}, "must be > 0"),
    ({"episode__max_seconds": "20"}, "must be a number"),
    ({"episode__start_joints": []}, "list of numbers"),
    ({"episode__start_joints": [0, "a"]}, "list of numbers"),
    ({"safety__max_tcp_force_n": -1}, ">= 0"),
    ({"safety__workspace_max": ...}, "both or neither"),
    ({"safety__workspace_min": [0, 0]}, "needs 3 values"),
    ({"safety__workspace_min": [0, 0, 1]}, "must be below"),
    ({"base_policy__checkpoint": "missing.pth"}, "does not exist"),
    ({"base_policy": ...}, "base_policy: missing"),
])
def test_bad_tasks_fail_with_the_key_named(task_dir, changes, message):
    with pytest.raises(TaskConfigError, match=message):
        load_task(_task(task_dir, **changes))


def test_files_need_not_exist_when_not_checked(task_dir):
    assert load_task(_task(task_dir, base_policy__checkpoint="later.pth"), check_files=False).checkpoint.endswith("later.pth")


def test_unreadable_and_non_mapping_files(tmp_path):
    with pytest.raises(TaskConfigError, match="cannot be read"):
        load_task(str(tmp_path / "none.yaml"))
    (tmp_path / "list.yaml").write_text("- a\n")
    with pytest.raises(TaskConfigError, match="not a mapping"):
        load_task(str(tmp_path / "list.yaml"))
    (tmp_path / "bad.yaml").write_text("a: [\n")
    with pytest.raises(TaskConfigError, match="not valid YAML"):
        load_task(str(tmp_path / "bad.yaml"))


# --- episode loop


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def loop():
    clock = Clock()
    lp = EpisodeLoop(max_seconds=10, clock=clock)
    lp.clock = clock
    return lp


def _run(loop):
    loop.start()
    return loop.homed()


def test_an_episode_with_a_takeover_ends_in_success(loop):
    assert loop.phase is Phase.IDLE
    loop.start()
    assert loop.phase is Phase.HOMING
    ep = loop.homed()
    assert (loop.phase, ep.index) == (Phase.RUNNING, 1)
    loop.clock.t += 2
    loop.takeover(True)
    loop.force(12.0)
    loop.clock.t += 1.5
    loop.takeover(False)
    loop.force(30.0)
    loop.clock.t += 1
    done = loop.end("success")
    assert loop.phase is Phase.IDLE and loop.current is None
    outcome, reason, extras = done.label()
    assert (outcome, reason) == ("success", "success")
    assert extras["interventions"] == [[2.0, 3.5]] and extras["intervention_s"] == 1.5
    assert extras["duration_s"] == 4.5 and extras["peak_tcp_force_n"] == 30.0 and extras["episode"] == 1


def test_timeout_ends_as_stopped_before_the_end_and_closes_a_takeover(loop):
    _run(loop)
    loop.clock.t += 6
    loop.takeover(True)
    assert loop.tick() is None
    loop.clock.t += 4
    ep = loop.tick()
    assert ep.label()[:2] == ("failure", "timeout") and ep.interventions == [[6.0, 10.0]]
    assert loop.tick() is None and loop.phase is Phase.IDLE


def test_safety_stop_ends_the_episode(loop):
    _run(loop)
    ep = loop.safety_stop("safety_stop: TCP force 40 N > 35 N")
    outcome, reason, extras = ep.label()
    assert (outcome, reason) == ("failure", "safety_stop") and extras["safety_events"] == ["safety_stop: TCP force 40 N > 35 N"]


def test_discarded_episodes_are_not_counted(loop):
    _run(loop)
    loop.discard()
    for outcome in ("success", "failure", "success"):
        _run(loop)
        loop.end(outcome)
    assert [e.index for e in loop.finished] == [2, 3, 4]  # numbers keep counting
    assert loop.next_index == 5
    assert loop.stats() == {"episodes": 3, "recent": 3, "recent_success": 2, "recent_success_rate": 0.667,
                            "recent_interventions": 0}
    assert loop.stats(last=1)["recent_success_rate"] == 1.0


def test_events_that_do_not_fit_the_phase_are_refused(loop):
    for bad in (loop.homed, lambda: loop.end("success"), lambda: loop.takeover(True), loop.discard, loop.cancel_start):
        with pytest.raises(EpisodeError):
            bad()
    loop.start()
    with pytest.raises(EpisodeError):
        loop.start()
    loop.cancel_start()
    assert loop.phase is Phase.IDLE
    _run(loop)
    with pytest.raises(EpisodeError):
        loop.takeover(False)  # not in a takeover
    with pytest.raises(EpisodeError):
        loop.end("maybe")
    loop.force(99.0)
    loop.end("failure")
    loop.force(500.0)  # between episodes: ignored
    assert loop.finished[-1].peak_tcp_force_n == 99.0


def test_the_residual_section(task_dir):
    (task_dir / "demos.prepare.h5").write_bytes(b"x")
    t = load_task(_task(task_dir, residual={"max_delta": 0.02, "folder": "rl", "offline": ["demos.prepare.h5"]}))
    r = t.residual
    assert (r.max_delta, r.eval_every, r.python) == ([0.02], 5, None)  # one number: every column
    assert r.folder == str(task_dir / "rl") and r.offline == [str(task_dir / "demos.prepare.h5")]
    assert r.path("actors") == str(task_dir / "rl" / "actors")
    assert load_task(_task(task_dir)).residual is None  # no section: the policy runs unchanged


@pytest.mark.parametrize("residual, message", [
    ({"folder": "rl"}, "auto needs the demos"),
    ({"max_delta": "big", "folder": "rl"}, "must be a number"),
    ({"max_delta": [0.02, 0], "folder": "rl"}, "must be > 0"),
    ({"max_delta": 0, "folder": "rl"}, "must be > 0"),
    ({"max_delta": 0.02}, "residual.folder: missing"),
    ({"max_delta": 0.02, "folder": "rl", "offline": "x.h5"}, "list of prepare files"),
    ({"max_delta": 0.02, "folder": "rl", "offline": ["missing.h5"]}, "does not exist"),
    ({"max_delta": 0.02, "folder": "rl", "eval_every": 0}, "whole number >= 1"),
    ({"max_delta": 0.02, "folder": "rl", "utd": 4}, "unknown key"),
])
def test_bad_residual_sections(task_dir, residual, message):
    with pytest.raises(TaskConfigError, match=message):
        load_task(_task(task_dir, residual=residual))


def _prepare_file(path, actions):
    """A prepare file with these demo actions (a_base + delta), as relay-d-rl prepare writes them."""
    import h5py
    import numpy as np

    with h5py.File(path, "w") as f:
        for i, a in enumerate(actions):
            a = np.asarray(a, np.float32)
            f[f"data/demo_{i}/a_base"], f[f"data/demo_{i}/delta"] = a - 0.5, np.full_like(a, 0.5)


def test_auto_max_delta_is_a_fraction_of_each_action_columns_range(task_dir):
    """Joints in rad and a gripper in 0..255 need different limits: one number cannot fit both, nor a new action."""
    _prepare_file(task_dir / "demos.prepare.h5", [[[0.0, 0.0], [1.0, 100.0]], [[-1.0, 50.0]]])
    residual = {"folder": "rl", "offline": ["demos.prepare.h5"]}
    assert load_task(_task(task_dir, residual=residual)).residual.max_delta == pytest.approx([0.04, 2.0])
    residual["max_delta_fraction"] = 0.1
    assert load_task(_task(task_dir, residual=residual)).residual.max_delta == pytest.approx([0.2, 10.0])
    assert load_task(_task(task_dir, residual=residual), check_files=False).residual.max_delta == []  # reads nothing
    residual["max_delta"] = [0.02, 4]
    assert load_task(_task(task_dir, residual=residual)).residual.max_delta == [0.02, 4.0]
    residual["max_delta"] = [0.02, 4, 1]
    with pytest.raises(TaskConfigError, match="3 values, but the actions have 2 columns"):
        load_task(_task(task_dir, residual=residual))


def test_auto_max_delta_refuses_a_column_that_never_changes(task_dir):
    _prepare_file(task_dir / "demos.prepare.h5", [[[0.0, 7.0], [1.0, 7.0]]])
    with pytest.raises(TaskConfigError, match=r"column\(s\) \[1\] never change"):
        load_task(_task(task_dir, residual={"folder": "rl", "offline": ["demos.prepare.h5"]}))


def test_max_delta_round_trips_through_the_command_line():
    from relay_d.rl.config import max_delta_arg, parse_max_delta

    assert parse_max_delta("0.02") == [0.02]
    assert parse_max_delta(max_delta_arg([0.0245, 4.56])) == [0.0245, 4.56]


def test_the_end_rule_is_read_and_checked(task_dir):
    end = {"stream": "robot_gripper_pos", "rises_above": 180, "falls_below": 150}
    rule = load_task(_task(task_dir, episode__end=end)).end
    assert (rule.stream, rule.rises_above, rule.falls_below, rule.for_s) == ("robot_gripper_pos", 180, 150, 1.0)
    assert load_task(_task(task_dir)).end is None
    for bad, message in (({**end, "falls_below": 200}, "never end"), ({**end, "stream": ""}, "stream"),
                         ({**end, "hold": 1}, "unknown key"), ({**end, "for_s": -1}, ">= 0")):
        with pytest.raises(TaskConfigError, match=message):
            load_task(_task(task_dir, episode__end=bad))


def _converted(folder, starts, grippers, rate=10):
    """A robomimic dataset as relay-d-convert leaves it: the .h5 plus its acquisition and obs configs next to it."""
    import h5py
    import numpy as np

    (folder / "action_dispatcher").mkdir(parents=True)
    (folder / "acquisition_config.yaml").write_text(yaml.safe_dump({"config": {"recording_frequency": rate}}))
    (folder / "action_dispatcher" / "obs_config.yaml").write_text(yaml.safe_dump({"config": {
        "input": {"joint_states": {"topic": "/joint_states", "joint_names": ["a", "b", "c"],
                                   "joint_order": ["c", "b", "a"]}, "grip": {"topic": "/g"}},
        "observations": {"robot_gripper_pos": ["grip.data"], "robot_joint_pos": ["joint_states.position[:]"],
                         "cam": {"source": "image"}}}}))
    with h5py.File(folder / "ds.h5", "w") as f:
        for i, (start, grip) in enumerate(zip(starts, grippers, strict=True)):
            n = len(grip)
            g = f.create_group(f"data/demo_{i}")
            g["obs/robot_joint_pos"] = np.tile(np.asarray(start, np.float32), (n, 1))
            g["obs/robot_gripper_pos"] = np.asarray(grip, np.float32)[:, None]
            g["actions"] = np.random.default_rng(i).random((n, 4)).astype(np.float32)
            g["rewards"], g["dones"] = np.zeros(n), np.zeros(n)
    _prepare_file(folder / "ds.prepare.h5", [np.random.default_rng(0).random((5, 4))])
    (folder / "model.pth").write_bytes(b"x")
    return folder / "ds.h5"


def test_relay_d_rl_task_writes_a_task_from_the_demos(tmp_path):
    from relay_d.rl import task_init
    from relay_d.rl.prepare import PrepareError

    # recorded order c, b, a; robot order a, b, c. Demos of 30 and 42 steps at 10 Hz; the gripper closes then opens
    ds = _converted(tmp_path / "data", starts=[[3.0, 2.0, 1.0], [3.2, 2.2, 1.2], [2.8, 1.8, 0.8]],
                    grippers=[[0] * 10 + [220] * 10 + [40] * 10, [5] * 10 + [230] * 22 + [100] * 10, [0, 200, 0]])
    out = task_init.make_task(str(ds), str(tmp_path / "data" / "model.pth"), task="ram",
                              prepared=str(tmp_path / "data" / "ds.prepare.h5"), progress=lambda m: None)
    task = load_task(out)
    assert task.start_joints == [1.0, 2.0, 3.0]  # median start, put in the robot's order
    assert task.max_seconds == 10  # 2 x 4.2 s, rounded up to 5 s
    # every demo went above 200 and ended at most at 100: the midpoint
    assert (task.end.stream, task.end.rises_above, task.end.falls_below) == ("robot_gripper_pos", 150, 150)
    assert task.residual.offline == [str(tmp_path / "data" / "ds.prepare.h5")] and len(task.residual.max_delta) == 4
    assert task.acquisition_config == str(tmp_path / "data" / "acquisition_config.yaml")
    with pytest.raises(PrepareError, match="already exists"):
        task_init.make_task(str(ds), str(tmp_path / "data" / "model.pth"), prepared=str(tmp_path / "data" / "ds.prepare.h5"))


def test_no_end_rule_when_no_stream_rises_and_falls_in_every_demo():
    import numpy as np

    from relay_d.rl.task_init import end_rule

    assert end_rule({"g": [np.array([0, 220, 40.0]), np.array([0, 220, 230.0])]}) is None  # one demo ends closed
    assert end_rule({"g": [np.array([0, 220, 40.0])], "f": [np.array([0, 1, 0.8])]})["stream"] == "g"  # widest gap for its range


def test_a_live_stream_value_comes_from_the_latest_messages():
    from types import SimpleNamespace

    from relay_d.acquisition.qt_app.utils.stream_builder import StreamBuilder

    parser = SimpleNamespace(yaml_data={"config": {"input": {"grip": {"topic": "/g"}}}},
                             get_input_data=lambda: [{"name": "grip", "topic": "/g"}],
                             get_streams=lambda: {"robot_gripper_pos": ["grip.data"]})
    builder = StreamBuilder(parser)
    assert builder.value("robot_gripper_pos", {"grip": SimpleNamespace(data=221.0)}) == [221.0]
    assert builder.value("robot_gripper_pos", {}) is None  # no message yet
    with pytest.raises(KeyError):
        builder.value("robot_joint_pos", {})


def test_the_app_api_gives_a_streams_newest_value_while_recording():
    from types import SimpleNamespace

    pytest.importorskip("rclpy")
    from relay_d.acquisition.api import AppAPI

    api = AppAPI.__new__(AppAPI)  # no ROS: only the parser and the subscribers' latest messages
    api._yaml_parser = SimpleNamespace(yaml_data={"config": {"input": {"grip": {"topic": "/g"}}}},
                                       get_input_data=lambda: [{"name": "grip", "topic": "/g"}],
                                       get_streams=lambda: {"robot_gripper_pos": ["grip.data"]})
    latest = {}
    api._topic_subscribers = SimpleNamespace(get_content=lambda: dict(latest))
    assert api.stream_value("robot_gripper_pos") is None
    latest["grip"] = SimpleNamespace(data=40.0)
    assert api.stream_value("robot_gripper_pos") == [40.0]
    latest["grip"] = SimpleNamespace(data="not a number")  # unreadable: None, never an exception in the session
    assert api.stream_value("robot_gripper_pos") is None
