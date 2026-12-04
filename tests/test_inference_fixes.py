"""Inference safety fixes: a refused chunk, the recorded joint order, an interrupted stop / RPC, a slow predict.
Each defect test fails on the code before the fix; the others pin the behaviour that must not change."""

import json
import socket
import threading
import time
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

pytest.importorskip("rclpy")
from relay_d.dispatch.api import InferenceSession  # noqa: E402
from test_action_dispatcher import _TRAJ, _js, _load, _state_node  # noqa: E402

_GRIP = {"indices": [2], "topic": "/grip", "msg_type": "std_msgs/msg/Float64", "mapping": {"data": 0}}


def _chunked_session(dispatcher, chunk):
    s = InferenceSession.__new__(InferenceSession)
    s.dispatcher = dispatcher
    s.model = SimpleNamespace(chunk_steps=3, get_action_chunk=lambda obs: chunk, reset=lambda: None)
    s._setup_chunking()
    return s


def _gripper_msgs(sent):
    return [m.data for m in sent if hasattr(m, "data") and not hasattr(m, "points")]


# ------------------------------------------------------------------ (a) a refused chunk


def test_a_refused_chunk_does_not_drive_the_gripper_alone(tmp_path):
    sent, subs = [], {}
    d = _load(tmp_path, {"arm": {**_TRAJ, "max_step": 0.1}, "grip": _GRIP}, _state_node(sent, subs))
    d.period = 0.05
    s = _chunked_session(d, np.tile([0.1, 0.0, 255.0], (5, 1)))
    for _ in range(3):  # no /joint_states: max_step has nothing to limit against, the arm's chunk is refused
        assert s.dispatch(s.predict({})) is None
    assert _gripper_msgs(sent) == []


def test_an_accepted_chunk_still_drives_the_gripper_step_by_step(tmp_path):
    sent, subs = [], {}
    d = _load(tmp_path, {"arm": {**_TRAJ, "max_step": 0.1}, "grip": _GRIP}, _state_node(sent, subs))
    d.period = 0.05
    subs["/joint_states"](_js(["a", "b"], [0.0, 0.0]))
    s = _chunked_session(d, np.array([[0.05, 0.0, 10.0], [0.05, 0.0, 20.0], [0.05, 0.0, 30.0]]))
    for _ in range(3):
        s.dispatch(s.predict({}))
    assert _gripper_msgs(sent) == [10.0, 20.0, 30.0]
    assert any(hasattr(m, "points") for m in sent)


def test_dispatch_trajectory_says_whether_it_sent(tmp_path):
    sent, subs = [], {}
    d = _load(tmp_path, {"arm": {**_TRAJ, "max_step": 0.1}}, _state_node(sent, subs))
    assert d.dispatch_trajectory(np.zeros((2, 2))) is False  # no measured position
    assert d.dispatch_trajectory(np.full((2, 2), np.nan)) is False
    subs["/joint_states"](_js(["a", "b"], [0.0, 0.0]))
    assert d.dispatch_trajectory(np.zeros((2, 2))) is True


# ------------------------------------------------------------------ (b) the recorded joint order


def test_b_the_joint_order_from_obs_config_wins_over_the_message_order():
    from relay_d.dispatch.obs_builder import _JointStateView

    recorded = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint"]
    live = _js(["elbow_joint", "shoulder_lift_joint", "shoulder_pan_joint"], [3.0, 2.0, 1.0])
    view = _JointStateView(live, recorded, ordered=True)
    assert view.name == recorded and list(view.position) == [1.0, 2.0, 3.0]
    # without joint_order (an older obs_config): the message's order, as before
    assert list(_JointStateView(live, recorded).position) == [3.0, 2.0, 1.0]


def _builder(filters, orders):
    from relay_d.dispatch.obs_builder import ObsBuilder

    b = ObsBuilder.__new__(ObsBuilder)  # skip ROS setup
    b._passthrough_sources, b._joint_filters, b._joint_orders = set(), filters, orders
    b._joint_mismatch_warned, b._lock, b._used_inputs = set(), threading.Lock(), None
    b._latest_inputs, b._input_timestamps, b._arrival = {}, {}, {}
    b.get_logger = lambda: SimpleNamespace(warn=lambda m: None)
    return b


def _jsmsg(names, pos):
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)), name=names,
                           position=pos, velocity=[], effort=[])


def test_obs_builder_reads_the_joints_in_the_recorded_order():
    b = _builder({}, {"js": ["j1", "j2"]})  # joint_order without joint_names: the recording had no filter
    b._topic_callback(_jsmsg(["j2", "finger", "j1"], [2.0, 9.0, 1.0]), "js")
    assert b._latest_inputs["js"].position == [1.0, 2.0]
    b._topic_callback(_jsmsg(["j1"], [5.0]), "js")  # j2 missing: held, never shifted
    assert b._latest_inputs["js"].position == [1.0, 2.0]


def test_obs_builder_without_joint_order_keeps_the_message_order():
    b = _builder({"js": ["j1", "j2"]}, {})
    b._topic_callback(_jsmsg(["j2", "j1"], [2.0, 1.0]), "js")
    assert b._latest_inputs["js"].position == [2.0, 1.0]


def _recording(path, demos):
    with h5py.File(path, "w") as f:
        for name, (order, outcome) in demos.items():
            g = f.create_group(f"data/{name}")
            g.create_group("arm").attrs["joint_names"] = json.dumps(order)
            g.create_group("cam")  # not a JointState: no attr
            if outcome:
                g.create_group("metadata").attrs["outcome"] = outcome


def test_the_converter_takes_the_recorded_joint_order_and_skips_excluded_demos(tmp_path):
    from relay_d.acquisition.qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter

    rec = tmp_path / "rec.h5"
    _recording(rec, {"demo_0": (["b", "a"], "failure"), "demo_1": (["a", "b"], "success")})
    conv = YAMLDrivenConverter(data_config={"input": {"arm": {"topic": "/js"}, "cam": {"topic": "/c"}}})
    assert conv._recorded_joint_orders([str(rec)]) == {"arm": ["b", "a"]}  # every demo: the first one wins
    conv.outcome_filter = {"success"}
    assert conv._recorded_joint_orders([str(rec)]) == {"arm": ["a", "b"]}  # the excluded failure does not decide


def test_obs_config_carries_the_joint_order_and_is_unchanged_without_one():
    from relay_d.acquisition.qt_app.ui.config.yaml_parser import YamlParser

    p = YamlParser()
    p.yaml_data = {"config": {"input": {}, "output": {"streams": {}}}}
    p.yaml_input_data_raw = {"arm": {"topic": "/js", "joint_names": ["a", "b"]}, "cam": {"topic": "/c"}}
    before = p.get_obs_config()["config"]["input"]
    assert before == p.yaml_input_data_raw
    with_order = p.get_obs_config(joint_order={"arm": ["b", "a"]})["config"]["input"]
    assert with_order["arm"] == {"topic": "/js", "joint_names": ["a", "b"], "joint_order": ["b", "a"]}
    assert with_order["cam"] == {"topic": "/c"}
    assert "joint_order" not in p.yaml_input_data_raw["arm"]  # the loaded config is not touched


# ------------------------------------------------------------------ (c) an interrupted stop


def _two_entries(tmp_path, interrupt):
    published = {"/g1": [], "/g2": []}

    def publisher(topic):
        def publish(msg):
            if topic == "/g1" and interrupt[0]:
                interrupt[0] = False
                raise KeyboardInterrupt  # Ctrl+C / SIGTERM (default_int_handler) arrives right here
            published[topic].append(msg.data)
        return SimpleNamespace(publish=publish)

    node = SimpleNamespace(create_publisher=lambda cls, topic, qos: publisher(topic))
    entry = {"indices": [0], "msg_type": "std_msgs/msg/Float64", "mapping": {"data": 0}, "stop": [0.0]}
    d = _load(tmp_path, {"g1": {**entry, "topic": "/g1"}, "g2": {**entry, "topic": "/g2", "indices": [1]}}, node)
    return d, published


def test_c_an_interrupted_stop_is_completed_by_the_next_call(tmp_path):
    interrupt = [False]
    d, published = _two_entries(tmp_path, interrupt)
    d.dispatch(np.array([1.0, 1.0]))
    interrupt[0] = True
    with pytest.raises(KeyboardInterrupt):
        d.send_stop()
    d.send_stop()  # run()'s finally / close()
    assert published["/g1"][1:] == [0.0] and published["/g2"][1:] == [0.0]


def test_a_completed_stop_is_sent_once_and_again_after_a_new_dispatch(tmp_path):
    d, published = _two_entries(tmp_path, [False])
    d.send_stop()  # nothing commanded yet: nothing to stop
    assert published == {"/g1": [], "/g2": []}
    d.dispatch(np.array([1.0, 1.0]))
    d.send_stop()
    d.send_stop()
    assert published == {"/g1": [1.0, 0.0], "/g2": [1.0, 0.0]}
    d.dispatch(np.array([2.0, 2.0]))
    d.send_stop()
    assert published == {"/g1": [1.0, 0.0, 2.0, 0.0], "/g2": [1.0, 0.0, 2.0, 0.0]}


# ------------------------------------------------------------------ (d) an interrupted RPC


def _runner(client):
    from relay_d.dispatch import remote_runner as rr

    r = rr.SubprocessPolicyRunner.__new__(rr.SubprocessPolicyRunner)
    r._closed, r._conn, r._proc, r._backend = False, client, None, "test"
    r._shm, r._shm_by_key = {}, {}
    return r


def test_d_an_interrupted_rpc_does_not_hand_its_reply_to_the_next_call(monkeypatch):
    from relay_d.dispatch import remote_runner as rr

    client, worker = socket.socketpair()
    r = _runner(client)
    real_select, calls = rr.select.select, [0]

    def select_once_interrupted(*a):
        calls[0] += 1
        if calls[0] == 1:
            raise KeyboardInterrupt
        return real_select(*a)

    monkeypatch.setattr(rr.select, "select", select_once_interrupted)
    monkeypatch.setattr(r, "close", lambda: setattr(r, "_closed", True))  # no worker process / shm to shut down
    with pytest.raises(KeyboardInterrupt):
        r._rpc({"cmd": "get_action", "n": 1}, timeout=5)
    rr.send_frame(worker, {"ok": True, "n": 1})  # the worker answers the first request (late)
    with pytest.raises(RuntimeError, match="closed"):
        r._rpc({"cmd": "get_action", "n": 2}, timeout=1)


def test_rpc_replies_and_worker_errors_keep_the_runner_open():
    from relay_d.dispatch import remote_runner as rr

    client, worker = socket.socketpair()
    r = _runner(client)

    def answer(reply):
        def run():
            rr.recv_frame(worker)
            rr.send_frame(worker, reply)
        t = threading.Thread(target=run)
        t.start()
        return t

    t = answer({"ok": True, "n": 1})
    assert r._rpc({"cmd": "x"}, timeout=5)[0]["n"] == 1
    t.join()
    t = answer({"ok": False, "error": "bad obs"})
    with pytest.raises(RuntimeError, match="bad obs"):
        r._rpc({"cmd": "x"}, timeout=5)
    t.join()
    assert not r._closed  # the error reply was read: still in step with the worker
    t = answer({"ok": True, "n": 3})
    assert r._rpc({"cmd": "x"}, timeout=5)[0]["n"] == 3
    t.join()


# ------------------------------------------------------------------ (e) a slow predict


def _session(predict):
    s = InferenceSession.__new__(InferenceSession)
    sent, stops = [], []
    s.obs_node = SimpleNamespace(get_input_ages=lambda: {}, get_obs_ages=lambda: {},
                                 get_logger=lambda: SimpleNamespace(error=lambda *a, **k: None))
    s.model = SimpleNamespace(obs_keys=[], reset=lambda: None)
    s._was_stale, s._chunked = False, False
    s.get_observation = lambda: {}
    s.predict = predict
    s.dispatch = sent.append
    s.dispatcher = SimpleNamespace(send_stop=lambda: stops.append(1))
    return s, sent, stops


def test_e_a_slow_predict_does_not_dispatch_an_old_action():
    s, sent, stops = _session(lambda obs: (time.sleep(0.4), np.zeros(1))[1])
    assert s.step(max_obs_age=0.2) is None
    assert sent == [] and stops == [1] and s._was_stale


def test_a_fast_predict_is_dispatched():
    s, sent, stops = _session(lambda obs: np.ones(1))
    assert s.step(max_obs_age=0.2) is not None
    assert len(sent) == 1 and stops == []
