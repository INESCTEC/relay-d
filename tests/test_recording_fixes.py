"""Recording fixes: a zero header stamp at inference, a stream row of another width, a narrow first joint
message. Each fails on the code before."""

import threading
import types

import h5py
import numpy as np
import pytest

pytest.importorskip("rclpy")
from sensor_msgs.msg import JointState  # noqa: E402

from relay_d.acquisition.qt_app.utils.stream_builder import StreamBuilder  # noqa: E402


def _stream_builder(inputs, streams):
    yaml = {"config": {"input": inputs, "output": {"streams": streams}}}
    parser = types.SimpleNamespace(yaml_data=yaml, get_input_data=lambda: [{"name": n, **s} for n, s in inputs.items()],
                                   get_streams=lambda: streams)
    return StreamBuilder(parser)


def _js(names, pos, sec=0):
    m = JointState(name=names, position=pos)
    m.header.stamp.sec = sec
    return m


# ------------------------------------------------------------------ a zero header stamp at inference


def _obs_builder():
    from relay_d.dispatch.obs_builder import ObsBuilder
    from relay_d.utils.numerics import parse_spec

    ob = ObsBuilder.__new__(ObsBuilder)  # skip ROS setup
    ob._lock, ob._latest_inputs, ob._input_timestamps, ob._latest = threading.Lock(), {}, {}, {}
    ob._arrival, ob._obs_refreshed, ob._used_inputs, ob._passthrough_sources = {}, {}, None, set()
    ob._passthrough_obs, ob._joint_filters, ob._joint_orders, ob._desync_warned = {}, {}, {}, set()
    ob._rotation_format, ob._sync_threshold = {}, 0.1
    ob.get_logger = lambda: types.SimpleNamespace(warn=lambda *a, **k: None, info=lambda *a, **k: None)
    ob._extractors = {"state": [parse_spec("arm.position[:]", set()), parse_spec("grip.position[:]", set())]}
    ob._obs_input_names = {"state": {"arm", "grip"}}
    return ob


def test_an_unset_stamp_does_not_block_the_observation_at_inference():
    ob = _obs_builder()
    ob._topic_callback(_js(["j1"], [0.5], sec=1_700_000_000), "arm")
    ob._topic_callback(_js(["g"], [0.02]), "grip")  # a driver that leaves header.stamp at 0 (recorded fine)
    ob._evaluate_all()
    assert ob._latest.get("state") is not None
    assert list(ob._latest["state"]) == pytest.approx([0.5, 0.02])


def test_stamped_inputs_out_of_sync_are_still_held():
    ob = _obs_builder()
    ob._topic_callback(_js(["j1"], [0.5], sec=1_700_000_000), "arm")
    ob._topic_callback(_js(["g"], [0.02], sec=1_700_000_005), "grip")  # 5 s apart, threshold 0.1 s
    ob._evaluate_all()
    assert ob._latest.get("state") is None


# ------------------------------------------------------------------ a stream row of another width


def test_a_row_of_another_width_is_held_and_the_demo_saves():
    sb = _stream_builder({"js": {"topic": "/joint_states"}}, {"state": ["js.position[:]"]})
    arm, grip = _js(["j1", "j2"], [0.1, 0.2]), _js(["g"], [0.03])
    for m in (arm, grip, arm):  # two publishers on /joint_states, no joint_names configured
        sb.evaluate({"js": m})
    assert np.allclose(sb.finalize()["state"], [[0.1, 0.2]] * 3)


# ------------------------------------------------------------------ a narrow first joint message


def test_a_narrow_first_joint_message_is_not_recorded_as_the_input():
    from relay_d.acquisition.qt_app.ui.record.data_recorder import DataRecorder
    from relay_d.acquisition.qt_app.ui.record.message_encoding import encode_message

    sb = _stream_builder({"js": {"topic": "/joint_states", "joint_names": ["j1", "j2"]}}, {"state": ["js.position[:]"]})
    grip, arm = _js(["g"], [0.03]), _js(["j1", "j2"], [0.1, 0.2])
    assert sb.apply_joint_filter("js", grip) is None  # before any full message: nothing (held as missing)
    samples = [encode_message(sb.apply_joint_filter("js", m)) for m in (arm, grip, arm)]
    rec = DataRecorder.__new__(DataRecorder)
    with h5py.File(":memory:", "w", driver="core", backing_store=False) as f:
        g = f.create_group("js")
        rec._save_data_type_to_h5_safe(g, "joint_state", samples)
        assert g.attrs["joint_names"] == '["j1", "j2"]'  # the joint_order the conversion writes for inference
        assert np.allclose(g["joint_positions"][()], [[0.1, 0.2]] * 3)
