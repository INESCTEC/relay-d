"""Cameras resized when converting (postprocess images.size / relay-d-convert --image-size) and, the same way, live
at inference (obs_config `resize`): the policy must see the same pixels in training and on the robot."""

import json
import threading
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

from relay_d.acquisition.convert_cli import main
from relay_d.acquisition.qt_app.ui.postprocess.postprocess_options import PostprocessOptions
from relay_d.utils.ros_media_codec import ResizedFrames, resize_image
from helpers import DATA_CONFIG, write_recording

W, H = 16, 12  # recorded frames are 32 x 24


@pytest.fixture
def workspace(tmp_path):
    rec = tmp_path / "rec.h5"
    write_recording(rec, [7, 5])
    cfg = tmp_path / "acquisition_config.yaml"
    cfg.write_text(yaml.safe_dump({"config": DATA_CONFIG}))
    return tmp_path, cfg, rec


def _live_builder(obs_config_path):
    """An ObsBuilder (no ROS node) built from a written obs_config.yaml, decoding with the real decode_image."""
    pytest.importorskip("rclpy")
    from relay_d.dispatch import obs_builder as ob_mod

    cfg = yaml.safe_load(open(obs_config_path))["config"]
    ob = ob_mod.ObsBuilder.__new__(ob_mod.ObsBuilder)
    cameras = {k: v for k, v in cfg["observations"].items() if isinstance(v, dict) and "source" in v}
    ob._obs_cfg, ob._input_cfg, ob._tf_inputs = cameras, cfg["input"], set()  # the streams need TF / joint inputs
    ob._extractors, ob._rotation_format, ob._obs_input_names = {}, {}, {}
    ob._passthrough_obs, ob._passthrough_resize = {}, {}
    ob._build_extractors()
    ob._passthrough_sources = set(ob._passthrough_obs.values())
    ob._joint_filters, ob._used_inputs, ob._lock = {}, None, threading.Lock()
    ob._latest_inputs, ob._input_timestamps, ob._latest, ob._arrival, ob._obs_refreshed = {}, {}, {}, {}, {}
    ob._sync_threshold, ob._desync_warned, ob._passthrough_decode_warned = None, set(), set()
    ob._decoded_passthrough_cache = {}
    ob.get_logger = lambda: SimpleNamespace(error=print, warn=lambda *a, **k: None)
    return ob


def _image_msg(frame):
    from sensor_msgs.msg import Image

    msg = Image()
    msg.height, msg.width = frame.shape[:2]
    msg.encoding, msg.step = "bgr8", frame.shape[1] * 3
    msg.data = frame.tobytes()
    return msg


def test_robomimic_frames_equal_the_live_frames(workspace):
    tmp, cfg, rec = workspace
    out = tmp / "out" / "dataset.h5"
    assert main(["--config", str(cfg), "--format", "robomimic", "--input", str(rec), "--output", str(out),
                 "--image-size", f"{W}x{H}"]) == 0
    obs_config = tmp / "out" / "action_dispatcher" / "obs_config.yaml"
    assert "&id" not in obs_config.read_text()  # plain lists, readable by hand
    assert yaml.safe_load(obs_config.read_text())["config"]["observations"]["agentview_image"]["resize"] == [W, H]
    with h5py.File(rec) as f:
        recorded = f["data/demo_0/camera_rgb/images"][()]
    with h5py.File(out) as f:
        converted = f["data/demo_0/obs/agentview_image"][()]
        assert f["data/demo_0/obs/robot_joint_pos"].shape == (7, 4)  # the rest is untouched
    assert converted.shape == (7, H, W, 3)

    ob = _live_builder(obs_config)
    for i in (0, 6):  # the robot publishes the recorded frame: the policy gets the converted one, pixel for pixel
        ob._topic_callback(_image_msg(recorded[i]), "camera_rgb")
        live = ob.get_obs()["agentview_image"]
        assert live.shape == (H, W, 3) and np.array_equal(live, converted[i])


def test_without_a_size_nothing_changes(workspace):
    tmp, cfg, rec = workspace
    out = tmp / "out" / "dataset.h5"
    assert main(["--config", str(cfg), "--format", "robomimic", "--input", str(rec), "--output", str(out)]) == 0
    obs = yaml.safe_load((tmp / "out" / "action_dispatcher" / "obs_config.yaml").read_text())["config"]
    assert "resize" not in obs["observations"]["agentview_image"]
    with h5py.File(out) as f:
        assert f["data/demo_0/obs/agentview_image"].shape == (7, 24, 32, 3)


def test_lerobot_videos_at_the_options_file_size(workspace):
    pytest.importorskip("av")
    tmp, cfg, rec = workspace
    (tmp / "postprocess_config.yaml").write_text(yaml.safe_dump({"postprocess": {"images": {"size": [W, H]}}}))
    out = tmp / "ds"
    assert main(["--config", str(cfg), "--format", "lerobot", "--input", str(rec), "--output", str(out)]) == 0
    info = json.loads((out / "meta/info.json").read_text())
    assert info["features"]["observation.images.agentview_image"]["shape"] == [H, W, 3]
    obs = yaml.safe_load((tmp / "action_dispatcher" / "obs_config.yaml").read_text())["config"]["observations"]
    assert obs["agentview_image"]["resize"] == [W, H]


@pytest.mark.parametrize("size", [[15, 12], [16], [0, 12], "16x12", [16.0, 12]])
def test_bad_sizes_are_refused(tmp_path, size):
    path = tmp_path / "postprocess_config.yaml"
    path.write_text(yaml.safe_dump({"postprocess": {"images": {"size": size}}}))
    options, problems = PostprocessOptions.load(str(path))
    assert options is None and "images.size" in problems[0]


def test_bad_cli_size_exits_2(workspace):
    tmp, cfg, rec = workspace
    with pytest.raises(SystemExit) as e:
        main(["--config", str(cfg), "--format", "robomimic", "--input", str(rec), "--output", str(tmp / "o.h5"),
              "--image-size", "15x12"])
    assert e.value.code == 2


def test_depth_takes_real_distances_and_keeps_its_shape():
    depth = np.arange(24 * 32, dtype=np.uint16).reshape(24, 32)
    out = resize_image(depth, (W, H), depth=True)
    assert out.shape == (H, W) and out.dtype == np.uint16 and set(out.ravel()) <= set(depth.ravel())
    one_channel = resize_image(depth[..., None], (W, H), depth=True)
    assert one_channel.shape == (H, W, 1)
    frames = ResizedFrames(np.stack([depth, depth]), (W, H), depth=True)
    assert frames.shape == (2, H, W) and np.array_equal(frames[1], out) and frames[0:2].shape == (2, H, W)
