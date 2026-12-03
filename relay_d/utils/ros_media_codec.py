"""
ros_media_codec.py
-------------------
Pure decode functions for sensor_msgs/Image and organized sensor_msgs/PointCloud2
messages, shared between the acquisition recorder
(relay_d/acquisition/qt_app/ui/record/data_recorder.py) and the live inference
observation builder (relay_d/dispatch/obs_builder.py) so both sides decode
pixel/point data identically — a live obs and its recorded-then-postprocessed
counterpart should never silently diverge because of two hand-written copies of
the same decode logic.

No ROS node / Qt dependency — plain functions over already-received message
objects, callable from either module without pulling in the other's
dependencies.

CompressedImage is intentionally NOT handled here: it isn't supported as an
`output.streams`/bridge-map obs on the acquisition side either (variable-length
bytes, no fixed per-frame shape), so there is nothing for a live obs to mirror.
Unorganized PointCloud2 (height <= 1) is likewise unsupported on both sides —
no fixed per-frame shape to decode into.
"""
import numpy as np

try:
    from sensor_msgs_py import point_cloud2
except ImportError:  # keep pure-numpy image decoding importable on ROS-free hosts
    point_cloud2 = None

from relay_d.utils.coloring_logger import logger


# encoding -> (numpy dtype, channels)
_ENCODINGS = {
    "mono8": (np.uint8, 1), "8UC1": (np.uint8, 1),
    "mono16": (np.uint16, 1), "16UC1": (np.uint16, 1),
    "32FC1": (np.float32, 1), "64FC1": (np.float64, 1),
    "8UC3": (np.uint8, 3), "bgr8": (np.uint8, 3), "rgb8": (np.uint8, 3),
    "bgra8": (np.uint8, 4), "rgba8": (np.uint8, 4),
    "bgr16": (np.uint16, 3), "rgb16": (np.uint16, 3),
}


def imgmsg_to_cv2(img_msg, desired_encoding: str = "passthrough"):
    """Pure numpy/cv2 replacement for cv_bridge.imgmsg_to_cv2.

    cv_bridge is a compiled ROS module built against NumPy 1.x, which breaks
    under NumPy 2 — this avoids that dependency entirely.
    """
    if img_msg.encoding not in _ENCODINGS:
        raise ValueError(f"Unsupported image encoding: {img_msg.encoding}")
    dtype, channels = _ENCODINGS[img_msg.encoding]
    dtype = np.dtype(dtype).newbyteorder(">" if img_msg.is_bigendian else "<")
    h, w = img_msg.height, img_msg.width
    itemsize = dtype.itemsize
    row_bytes = w * channels * itemsize
    raw = np.frombuffer(img_msg.data, dtype=np.uint8, count=h * img_msg.step)
    if img_msg.step == row_bytes:
        # Unpadded rows (the common case): view directly without a full-frame copy.
        img = raw.view(dtype).reshape(h, w, channels)
    else:
        # `step` includes row padding: crop per row and pack contiguously before viewing.
        rows = raw.reshape(h, img_msg.step)[:, :row_bytes]
        img = np.ascontiguousarray(rows).view(dtype).reshape(h, w, channels)
    img = img.astype(dtype.newbyteorder("="), copy=False)
    if channels == 1:
        img = img[:, :, 0]

    if desired_encoding in ("passthrough", img_msg.encoding):
        return img
    import cv2
    src, dst = img_msg.encoding, desired_encoding
    codes = {
        ("rgb8", "bgr8"): cv2.COLOR_RGB2BGR, ("bgr8", "rgb8"): cv2.COLOR_BGR2RGB,
        ("bgra8", "bgr8"): cv2.COLOR_BGRA2BGR, ("rgba8", "bgr8"): cv2.COLOR_RGBA2BGR,
        ("bgra8", "rgb8"): cv2.COLOR_BGRA2RGB, ("rgba8", "rgb8"): cv2.COLOR_RGBA2RGB,
        ("mono8", "bgr8"): cv2.COLOR_GRAY2BGR, ("8UC1", "bgr8"): cv2.COLOR_GRAY2BGR,
        ("mono8", "rgb8"): cv2.COLOR_GRAY2RGB, ("8UC1", "rgb8"): cv2.COLOR_GRAY2RGB,
        ("bgr8", "mono8"): cv2.COLOR_BGR2GRAY, ("rgb8", "mono8"): cv2.COLOR_RGB2GRAY,
    }
    if (src, dst) not in codes:
        raise ValueError(f"Unsupported conversion {src} -> {dst}")
    return cv2.cvtColor(img, codes[(src, dst)])


def cv2_to_imgmsg(arr, encoding: str = "bgr8"):
    """Pure numpy replacement for cv_bridge.cv2_to_imgmsg."""
    from sensor_msgs.msg import Image
    arr = np.ascontiguousarray(arr)
    msg = Image()
    msg.height, msg.width = int(arr.shape[0]), int(arr.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(arr.strides[0])
    msg.data = arr.tobytes()
    return msg


_no_bgr8_warned = set()  # (encoding, frame_id) already warned about: once per camera, not once per frame


def decode_image(img_msg, is_depth: bool = False):
    """Decode a sensor_msgs/Image into an (H, W, C) or (H, W) numpy array.

    `is_depth` selects "passthrough" mode instead of "bgr8" so the native depth
    encoding (typically 32FC1 float meters or 16UC1 uint16 millimeters) is
    preserved instead of being reinterpreted as color. An encoding with no bgr8
    conversion (16UC1, 32FC1, mono16, 8UC3, rgb16, ...) is also kept as decoded.

    Returns None on decode failure.
    """
    try:
        if is_depth or img_msg.encoding not in _ENCODINGS:
            return imgmsg_to_cv2(img_msg, "passthrough")  # an unknown encoding raises here
        try:
            return imgmsg_to_cv2(img_msg, "bgr8")
        except ValueError as e:
            key = (img_msg.encoding, getattr(getattr(img_msg, "header", None), "frame_id", ""))
            if key not in _no_bgr8_warned:
                _no_bgr8_warned.add(key)
                logger.warning(f"{e}: keeping '{img_msg.encoding}' images as decoded (frame '{key[1]}')")
            return imgmsg_to_cv2(img_msg, "passthrough")
    except Exception as e:
        logger.error(f"Error decoding image message: {e}")
        return None


def decode_organized_pointcloud(pc_msg):
    """Decode an ORGANIZED sensor_msgs/PointCloud2 (height > 1) into a fixed
    (height, width, len(fields)) float32 array, with NaN (invalid/no-return)
    points zeroed rather than dropped, so every frame has the same shape.

    Returns None for unorganized/ragged clouds (height <= 1) — those have no
    fixed per-frame shape and are not supported here — or on decode failure.
    """
    try:
        if point_cloud2 is None:
            raise ImportError("sensor_msgs_py is required to decode PointCloud2 messages")
        if pc_msg.height <= 1:
            return None
        field_names = [field.name for field in pc_msg.fields]
        # skip_nans=False preserves the (height, width) raster layout —
        # skipping NaNs would misalign the reshape below.
        raw = point_cloud2.read_points(pc_msg, field_names=field_names, skip_nans=False)
        # read_points returns a structured array (named per-field dtype) on
        # this ROS distro — flatten to plain float32 columns before reshaping
        # into the (H, W, fields) raster.
        if isinstance(raw, np.ndarray) and raw.dtype.names:
            from numpy.lib import recfunctions as rfn
            flat = rfn.structured_to_unstructured(raw, dtype=np.float32)
        else:
            flat = np.array(list(raw), dtype=np.float32)
        points = flat.reshape(pc_msg.height, pc_msg.width, len(field_names))
        return np.nan_to_num(points, nan=0.0)
    except Exception as e:
        logger.error(f"Error decoding pointcloud message: {e}")
        return None


def resize_image(img: np.ndarray, size, depth: bool = False) -> np.ndarray:
    """``img`` (H, W[, C]) at ``size`` = (width, height): the one resize of both the conversion
    (postprocess ``images.size``) and live inference (obs_config ``resize``), so a policy sees the same pixels.
    Colour is averaged (INTER_AREA); depth takes the nearest pixel, never a mix of two distances."""
    import cv2

    w, h = int(size[0]), int(size[1])
    if img.shape[0] == h and img.shape[1] == w:
        return img
    out = cv2.resize(np.ascontiguousarray(img), (w, h), interpolation=cv2.INTER_NEAREST if depth else cv2.INTER_AREA)
    return out.reshape((h, w) + img.shape[2:])  # cv2 drops a trailing channel axis of 1


class ResizedFrames:
    """(N, H, W[, C]) frames of ``src`` (an h5py dataset or array) resized on read, a few at a time: a camera
    episode is never in RAM whole. ``chunks`` None: never byte-copied as raw chunks."""

    chunks = None

    def __init__(self, src, size, depth: bool = False):
        self.src, self.size, self.depth = src, (int(size[0]), int(size[1])), depth
        self.dtype, self.ndim = np.dtype(src.dtype), len(src.shape)
        self.shape = (src.shape[0], self.size[1], self.size[0]) + tuple(src.shape[3:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        frames = np.asarray(self.src[idx])
        if frames.ndim == self.ndim - 1:  # one frame
            return resize_image(frames, self.size, self.depth)
        out = np.empty((len(frames),) + self.shape[1:], self.dtype)
        for i, frame in enumerate(frames):
            out[i] = resize_image(frame, self.size, self.depth)
        return out
