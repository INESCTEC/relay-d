"""
obs_builder.py
--------------
Builds the observation dict for model inference by subscribing to ROS2 topics
and performing TF lookups, as configured in obs_config.yaml. The config syntax
(inputs, observation specs, rotation_format, passthrough
`source:` entries, sync threshold) is documented, with examples, in
config_templates/obs_config_template.yaml: that file is the reference.

A custom `tf_topic` that cannot be subscribed to, or never produces its
transform, raises TfTopicSubscriptionError; it never falls back to /tf silently.
"""

import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from tf2_ros import Buffer

from rosidl_runtime_py.utilities import get_message
from relay_d.utils.config_loader import load_yaml_config
from relay_d.utils.numerics import (
    enriched_tf,
    entry_inputs,
    evaluate_entries,
    inputs_in_sync,
    parse_spec,
    quat_to_euler,
    select_joints,
    stamp_to_sec,
    stream_entry,
)
from relay_d.utils.qos import subscription_qos
from relay_d.utils.ros_media_codec import decode_image, decode_organized_pointcloud, resize_image
from relay_d.utils.tf_topic import get_or_create_tf_buffer


# ---------------------------------------------------------------------------
# JointState filtered view
# ---------------------------------------------------------------------------

class _JointStateView:
    """A JointState reduced to the configured joint_names, so attrgetter("position")(view) yields
    only those joints. Same order and zero-fill as the recorder (numerics.select_joints); with ``ordered``, in the
    order of ``joint_names`` instead (obs_config ``joint_order``: the recorded order, whatever the message's)."""

    def __init__(self, msg, joint_names: List[str], ordered: bool = False):
        self.name, self.position, self.velocity, self.effort = select_joints(msg, set(joint_names))
        if ordered:
            idx = [self.name.index(n) for n in joint_names]
            self.name, self.position, self.velocity, self.effort = (
                [arr[i] for i in idx] for arr in (self.name, self.position, self.velocity, self.effort))


# Extractor tuple (input_name, payload, is_slice, math_op): see numerics.parse_spec
_Entry = Tuple[str, Any, bool, Any]


# ---------------------------------------------------------------------------
# ObsBuilder
# ---------------------------------------------------------------------------

class ObsBuilder(Node):
    """
    ROS2 node that maintains the latest observation dict.

    Subscriptions and TF lookups are driven entirely by obs_config.yaml.
    Call get_obs() from the inference loop to get the latest snapshot.
    """

    def __init__(self, obs_config_path: str):
        cfg = load_yaml_config(obs_config_path)["config"]
        for name, spec in cfg.get("input", {}).items():
            if "static" in spec:  # checked before the node exists: refused even without rclpy.init()
                raise ValueError(
                    f"input '{name}': 'static' inputs were removed: the recorder never wrote them, so no model "
                    f"was trained on one. Remove it from obs_config.yaml (and from the observations that use it)."
                )

        super().__init__("obs_builder")

        self._input_cfg: Dict[str, dict]      = cfg.get("input", {})
        self._obs_cfg:   Dict[str, List[str]] = cfg.get("observations", {})

        sync_cfg = cfg.get("sync", {}) or {}
        self._sync_threshold: Optional[float] = sync_cfg.get("threshold") or None  # missing or 0 = off, as when recording

        self._lock = threading.Lock()
        self._latest_inputs: Dict[str, Any]        = {}   # raw messages / enriched TF
        self._input_timestamps: Dict[str, float]   = {}   # per-input timestamp, seconds
        self._latest:        Dict[str, np.ndarray] = {}   # evaluated obs (sample-and-hold)
        self._arrival:       Dict[str, float]      = {}   # per-input local arrival time (monotonic)
        self._obs_refreshed: Dict[str, float]      = {}   # per-obs time _latest was last rewritten (monotonic)

        self._tf_warned: set              = set()  # throttle: warn once per failing TF input
        self._joint_mismatch_warned: set  = set()  # throttle: warn once per joint filter input
        self._desync_warned: set          = set()  # throttle: warn once per desynced obs
        self._passthrough_decode_warned: set = set()  # throttle: warn once per bad passthrough source
        self._nan_obs_warned: set         = set()  # throttle: warn once per obs with non-finite values
        # input_name -> (raw_msg_obj, read_only_decoded_ndarray): keeps lazy decode at most once per unique message
        self._decoded_passthrough_cache: Dict[str, Tuple[Any, np.ndarray]] = {}
        self._input_subs: Dict[str, Any] = {}  # never shadow rclpy.node.Node._subscriptions (list)
        self._tf_timer = None


        # Classify inputs
        self._tf_inputs: set                      = set()
        self._joint_filters: Dict[str, List[str]] = {}
        self._joint_orders: Dict[str, List[str]] = {}  # written by the conversion: the recorded order
        for name, spec in self._input_cfg.items():
            if "parent_frame" in spec and "child_frame" in spec:
                self._tf_inputs.add(name)
            if "joint_names" in spec:
                self._joint_filters[name] = spec["joint_names"]
            if spec.get("joint_order"):
                self._joint_orders[name] = list(spec["joint_order"])
            elif "joint_names" in spec:
                self.get_logger().info(
                    f"Input '{name}': no joint_order in obs_config (converted before Relay-D recorded it): the joints "
                    "are read in the order the driver sends them. Re-convert the dataset to pin the recorded order.")

        # Build per-obs extractor lists
        self._extractors:      Dict[str, List[_Entry]]          = {}
        self._rotation_format: Dict[str, Optional[str]]         = {}
        self._obs_input_names: Dict[str, set]                   = {}
        self._passthrough_obs: Dict[str, str]                   = {}  # obs_name -> input_name
        self._passthrough_resize: Dict[str, Tuple[int, int]]    = {}  # obs_name -> (width, height) of its images
        self._used_inputs: Optional[set] = None  # None = all; set by use_only()
        self._build_extractors()
        # Inputs whose live messages must be decoded (Image/organized
        # PointCloud2) into a plain array instead of stored as a raw ROS
        # message, because at least one obs references them via `source:`.
        self._passthrough_sources: set = set(self._passthrough_obs.values())

        # NOTE: _latest intentionally starts empty. It is populated only when real
        # data arrives via callbacks, so _wait_for_obs() correctly blocks until
        # actual sensor data has been received (not pre-filled zeros).

        # TF — one Buffer per distinct (tf_topic, tf_static_topic) pair
        # referenced by config.input, keyed the same way as the acquisition
        # side (relay_d.utils.tf_topic). Inputs that don't set tf_topic /
        # tf_static_topic default to the standard /tf, /tf_static pair. Every
        # pair is created by get_or_create_tf_buffer (one listener class, with
        # the stale-stamp filter), which for a custom pair raises TfTopicSubscriptionError
        # (uncaught here — crashes node startup) if that custom topic can't
        # be subscribed to. This is deliberate: a broken custom tf_topic
        # must never silently fall back to reading the default /tf tree.
        self._tf_buffers: Dict[tuple, Buffer] = {}
        self._tf_listeners: dict = {}
        self._DEFAULT_TF_KEY = ("/tf", "/tf_static")
        self._tf_input_buffer: Dict[str, Buffer] = {}

        for name in self._tf_inputs:
            spec = self._input_cfg[name]
            tf_topic = spec.get("tf_topic", "/tf")
            tf_static_topic = spec.get("tf_static_topic", "/tf_static")
            self._tf_input_buffer[name] = get_or_create_tf_buffer(
                self._tf_buffers,
                self._tf_listeners,
                self,
                tf_topic,
                tf_static_topic,
                self._DEFAULT_TF_KEY,
            )

        # Topic subscriptions (msg type auto-discovered from topic graph)
        self._pending_topics: List[Tuple[str, str]] = []
        self._retry_timer = None
        self._setup_subscriptions()

        if self._tf_inputs:
            self._tf_timer = self.create_timer(0.02, self._tf_callback)   # 50 Hz TF poll

        self.get_logger().info("ObsBuilder ready.")

    # ------------------------------------------------------------------
    # Extractor building
    # ------------------------------------------------------------------

    def _build_extractors(self) -> None:
        for obs_name, stream_def in self._obs_cfg.items():
            # Passthrough obs: {source: <input_name>} — no specs, no
            # rotation-format. Deliberately kept OUT of
            # self._extractors/_rotation_format entirely (those
            # all assume a flat float row); handled by its own pass in
            # _topic_callback/_evaluate_all instead.
            if isinstance(stream_def, dict) and "source" in stream_def:
                input_name = stream_def["source"]
                if input_name not in self._input_cfg:
                    raise ValueError(
                        f"obs '{obs_name}': source '{input_name}' is not a "
                        f"configured input. Check config.input in obs_config.yaml."
                    )
                self._passthrough_obs[obs_name] = input_name
                size = stream_def.get("resize")
                if size is not None:  # the dataset's cameras were resized when converting: the same here
                    if (not isinstance(size, (list, tuple)) or len(size) != 2
                            or not all(isinstance(v, int) and v > 0 for v in size)):
                        raise ValueError(f"obs '{obs_name}': resize {size!r} must be [width, height] in pixels")
                    self._passthrough_resize[obs_name] = (int(size[0]), int(size[1]))
                continue

            if isinstance(stream_def, list):
                rot_fmt = None
            else:
                old = [k for k in ("normalize", "normalized_range", "limits") if k in stream_def]
                if old:  # an old checkpoint trained on normalized obs would act wrongly on raw ones
                    raise ValueError(
                        f"obs '{obs_name}': Relay-D no longer normalizes observations "
                        f"(robomimic/LeRobot do it with the checkpoint's stats). Remove "
                        f"{', '.join(old)} from obs_config.yaml, then re-convert and retrain."
                    )

                # rotation_format (dict form only)
                rot_fmt = stream_def.get("rotation_format")
                if rot_fmt is not None:
                    rot_fmt = str(rot_fmt).strip().lower()
                    if rot_fmt == "quat":  # the default when recording: the values are used as they are
                        rot_fmt = None
                    elif rot_fmt != "rpy":
                        raise ValueError(
                            f"obs '{obs_name}': unsupported rotation_format "
                            f"'{stream_def['rotation_format']}' — only 'quat' or 'rpy' "
                            f"(quaternion x,y,z,w -> roll,pitch,yaw) is supported."
                        )
            self._rotation_format[obs_name] = rot_fmt

            specs = stream_entry(stream_def)[0]
            entries: List[_Entry] = []
            for raw_spec in specs:
                try:
                    entries.append(parse_spec(raw_spec, self._tf_inputs, self._input_cfg))
                except ValueError as e:
                    raise ValueError(f"obs '{obs_name}' spec '{raw_spec}': {e}. Check obs_config.yaml.") from None

            if rot_fmt == "rpy":
                self._validate_rpy(obs_name, specs, entries)

            self._extractors[obs_name] = entries

            self._obs_input_names[obs_name] = entry_inputs(entries)  # for the sync check

    def _validate_rpy(self, obs_name: str, specs: List[str],
                       entries: List[_Entry]) -> None:
        """rotation_format: rpy needs exactly 4 plain scalar specs (x, y, z, w)."""
        if len(entries) != 4:
            raise ValueError(
                f"obs '{obs_name}': rotation_format: rpy requires exactly 4 specs "
                f"(quaternion x, y, z, w) — got {len(entries)}."
            )
        for spec_txt, (inp_name, _, is_slice, math_op) in zip(specs, entries):
            if inp_name in ("__zero__", "__binop__") or is_slice or math_op is not None:
                raise ValueError(
                    f"obs '{obs_name}': rotation_format: rpy specs must be plain "
                    f"scalar field paths — '{spec_txt}' is not. zero:N, '[:]' "
                    f"slices, arithmetic and sin()/cos() are not allowed here."
                )

        suffixes = [s.strip().rsplit(".", 1)[-1].lower() for s in specs]
        if suffixes != ["x", "y", "z", "w"]:
            self.get_logger().warn(
                f"obs '{obs_name}': rotation_format: rpy expects the 4 specs in "
                f"quaternion x, y, z, w order — got {suffixes}. Verify the order "
                f"(w LAST, not first); a wrong order silently yields wrong angles."
            )

    # ------------------------------------------------------------------
    # Subscription setup with auto type discovery
    # ------------------------------------------------------------------

    def _setup_subscriptions(self) -> None:
        topic_map = {name: tlist for name, tlist in self.get_topic_names_and_types()}
        for input_name, spec in self._input_cfg.items():
            if input_name in self._tf_inputs:
                continue
            topic = spec["topic"]
            if topic in topic_map and topic_map[topic]:
                self._subscribe(input_name, topic, get_message(topic_map[topic][0]))
            else:
                self.get_logger().warn(
                    f"Topic '{topic}' not yet advertised — will retry every 1 s."
                )
                self._pending_topics.append((input_name, topic))

        if self._pending_topics:
            self._retry_timer = self.create_timer(1.0, self._retry_subscriptions)

    def _subscribe(self, input_name: str, topic: str, msg_class) -> None:
        sub = self.create_subscription(
            msg_class,
            topic,
            lambda msg, n=input_name: self._topic_callback(msg, n),
            subscription_qos(self, topic),
        )
        self._input_subs[input_name] = sub
        self.get_logger().info(
            f"Subscribed to '{topic}' ({msg_class.__name__}) as input '{input_name}'"
        )

    def _retry_subscriptions(self) -> None:
        topic_map = {name: tlist for name, tlist in self.get_topic_names_and_types()}
        remaining = []
        for input_name, topic in self._pending_topics:
            if topic in topic_map and topic_map[topic]:
                self._subscribe(input_name, topic, get_message(topic_map[topic][0]))
            else:
                remaining.append((input_name, topic))
        self._pending_topics = remaining
        if not remaining and self._retry_timer is not None:
            self._retry_timer.cancel()
            self._retry_timer = None

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _decode_passthrough(self, input_name: str, msg: Any) -> Optional[np.ndarray]:
        """Decode a camera/pointcloud message for a passthrough obs into a
        plain numpy array (no flatten) via the shared codec module,
        so a live obs matches what a trained model saw during postprocessing
        (relay_d/acquisition/qt_app/ui/postprocess/yaml_driven_converter.py's
        bridge-map obs). Returns None (and warns once) on anything it can't
        decode: a message type other than Image/PointCloud2, or an
        unorganized (height<=1) cloud.
        """
        if isinstance(msg, Image):
            is_depth = self._input_cfg[input_name].get("modality") == "depth"
            decoded = decode_image(msg, is_depth=is_depth)
        elif isinstance(msg, PointCloud2):
            decoded = decode_organized_pointcloud(msg)
        else:
            decoded = None
            if input_name not in self._passthrough_decode_warned:
                self._passthrough_decode_warned.add(input_name)
                self.get_logger().error(
                    f"Input '{input_name}' is a {type(msg).__name__}, not an "
                    f"Image or PointCloud2 — every obs with 'source: "
                    f"{input_name}' will never produce data."
                )
            return decoded

        if decoded is None and input_name not in self._passthrough_decode_warned:
            self._passthrough_decode_warned.add(input_name)
            self.get_logger().error(
                f"Input '{input_name}': decode failed (for PointCloud2 this "
                f"means it's unorganized/height<=1 — not supported as an obs; "
                f"see the 'output.streams' comment block in config_template.yaml)."
            )
        return decoded

    def _validate_passthrough_msg(self, input_name: str, msg: Any) -> bool:
        """Fast O(1) check on the ROS executor thread before accepting a passthrough message.

        Actual pixel/point decoding is deferred to _evaluate_all() so high-rate cameras never
        decode unused frames on the rclpy spin thread.
        """
        if isinstance(msg, Image):
            return True
        if isinstance(msg, PointCloud2):
            if msg.height > 1:
                return True
            if input_name not in self._passthrough_decode_warned:
                self._passthrough_decode_warned.add(input_name)
                self.get_logger().error(
                    f"Input '{input_name}': PointCloud2 is unorganized (height<=1) — "
                    f"not supported as an obs; see the 'output.streams' comment block in config_template.yaml."
                )
            return False
        if input_name not in self._passthrough_decode_warned:
            self._passthrough_decode_warned.add(input_name)
            self.get_logger().error(
                f"Input '{input_name}' is a {type(msg).__name__}, not an "
                f"Image or PointCloud2 — every obs with 'source: "
                f"{input_name}' will never produce data."
            )
        return False

    def _topic_callback(self, msg: Any, input_name: str) -> None:
        if not self._is_used(input_name):
            return  # subscribed before use_only(): the policy does not read it
        # Capture timestamp before any wrapping (e.g. _JointStateView) hides the original message's header.
        # Only a header stamp takes part in the sync check, as when recording: the node's clock next to
        # robot-clock stamps (sim time, bag replay) would hold every observation that mixes the two.
        # A stamp of 0 is unset (a driver that does not fill it), not a time: left out of the sync check, as when
        # recording (compared with real stamps it read as decades out of sync, and the obs was never produced).
        ts = (stamp_to_sec(msg.header.stamp) or None) if hasattr(msg, "header") else None

        if input_name in self._passthrough_sources:
            if not self._validate_passthrough_msg(input_name, msg):
                return   # sample-and-hold: leave any previous value and arrival untouched
            with self._lock:
                self._latest_inputs[input_name] = msg
                if ts is not None:
                    self._input_timestamps[input_name] = ts
                self._arrival[input_name] = time.monotonic()
            return

        order = getattr(self, "_joint_orders", {}).get(input_name)
        jnames = order or self._joint_filters.get(input_name)
        if jnames is not None:
            msg_names = list(msg.name)
            missing = [n for n in jnames if n not in msg_names]
            if missing:
                # Sample-and-hold: a message without every configured joint (e.g. a gripper-only
                # publisher on the same topic) would change the width and shift the values.
                if input_name not in self._joint_mismatch_warned:
                    self._joint_mismatch_warned.add(input_name)
                    self.get_logger().warn(
                        f"[joint_names] Input '{input_name}': configured joints not found "
                        f"in message; such messages are ignored.\n"
                        f"  Configured : {jnames}\n"
                        f"  Published  : {msg_names}\n"
                        f"  Missing    : {missing}\n"
                        f"  Update 'joint_names' in obs_config.yaml to match exactly."
                    )
                return
            msg = _JointStateView(msg, jnames, ordered=order is not None)
        with self._lock:
            self._latest_inputs[input_name] = msg
            if ts is not None:
                self._input_timestamps[input_name] = ts
            self._arrival[input_name] = time.monotonic()

    def _tf_callback(self) -> None:
        updates = {}
        ts_updates = {}
        tf_warned = getattr(self, "_tf_warned", None)
        for name in self._tf_inputs:
            spec = self._input_cfg[name]
            try:
                tf = self._tf_input_buffer[name].lookup_transform(
                    spec["parent_frame"],
                    spec["child_frame"],
                    rclpy.time.Time(),
                )
                t, r = tf.transform.translation, tf.transform.rotation
                if not all(math.isfinite(v) for v in (t.x, t.y, t.z, r.x, r.y, r.z, r.w)):
                    if tf_warned is not None and f"nan:{name}" not in tf_warned:
                        tf_warned.add(f"nan:{name}")
                        get_logger = getattr(self, "get_logger", None)
                        if callable(get_logger):
                            get_logger().warn(
                                f"[TF] Non-finite transform for '{name}' "
                                f"({spec['parent_frame']} → {spec['child_frame']}); holding last value."
                            )
                    continue
                updates[name] = enriched_tf(tf)
                ts_updates[name] = stamp_to_sec(tf.header.stamp)
            except Exception as exc:
                if tf_warned is not None and name not in tf_warned:
                    tf_warned.add(name)
                    get_logger = getattr(self, "get_logger", None)
                    if callable(get_logger):
                        get_logger().warn(
                            f"[TF] Lookup failed for '{name}' "
                            f"({spec['parent_frame']} → {spec['child_frame']}): {exc}"
                        )
        if updates:
            with self._lock:
                self._latest_inputs.update(updates)
                # a TF lookup keeps returning the last transform: only a new stamp is fresh data
                for name, ts in ts_updates.items():
                    if ts == 0.0:
                        # A chain of only static transforms comes back stamped 0 and never changes: always fresh
                        # (not stale forever), and no time to sync on (the node clock is not the robot's).
                        self._arrival[name] = time.monotonic()
                        self._input_timestamps.pop(name, None)
                    elif self._input_timestamps.get(name) != ts:
                        self._arrival[name] = time.monotonic()
                        self._input_timestamps[name] = ts

    # ------------------------------------------------------------------
    # Stream evaluation
    # ------------------------------------------------------------------

    def _evaluate_all(self) -> None:
        with self._lock:
            snapshot = dict(self._latest_inputs)
            ts_snapshot = dict(self._input_timestamps)

        new_vals: Dict[str, np.ndarray] = {}

        for obs_name, entries in self._extractors.items():
            input_names = self._obs_input_names[obs_name]
            if not inputs_in_sync(input_names, ts_snapshot, self._sync_threshold):
                self._warn_desync(obs_name, input_names, ts_snapshot)
                continue   # sample-and-hold: leave self._latest[obs_name] untouched

            try:
                row = evaluate_entries(entries, snapshot.get)
            except Exception as exc:
                self.get_logger().warn(f"Extraction failed for obs '{obs_name}': {exc}", throttle_duration_sec=5.0)
                row = None
            ok = row is not None

            if ok and self._rotation_format.get(obs_name) == "rpy":
                # 4 raw quaternion floats -> (roll, pitch, yaw); a zero / NaN quaternion gives NaN, which the
                # conversion refuses too: hold the last value (it goes stale) instead of feeding NaN to the policy
                with np.errstate(invalid="ignore", divide="ignore"):  # a zero quaternion: handled just below
                    row = [float(v) for v in quat_to_euler(row)]
            if ok:
                arr = np.array(row, dtype=np.float32)
                if np.isfinite(arr).all():
                    new_vals[obs_name] = arr
                else:
                    warned = getattr(self, "_nan_obs_warned", None)
                    if warned is not None and obs_name not in warned:
                        warned.add(obs_name)
                        get_logger = getattr(self, "get_logger", None)
                        if callable(get_logger):
                            get_logger().warn(
                                f"[ObsBuilder] obs '{obs_name}' contained NaN/Inf; holding last finite value."
                            )

        # Passthrough obs (camera/organized-pointcloud): decode lazily once per unique message
        # here rather than on every incoming callback on the rclpy spin thread.
        cache = getattr(self, "_decoded_passthrough_cache", None)
        resize = getattr(self, "_passthrough_resize", {})
        for obs_name, input_name in self._passthrough_obs.items():
            if not inputs_in_sync({input_name}, ts_snapshot, self._sync_threshold):
                self._warn_desync(obs_name, {input_name}, ts_snapshot)
                continue
            raw = snapshot.get(input_name)
            if raw is None:
                continue
            if isinstance(raw, np.ndarray):
                arr = raw
            else:
                size = resize.get(obs_name) if isinstance(raw, Image) else None  # a point cloud is never resized
                key = obs_name if size else input_name  # a resized image is its obs's own
                cached = cache.get(key) if cache is not None else None
                if cached is not None and cached[0] is raw:
                    arr = cached[1]
                else:
                    arr = self._decode_passthrough(input_name, raw)
                    if arr is None:
                        continue
                    if size:
                        arr = resize_image(arr, size, self._input_cfg[input_name].get("modality") == "depth")
                    arr.setflags(write=False)
                    if cache is not None:
                        cache[key] = (raw, arr)
            new_vals[obs_name] = arr

        if new_vals:
            now_mono = time.monotonic()
            with self._lock:
                self._latest.update(new_vals)
                self._obs_refreshed.update(dict.fromkeys(new_vals, now_mono))

    def _warn_desync(self, obs_name: str, names: set, timestamps: Dict[str, float]) -> None:
        if obs_name in self._desync_warned:
            return
        self._desync_warned.add(obs_name)
        ts = {n: timestamps[n] for n in names if n in timestamps}
        gap = (max(ts.values()) - min(ts.values())) if len(ts) >= 2 else 0.0
        self.get_logger().warn(
            f"[sync] obs '{obs_name}': inputs {ts} out of sync "
            f"(gap={gap*1000:.1f}ms > threshold={self._sync_threshold*1000:.1f}ms). "
            f"Holding last value. (further desyncs on this obs won't be logged)"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def low_dim_obs_names(self) -> List[str]:
        """Names of the vector observations (not the camera / point cloud passthrough ones), in obs_config order."""
        return list(self._extractors)

    def get_obs(self) -> Dict[str, np.ndarray]:
        """Return a thread-safe snapshot of the latest observations.

        Observations are evaluated here, once per call, from the newest inputs (not on every
        incoming message: a fast topic would recompute every observation hundreds of times a second).
        """
        self._evaluate_all()
        with self._lock:
            # Read-only arrays (decoded camera/pointcloud frames) are immutable and returned zero-copy.
            return {k: (v if not v.flags.writeable else v.copy()) for k, v in self._latest.items()}

    def use_only(self, obs_keys) -> None:
        """Limit the node to the inputs behind these observations (the policy's): obs_config lists every recorded
        stream, and an unused one must not stop the robot when not published, nor be decoded / looked up every tick.
        Call after reading low_dim_obs_names, which then lists only the used observations."""
        keys = set(obs_keys)
        used = set()
        for k in keys:
            used |= self._obs_input_names.get(k, set())
            if k in self._passthrough_obs:
                used.add(self._passthrough_obs[k])
        self._used_inputs = used
        self._extractors = {k: v for k, v in self._extractors.items() if k in keys}
        self._passthrough_obs = {k: v for k, v in self._passthrough_obs.items() if k in keys}
        self._passthrough_sources &= used
        self._tf_inputs &= used
        self._pending_topics = [p for p in self._pending_topics if p[0] in used]

        # Tear down unused DDS subscriptions so FastDDS/CycloneDDS stops transferring & deserializing
        # high-bandwidth cameras / point clouds the loaded policy never reads.
        subs = getattr(self, "_input_subs", None)
        if subs:
            destroy_sub = getattr(self, "destroy_subscription", None)
            for inp_name in [n for n in subs if n not in used]:
                sub = subs.pop(inp_name)
                if callable(destroy_sub):
                    try:
                        destroy_sub(sub)
                    except Exception:
                        pass
        if not self._tf_inputs:
            tf_timer = getattr(self, "_tf_timer", None)
            if tf_timer is not None:
                try:
                    tf_timer.cancel()
                except Exception:
                    pass
                self._tf_timer = None
            tf_listeners = getattr(self, "_tf_listeners", None)
            if tf_listeners:
                for key in list(tf_listeners):
                    try:
                        tf_listeners[key].unregister()
                    except Exception:
                        pass
                tf_listeners.clear()
        if not self._pending_topics:
            retry_timer = getattr(self, "_retry_timer", None)
            if retry_timer is not None:
                try:
                    retry_timer.cancel()
                except Exception:
                    pass
                self._retry_timer = None

    def _is_used(self, input_name: str) -> bool:
        return self._used_inputs is None or input_name in self._used_inputs

    def get_input_ages(self) -> Dict[str, float]:
        """Seconds since each live input (topic or TF) the policy uses last received new data."""
        now = time.monotonic()
        with self._lock:
            return {k: now - t for k, t in self._arrival.items() if self._is_used(k)}

    def get_obs_ages(self) -> Dict[str, float]:
        """Seconds since each observation was last rewritten. Unlike get_input_ages(), this
        keeps growing while an obs is held (inputs out of sync), even if inputs still arrive."""
        now = time.monotonic()
        with self._lock:
            return {k: now - t for k, t in self._obs_refreshed.items()}

    def validate_inputs(self, timeout: float = 10.0) -> Tuple[bool, dict]:
        """Check that every configured input source (the policy's, after use_only()) is reachable.

        Polls the ROS graph for topic inputs and calls lookup_transform for TF
        inputs, retrying until timeout. Must be called after the executor is
        spinning (so TF callbacks and topic graph queries are live).

        Returns (all_ok, report) where report[input_name] is a dict with:
          ok: bool, kind: str, detail: str, error: str (on failure only)
        """
        deadline = time.monotonic() + timeout
        report: dict = {}

        # Topic inputs — probe ROS graph with retries
        topic_inputs = {
            name: self._input_cfg[name]["topic"]
            for name in self._input_cfg
            if name not in self._tf_inputs and self._is_used(name)
        }
        pending_topics = set(topic_inputs)

        # TF inputs — probe via lookup_transform with retries
        pending_tf = {n for n in self._tf_inputs if self._is_used(n)}

        while (pending_topics or pending_tf) and time.monotonic() < deadline:
            if pending_topics:
                topic_map = {n: tlist for n, tlist in self.get_topic_names_and_types()}
                resolved = set()
                for input_name in list(pending_topics):
                    topic = topic_inputs[input_name]
                    if topic in topic_map and topic_map[topic]:
                        msg_type = topic_map[topic][0]
                        detail = f"topic={topic}  type={msg_type}"
                        if input_name in self._joint_filters:
                            detail += f"  joint_names={self._joint_filters[input_name]}"
                        report[input_name] = {
                            "ok": True,
                            "kind": "topic",
                            "topic": topic,
                            "msg_type": msg_type,
                            "detail": detail,
                        }
                        resolved.add(input_name)
                pending_topics -= resolved

            if pending_tf:
                resolved = set()
                for name in list(pending_tf):
                    spec = self._input_cfg[name]
                    parent, child = spec["parent_frame"], spec["child_frame"]
                    tf_topic = spec.get("tf_topic", "/tf")
                    try:
                        self._tf_input_buffer[name].lookup_transform(
                            parent, child, rclpy.time.Time()
                        )
                        report[name] = {
                            "ok": True,
                            "kind": "tf",
                            "parent": parent,
                            "child": child,
                            "tf_topic": tf_topic,
                            "detail": f"{parent} → {child} (tf_topic={tf_topic})",
                        }
                        resolved.add(name)
                    except Exception:
                        pass
                pending_tf -= resolved

            if pending_topics or pending_tf:
                time.sleep(0.2)

        # Mark remaining as failed with diagnostic hints
        for input_name in pending_topics:
            topic = topic_inputs[input_name]
            try:
                available = sorted(n for n, _ in self.get_topic_names_and_types())
                avail_str = ", ".join(available) if available else "(none advertised)"
            except Exception:
                avail_str = "(could not query)"
            report[input_name] = {
                "ok": False,
                "kind": "topic",
                "topic": topic,
                "detail": "",
                "error": f"Topic '{topic}' not found in ROS graph after {timeout:.0f}s",
                "hint": f"Available topics: {avail_str}",
            }

        for name in pending_tf:
            spec = self._input_cfg[name]
            parent, child = spec["parent_frame"], spec["child_frame"]
            tf_topic = spec.get("tf_topic", "/tf")
            try:
                frames_str = self._tf_input_buffer[name].all_frames_as_string()
            except Exception:
                frames_str = "(tf buffer not ready)"
            report[name] = {
                "ok": False,
                "kind": "tf",
                "parent": parent,
                "child": child,
                "tf_topic": tf_topic,
                "detail": f"{parent} → {child} (tf_topic={tf_topic})",
                "error": (
                    f"TF transform '{parent}' → '{child}' not available on "
                    f"tf_topic '{tf_topic}' after {timeout:.0f}s"
                ),
                "hint": f"Available TF frames:\n{frames_str}",
            }

        all_ok = all(v["ok"] for v in report.values())
        return all_ok, report
