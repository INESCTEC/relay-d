#!/usr/bin/env python3
"""Screenshots for docs/tutorials: the real RelayDApp window, offscreen, on synthetic ROS topics and data.

    source /opt/ros/jazzy/setup.bash
    ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST python3 scripts/docs_screenshots.py [--out DIR]

Everything it writes (recordings, datasets, settings) goes to a temporary folder; only the PNGs land in --out
(default img/screenshots/tutorial). No robot, no network, no torch. Run it again whenever the GUI changes.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
WORK = Path(tempfile.mkdtemp(prefix="relayd_docs_"))
os.environ["RELAYD_SETTINGS_FILE"] = str(WORK / "settings.json")  # never the user's settings
REPO = Path(__file__).resolve().parents[1]
FPS = 10
W, H = 1400, 900

CONFIG = f"""config:
  dataset_name: pick_and_place
  recording_frequency: {FPS}
  sync_tolerance_sec: 0.05
  sync_mode: soft
  input:
    joint_1:
      topic: /joint_states
      joint_names: [shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]
    tf_eef:
      parent_frame: base
      child_frame: tool0
    camera_front:
      topic: /camera/front/image_raw
      modality: rgb
    camera_wrist:
      topic: /camera/wrist/image_raw
      modality: rgb
  output:
    front_image: camera_front/images
    wrist_image: camera_wrist/images
    streams:
      robot_joint_pos:
        - joint_1.position[:]
      eef_translation:
        - tf_eef.translation.x
        - tf_eef.translation.y
        - tf_eef.translation.z
  actions_to_extract: [robot_joint_pos]
"""


def start_fake_robot():
    """/joint_states, /tf (base -> tool0) and two cameras, moving, at 30 Hz, from their own thread."""
    import numpy as np
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import Image, JointState
    from tf2_ros import TransformBroadcaster

    node = Node("docs_fake_robot")
    pub_js = node.create_publisher(JointState, "/joint_states", 10)
    cams = {name: node.create_publisher(Image, f"/camera/{name}/image_raw", 10) for name in ("front", "wrist")}
    tf = TransformBroadcaster(node)
    names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    yy, xx = np.mgrid[0:240, 0:320]
    t0 = time.time()

    def tick():
        t = time.time() - t0
        stamp = node.get_clock().now().to_msg()
        js = JointState(name=names, position=[0.6 * math.sin(0.7 * t + i) for i in range(6)],
                        velocity=[0.0] * 6, effort=[0.0] * 6)
        js.header.stamp = stamp
        pub_js.publish(js)
        tr = TransformStamped()
        tr.header.stamp, tr.header.frame_id, tr.child_frame_id = stamp, "base", "tool0"
        tr.transform.translation.x = 0.4 + 0.1 * math.sin(t)
        tr.transform.translation.y = 0.1 * math.cos(t)
        tr.transform.translation.z = 0.3
        tr.transform.rotation.w = 1.0
        tf.sendTransform(tr)
        for k, (name, pub) in enumerate(cams.items()):
            cx, cy = 160 + 90 * math.sin(t + k), 120 + 60 * math.cos(1.3 * t + k)
            img = np.zeros((240, 320, 3), np.uint8)
            img[..., 0] = (xx * 0.6 + 40 * k).astype(np.uint8)
            img[..., 1] = (yy * 0.8).astype(np.uint8)
            img[..., 2] = 90
            img[(xx - cx) ** 2 + (yy - cy) ** 2 < 30 ** 2] = (230, 60, 50) if k == 0 else (50, 200, 80)
            msg = Image(height=240, width=320, encoding="rgb8", step=320 * 3, data=img.tobytes())
            msg.header.stamp, msg.header.frame_id = stamp, f"camera_{name}"
            pub.publish(msg)

    node.create_timer(1 / 30, tick)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=lambda: rclpy.ok() and ex.spin(), daemon=True).start()
    return ex


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "img" / "screenshots" / "tutorial")
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import rclpy
    from rclpy.node import Node
    from PyQt5.QtWidgets import QApplication

    from relay_d.utils import user_settings

    recordings = WORK / "recordings"
    recordings.mkdir()
    # Neutral paths in the pictures: the environments are shown as ~/.relayd/envs/<fmt> (literal "~": the real ones
    # are never looked at, so this machine's state and home folder stay out of the docs).
    from relay_d.training import envsetup

    envsetup.default_env_dir = lambda fmt="lerobot": Path("~/.relayd/envs") / fmt
    user_settings.save({**user_settings.values(), "hdf5_save_folder": str(recordings), "theme": args.theme,
                        "startup_page": "help", "confirm_destructive": False,
                        **{f"python_{f}": f"~/.relayd/envs/{f}/bin/python" for f in ("robomimic", "lerobot", "rl")}})

    import relay_d.acquisition.qt_app.app as app
    from relay_d.acquisition.qt_app.utils.custom_message_box import CustomMessageBox

    boxes = []
    for kind in ("info", "warning", "error"):  # no modal box may block an offscreen run: log them instead
        setattr(CustomMessageBox, kind, staticmethod(lambda text="", *a, _k=kind, **k: boxes.append((_k, str(text)))))
    CustomMessageBox.question = staticmethod(lambda *a, **k: True)
    app.ask_save_folder = lambda window: True

    rclpy.init()
    qapp = QApplication(sys.argv)
    robot = start_fake_robot()
    window = app.UI(Node("docs_screenshots"))
    window.resize(W, H)
    shots = []

    def pump(seconds):
        end = time.time() + seconds
        while time.time() < end:
            qapp.processEvents()
            time.sleep(0.01)

    def until(cond, seconds=60):
        end = time.time() + seconds
        while not cond() and time.time() < end:
            pump(0.05)
        if not cond():
            raise SystemExit(f"timed out waiting ({seconds} s)")

    def shot(name, widget=None):
        pump(0.3)
        path = args.out / f"{name}.png"
        (widget or window).grab().save(str(path))
        shots.append(path)
        print(f"  {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")

    def go(button):
        window.on_menu_button_clicked(button)
        pump(0.5)

    cfg = WORK / "acquisition_config.yaml"
    cfg.write_text(CONFIG)
    pump(2)  # the fake topics become visible

    # 1. Start, Help, Settings
    shot("01_help")
    go("btn_settings")
    tabs = window.page_settings_ui.tabs
    for i in range(tabs.count()):
        if tabs.tabText(i) in ("General", "Recording", "Training"):  # the ones the tutorial shows
            tabs.setCurrentIndex(i)
            shot(f"01_settings_{tabs.tabText(i).lower()}")
    tabs.setCurrentIndex(0)

    # 2. Config: load a file, then the builder's steps on the loaded config
    go("btn_import")
    page_config = window.page_config
    page_config.tabs.setCurrentIndex(0)
    page_config.load_config_path(str(cfg))
    pump(1)
    shot("02_config_loaded")
    builder = page_config.builder
    page_config.tabs.setCurrentIndex(1)
    builder.load_current()
    builder.refresh_topics()
    builder.refresh_frames()
    for i in range(builder.tabs.count()):
        builder.tabs.setCurrentIndex(i)
        if i == 2 and builder.list_obs.count():
            builder.list_obs.setCurrentRow(0)
        pump(0.5)
        shot(f"02_builder_{i + 1}_{builder.tabs.tabText(i).split()[-1].lower()}")
    page_config.tabs.setCurrentIndex(0)

    # 3. Record: live views, then three short demos
    go("btn_start")
    pump(3)
    shot("03_record_live")
    record = window.page_record
    for n in range(3):
        record.start_recording()
        pump(1.0)
        if n == 0:
            shot("03_record_recording")
        pump(1.5)
        record.stop_recording()
        until(lambda: not record.is_recording and record.data_recorder.recording_lock.acquire(blocking=False)
              and (record.data_recorder.recording_lock.release() or True))
        pump(0.5)
    shot("03_record_stopped")
    files = sorted(record.session_h5_files)
    session = Path(files[0]).parent if files else None
    if not files:
        raise SystemExit(f"no demo was recorded: {boxes[-3:]}")

    # 4. Review: a demo, its labels, the filter, the playback tab
    go("btn_review")
    review = window.page_review_ui
    review.session_dir = str(session)
    review.refresh_demo_list()
    review.list_demos.setCurrentRow(0)
    pump(1.5)
    shot("04_review_demo")
    review.label_selected_demo("success")
    review.list_demos.setCurrentRow(1)
    pump(1)
    review.label_selected_demo("failure")
    pump(0.5)
    shot("04_review_labelled")
    review.combo_outcome_filter.setCurrentIndex(1)
    shot("04_review_filter_success")
    review.combo_outcome_filter.setCurrentIndex(0)
    tabs = review.tab_widget
    if tabs is not None and tabs.count() > 1:
        tabs.setCurrentIndex(tabs.count() - 1)
        shot("04_review_playback")
        tabs.setCurrentIndex(0)

    # 5. Data Post Process: inputs, pre-check, convert (robomimic)
    go("btn_data_post_process")
    pp = window.page_postprocess
    if pp.output_format != "robomimic":  # a click on the selected format deselects it
        window.btn_format_robomimic.click()
    pp.add_inputs([str(session)])
    pump(2)
    shot("05_convert_precheck")
    pp.convert_dataset()
    until(lambda: any("convert" in t.lower() for _k, t in boxes) and not pp._converting, 120)
    pump(1)
    out_dir = max((d for d in recordings.iterdir() if d.name.endswith("_Robomimic")), key=lambda d: d.stat().st_mtime)

    # 6. Train: the dataset folder, and one (trivial) run in the table
    from relay_d.training import launcher

    go("btn_train")
    train = window.page_train_ui
    train.load_folder(str(out_dir))
    pump(1)
    shot("06_train_form")
    launcher.start_job(out_dir, "robomimic", lambda _run: ["true"], meta={"note": "docs"}, terminal=False)
    pump(2.5)
    train.refresh_runs()
    shot("06_train_runs")

    # 7. Run: the form, filled (nothing is started)
    go("btn_run")
    run = window.page_run_ui
    ckpt = out_dir / "training_runs" / "model_epoch_100.pth"
    ckpt.write_bytes(b"")  # a placeholder: the form only checks that it exists
    run.edit_checkpoint.setText(str(ckpt))
    run.edit_dispatch.setText(str(out_dir / "action_dispatcher"))
    run._update_buttons()
    shot("07_run_form")

    # 8-9. RL: report, a task.yaml with a residual section, a learner run
    go("btn_rl")
    rl = window.page_rl_ui
    rl.run_report(str(recordings))
    until(lambda: rl._busy == 0)
    shot("08_rl_report")
    (WORK / "demos.prepare.h5").write_bytes(b"")
    task = WORK / "task.yaml"
    task.write_text(f"""task: pick_and_place
instruction: put the cube in the bowl
acquisition_config: {cfg}
base_policy: {{checkpoint: {ckpt}, obs_config: {out_dir / 'action_dispatcher' / 'obs_config.yaml'}}}
episode: {{max_seconds: 20, start_joints: [0, -1.57, 1.57, -1.57, -1.57, 0]}}
residual: {{max_delta: 0.02, folder: {WORK / 'rl'}, offline: [{WORK / 'demos.prepare.h5'}], eval_every: 5}}
""")
    rl.load_task(str(task))
    launcher.start_job(str(WORK / "rl"), "learner", lambda _run: ["true"], meta={"task": "pick_and_place"}, terminal=False)
    pump(2.5)
    rl.refresh_runs()
    shot("09_rl_learner")

    # The README's overview grid: the same pictures under the names it uses
    for src, dst in (("02_config_loaded", "config"), ("04_review_labelled", "review"), ("05_convert_precheck", "postprocess"),
                     ("06_train_runs", "train"), ("07_run_form", "run"), ("01_settings_general", "settings"),
                     ("03_record_live", "record"), ("08_rl_report", "rl")):
        if (args.out / f"{src}.png").exists():
            (args.out.parent / f"{dst}.png").write_bytes((args.out / f"{src}.png").read_bytes())

    print(f"{len(shots)} screenshots in {args.out}; work folder {WORK}")
    print("message boxes:", json.dumps(boxes, indent=1)[:2000])
    robot.shutdown()
    window._recording_saved_or_dropped = lambda: True
    window.close()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
