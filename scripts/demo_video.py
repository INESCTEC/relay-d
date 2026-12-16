#!/usr/bin/env python3
"""Demo video for the website: the real RelayDApp on a simulated robot (relayd-sim), the whole loop, recorded.

    source /opt/ros/jazzy/setup.bash
    python3 scripts/demo_video.py --sim ../relayd-sim --checkpoint <pretrained_model of an ACT run on data/panda>

Scene on a 1920x1080 area at the top-left of the screen (the screen must stay free while it runs, ~5 min):
  left            the RelayDApp window, driven by this script (the mouse pointer moves to each button it presses)
  top right       the robot: two live camera topics of relayd-sim (a Franka picks a cube)
  bottom right    a terminal (picture in picture) that types and runs the same step from the CLI / Python
  bottom          a caption bar: the step, and how many clicks it took so far

Steps: load the config -> record 3 expert demos -> review and label -> convert to LeRobot -> start a training
(stopped after a few seconds: the policy that runs next was trained earlier with the same button, --checkpoint)
-> run the policy on the simulated robot. Recordings and datasets go to a temporary folder.

Writes site/media/demo.mp4 (H.264), demo.vtt (the captions) and poster.jpg.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

for k, v in (("QT_SCALE_FACTOR", "1"), ("QT_AUTO_SCREEN_SCALE_FACTOR", "0"), ("QT_ENABLE_HIGHDPI_SCALING", "0")):
    os.environ[k] = v  # pixel-exact layout on a HiDPI screen
WORK = Path(tempfile.mkdtemp(prefix="relayd_video_"))
os.environ["RELAYD_SETTINGS_FILE"] = str(WORK / "settings.json")  # never the user's settings
REPO = Path(__file__).resolve().parents[1]
W, H = 1920, 1080
APP = (0, 0, 1200, 980)
CAMS = (1200, 0, 720, 540)
TERM = (1200, 540, 720, 440)
BAR = (0, 980, 1920, 100)


def vtt_time(t):
    h, rem = divmod(max(t, 0.0), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


assert vtt_time(3725.5) == "01:02:05.500" and vtt_time(0) == "00:00:00.000"


def move_window(wid, rect, origin, above=False):
    """Place an X window with wmctrl: GNOME ignores the position a frameless Qt window asks for."""
    x, y, w, h = rect
    subprocess.run(["wmctrl", "-i", "-r", wid, "-e", f"0,{origin[0] + x},{origin[1] + y},{w},{h}"])
    if above:
        subprocess.run(["wmctrl", "-i", "-r", wid, "-b", "add,above"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sim", type=Path, default=REPO.parent / "relayd-sim", help="relayd-sim checkout")
    ap.add_argument("--checkpoint", required=True, help="pretrained_model folder of a policy trained on relayd-sim's panda data")
    ap.add_argument("--out", type=Path, default=REPO / "site" / "media")
    ap.add_argument("--demos", type=int, default=3)
    args = ap.parse_args()
    sim_cfg = args.sim / "configs" / "panda"
    if not (sim_cfg / "acquisition.yaml").exists() or not Path(args.checkpoint).is_dir():
        raise SystemExit(f"need {sim_cfg}/acquisition.yaml and the checkpoint folder {args.checkpoint}")
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copy(sim_cfg / "acquisition.yaml", WORK / "acquisition.yaml")

    # The simulator, with its viewer, before anything else (it takes a while to start)
    sim = subprocess.Popen([str(args.sim / "scripts" / "sim.sh"), "panda", "--no-console"],
                           stdout=open(WORK / "sim.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool, String
    from std_srvs.srv import Trigger
    from PyQt5.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
    from PyQt5.QtGui import QCursor, QFont, QImage, QPixmap
    from PyQt5.QtWidgets import QApplication, QHBoxLayout, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

    from relay_d.utils import user_settings

    recordings = WORK / "recordings"
    recordings.mkdir()
    user_settings.save({**user_settings.values(), "hdf5_save_folder": str(recordings), "theme": "dark",
                        "startup_page": "help", "confirm_destructive": False, "train_use_terminal": False})

    import relay_d.acquisition.qt_app.app as app
    from relay_d.acquisition.qt_app.utils.custom_message_box import CustomMessageBox

    boxes = []
    for kind in ("info", "warning", "error"):  # no modal box may block the script: log them instead
        setattr(CustomMessageBox, kind, staticmethod(lambda text="", *a, _k=kind, **k: boxes.append((_k, str(text)))))
    CustomMessageBox.question = staticmethod(lambda *a, **k: True)
    app.ask_save_folder = lambda window: True

    rclpy.init()
    qapp = QApplication(sys.argv)

    # Sim events and services, on their own node and thread
    simnode = Node("demo_video_sim")
    events, success = [], [False]
    latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    simnode.create_subscription(String, "/sim/episode_event", lambda m: events.append(m.data), latched)
    simnode.create_subscription(Bool, "/sim/success", lambda m: success.__setitem__(0, m.data), 10)
    frames = {}  # camera -> latest rgb8 Image message, shown by the robot panel
    for cam in ("front", "side"):
        simnode.create_subscription(Image, f"/sim/camera/{cam}/image_raw", lambda m, c=cam: frames.__setitem__(c, m), 2)
    srv = {name: simnode.create_client(Trigger, f"/sim/{name}") for name in ("run_expert", "reset")}
    ex = SingleThreadedExecutor()
    ex.add_node(simnode)
    threading.Thread(target=ex.spin, daemon=True).start()

    def pump(seconds):
        end = time.time() + seconds
        while time.time() < end:
            qapp.processEvents()
            time.sleep(0.01)

    # Stage: the app, the terminal and the caption bar tile the 1920x1080 area below the desktop's top panel
    avail = qapp.primaryScreen().availableGeometry()
    origin = (avail.x(), avail.y())
    if avail.width() < W or avail.height() < H:
        raise SystemExit(f"the primary screen leaves {avail.width()}x{avail.height()} free, the video needs {W}x{H}")

    def frameless(widget, rect, on_top=False):
        flags = Qt.FramelessWindowHint | (Qt.WindowStaysOnTopHint if on_top else Qt.Widget)
        widget.setWindowFlags(widget.windowFlags() | flags)
        widget.resize(rect[2], rect[3])
        widget.show()
        pump(0.5)
        move_window(hex(int(widget.winId())), rect, origin, above=on_top)

    window = app.UI(Node("demo_video"))
    frameless(window, APP)

    robot = QWidget()
    robot.setStyleSheet("background:#0b0e14; color:#e6edf3;")
    rl = QVBoxLayout(robot)
    rl.setContentsMargins(10, 8, 10, 10)
    rtitle = QLabel("The robot — live ROS camera topics (ManiSkill simulation)")
    rtitle.setStyleSheet("color:#9aa4b5; font: bold 13px sans-serif;")
    rl.addWidget(rtitle)
    row = QHBoxLayout()
    views = {cam: QLabel() for cam in ("front", "side")}
    for v in views.values():
        v.setAlignment(Qt.AlignCenter)
        row.addWidget(v)
    rl.addLayout(row, 1)

    def show_frames():
        for cam, v in views.items():
            m = frames.get(cam)
            if m is not None and m.encoding == "rgb8":
                img = QImage(bytes(m.data), m.width, m.height, m.step, QImage.Format_RGB888)
                v.setPixmap(QPixmap.fromImage(img).scaled(345, 345, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    cam_timer = QTimer()
    cam_timer.timeout.connect(show_frames)
    cam_timer.start(50)
    frameless(robot, CAMS, on_top=True)

    term = QWidget()
    term.setStyleSheet("background:#0f1724; color:#e6edf3;")
    lay = QVBoxLayout(term)
    lay.setContentsMargins(10, 6, 10, 10)
    title = QLabel("Terminal / Python — the same step, without the GUI")
    title.setStyleSheet("color:#9aa4b5; font: bold 13px sans-serif;")
    lay.addWidget(title)
    out = QPlainTextEdit()
    out.setReadOnly(True)
    out.setFont(QFont("DejaVu Sans Mono", 12))
    out.setStyleSheet("border:none;")
    lay.addWidget(out)
    frameless(term, TERM, on_top=True)

    bar = QWidget()
    bar.setStyleSheet("background:#e8590c; color:white;")
    bl = QHBoxLayout(bar)
    bl.setContentsMargins(32, 0, 32, 0)
    caption = QLabel("")
    caption.setStyleSheet("font: bold 30px sans-serif;")
    clicks_label = QLabel("")
    clicks_label.setStyleSheet("font: 24px sans-serif;")
    bl.addWidget(caption, 1)
    bl.addWidget(clicks_label)
    frameless(bar, BAR, on_top=True)

    def until(cond, seconds=60, what="condition"):
        end = time.time() + seconds
        while not cond() and time.time() < end:
            pump(0.05)
        if not cond():
            raise SystemExit(f"timed out waiting for {what} ({seconds} s); message boxes: {boxes[-3:]}")

    # Capture starts once the viewer is in place
    until(lambda: srv["run_expert"].service_is_ready() and len(frames) == 2, 120, "the simulator")
    pump(2)
    raw = WORK / "raw.mp4"
    ffmpeg = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "x11grab", "-framerate", "30", "-draw_mouse", "1",
                               "-video_size", f"{W}x{H}", "-i", f"{os.environ.get('DISPLAY', ':0')}+{origin[0]},{origin[1]}",
                               "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20", str(raw)], stdin=subprocess.PIPE)
    t0 = time.time()
    cues, clicks = [], [0]

    def step(text):
        if cues:
            cues[-1][1] = time.time() - t0
        cues.append([time.time() - t0, None, text])
        caption.setText(text)
        pump(1.5)

    def click(widget, then=None):
        """Glide the pointer to the widget, press it (or run `then` instead of its click), count the click."""
        start, target = QCursor.pos(), widget.mapToGlobal(widget.rect().center())
        for i in range(1, 21):
            QCursor.setPos(start + (target - start) * i / 20)
            pump(0.025)
        pump(0.2)
        widget.setDown(True) if hasattr(widget, "setDown") else None
        pump(0.15)
        widget.setDown(False) if hasattr(widget, "setDown") else None
        clicks[0] += 1
        clicks_label.setText(f"clicks so far: {clicks[0]}")
        (then or widget.click)()
        pump(0.6)

    env = QProcessEnvironment.systemEnvironment()

    def shell(cmd, run=True, wait=60):
        """Type `cmd` in the terminal, then run it there (from WORK) or only show it."""
        prefix = out.toPlainText() + "\n\n" if out.toPlainText() else ""
        typed = "$ " if run else ""
        for ch in cmd:
            typed += ch
            out.setPlainText(prefix + typed)
            out.verticalScrollBar().setValue(out.verticalScrollBar().maximum())
            pump(0.02)
        if not run:
            return
        proc = QProcess()
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(WORK))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyRead.connect(lambda: out.appendPlainText(bytes(proc.readAll()).decode(errors="replace").rstrip()))
        proc.start("bash", ["-c", cmd])
        until(lambda: proc.state() == QProcess.NotRunning, wait, cmd)

    def call(name):
        srv[name].call_async(Trigger.Request())

    def go(name):
        click(getattr(window, name), lambda: window.on_menu_button_clicked(name))

    # 1. Config
    step("1 · Describe what to record: load a YAML config")
    go("btn_import")
    page_config = window.page_config
    page_config.tabs.setCurrentIndex(0)
    click(window.btn_insert_config, lambda: page_config.load_config_path(str(WORK / "acquisition.yaml")))
    shell("head -14 acquisition.yaml")
    pump(3)

    # 2. Record
    step("2 · Record demos: press Start, show the task, press Stop")
    go("btn_start")
    pump(3)
    shell('# Python\nfrom relay_d.acquisition.api import AppAPI\n'
          'api = AppAPI("acquisition.yaml", output_dir="recordings/")\n'
          'api.start_spinning(); api.start_recording()\n'
          '...                       # the robot does the task\n'
          'api.stop_recording()      # saved and checked, like Stop', run=False)
    record = window.page_record
    for n in range(args.demos):
        events.clear()
        click(window.btn_start_record)
        call("run_expert")
        until(lambda: any(e.startswith("expert_done") for e in events), 90, "the expert demo")
        click(window.btn_stop_record)
        until(lambda: not record.is_recording and record.data_recorder.recording_lock.acquire(blocking=False)
              and (record.data_recorder.recording_lock.release() or True), 60, "the demo to be saved")
        if n == 0:
            caption.setText(f"2 · Record demos — {args.demos} demos, two clicks each")
    files = sorted(record.session_h5_files)
    if not files:
        raise SystemExit(f"no demo was recorded: {boxes[-3:]}")
    session = Path(files[0]).parent
    env.insert("S", str(session.relative_to(WORK)))

    # 3. Review and label
    step("3 · Review and label: check each demo, mark it success or failure")
    go("btn_review")
    review = window.page_review_ui
    review.session_dir = str(session)
    review.refresh_demo_list()
    review.list_demos.setCurrentRow(0)
    pump(2)
    for row in range(review.list_demos.count()):
        review.list_demos.setCurrentRow(row)
        pump(0.8)
        click(review.btn_success)
    shell("relay-d-label list $S")

    # 4. Convert
    step("4 · Convert to a LeRobot dataset: one click")
    go("btn_data_post_process")
    pp = window.page_postprocess
    if pp.output_format != "lerobot":
        click(window.btn_format_lerobot)
    pp.add_inputs([str(session)])
    pump(1.5)
    n_boxes = len(boxes)
    click(pp.btn_convert)
    until(lambda: len(boxes) > n_boxes and not pp._converting, 300, "the conversion")
    pump(1)
    out_dir = max((d for d in recordings.iterdir() if d.name.endswith("_Lerobot")), key=lambda d: d.stat().st_mtime)
    env.insert("D", str(out_dir.relative_to(WORK)))
    shell("relay-d-convert --config acquisition.yaml --format lerobot --input $S --output cli_dataset", wait=300)

    # 5. Train
    step("5 · Train: pick a policy, press Start Training")
    go("btn_train")
    train = window.page_train_ui
    train.load_folder(str(out_dir))
    pump(1.5)
    train.combo_policy.setCurrentText("act")
    if "steps" in train._param_widgets:
        train._param_widgets["steps"][0].setValue(2000)
    pump(1)
    click(train.btn_start)
    until(lambda: train.table.rowCount() > 0, 180, "the training run")
    shell("relay-d-train --folder $D --format lerobot --policy act --steps 2000 --dry-run")
    pump(12)
    caption.setText("5 · Train — a real run takes hours: the next step uses a policy trained earlier, the same way")
    pump(3)
    train.refresh_runs()
    if train._selected_run() is not None:
        train.stop_run()
    pump(2)

    # 6. Run
    step("6 · Run the policy on the robot: choose it, press Start")
    go("btn_run")
    run = window.page_run_ui
    run.edit_checkpoint.setText(str(args.checkpoint))
    run.edit_dispatch.setText(str(sim_cfg))
    run.check_dry_run.setChecked(False)
    run._update_buttons()
    call("reset")
    pump(2)
    shell("lfd-inference-node --checkpoint <run>/pretrained_model \\\n"
          "  --obs-config obs_config.yaml --action-config action_config.yaml", run=False)
    success[0] = False
    click(run.btn_start)
    end = time.time() + 60
    while not success[0] and time.time() < end:  # not fatal: the video still ends cleanly if the policy misses
        pump(0.1)
    caption.setText("6 · Run — the cube is at the goal" if success[0] else "6 · Run — the policy drives the robot")
    pump(3)
    click(run.btn_stop)
    pump(2)

    step(f"From demos to a running policy in {clicks[0]} clicks — github.com/INESCTEC/relay-d")
    pump(4)
    cues[-1][1] = time.time() - t0

    # Stop, encode, captions, poster
    ffmpeg.communicate(b"q")
    final = args.out / "demo.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-preset", "slow", "-crf", "26",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(final)], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{cues[3][0] + 4:.1f}", "-i", str(final), "-frames:v", "1",
                    "-q:v", "3", str(args.out / "poster.jpg")], check=True)
    (args.out / "demo.vtt").write_text("WEBVTT\n\n" + "\n".join(f"{vtt_time(a)} --> {vtt_time(b)}\n{t}\n" for a, b, t in cues))
    print(f"{final} ({final.stat().st_size / 1e6:.1f} MB), {clicks[0]} clicks; work folder {WORK}")
    print("message boxes:", json.dumps(boxes, indent=1)[:2000])

    run.shutdown()
    window._recording_saved_or_dropped = lambda: True
    window.close()
    os.killpg(sim.pid, 2)
    rclpy.try_shutdown()
    os._exit(0)  # Qt and rclpy threads can crash while tearing down; everything is written by now


if __name__ == "__main__":
    sys.exit(main())
