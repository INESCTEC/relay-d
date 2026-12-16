"""RL tab: what the recordings say (``relay-d-rl report``), the residual learner of a task.yaml
(``relay-d-rl learn``) and the ``rl`` environment (``relay-d-rl env``).

The episodes themselves run on the robot side (the bringup's ``rl_session.py``). The learner runs like a training
run: in its own terminal (or in the background), it keeps going when this window is closed, and the table follows
it from disk.
"""

import os
import time

from PyQt5.QtCore import QTimer, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from relay_d.rl import report
from relay_d.rl.cli import start_learner
from relay_d.rl.config import TaskConfigError, load_task
from relay_d.training import envsetup, launcher, runs
from relay_d.utils import user_settings
from relay_d.utils.coloring_logger import logger
from ...utils.background import run_in_background
from ...utils.custom_message_box import CustomMessageBox
from ..page_style import add_page_header, page_layout

_REFRESH_MS = 2000  # run table / environment refresh
REPORT_COLUMNS = ["File", "Demo", "Outcome", "End reason", "Checkpoint", "Duration (s)", "Peak force (N)", "Issues"]


def _summary(rep) -> str:
    """The report's text without the per-demo lines (the table shows those)."""
    return "\n".join(line for line in report.format_text(rep).splitlines() if not (line.startswith("  ") and "::" in line))


class RLPage:
    def __init__(self, ui_instance):
        self.ui = ui_instance
        self.report_folder = ""
        self.task = None  # TaskConfig of the chosen task.yaml (None: none, or not usable)
        self._runs = []
        self._busy = 0
        self._building = envsetup.status(envsetup.default_env_dir("rl")) == "running"
        self._build_ui()
        self._refresh_env()

        self._timer = QTimer(self.ui.page_rl)
        self._timer.timeout.connect(self._tick)
        self._timer.start(_REFRESH_MS)

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        root = page_layout(self.ui.page_rl)
        add_page_header(root, "Reinforcement Learning")

        # Report
        box = QGroupBox("Report: how attempts ended, success rate per checkpoint, suspicious demos")
        lay = QVBoxLayout(box)
        row = QHBoxLayout()
        self.edit_report = QLineEdit()
        self.edit_report.setReadOnly(True)
        self.edit_report.setPlaceholderText("Folder with recordings (demos, labelled attempts, RL episodes)")
        self.btn_report = QPushButton("Choose Folder...")
        self.btn_report.clicked.connect(self.choose_report_folder)
        self.btn_refresh_report = QPushButton("Refresh")
        self.btn_refresh_report.clicked.connect(lambda: self.run_report(self.report_folder))
        row.addWidget(self.edit_report, 1)
        row.addWidget(self.btn_report)
        row.addWidget(self.btn_refresh_report)
        lay.addLayout(row)
        self.label_report = QLabel("No folder chosen")
        self.label_report.setWordWrap(True)
        lay.addWidget(self.label_report)
        self.table_report = QTableWidget(0, len(REPORT_COLUMNS))
        self.table_report.setMinimumHeight(140)
        self.table_report.setHorizontalHeaderLabels(REPORT_COLUMNS)
        self.table_report.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_report.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_report.horizontalHeader().setSectionResizeMode(len(REPORT_COLUMNS) - 1, QHeaderView.Stretch)
        lay.addWidget(self.table_report)
        root.addWidget(box, 1)

        # Residual learner
        box = QGroupBox("Residual learner (task.yaml with a residual section)")
        lay = QVBoxLayout(box)
        row = QHBoxLayout()
        self.edit_task = QLineEdit()
        self.edit_task.setReadOnly(True)
        self.edit_task.setPlaceholderText("task.yaml")
        self.btn_task = QPushButton("Choose task.yaml...")
        self.btn_task.clicked.connect(self.choose_task)
        row.addWidget(self.edit_task, 1)
        row.addWidget(self.btn_task)
        lay.addLayout(row)
        self.label_task = QLabel("")
        self.label_task.setWordWrap(True)
        lay.addWidget(self.label_task)
        form = QFormLayout()
        self.combo_device = QComboBox()
        self.combo_device.addItems(["cpu", "cuda"])
        self.combo_device.setCurrentText(user_settings.get("infer_device") or "cuda")  # off the robot loop's CPU
        self.spin_pretrain = QSpinBox()
        self.spin_pretrain.setRange(0, 10_000_000)
        self.spin_pretrain.setValue(1000)
        self.spin_utd = QSpinBox()
        self.spin_utd.setRange(1, 1000)
        self.spin_utd.setValue(4)
        form.addRow("Device", self.combo_device)
        form.addRow("Updates on the demos before actor version 1", self.spin_pretrain)
        form.addRow("Updates per new episode step", self.spin_utd)
        lay.addLayout(form)
        self.btn_start = QPushButton("Start Learner")
        self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self.start)
        lay.addWidget(self.btn_start)
        self.table = QTableWidget(0, 4)
        self.table.setMinimumHeight(110)
        self.table.setHorizontalHeaderLabels(["Run", "Status", "Started", "Command"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        lay.addWidget(self.table)
        row = QHBoxLayout()
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(self.stop_run)
        row.addWidget(self.btn_stop)
        for text, slot in (("Follow log in terminal", self.follow_log), ("Open run folder", self.open_run_folder)):
            btn = QPushButton(text)
            btn.clicked.connect(slot)
            row.addWidget(btn)
        row.addStretch(1)
        lay.addLayout(row)
        root.addWidget(box, 1)

        # rl environment
        box = QGroupBox("rl environment (torch for the residual actor and learner)")
        lay = QHBoxLayout(box)
        self.label_env = QLabel("")
        self.label_env.setWordWrap(True)
        self.btn_env = QPushButton("Set up rl environment")
        self.btn_env.clicked.connect(self.setup_environment)
        lay.addWidget(self.label_env, 1)
        lay.addWidget(self.btn_env)
        root.addWidget(box)

    def _set_busy(self, delta):
        self._busy += delta
        idle = self._busy == 0
        for w in (self.btn_report, self.btn_refresh_report, self.btn_task, self.btn_stop,
                  self.combo_device, self.spin_pretrain, self.spin_utd):
            w.setEnabled(idle)
        self.btn_refresh_report.setEnabled(idle and bool(self.report_folder))
        self.btn_start.setEnabled(idle and self.task is not None)

    def _run_in_background(self, work, on_done):
        run_in_background(self.ui.page_rl, work, on_done, self._set_busy)

    # ------------------------------------------------------------------ report

    def choose_report_folder(self):
        start = self.report_folder or user_settings.get("hdf5_save_folder") or os.path.expanduser("~")
        folder = QFileDialog.getExistingDirectory(self.ui, "Choose a folder with recordings", start)
        if folder:
            self.run_report(folder)

    def run_report(self, folder):
        if not folder:
            return
        self.report_folder = folder
        self.edit_report.setText(folder)
        self.label_report.setText("Reading the recordings...")

        def done(rep, error):
            if error is not None:
                logger.error(f"RL report failed: {error}")
                self.label_report.setText(f"Could not build the report: {error}")
                self.table_report.setRowCount(0)
                return
            self.show_report(rep)

        self._run_in_background(lambda: report.build([folder]), done)  # reads every .h5: not on the GUI thread

    def show_report(self, rep):
        demos = rep["demos"]
        self.table_report.setRowCount(len(demos))
        for row, d in enumerate(demos):
            values = (os.path.basename(d["file"]), d["demo"], d["outcome"], d["end_reason"] or "",
                      report._short(d["checkpoint"]) if d["checkpoint"] else "",
                      "" if d["duration_s"] is None else f"{d['duration_s']:.1f}",
                      "" if d["peak_tcp_force_n"] is None else f"{d['peak_tcp_force_n']:.1f}", "; ".join(d["issues"]))
            for col, text in enumerate(values):
                item = QTableWidgetItem(str(text))
                item.setToolTip(d["file"] if col == 0 else str(text))
                self.table_report.setItem(row, col, item)
        self.label_report.setText(_summary(rep) if demos or rep["unreadable"] else "No recordings found in this folder.")

    # ------------------------------------------------------------------ learner

    def choose_task(self):
        start = os.path.dirname(self.edit_task.text()) or user_settings.get("config_folder") or os.path.expanduser("~")
        path, _ = QFileDialog.getOpenFileName(self.ui, "Choose a task.yaml", start, "YAML (*.yaml *.yml)")
        if path:
            self.load_task(path)

    def load_task(self, path):
        """Show the task's residual settings and its learner runs. The files it names are checked at Start."""
        self.edit_task.setText(path)
        try:
            task = load_task(path, check_files=False)
            if task.residual is None:
                raise TaskConfigError(f"{path} has no residual section: nothing to learn")
        except TaskConfigError as e:
            self.task = None
            self.label_task.setText(f"Not usable: {e}")
        else:
            self.task = task
            r = task.residual
            self.label_task.setText(f"{task.task}: max_delta {r.max_delta or 'auto'}, folder {r.folder}, "
                                    f"{len(r.offline)} offline file(s); Python: {r.python or envsetup.python_for('rl')}")
        self._set_busy(0)
        self.refresh_runs()

    def start(self):
        path = self.edit_task.text()
        if not path:
            return
        device, pretrain, utd = self.combo_device.currentText(), self.spin_pretrain.value(), self.spin_utd.value()
        terminal = user_settings.get("train_use_terminal")

        def done(result, error):
            if error is not None:  # TaskConfigError: a missing file / bad key; anything else is unexpected
                CustomMessageBox.error(str(error), title="Cannot start the learner")
                return
            _task, run_dir = result
            logger.info(f"Started learner run {run_dir}")
            if runs.read_run(run_dir).meta.get("terminal") is None:
                CustomMessageBox.info(f"The learner runs in the background.\nLog: {run_dir / 'train.log'}",
                                      title="Learner started")
            self.refresh_runs(select=run_dir.name)

        self._run_in_background(lambda: start_learner(path, device, pretrain, utd, terminal), done)

    def refresh_runs(self, select=None):
        found = runs.list_runs(self.task.residual.folder) if self.task is not None else []
        selected = select or self._selected_name()
        self.table.setRowCount(len(found))
        for row, r in enumerate(found):
            started = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r.meta.get("started", 0)))
            for col, text in enumerate((r.path.name, r.status, started, r.meta.get("command", ""))):
                self.table.setItem(row, col, QTableWidgetItem(text))
            if r.path.name == selected:
                self.table.selectRow(row)
        self._runs = found

    def _selected_name(self):
        row = self.table.currentRow()
        item = self.table.item(row, 0) if row >= 0 else None
        return item.text() if item else None

    def _selected_run(self):
        row = self.table.currentRow()
        if 0 <= row < len(self._runs):
            return self._runs[row]
        CustomMessageBox.info("Select a run in the table first.", title="Learner runs")
        return None

    def stop_run(self):
        run = self._selected_run()
        if run is None or run.status not in (runs.RUNNING, runs.STARTING):
            return
        if not user_settings.get("confirm_destructive") or CustomMessageBox.question(
            f"Stop {run.path.name}?", title="Stop the learner"
        ):
            def done(stopped, _error):
                if not stopped:
                    CustomMessageBox.error("The learner did not stop; close its terminal window.", title="Stop the learner")
                self.refresh_runs()

            self._run_in_background(lambda: runs.stop(run.path), done)

    def follow_log(self):
        run = self._selected_run()
        if run is not None and not launcher.reopen_terminal(run.path):
            CustomMessageBox.info(f"No terminal available. The log is at:\n{run.log}", title="Log")

    def open_run_folder(self):
        run = self._selected_run()
        if run is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.path)))

    # ------------------------------------------------------------------ environment

    def _refresh_env(self):
        env_dir = envsetup.default_env_dir("rl")
        state = envsetup.status(env_dir)
        if self._building and state in ("ready", "failed"):
            self._building = False
            if state == "failed":
                CustomMessageBox.error(f"The rl setup failed. Last lines of {env_dir}.setup.log:\n\n{envsetup.log_tail(env_dir)}",
                                       title="Set up rl environment")
        text = {"ready": "ready", "missing": "not built", "running": "being built (see its terminal or log)",
                "failed": "the last build failed"}.get(state, state)
        self.label_env.setText(f"{env_dir}: {text}. RL runs with {envsetup.python_for('rl')}")
        self.btn_env.setText("Update rl environment" if state == "ready" else "Set up rl environment")
        self.btn_env.setEnabled(state != "running")

    def setup_environment(self):
        env_dir = envsetup.default_env_dir("rl")
        if not CustomMessageBox.question(
            f"Build (or update) the rl environment in\n{env_dir}\n\nIt downloads a few GB (torch with CUDA) and takes a "
            "few minutes. Your other Python environments are not changed.",
            title="Set up rl environment",
        ):
            return

        def done(_value, error):
            if error is not None:
                self._building = False
                CustomMessageBox.error(f"Could not start the setup: {error}", title="Set up rl environment")
            self._refresh_env()

        self._building = True
        self._run_in_background(lambda: envsetup.start("rl", env_dir, terminal=user_settings.get("train_use_terminal")), done)

    def _tick(self):
        self.refresh_runs()
        self._refresh_env()
