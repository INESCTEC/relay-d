![logo](./img/relayd_logo.png)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![CI](https://github.com/INESCTEC/relay-d/actions/workflows/ci.yml/badge.svg)](https://github.com/INESCTEC/relay-d/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/INESCTEC/relay-d)](https://github.com/INESCTEC/relay-d/releases)
[![Website](https://img.shields.io/badge/website-demo%20video-orange)](https://oss.inesctec.pt/relay-d/)

# Relay-D

**Description:** Relay-D is a standalone application for recording synchronized data from multi-modal sensor robotic systems built on ROS 2, and for running the trained policies back on the robot. It streamlines the entire Learning-from-Demonstration (LfD) training loop by facilitating three core tasks: recording robot sensor data, converting it into imitation-learning training datasets, and deploying the trained policy back onto the robot.

- **What it does** — records robot sensor topics and TF to HDF5 per a YAML config, converts recordings into [Robomimic](https://robomimic.github.io/) or [LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/main/en/lerobot-dataset-v3) training datasets, and runs a trained LfD policy live on the robot (subscribing to sensor data, running a forward pass, and dispatching the resulting action).
- **Who it is for** — robotics researchers and engineers building imitation-learning pipelines on ROS 2 (Jazzy) robots.
- **The problem it solves** — LfD projects usually stitch together bespoke, one-off scripts for recording, format conversion, and inference. Relay-D replaces that with a single, consistent tool covering the whole loop, so datasets recorded for training are guaranteed to be compatible with the config format consumed at inference time.

---

## 1. Project status

**Stable — 1.0.0.** Recording, review and labelling, conversion (robomimic / LeRobot), training and live inference work end to end and are covered by CI (with and without ROS 2). Config formats follow [Semantic Versioning](https://semver.org/): breaking changes only in a new major version, listed in the [CHANGELOG](CHANGELOG.md). Residual RL and running policies on real hardware have so far been validated in simulation only (see [Known issues](#7-known-issues)).

---

## 2. Technology stack

- **Language:** Python ≥ 3.12
- **Frameworks and libraries:** ROS 2 Jazzy (`rclpy`, `tf2_ros`), PyQt5 (`RelayDApp` GUI), PyTorch (installed with robomimic / LeRobot), [Robomimic](https://robomimic.github.io/) (optional, imitation-learning backend), OpenCV, h5py
- **Other tools:** pip/setuptools packaging, GitHub Actions (CI)

Relay-D is a plain pip package (not a colcon/ament package) intended to run standalone inside a Python environment where ROS 2 Jazzy has already been sourced — it is not a ROS 2 node package in its own right, but it depends on a sourced ROS 2 environment at runtime.

It is composed of three subsystems that interoperate directly:

- **`relay_d.acquisition`** — the `RelayDApp` GUI: records robot sensor data (topics + TF) to HDF5 per a YAML config, and converts recordings to Robomimic or LeRobot format. Also exposes a headless `AppAPI` for programmatic recording that runs the same code as the GUI (same config checks, same start/stop, same conversion and files).
- **`relay_d.dispatch`** — the `lfd-inference-node` CLI: runs a trained LfD policy live on the robot. Also exposes a programmatic `InferenceSession` API.
- **`relay_d.training`** — the `relay-d-train` CLI and the Train tab: starts and follows robomimic and LeRobot training runs.
- **`relay_d.rl`** — the `relay-d-rl` CLI: success rates and policy analysis from labelled recordings, and residual RL
  (task config, episode loop, SAC actor and learner) on top of a trained policy.
- **`relay_d.utils`** — utilities shared by all of them: user settings, colored logger, config loader, QoS, TF-topic and ROS media helpers.

See [Architecture diagrams](#6-architecture-diagrams) for how these pieces fit together.

---

## 3. Dependencies

### Python (pip-installable, declared in `pyproject.toml`)

| Package | Used for |
|---|---|
| `numpy` | array/data handling (NumPy 1.x and 2.x both supported) |
| `pyyaml` | YAML config parsing |
| `h5py` | HDF5 recording/dataset I/O |
| `opencv-python-headless` | image processing (no GUI/X11 dependency — PyQt5 supplies the GUI) |
| `pyqt5` | `RelayDApp` GUI toolkit |
| `pyqtgraph` | live plotting widgets in the GUI's review page |

**Optional extra** — `pip install ".[robomimic]"`:

| Package | Used for |
|---|---|
| `robomimic` (`>=0.4`) | imitation-learning policy backend. **Must** be installed from an [ARISE-Initiative](https://github.com/ARISE-Initiative/robomimic) source checkout, not plain PyPI (see [Installation](#4-installation)) |

**For `lfd-inference-node` / `InferenceSession`** there is no extra: policies run with the package that trained them, installed
in the Python that runs the node: `robomimic` (above) for `.pth` checkpoints, or `lerobot` (`pip install 'lerobot[training]'`,
plus `'lerobot[diffusion]'` for Diffusion and `'lerobot[smolvla]'` for SmolVLA) for LeRobot checkpoints. See "Running inference on the robot".

**Optional extra** — `pip install ".[lerobot]"` (only needed to convert recordings to the [LeRobotDataset](https://huggingface.co/docs/lerobot/main/en/lerobot-dataset-v3) format):

| Package | Used for |
|---|---|
| `pyarrow` | writing the LeRobot parquet data and metadata files |
| `av` (PyAV) | encoding camera streams to mp4. Only needed when the recording contains camera images |

**Dev-only** — `pip install --group dev .` / `[dependency-groups] dev`:

| Package | Used for |
|---|---|
| `pytest` | ROS-free test suite (`pytest` from the repo root) |

### System / ROS 2 (not pip-installable)

These must come from a sourced ROS 2 Jazzy environment (see [Installation](#4-installation)) rather than `pip`:

| Package | Used for |
|---|---|
| `rclpy` | ROS 2 Python client library — nodes, topics, actions |
| `tf2_ros`, `tf2_msgs` | transform lookups |
| `geometry_msgs`, `std_msgs`, `sensor_msgs`, `sensor_msgs_py`, `trajectory_msgs`, `builtin_interfaces` | ROS 2 message types |
| `rosidl_runtime_py` | introspecting ROS 2 message/service definitions |
| `xacro` | resolving robot description macros (used by `scripts/extract_joint_limits.py`, which prints URDF joint limits for the `limits:` clamp of an `action_config.yaml` entry, in real units) |

### Other system libraries

- **Qt5** shared libraries (via `PyQt5`) — required at runtime for the `RelayDApp` GUI.
- **libhdf5** (via `h5py`) — usually pulled in automatically by the `h5py` wheel; only relevant if building `h5py` from source.

Keep dependencies up to date to avoid security vulnerabilities and compatibility issues (see `pyproject.toml` and `CHANGELOG.md` for the currently pinned versions).

---

## 4. Installation

**Quick install** (Ubuntu 24.04 with [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) already installed):

```bash
git clone git@github.com:INESCTEC/relay-d.git && cd relay-d
./scripts/install.sh            # --no-lerobot / --no-robomimic to skip a training environment
```

It installs `relay_d` into the system Python (the ROS one), so any script can `import relay_d` without a venv: dependencies
from apt where apt has them (built against ROS's NumPy 1.26), the rest with `pip install --user --break-system-packages`,
and `relay_d` itself with `--no-deps -e` so pip never pulls NumPy 2 over ROS. torch / LeRobot / robomimic go into their own
environments in `~/.relayd/envs` (the same ones the Train tab's **Set up ... environment** button builds), used automatically
for training and `lfd-inference-node`. Safe to run again. The manual steps:

```bash
# 1. Source ROS 2
source /opt/ros/jazzy/setup.bash
sudo apt install python3-pip python3-numpy python3-yaml python3-opencv python3-pyqt5 \
    ros-jazzy-tf2-ros ros-jazzy-geometry-msgs ros-jazzy-std-msgs \
    ros-jazzy-sensor-msgs ros-jazzy-image-transport ros-jazzy-xacro \
    ros-jazzy-rviz2 ros-jazzy-robot-state-publisher ros-jazzy-sensor-msgs-py

# 2. Clone
cd ~/ros2_ws/src
git clone git@github.com:INESCTEC/relay-d.git
cd relay-d

# 3. Install (system Python: what apt lacks, then relay_d without letting pip replace the apt packages)
pip install --user --break-system-packages h5py "pyarrow<21" av "pyqtgraph>=0.13.7"
pip install --user --break-system-packages --no-deps -e .
# Or, in a venv only you use: pip install -e ".[lerobot]"

# Optional: robomimic, to run robomimic policies (`lfd-inference-node --backend robomimic`).
# IMPORTANT: PyPI's `robomimic` package only goes up to 0.3.0 and is NOT
# compatible with checkpoints trained from a newer ARISE-Initiative source
# checkout (this dispatcher targets >=0.4, e.g. 0.5.0). Install your
# robomimic source checkout in editable mode FIRST, then install this
# extra — do NOT rely on `pip install robomimic` alone.
# Version from source and pip may differ when training models
pip install -e /path/to/your/robomimic/checkout   # e.g. your ARISE-Initiative source clone
pip install -e ".[robomimic]"

# Verify afterward that the correct version/source is active:
python -c "import robomimic; print(robomimic.__version__, robomimic.__file__)"
# Expect your checkout's version and a path under your local checkout,
# NOT a site-packages/robomimic path installed from PyPI.
```

This is a plain pip package (not a colcon/ament package) — no `colcon build` step is required. It just needs to run inside a Python environment where ROS 2 has already been sourced.

---

## 5. Usage

### The pipeline

```
 config ──► record ──► review & label ──► convert ──► train ──► run on the robot ──► measure ──► improve
 (5.1)      (5.2)      (5.3)              (5.4)       (5.5)     (5.6)                (5.7)       (5.7, 5.8: RL)
              ▲                                                                                     │
              └────────────────────── more demos, corrections, labelled attempts ◄──────────────────┘
```

Every step has a GUI page (`RelayDApp`), a command and a Python API. They run the same code and write the same files.
**Step-by-step tutorials, with a screenshot of every page and its terminal equivalent: [docs/tutorials](docs/tutorials/README.md).**

| Step | GUI page | Command | Python | Tutorial |
|---|---|---|---|---|
| 5.1 Config | Import / Build from ROS | (a YAML file) | — | [2](docs/tutorials/02_config.md) |
| 5.2 Record | Start Recording | — | `AppAPI.start_recording / stop_recording` | [3](docs/tutorials/03_record.md) |
| 5.3 Review & label | Review | `relay-d-label` | `AppAPI.set_outcome`, `relay_d.acquisition.outcomes` | [4](docs/tutorials/04_review_and_label.md) |
| 5.4 Convert | Data Post Process | `relay-d-convert` | `AppAPI.convert_recording_to_dataset` | [5](docs/tutorials/05_convert.md) |
| 5.5 Train | Train | `relay-d-train` | `relay_d.training.launcher` | [6](docs/tutorials/06_train.md) |
| 5.6 Run | Run | `lfd-inference-node` | `InferenceSession` | [7](docs/tutorials/07_run.md) |
| 5.7 Measure / analyse | RL page: Report (`report`) | `relay-d-rl report / prepare` | `relay_d.rl.report / prepare` | [8](docs/tutorials/08_measure.md) |
| 5.8 Residual RL | RL page: learner start / stop, rl environment | `relay-d-rl env / learn` | `relay_d.rl` (+ a robot session) | [9](docs/tutorials/09_residual_rl.md) |

Everything lands in the recordings folder (Settings), named by what it holds:

```
<recordings folder>/
  2026-11-02_15-00-00_Recording/     the demos of one recording session (*.h5)
  2026-11-02_15-10-00_Robomimic/     dataset_<time>_Robomimic.h5, its configs, action_dispatcher/, training_runs/
  2026-11-02_15-12-00_Lerobot/       dataset_<time>_Lerobot/ (LeRobot folder), configs, action_dispatcher/, training_runs/
```

| | |
|---|---|
| ![Configuration page](./img/screenshots/config.png) Configuration | ![Review page](./img/screenshots/review.png) Review |
| ![Data Post Process page](./img/screenshots/postprocess.png) Data Post Process | ![Train page](./img/screenshots/train.png) Train |
| ![Run page](./img/screenshots/run.png) Run | ![RL page](./img/screenshots/rl.png) RL |
| ![Record page](./img/screenshots/record.png) Record | ![Settings page](./img/screenshots/settings.png) Settings |

*Screenshots of the real `RelayDApp`, run offscreen on synthetic topics by `scripts/docs_screenshots.py` (run it again when the GUI changes).*

### 5.1 Write the acquisition config

Step by step, with screenshots: [docs/tutorials/02_config.md](docs/tutorials/02_config.md).

One YAML says what is recorded (topics, TF), which **observations** a policy sees (streams built from message
fields) and which streams form the **action**.

The easiest way to write it: **Config → Build from ROS**, with the robot's drivers running.
1. **Sources:** pick live topics and TF frame pairs.
2. **Inputs:** set the modality and the `joint_names` (**Read joint names from the topic**).
3. **Observations:** tick message fields (`joint_1.position[:]`, `tf_eef.translation.x`; arithmetic and
   `sin()` / `cos()` allowed). Cameras are added as image observations. Values stay in real units: the training
   libraries normalise.
4. **Actions:** the streams that form the action, in order, absolute or delta.
5. **Recording:** name, frequency, buffer, sync.
6. **Review:** errors block saving. **Save and use now** loads it. **Edit loaded config** brings a file back.

Things to know:
- **An action is the next measured value:** `action[t] = stream[t+1]`. The policy learns what the robot did, not
  what it was commanded.
- **`recording_frequency` is the policy's rate too:** a demo more than 10 % off it fails the after-recording check.

### 5.2 Record

Step by step, with screenshots: [docs/tutorials/03_record.md](docs/tutorials/03_record.md).

`RelayDApp` → **Start Recording**: Start / Stop per demo, with live views of every input.
- **Before recording:** a config whose topics or TF are not live is refused before anything is recorded.
- **After each demo:** a check runs (rate, gaps, sample counts).
- **Headless:** `AppAPI(config, output_dir)` with `start_recording()` / `stop_recording()` / `delete_demo(path)`
  runs the same code (a robot's own teleop script, for example).

### 5.3 Review and label (success / failure)

Step by step, with screenshots: [docs/tutorials/04_review_and_label.md](docs/tutorials/04_review_and_label.md).

- **Review page:**
  - plays back every recorded stream and camera;
  - shows the check of each demo;
  - **✔ Success / ✖ Failure / Clear** label the selected demo, and a filter shows one outcome;
  - **Delete / Reject** removes a bad demo.
- **Record page:** with the setting *Ask success / failure after each demo* (off by default), Stop asks right away.
- **Command line:**

  ```bash
  relay-d-label set rec.h5 --outcome success
  relay-d-label set rec.h5::demo_1 --outcome failure --reason timeout --note "RAM stuck"
  relay-d-label list recordings/                       # every demo, its label, the counts
  relay-d-label export recordings/ --format csv --output labels.csv
  ```

**The label is stored inside the recording** (attributes of `data/<demo>/metadata`), so it travels with the file.
A failure says how it ended:
- `failure`: it really failed (terminal).
- `timeout`, `operator_stop`, `safety_stop`: it was **stopped before the end**. This is not terminal: RL must not
  learn that those states are hopeless.

A label set automatically (`classifier`, `physical_check`) never replaces one set by a person, or one recorded by
an RL episode (`episode`), unless forced.

### 5.4 Convert to a training dataset

Step by step, with screenshots: [docs/tutorials/05_convert.md](docs/tutorials/05_convert.md).

```bash
relay-d-convert --config acquisition_config.yaml --format robomimic --input recordings/ --output out/dataset.h5
relay-d-convert --config acquisition_config.yaml --format lerobot  --input recordings/ --output my_lerobot_dataset
relay-d-convert --config acquisition_config.yaml --format robomimic --input recordings/ --check   # dry run
```

- **Inputs and outputs:**
  - `--input` takes files and folders (searched recursively).
  - No ROS or display is needed.
  - Next to the dataset: the configs used and **`action_dispatcher/`** (`obs_config.yaml`, an
    `action_config.yaml` template, `inference_script.py`), which inference needs.
- **Format options:** the train / validation split, the LeRobot task, robot type and state streams, and the image
  size come from `postprocess_config.yaml` (`--options`, or one next to the config; template in
  `relay_d/acquisition/qt_app/ui/config/templates/`). Every key, for reference:

  ```yaml
  # postprocess_config.yaml: next to acquisition_config.yaml, or --options. Every key is optional.
  # It only changes the conversion, never the recording: change it and convert again, no new demos.
  postprocess:
    robomimic:
      splits:
        train_frac: 0.8        # mask/train
        val_frac: 0.2          # mask/valid (any rest also trains)
    lerobot:                   # no split: every episode trains (lerobot-train has no validation loss; evaluate on the robot, 5.7)
      task: "pick the part and place it in the box"      # default: dataset_name
      robot_type: ur5                                    # written to meta/info.json
      state_streams: [robot_joint_pos, eef_translation]  # observation.state, in this order (default: all numeric streams)
    images:
      size: [320, 180]         # width, height (even), every camera; also written to obs_config.yaml (resize:)
  ```

  LeRobot video quality (CRF, preset, keyframe interval) is in **Settings → Post-process**, for every conversion.
- **Smaller images: `--image-size 320x180`** (or `images: {size: [320, 180]}` in `postprocess_config.yaml`):
  - every camera (colour and depth) is resized when converting; policies use ~84–256 px, so 720p / 1080p only costs
    disk and GPU memory;
  - the size is written into `action_dispatcher/obs_config.yaml` (`resize:`), and inference resizes the live images
    with the same function: training and the robot see the same pixels;
  - keep the recordings: converting again at another size needs no new demos.
- **`--check`** (and the Post-process page, always) shows, before anything is written:
  - each demo: samples, rate, the config it was recorded with, its label, and whether it converts or why not;
  - the output layout.
- **Outcome labels:**
  - `--outcomes success` (Post-process: *Successes only*) converts only those, which is **filtered behaviour
    cloning**;
  - `--unlabelled-as success|failure|exclude`: the default, `success`, gives exactly the output of earlier
    releases;
  - the last step's reward is 1 for a success; `done` is 0 for a stop before the end;
  - LeRobot datasets also get `next.reward` / `next.done` columns, only when labels exist.

### 5.5 Train

Step by step, with screenshots: [docs/tutorials/06_train.md](docs/tutorials/06_train.md).

```bash
relay-d-train --folder <Post-process output folder> --epochs 200                       # robomimic (bc_rnn_gmm)
relay-d-train --folder <folder> --format lerobot --policy act --steps 50000            # LeRobot ACT
relay-d-train --folder <folder> --augment          # random crop + colour on the camera images while training
relay-d-train --folder <folder> --list             # runs of this folder; --stop <run>; --dry-run prints the command
```

The **Train** tab does the same and follows the runs (status, stop, log). Runs live in `training_runs/<run>/` next
to the dataset (`run.json`, `train.log`, the checkpoints) and keep going if Relay-D closes.

- **Environments:**
  - training runs in its own environment per library: **Set up … environment** on the Train tab builds
    `~/.relayd/envs/robomimic` or `~/.relayd/envs/lerobot` (several GB);
  - otherwise the "Python for robomimic / LeRobot" setting, else the running Python;
  - "Check environment" tests it;
  - inference uses the same environments.
- **Policies:**
  - robomimic: `bc_rnn_gmm`, `bc_transformer_gmm`, `diffusion_policy`;
  - LeRobot: `act`, `diffusion`, and `smolvla`. SmolVLA is a vision-language model fine-tuned from
    `lerobot/smolvla_base`: fewer demos, a CUDA GPU of 8 GB, about 1 GB downloaded once.
  - Every LeRobot policy needs a camera.
- **Augment:** helps a policy cope with light and framing changes with fewer demos. The dataset is not changed.
- **GPU memory:** robomimic's default batch (100 × sequence 10) can exceed 8 GB with two cameras; lower
  `--batch-size`.

### 5.6 Run the policy on the robot

Step by step, with screenshots: [docs/tutorials/07_run.md](docs/tutorials/07_run.md).

```bash
lfd-inference-node --checkpoint model.pth \
    --obs-config <dataset>/action_dispatcher/obs_config.yaml --action-config action_config.yaml --dry-run
lfd-inference-node --checkpoint <run>/output/checkpoints/last/pretrained_model ...     # LeRobot
```

The node reads the sensors (`obs_config.yaml`), runs the policy in its own worker process (the library's
environment), and sends the action as `action_config.yaml` maps it: to topics, action servers, or a
`ros2_control` `JointTrajectory`.

**First run of a new checkpoint or `action_config`:** use `--dry-run`. It runs the whole loop on the live sensors
and only logs the commands.

**`action_config.yaml`:**
- `limits`: clamp each command (real units; `scripts/extract_joint_limits.py` prints a URDF's joint limits).
- `max_step`: keep each command within that distance of the robot's **measured** position.
- `stop:`: values sent when inference stops (stale inputs, model error, Ctrl+C).
- `trajectory: true`: send a `JointTrajectory`. ACT sends its whole chunk.

At startup the node checks the action indices against the model.

**Rate:** the node runs at the rate the policy was trained at. Another rate makes the robot move faster or slower
than the demos.

**LeRobot state order:** the node feeds the vector observations as `observation.state` in the training dataset's
order, read through the checkpoint.
- If the dataset folder was moved, it is found next to the checkpoint's run.
- Failing that, the order falls back to `obs_config.yaml` with a warning: check it, or pass `--state-keys`.

**Run tab:** choose the checkpoint and the dataset's `action_dispatcher/` folder, keep **Dry run** for a first
look, **Start**. **STOP** sends the `stop:` values and cancels goals.

**From Python:** `InferenceSession` runs the same loop step by step (`get_observation`, `predict`, `dispatch`,
which returns the command as it was sent after the limits).

### 5.7 Measure and improve

Step by step, with screenshots: [docs/tutorials/08_measure.md](docs/tutorials/08_measure.md).

Record attempts while the policy runs (with the robot's own session, or `AppAPI`) and label them (5.3). Then:

```bash
relay-d-rl report attempts/ demos/                 # success rate per checkpoint (and per RL actor version), how attempts ended, peak force, odd demos
relay-d-rl prepare --dataset ds.h5 --checkpoint model.pth    # the policy replayed over a converted dataset (robomimic .h5 or LeRobot folder)
relay-d-rl report demos/ --prepared ds.prepare.h5  # + where the policy disagrees with the demos (per tenth of an episode)
```

- **`report`:**
  - groups attempts by the checkpoint stored with their label;
  - flags demos with long pauses in the middle, or that took over 2× the median success.
- **`prepare`:**
  - stores what the policy would have done at every recorded step;
  - the phases where it disagrees with you are where it will fail;
  - it is also the demos' input to RL (5.8).
- **To improve:**
  - add demos where `report` shows failures;
  - add corrections recorded while taking over a running policy (DAgger: a robot session);
  - retrain on the successes only (`--outcomes success`).

### 5.8 Residual RL

Step by step, with screenshots: [docs/tutorials/09_residual_rl.md](docs/tutorials/09_residual_rl.md).

A small **residual actor** adds a correction δ to the imitation policy's action, and SAC learns it from real
episodes and from the demos.
- **Bounded:** `|δ| ≤ max_delta` per action column. Default `auto`: `max_delta_fraction` (0.02) × each column's
  range in the demos, so every action column gets a limit in its own units.
- **Starts at exactly 0:** before learning, the robot runs the imitation policy unchanged.

What Relay-D provides (`relay_d.rl`):

| Piece | Role |
|---|---|
| `task.yaml` (`config.py`) | one file per task: base policy, start pose, time limit, safety, and the `residual:` section (`max_delta`, folder, demo `prepare` files, `eval_every`). Checked before the arm moves |
| `relay-d-rl task --dataset ds --checkpoint ckpt` | writes the `task.yaml` from what `relay-d-convert` left next to the dataset and from the demos: start pose (robot joint order), time limit, `episode.end`, `residual` (runs `prepare` if needed). Review it before the arm moves |
| `episode.py` | the episode loop without robot code: start pose → policy ⇄ takeover → end. Each end gives a label (success, failure, timeout, safety stop) |
| `relay-d-rl env` | builds `~/.relayd/envs/rl` (torch); or set `python_rl` |
| `residual_node.py` | the inference process: sends `a_base + δ`, logs every step, and has `/rl/start_episode` / `/rl/end_episode` |
| `relay-d-rl learn --task task.yaml` | the learner. It pre-trains on the demos (actor 1), then learns from each new episode (half demos, half episodes per batch) and saves a version each time. It runs as a stoppable run (`relay-d-train --folder <folder> --list`), at low CPU priority so the robot's inference keeps its rate, and resumes after a crash |
| `task.yaml` `episode.end` | when an episode looks finished: a one-value stream of the acquisition config (e.g. the gripper) went above `rises_above`, then stayed below `falls_below` for `for_s` s. The robot session stops the arm and asks for the label (`EndDetector`, `AppAPI.stream_value`) |
| `relay-d-rl success-train <attempts> --camera <key>` | optional success classifier (frozen ResNet18 + logistic regression on the last frame of labelled attempts). Set `reward.success_model` in `task.yaml` and the robot session can propose (or, above `reward.auto_label`, set) the label |
| `buffer.py` | pairs each actor step with the episode's recording: the actor learns from what the arm **did** (takeovers included), not from what it asked |

**The robot side** is a session that drives `episode.py` with keys, the start pose and the safety stops. For a UR5
it is `rl_session.py` in its ROS 2 bringup package (`data_collection_bringup`); a new robot needs its own.

Every `eval_every`-th episode runs the actor without exploration: that is the number to watch.

**Today:**
- the reward comes from the labels (a person's keys);
- the actor sees the vector observations and `a_base`, not the cameras.

### Settings

The **Settings** tab (General, Recording, Review, Post-process, Training, Inference) edits
`~/.relayd_settings.json`.
- **The command-line tools read it too:** a setting is the default of `relay-d-train`, `relay-d-convert`,
  `lfd-inference-node` and `AppAPI`.
- **What wins:** a command-line flag beats the setting, which beats the built-in default.
- **What it cannot change:** what changes the recorded data (`recording_frequency`, sync) comes only from the
  acquisition YAML.
- **When it applies:** settings marked "(restart)" apply at the next start.
- **The full list:** `SETTINGS` in `relay_d/utils/user_settings.py`. `RELAYD_SETTINGS_FILE` points to another file;
  `RELAYD_LOG_LEVEL` overrides the log level.

### Package layout

```
relay_d/
├── acquisition/   # RelayDApp GUI, AppAPI, conversion (relay-d-convert), outcome labels (relay-d-label)
├── dispatch/      # inference (lfd-inference-node, InferenceSession), policy workers, action dispatch
├── training/      # training runs and environments (relay-d-train, Train tab)
├── rl/            # analysis and residual RL (relay-d-rl): report, prepare, task.yaml, episodes, SAC, learner
└── utils/         # settings, logger, config loader, TF / ROS helpers
scripts/           # install.sh, extract_joint_limits.py, reprocess_recorded_data.py
```

---

## 6. Architecture diagrams

The full pipeline — from YAML config, through recording and conversion, to training and live inference — plus the relationship between the `relay_d.acquisition` and `relay_d.dispatch` subsystems, is diagrammed in:

- [`docs/diagrams/architecture.md`](docs/diagrams/architecture.md) — pipeline flowchart (Mermaid)

---

## 7. Known issues

- **No robot in CI.** CI runs the whole suite twice: on a plain runner and inside `ros:jazzy` (rclpy, the recorder, the dispatcher, `AppAPI`), but against no live robot or simulator. The end-to-end pipeline on a simulated robot (`scripts/sim_e2e_test.py`) is run by hand. See [CONTRIBUTING.md](CONTRIBUTING.md).
- **Residual RL has only been tested in simulation (URSim).** Its reward comes from a person's labels, and the actor does not see the cameras yet. On a real robot keep `max_delta` small and the robot's own safety limits on.
- **Checkpoints run code when loaded.** Robomimic `.pth` checkpoints are Python pickles, so loading one executes whatever is inside. Only load checkpoints you trained or trust. LeRobot checkpoints (safetensors) do not have this problem.
- **`robomimic` version mismatch on PyPI.** The published `robomimic` package on PyPI only goes up to `0.3.0`, which is **not** compatible with checkpoints trained against a newer [ARISE-Initiative](https://github.com/ARISE-Initiative/robomimic) source checkout (this project targets `>=0.4`). You must install your own `robomimic` source checkout in editable mode before installing the `[robomimic]` extra — see [Installation](#4-installation).

---

## 8. License

Relay-D is licensed under the **GNU General Public License v3.0 or later** — see [LICENSE](LICENSE) for the full text and [NOTICE](NOTICE) for the copyright notice, authors and the libraries it uses.

Copyright © 2026 INESC TEC.

---

## 9. Documentation and resources

- [Website and demo video](https://oss.inesctec.pt/relay-d/)
- [Tutorials](docs/tutorials/README.md) — every page of the app, with its terminal equivalent
- [CHANGELOG.md](CHANGELOG.md) — release history and notable changes
- [CITATION.cff](CITATION.cff) — citation metadata; use this if you use Relay-D in academic work
- `relay_d/dispatch/config_templates/*.yaml` and `relay_d/acquisition/qt_app/ui/config/templates/config_template.yaml` — reference config templates for the dispatch and acquisition subsystems
- [Architecture diagrams](docs/diagrams/architecture.md) — pipeline and subsystem overview

---

## 10. Community standards and contribution

This repository follows INESC TEC's organisation-wide governance documents. Please review these before contributing:

- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Security Issue Reporting Template](docs/reporting_template.md)
- [Security Policy](SECURITY.md)

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up a development environment, coding conventions, and the pull-request process. By participating, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

To report a security vulnerability, see [SECURITY.md](SECURITY.md) instead of opening a public issue.

---

## 11. Credits and acknowledgements

- Pedro A. Dias – Developer, INESC TEC
- Artur Cordeiro – Developer, INESC TEC

---

## 12. Contacts

For support or inquiries, contact:

- Pedro Dias – pedro.a.dias@inesctec.pt <!-- TODO: confirm actual address -->
- Artur Cordeiro – artur.j.cordeiro@inesctec.pt <!-- TODO: confirm actual address -->
