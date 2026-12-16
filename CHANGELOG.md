# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] — 2026-12-15

### Upgrade notes (read first)
- **robomimic policies no longer normalize observations (`train.hdf5_normalize_obs: false`, robomimic's own default).** With it on,
  robomimic normalizes per element: each camera pixel was divided by its own standard deviation (floor 0.001), so a pixel that barely
  changes across demos (a still background) turned a 0.02 change in noise, brightness or compression into ~20 standard deviations.
  That made camera policies (Diffusion Policy, BC-RNN-GMM, BC-Transformer-GMM) fragile to image changes, unlike LeRobot's per-channel
  normalization. **Retrain to compare robustness**; checkpoints trained before still run as they are (their stats are in the checkpoint).
- **Re-convert your datasets and retrain.** An absolute action is now the target of the next step (`action[t] = value[t+1]`), see *Changed*. Datasets converted before this release taught the policy to hold still.
- **LeRobot environment:** press **Set up lerobot environment** (Train tab) again: it adds `lerobot[smolvla]`. The `.[lerobot]` extra now needs `pyarrow<21` (pyarrow 21+ needs NumPy 2, ROS Jazzy has 1.26).
- **`relay_d.dispatch.DispatcherHelpers` is gone:** use `save_dispatch_templates(output_dir)`.
- **`lfd-inference-node --hz`** defaults to the rate the LeRobot policy was trained at (its dataset fps), no longer the `infer_hz` setting (10 Hz). robomimic checkpoints still use the setting: pass `--hz <recording_frequency>`.
- **Action configs copied from the template:** the `robotiq_gripper` entry must map `position: 0`, not `7` (see *Fixed*).
- **Relay-D no longer normalizes** (robomimic and LeRobot already normalize and un-normalize with the dataset's stats). Remove
  `normalize` / `normalized_range` / `limits` from acquisition streams and `obs_config.yaml`, and `denormalize` / `normalized_range` /
  `apply_limits` from `action_config.yaml`; configs that still have them are refused. `limits` on an action entry now only **clamps**
  the real value: an old action config with `limits` and no `denormalize` key (it defaulted to true) used to rescale [-1, 1] and now
  clamps, so it is only right for a policy retrained on this release.
- **Removed config keys now stop with "'<key>' was removed: ...; <what to do>"** instead of being ignored. Acquisition config:
  `output_map` and `fill_default` (also refused at Start: they changed the recorded data), `transfer_rate`, `output.prefix_path`,
  `config.data`, `metadata.*`, and the old post-process keys (`training_model`, `*_frac`, `lerobot`). `postprocess_config.yaml`:
  `robomimic.metadata`, `robomimic.training_model`, `splits.test_frac`. `action_config.yaml`: `command:` entries, `dedupe`, and the
  `scale` / `clip` / `vacuum` / `magnetic` transforms. `obs_config.yaml`: `static` inputs. `recording_frequency` is required in the
  acquisition YAML, and the `rec_default_frequency` / `rec_default_sync_*` settings are gone (the YAML is the only source).
- **Acquisition template:** the streams that read inputs which are only commented examples (`tf_object`, `ee_pose`, ...) are
  commented out too; before, a "Generate Defaults" config failed its own check and inference refused its obs_config.
- **Action template:** only `move_arm_joint` and `robotiq_gripper` are live (`move_eef` became a commented example); before, a copied
  template commanded the arm twice per tick, as a pose and as joint deltas.
- **New folder names:** recording sessions end in `_Recording`, Post-process outputs in `_Robomimic` / `_Lerobot`. Existing folders keep their names.
- **Joint order at inference now follows the message, as recorded.** With `joint_names` listed in a different order than the
  robot publishes, the live policy used to get the joints in the config's order while the dataset holds them in message order.
  Policies trained on such data now get the right order; nothing to re-convert.
- **Re-convert datasets that use `delta_actions` on an `rpy` stream:** the deltas used to jump by about 2π when an angle crossed ±π.
- **Start refuses to record** while an input cannot be subscribed (it was left out of the demo silently).

### Added
- **Website** (`site/`, published to GitHub Pages by `.github/workflows/pages.yml`): what Relay-D does, a demo video of the
  whole loop on a simulated robot, and each step with its terminal equivalent. `scripts/demo_video.py` records the video again.
- **Release workflow** (`.github/workflows/release.yml`): a `v<version>` tag builds the sdist and wheel and publishes a GitHub
  Release with this file's section as its notes (it refuses a tag that does not match `pyproject.toml`).
- The copyright notice moved from `LICENSE` to `NOTICE`, so `LICENSE` is the plain GPL-3.0 text (GitHub now recognises it).
- **Outcome labels (success / failure) on recorded demos**, stored inside each `.h5` (attributes of
  `data/<demo>/metadata`):
  - **Where to set them:** Review page buttons and filter, an optional question after Stop (setting *Ask success /
    failure after each demo*, off by default), the new `relay-d-label` CLI (set / list / export JSON or CSV), and
    `AppAPI.set_outcome`.
  - **How conversions use them:** `--outcomes` / *Convert: ...* converts only the chosen outcomes (e.g. successes, for
    filtered BC). `--unlabelled-as` says what an unlabelled demo counts as. robomimic rewards / dones of the last step
    follow the label (a stop before the end is not terminal), and converted demos keep `source_file`, `source_demo`,
    `outcome` and `end_reason`. LeRobot datasets with labels get `next.reward` / `next.done` columns; a local test
    checks that the LeRobot library loads them and that ACT trains on such a dataset.
  - **Unlabelled recordings convert exactly as before**, pinned by a test fingerprint of the robomimic and LeRobot
    output.
- **`relay-d-rl` (`relay_d.rl`), analysis before RL:**
  - `report`: success rate per checkpoint from the outcome labels, how attempts ended, peak force, suspicious demos
    (pauses, very long demos).
  - `prepare`: the trained policy replayed over a converted dataset (`a_base`, `delta`), and with `report
    --prepared`, where it disagrees with the recordings (per tenth of an episode, per demo, normalised per action
    column).
  - Needs neither ROS nor torch in the calling environment.
- **Residual RL (step 6):**
  - SAC actor / critics: correction bounded by `max_delta`, mean 0 at the start.
  - The actor runs in the policy worker (`relay_d.rl.actor_worker:ResidualActor`).
  - `relay_d.rl.residual_node`: `a_base + delta`, a step log, `/rl/start_episode` and `/rl/end_episode`.
  - Episode files and SAC transitions (`relay_d.rl.buffer`; delta from the measured action).
  - `relay_d.rl.learner` / `relay-d-rl learn` (pre-train on demos, then online; resumable).
  - The `task.yaml` `residual:` section. `prepare` files now include the actor's `state`.
- **Ground work for the RL actor (step 5):**
  - `ActionDispatcher.dispatch` / `InferenceSession.dispatch` return the action as sent (after `limits` /
    `max_step`), or None when nothing was sent. For diagnostics; what is sent is unchanged.
  - The policy worker runs any runner class (`backend="module:Class"`, with `options`), in the Python of the
    environment you choose (`env=`).
  - An `rl` environment (torch, numpy, h5py, PyYAML; `relay-d-rl env`) and the `python_rl` setting.
  - `launcher.start_job` runs any long job (the learner) as a listed, stoppable training run.
- **`relay_d.rl` episode loop:** `config.py` (task.yaml: base policy, start pose, time limit, safety; checked
  before the arm moves) and `episode.py` (phases, timeout, takeover intervals, the label of each end). Outcome
  source `episode` for ends the loop saw (timeout, safety stop), protected from automatic labels like a person's.
- **Image augmentation for training:** `relay-d-train --augment`, or **Augment images while training** on the Train tab. robomimic
  gets a random crop of 90% of each camera image (`CropRandomizer`; the model centre-crops by itself at inference) and colour jitter with LeRobot's ranges (`ColorRandomizer`:
  brightness 0.2, contrast 0.2, saturation 0.5, hue 0.05; none at inference). LeRobot turns on
  its image transforms (`--dataset.image_transforms.enable=true`: colour, sharpness, small shift / rotation). Only during training:
  the dataset is not changed. Off by default; refused for a dataset without a camera. Recorded in the run's `run.json`.
- **`max_step` in `action_config.yaml`:** each command stays within ±`max_step` of the robot's measured position
  (`JointState` on `state_topic`, joints by `joint_names`), like LeRobot's `max_relative_target`; without a fresh measured
  position nothing is sent. `limits` only clamped absolute values, so a 1 rad jump inside them went out.
- **Trajectory outputs (`trajectory: true`):** `trajectory_msgs/JointTrajectory` for a `ros2_control`
  `joint_trajectory_controller`, which interpolates at its own rate (RTDE, FRI). A LeRobot ACT policy sends its whole
  chunk once every `n_action_steps` ticks (`LeRobotPolicyRunner.get_action_chunk`, the same actions `select_action`
  runs); other policies one point per tick. Their stop holds the measured position.
- **`scripts/install.sh`: one-command install on a new PC** (Ubuntu 24.04 with ROS 2 Jazzy). Installs `relay_d` into the system Python (so any script can import it without a venv; dependencies from apt, the rest with `pip --user`, NumPy stays at ROS's 1.26) and builds the lerobot and robomimic environments in `~/.relayd/envs` (`--no-lerobot` / `--no-robomimic` to skip one).
- **Review shows everything that was recorded.**
  - **Images:** every camera of the demo is shown side by side (raw or compressed), each in its own card titled with its name and resolution. The frame fills the card, keeps its aspect ratio and rescales with the window. One slider drives them all, with the frame number and the time since the start. Before, only the first camera was shown.
  - **Every other recorded dataset gets its own channel too:**
    - raw input data (e.g. `joint_states/joint_positions`, with the joint names as legend), `timestamps` and `timestamp_spreads` are plotted;
    - messages stored as JSON (types without their own encoder, e.g. `std_msgs/Float64MultiArray`) are decoded: their numeric fields are plotted over the demo, and the sample you pick is shown as indented JSON, with readable field names and number lists on one line;
    - the cursor of these plots follows the picked sample.
- **`AppAPI.delete_demo(path)`** deletes a recorded demo and drops it from the session, like the GUI's Review > Delete / Reject Demo (same `delete_demo_file()`). A script can now reject a bad demo (e.g. a failed scripted run) without `shutdown()` then converting a missing file.
- **SmolVLA**, a third LeRobot policy (Train tab, `relay-d-train --policy smolvla`). It is a 450M vision-language-action model fine-tuned from the pretrained `lerobot/smolvla_base` (`--policy.path`, downloaded once), not trained from scratch,
  and it follows the dataset's task sentence. The dataset's cameras (at most 3) are renamed to the model's `camera1..3` with `--rename_map`, which LeRobot keeps in the checkpoint. "Set up lerobot environment" installs
  `lerobot[smolvla]` (`transformers`, `num2words`). Measured on an RTX 4060 Laptop (8 GB): the fine-tune peaks at about 4.2 GB with the default batch size, and inference needs under 1 GB.
- **Task sentence at inference:** `lfd-inference-node --task "..."` / `InferenceSession(task=...)`, by default the training dataset's task (`meta/tasks.parquet`). A language policy without a task stops at startup. For a fine-tuned checkpoint
  the state size and cameras are taken from the training dataset, because the checkpoint config keeps the pretrained model's ones.
- **Safe stop:** a command or topic entry of `action_config.yaml` can set `stop: [...]` (e.g. `[0, 0, 0]` for a velocity), sent once when inference stops sending: inputs go stale, the model fails, `on_timeout: raise`, Ctrl+C, the end of
  `run()`, or `close()`. Before, the node just went quiet and a controller without a watchdog kept the last command. A broken `stop` (wrong length, a mapping that does not fit, set on an `action: true` entry) stops startup.
- **Recorded-rate check:** a demo recorded more than 10% off `recording_frequency` (a PC that could not keep up) fails the after-recording check and is left out of robomimic and LeRobot datasets: the policy runs at that frequency, so
  it would move faster than shown.
- **CI runs the ROS-dependent tests** in a `ros:jazzy` container job (dispatcher, recorder, `AppAPI`, inference session). `pytest` also runs locally with ROS sourced (`pyproject.toml` disables the ROS pytest plugins).
- Verified end to end against LeRobot 0.6.1: `LeRobotDataset` loads a Relay-D dataset (frames, RGB video, `action[t] = state[t+1]`, ACT-style action chunks via `delta_timestamps`), `lerobot_train` trains on it with the Train tab's
  command (ACT and SmolVLA), and `LeRobotPolicyRunner` runs the checkpoint, with state and action normalized by the dataset's own stats.

### Changed
- **Demos missing an observation, or with another width, are skipped** (robomimic and LeRobot, pre-check included):
  a missing numeric observation was filled with zeros, and a stream with another joint count was written as is (robomimic),
  so training saw false observations or failed when batching. The pre-check names the demo and the reason
  (`no <key> (observation stream)`, `'<key>' has shape (6,) per sample, other demos (4,)`). This can convert fewer demos
  than before.
- **Training actions are next-step targets:** an absolute action (a stream not in `delta_actions`) is the stream's value at t+1, as a delta already looked one step ahead; it was the value at t, so a state stream used as an action
  taught the policy to stand still. A stream that is both `normalize: true` and in `delta_actions` is refused (conversion and the config check): the dispatcher cannot turn a normalized delta back into real units.
- **LeRobot policies run at their training rate:** `--hz` defaults to the dataset's fps (read through the checkpoint), and `InferenceSession.run()` warns when the rate differs (a 30 fps policy at 10 Hz played its actions 3x slower).
- **Output names:** a recording session folder ends in `_Recording` (after the `session_folder_format` pattern). A Post-process output folder and the dataset inside it end in `_Robomimic` or `_Lerobot`
  (`2026-11-02_15-10-00_Robomimic/dataset_<time>_Robomimic.h5`, `2026-11-02_15-12-00_Lerobot/dataset_<time>_Lerobot/`). `AppAPI` writes `combined_dataset_Robomimic.h5` / `combined_dataset_Lerobot` into the session folder, and Review
  leaves `*_Robomimic.h5` out of the demo list. Training finds datasets by their content, as before.
- **Record page Stop** saves in a background thread: the window no longer freezes while a large demo is written, the buttons are locked until it is done, and closing the window waits for that save. Demo names carry milliseconds,
  so two Starts in one second no longer clash.
- The exported `inference_script.py` is a thin wrapper around `lfd-inference-node` (same options and defaults; only `--obs-config` / `--action-config` default to the files next to it).
- `relay_d.dispatch.save_dispatch_templates(output_dir)` replaces `DispatcherHelpers`; the action dispatcher walks field paths in one place (`_walk` / `_assign`).
- The app logo is a small PNG (11 KB instead of 3.9 MB), so `resources_rc.py` shrinks by about 250k lines; duplicate icon entries are removed from `resources.qrc`.

### Fixed
- **Inference safety:**
  - A refused action chunk (no fresh measured position for `max_step`, a non-finite chunk) no longer lets the other
    outputs (the gripper) play the rest of that chunk on their own.
  - A stop cut off by Ctrl+C / SIGTERM is finished by the next `send_stop` (run()'s finally, close()): every entry gets
    its stop.
  - An RPC to the policy worker cut off before its reply closes the worker, so the next call fails and no longer reads
    the previous reply, which made every action one step late.
  - An action whose predict took longer than the stale limit (`infer_max_obs_age_s`) is not sent: the stop is sent.
  - The conversion writes each JointState input's recorded joint order to `obs_config.yaml` (`joint_order`). Inference
    reads the live joints in that order, so a driver that publishes them in another order no longer permutes the policy's
    state. **Re-convert to get it**: older `obs_config.yaml` files keep the message order, with an info line at start.
- **Review shows depth frames:** 16UC1 / 32FC1 (and 16-bit colour) frames are scaled to 8-bit for display; their raw bytes
  showed as coloured noise.
- **Recording:**
  - A camera slower than `recording_frequency` no longer fills the recording buffer: its held frame is compressed
    once and counted once (a 5 Hz camera recorded at 30 Hz filled it 6x too fast).
  - A header stamp of 0 (a driver that does not fill it) is left out of the sync check at inference too, as when
    recording; the observation was never produced.
  - A stream row of another width (two publishers on one JointState topic without `joint_names`) is held instead of
    making the whole demo unsaveable.
  - A joint input whose first message misses a configured joint is held until a full one, instead of recording that
    message's joints as the input's `joint_names` (the order the conversion writes for inference).
- **The Run tab's STOP and Ctrl+C now send the safe stop:** STOP sent SIGINT, and rclpy's SIGINT handler shut ROS down
  before the node could publish its stop / hold (`publisher's context is invalid`), so the robot kept its last command.
  STOP now sends SIGTERM; the node handles SIGTERM and SIGINT alike (`signals_run_the_safe_stop`), and an
  `InferenceSession` that starts rclpy no longer installs rclpy's signal handlers, so Ctrl+C in a script stops safely too.
- **Action entries without `feedback` are warned about at start:** they send a new goal every tick that preempts the
  last; a `joint_trajectory_controller` crashed under that at 20 Hz. Use a `trajectory: true` entry for continuous control.
- **`goal_init` can pre-allocate a nested array** (`trajectory.points: 1`), so an action entry can send
  `control_msgs/FollowJointTrajectory`, the standard arm action (`joint_trajectory_controller`, `ur_robot_driver`). Only
  top-level arrays worked: the `1` overwrote the list and startup failed.
- **The inference node no longer drives the robot after the GUI died:** started from the Run tab (new
  `--exit-with-parent`), it sends the safe stop and exits when the GUI process is gone. Before, a crashed GUI left the
  policy running with nobody able to stop it.
- **The generated `action_config.yaml` has a `stop:`** for the arm (zero deltas: it holds where it is), and the node warns
  at start for every output without `stop:` (its last command stays active when inference stops) or without `limits`
  (the model's outputs go out unclamped).
- **A crash mid-demo no longer leaves an empty `<demo>.h5`** that Review and the converters took for a demo: a demo is
  written as `<demo>.h5.partial` and renamed once saved.
- **An empty demo is no longer "saved":** with no sample recorded (e.g. `sync_mode: strict` dropping every tick) nothing
  is written, Stop reports it with the reason, and the GUI says so instead of asking to check the disk. A topic with an
  unset header stamp (0) no longer counts in the sync check, which made strict mode drop every tick.
- **`AppAPI.stop_recording()` returns False for a demo cut short** (buffer full, recording loop failing); the demo is
  still saved and converted. It returned True with only a log line.
- **Delta actions of `*.euler.roll/pitch/yaw` specs wrap at ±π** like `rotation_format: rpy` streams (a yaw crossing ±π
  read as a -6.26 rad turn). The config check warns about `delta_actions` on quaternion components.
- **A second conversion into the same folder keeps an edited `action_dispatcher/action_config.yaml`** (it was reset to the
  template), and converting into the config's own folder no longer skips the dispatcher files (`SameFileError`).
- **Train tab Stop:** a run that survived SIGKILL was marked "stopped"; it now stays "running" and Stop reports failure.
- **A TF input whose source stopped was saved as live data:** a TF lookup returns a new object every tick, so the
  stopped-publishing check (by identity) never fired. An input whose non-zero header stamp does not advance now counts as
  held, and the Review flags it; an all-static TF chain (stamp 0) is still never flagged.
- **Record page cards:** a card whose input name does not start with `image_` (e.g. `camera_rgb`) showed "Topic Name"
  instead of its name; TF/pose cards never showed theirs either. The joint card kept its input name (`joint_1 · 7 joints`).
  The "Ready (press Start Recording…)" status no longer lands in the small metric badges, where it was cut off; the badges
  have short texts (`Pos`, `Vel`, `Eff`, `FPS`, time) with the meaning and units in their tooltips, and no fake placeholder values.
- **Drop-down and spin-box arrows** were drawn as small squares or lines, and a checked checkbox had no tick: the themes now
  use SVG icons (`ui/styles/icons/`).
- **Dark theme sidebar:** the menu and Start/Stop Record icons (black PNGs) were almost invisible; they are now drawn in
  each button's text colour and follow its state (grey while disabled, green/red once usable).
- **Camera card:** the image overflowed the card's right margin (the video area asked for 400 px in a narrower card).
- **Recording:** an input that stops publishing mid-demo (a dead camera) now counts as gap-filled once it repeats past the stale input limit (`infer_max_obs_age_s`), for every input, so the after-recording check warns / fails; before, the demo passed with frozen frames. A failed close of the demo file sets it aside as `.partial` instead of leaving a possibly corrupt `.h5` in place. A JointState missing a configured joint holds the last full row (as live inference does) instead of recording a narrower one; stream rows stay aligned if evaluation fails half way.
- **AppAPI / Record:** a demo saved by a retry at Start is added to the session once (a later failed Start added it again, so it was converted twice); the converter also drops duplicate input files.
- **Training:** Stop on a run that is still starting waits for it to start and then stops it (before, it reported success and training ran to the end). A process id reused after a reboot no longer reads as a running environment setup or training run.
- **Config page:** a config that fails to load leaves the previous one untouched (empty `input:` / `output:` sections now load); Save keeps comments and key order and writes atomically.
- **Run tab:** the rate field accepts only `12.5` (not `12,5` or `1,000`) whatever the system's number format, so `--hz` no longer fails.
- **Inference:** `limits` with `lower_lim > upper_lim` or a missing bound are refused at startup (they pinned the joint to one value). Inputs the policy does not read are no longer decoded each tick; no default `/tf` listener when every TF input uses its own topic. `InferenceSession.close()` shuts rclpy down only if the session started it. Per-tick extraction and "action server not ready" warnings are throttled.
- **Environments:** the robomimic environment pins torch 2.14.1 / torchvision 0.29.1 and its other dependencies to the versions it is tested with. `scripts/install.sh` also installs `python3-pyqt5.qtmultimedia` (without it no GUI page loads), rviz2, robot_state_publisher and sensor_msgs_py, and refuses to start while the GUI is building the same environment.
- **AppAPI and the CLIs behave like the GUI:**
  - `AppAPI.start_recording()` during a recording is refused before touching the subscriptions (it re-subscribed every input of the running demo); `initialize()` during a recording is refused, as the Config page does.
  - `AppAPI.initialize(path)` also switches the conversion config (it kept converting with the first one); a config that cannot convert leaves the previous one in place.
  - `AppAPI(config)` raises `ValueError` when the config is rejected (it returned an object that could not record); `delete_demo()` accepts a relative path.
  - The `ros_domain_id` setting applies to AppAPI, `lfd-inference-node` and `InferenceSession` too (it only applied to the GUI); an environment `ROS_DOMAIN_ID` still wins.
  - `relay-d-train` checks the Python environment before starting, as the Train tab does (it said "Started" and the run then failed).
  - Train tab: a folder with a saved `robomimic_config.json` offers it as the first policy, the default of `relay-d-train` without `--policy` (the tab always used `bc_rnn_gmm`).
- **Inference sync under sim time / bag replay:** a message without a header (and a chain of only static transforms) took the node's clock as its time, next to the robot-clock stamps of the other inputs, so every observation mixing them was held and pre-flight failed. Only header stamps take part in the sync check now, as when recording.
- **Inference:** a goal rejected after it timed out no longer makes a newer goal resend (and pre-empt itself); a zero or NaN quaternion on an `rpy` observation holds the last value (and goes stale) instead of feeding NaN to the policy.
- **Conversion:** a file that cannot be read is named in the summary ("Converted 3 of 3 demos" hid a whole missing file); a non-integer `recording_frequency` is refused for LeRobot instead of rounded (7.5 Hz played 6.7% fast).
- **Recording:** message classes are cached by type, not by topic (the same topic with another type in another config got no data), and a type whose package cannot be imported is an error instead of a guess from the topic name.
- **Settings:** a hand-edited value outside a setting's range falls back to the default (e.g. a huge stale-input limit turned the check off). **Training:** Ctrl+C keeps the training's last output in `train.log` (`tee -i`). Two inference tooltips now say what the code does.
- **robomimic camera policies trained with `train.hdf5_normalize_obs` failed every inference call** (`shape mismatch in @normalize_obs`, no command sent): robomimic's `RolloutPolicy` normalizes images before it converts them to CHW in [0, 1], but training computed the stats on converted images. The inference runner now converts the images itself and tells `RolloutPolicy` not to convert them again. Policies trained without that option behave as before; no retraining needed. A robomimic whose `RolloutPolicy` lacks the `postprocess_visual_obs` argument this relies on is refused when the node starts.
- **Inference:** a goal cancelled by a safe stop is sent again when inference resumes; a topic message that cannot be filled
  stops every output instead of leaving the others moving; `sync.threshold: 0` means off (as when recording) instead of
  "exact match"; `rotation_format: quat` is accepted; the stale and pre-flight checks only cover the inputs the policy reads.
- **Recording:** TF is looked up at the camera/topic stamp, not at its own latest stamp; messages without a header no longer
  take part in the sync check (strict mode dropped every tick under sim time), and dropped ticks are logged and stored as
  `strict_sync_dropped_ticks`; "Restart Subscribers" is refused while recording; the demo being recorded cannot be deleted;
  a failed save is renamed to `.h5.partial` (removed once a retry saves it); Stop is available at once after Start.
- **Conversion:** a 1-wide action or state in a LeRobot dataset is a plain value column (LeRobot failed to load it); an
  existing robomimic output is never truncated; camera frames are copied in slices instead of loaded whole; the GUI converts
  in the background; `relay-d-convert` refuses a folder that holds another config's `acquisition_config.yaml`.
- **Training:** robomimic validation is turned off when the validation split is smaller than one batch (it crashed after epoch 1).
- **robomimic environment:** the setup now installs `six` and `packaging`, which robomimic imports without declaring them; on a fresh machine the environment failed its check with `No module named 'six'`. Press **Set up robomimic environment** again.
- **robomimic environment had no OpenCV:** `lfd-inference-node` re-executes into it with Relay-D on `PYTHONPATH` but not Relay-D's dependencies, so every camera frame failed (`No module named 'cv2'`). "Set up robomimic environment" now installs `opencv-python-headless` and checks `import cv2`; press it again to update an existing environment.
- **`lfd-inference-node` kept its rate with several cameras:** the node spun its inputs with rclpy's `MultiThreadedExecutor`, which could not keep up with 3 cameras + 4 other inputs at 20 Hz next to the inference loop: inputs went stale for seconds and only ~6 commands/s were sent. It now spins with a `SingleThreadedExecutor`, like the recorder (measured 19.95 Hz, no stale input).
- **`relay-d-train --folder` with a relative path** failed at once (`FileNotFoundError` for `robomimic_config.json`): `run.sh` changes to the run folder, where the relative dataset and config paths no longer resolve. Dataset paths are now made absolute.
- **Conversion no longer guesses:** a configured path that is missing is not replaced by the first group with the same field name (an arm path could read the gripper), and a dataset whose length differs from the demo's timestamps
  fails that demo instead of being stretched. The train/validation masks sort demos by number (`demo_2` before `demo_10`).
- **`AppAPI.shutdown()`** keeps everything running and returns False when the last recording could not be saved (it was only in memory and got lost); True otherwise. Closing the GUI with an unsaved demo retries the save and asks
  before losing it.
- **Action dispatcher:** a `scale` / `strength_scale` with `in_min == in_max` stops startup (the magnetic gripper crashed the node the first time it switched on); an ack that arrives while a stale one is being read is no longer lost.
- **Action template:** `robotiq_gripper` mapped `position: 7`, but mapping values index the entry's slice (`indices: [7]` has only index 0), so the copied template failed its startup check. It is now `position: 0`.
- **`.[lerobot]` extra:** pyarrow is capped below 21: pyarrow 21+ needs NumPy 2 at import and ROS Jazzy's Python has NumPy 1.26, so LeRobot conversion failed on a standard ROS machine.
- **Joint states:** a message without every configured joint (e.g. a gripper-only publisher on the same topic) is ignored instead of shifting the values (`ObsBuilder`, recording streams), and an array the driver does not fill for
  every joint (often `velocity`) reads as zeros/empty instead of raising or being misread. Joint datasets keep one row per timestamp, an empty first row is zero-padded instead of failing the save.
- **Observations:** an obs whose `limits` count matches neither 1 nor its width is left unset (pre-flight fails) instead of reusing the last limit.
- **Recording:** a new demo never overwrites an existing file (the demo counter restarts in every process), and a demo saved by a retry at Start joins the session; a YAML date in the config metadata no longer drops the metadata
  keys after it; pressing Start again after a failed start no longer subscribes twice; unorganized point clouds are stored as metadata only instead of being decoded into the RAM buffer.
- **Environment setup:** the folder name in the setup script is shell-quoted correctly.

### Removed
- **`PyQt5.QtMultimedia` is no longer needed** (`python3-pyqt5.qtmultimedia` is gone from the install steps): the camera
  card showed its frames in a QLabel laid over an unused `QVideoWidget`/`QMediaPlayer`; it is now a plain QLabel.
- **`resources_rc.py` (14 862 generated lines) and `resources.qrc`:** icons and images are loaded from
  `qt_app/resources/` by relative path, so there is no `pyrcc5` step.
- The unused compiled card widgets `ui/containers/{image,joint,pose,actuactor}Widget_ui.py` (the app loads the `.ui` files;
  only `mainWindow_ui.py` is kept, for the tests).
- `YAMLDrivenConverter(config_loader, ...)`: the unused first argument is gone (`YAMLDrivenConverter(data_config=...)`), with
  `load_data_config`. The training launcher no longer looks for `<dataset>_acquisition_config.yaml` (nothing wrote it).
- `relay_d.dispatch.DispatcherHelpers` (replaced by `save_dispatch_templates`).
- The converter's field-scan fallback (`_scan_for_field`) and the resampling of datasets of the wrong length (`_resize_data`): both hid broken data (see *Fixed*).

### Changed (Post-process)
- **Pre-check before converting** (`YAMLDrivenConverter.precheck`, `relay-d-convert --check`, the Post-process page): per demo the
  samples, recorded rate, the config it was recorded with (from the recording's metadata) and whether it converts or why not, plus the
  layout that will be written, computed by the converter's own rules, so the page and the conversion cannot disagree. Conversion and
  pre-check use one set of per-demo checks.
- **Wrong config named plainly:** a demo whose metadata shows another `recording_frequency` says "recorded at 20 Hz with
  config_peter.yaml; the loaded config says 30 Hz" instead of "this PC could not keep up"; a configured stream that is in none of the
  selected recordings stops the conversion and lists the streams they do have (before, it was zero-filled with a warning).
- **Post-process page:** the raw HDF5 tree is replaced by the pre-check table and an output preview built from the real config and
  recordings (the earlier preview came from hand-written description files that had drifted from what conversion writes); recordings
  can be added by file or by folder and dropped again with Remove selected / Delete (the files stay on disk); Convert says how many demos it will convert and why it is disabled.

### Fixed (GUI = API)
The GUI, `AppAPI`, `relay-d-convert` and `lfd-inference-node` / `InferenceSession` now run the same code at every step.
- **Recording through the GUI was about 100 ms stale:** its Qt timer ran one ROS callback per node every 10 ms, so with 4 topics at
  100 Hz it handled ~78 of 400 messages a second. `TopicSubscribers` now drains its callbacks in its own thread, in the GUI and in
  `AppAPI` alike (measured: 400 msg/s, 5 ms median age); inference was already fresh, so training and run time now see the same data.
- **Recording start/stop is one function** (`start_demo`): `AppAPI` subscribes every input at each start and clears them at stop as the
  GUI does, refuses an unavailable topic / TF or an unparsable stream spec at `initialize` (as the Config page), names demos
  `{dataset_name}_{ms}`, and logs the after-recording check.
- **One writer for the files next to a dataset** (`write_dataset_files`): the CLI and `AppAPI` now also write
  `acquisition_config.yaml`, `postprocess_config.yaml` and `action_dispatcher/` (before, only the Post-process page did, so their
  datasets could not be run from the Run tab and lost `modality:` for training). The CLI writes them with plain names, and for LeRobot
  beside the dataset folder, where the Train launcher looks. A broken options file stops the conversion everywhere; the GUI resets
  the options at each config load; `AppAPI` writes a new `<date>_<Format>` folder instead of overwriting `combined_dataset_*`, and
  `shutdown()` uses the default-format setting. Converted robomimic files given as inputs are skipped; inputs sort by full path. A
  three-way check converting the same recordings gave identical files and dataset contents.
- **Inference:** SIGTERM now sends the safe stop (it killed the node without it); the stop also cancels action goals still running;
  `InferenceSession` uses the `infer_device` setting and the policy's rate by default (it ran unthrottled on the CPU); a model error
  exits 1 (the Run tab showed "Stopped"); the Run tab's node runs in its own process group, so a terminal Ctrl+C reaches it once.

### Added (checkpoint to robot)
- **Run tab:** start a policy from the GUI (checkpoint + the dataset's `action_dispatcher/` folder, device, Hz, Dry run on by default),
  follow its log, and stop it with a red **STOP** that sends Ctrl+C, so the node sends each entry's `stop:`; if the node does not
  exit within 5 s it is killed and the log says the stop may not have been sent. Closing Relay-D stops a running policy first.
- **`lfd-inference-node --dry-run`** (and `InferenceSession(dry_run=True)`): the whole loop runs on live sensors, but no publisher or
  action client is created and every command and stop is logged instead of sent; config errors still stop startup.
- **Action layout check:** an `action_config.yaml` index past the model's action size stops startup; action columns no entry sends
  are listed in a warning.

### Fixed (checkpoint to robot)
- **robomimic policies run at their recording rate:** conversion stores `recording_frequency` in the dataset's `env_args`
  (`env_kwargs.control_freq`), robomimic keeps it in the checkpoint, and `--hz` defaults to it as for LeRobot. Before, robomimic ran at the
  `infer_hz` setting (10 Hz) whatever the demos were recorded at. Checkpoints trained on older conversions still need `--hz`.
- The recorded-rate check (more than 10% off `recording_frequency`) now also leaves such demos out of robomimic datasets.

### Removed (pipeline cleanup)
One path from collection to inference; nothing kept that the trainers ignore or that could make the data mean two things.
- **Recording:** Pause / Resume (a resume made the action at that row a jump; stop and start a new demo instead), `output_map` (a
  second name for an input's group; it also broke inference for a camera, whose obs `source` became the group name), `fill_default`
  (made-up values before the first message; leading samples are back-filled with the first real one), the dead `transfer_rate`,
  `prefix_path`, `config.data` keys, the old nested `output:` parsing, and `AppAPI.pause_recording` / `resume_recording` /
  `get_recording_status`. Stale data is now flushed at every Start (the GUI did not, the API did).
- **Conversion:** the path for recordings without `streams/` (its datasets could not run at inference), `next_obs` and `states` in the
  robomimic file (robomimic does not load them with the shipped configs; about half the size with cameras), robosuite env metadata
  (`env_args` is a fixed stub, rollout is off), the test split (`mask/eval`, read by nothing), `robomimic_config.json` written at
  Post-process (the Train launcher builds it) and the output-structure preview, `scripts/convert_dataset.py` (use `relay-d-convert`).
  Every stream is now length-checked against the demo instead of being cut.
- **Training:** the robomimic policy is chosen only on the Train tab / `--policy` (no "From the folder's config"); an older folder's saved
  `robomimic_config.json` is still used when no policy is given.
- **Review:** the LeRobot dataset viewer (LeRobot has its own); Review shows recorded demos.
- **Inference:** `command:` entries that shelled out (`ros2 topic pub`, about 1.5 s per call), `dedupe`, the `scale` / `clip` /
  `vacuum` / `magnetic` transforms (`threshold` gains `on_value` / `off_value`; `limits` clamps), `static` obs inputs (the recorder
  never produced them, so no model was trained on them).
- Settings `review_plot_max_points` and `postprocess_default_training_model`; unused entries in `LICENSE` / `THIRD_PARTY_LICENSES.md`
  (xmltodict, scipy, jurigged, watchdog, cv_bridge; torch is listed as optional); the re-exports of `relay_d.training`.

### Removed (normalization)
- Relay-D's own min/max normalization: the converter, `ObsBuilder`, the dispatcher's `denormalize`, the Config builder's
  "Normalize" checkbox with its limits table and URDF fill, and `numerics.normalize`. Every supported trainer (robomimic with the
  shipped configs, LeRobot ACT / Diffusion / SmolVLA) already normalizes with the dataset's stats and un-normalizes at inference; the
  second layer only added a way to get it wrong (`action_config.yaml` limits were never checked against the conversion limits, so a
  normalized arm action could reach the robot as [-1, 1]). `limits` in `action_config.yaml` remains, as a clamp in real units, and
  `scripts/extract_joint_limits.py` prints such blocks from a URDF.

### Fixed (audit 3)
- **Robot safety:** a non-finite action, or an error in `InferenceSession.step()`, now sends the configured `stop` (it went quiet and the last
  command kept running). Command values are written as plain decimals (`0.00005`, not `5e-05`, which `ros2 topic pub` read as text). A command
  entry with the wrong number of `limits` now stops startup, like topic entries. The exported `inference_script.py` uses the configs next to it,
  not the ones in the current folder.
- **Recording:** loading, saving or removing a config while recording is refused (it corrupted the demo); a demo whose file fails to close is
  kept for the retry; `recording_frequency <= 0` is refused at Start, and a recording loop that dies is reported like a full buffer; `fill_default`
  seeds no longer split a stream in two; cameras whose encoding has no `bgr8` conversion (`16UC1`, `32FC1`, `mono16`, ...) are recorded as decoded
  instead of failing every frame; `AppAPI` honours an input's `tf_topic` / `tf_static_topic`. Stream specs (`sin(a - b)`, `zero:N`, `euler.*`,
  `rot6d.*`) are parsed the same way when recording and at inference.
- **Conversion:** a demo missing an action stream or a camera is skipped (it got all-zero actions or black frames); a config without
  `actions_to_extract` fails (and the config check reports it) instead of writing zero actions; `modality: depth` is found through the output
  key; a LeRobot episode that fails halfway aborts the dataset instead of leaving mis-indexed rows; the success message says how many demos were
  skipped; robomimic image `next_obs` is written straight to the file (half the peak RAM).
- Removed: the unused `scripts` (`xmltodict`) extra, `_stop_procs`, `fill_none_gaps`, `gripper_key_map`, and duplicate helpers (now
  `numerics.stamp_to_sec` / `numerics.enriched_tf`, `review.demo_validator.first_demo`, `robomimic_config_handler.explicit_modalities`).

### Fixed (audit)
- **Action dispatcher:** a `mapping` that does not fit its message (a wrong field name or index) now stops startup; before, the first tick sent the other entries (the arm) and skipped that one (the gripper). An output that is not finite
  after its `transform` (a `scale` with `in_min == in_max`) skips the whole tick instead of being published.
- **Environment setup:** a build that is still running is recognised by its process (`<env>.setup.pid`), not by how recently its log grew (pip prints nothing into a pipe, so a long download looked "failed" after 15 minutes and a second
  build could start in the same folder). `lerobot` is pinned to the release the launcher's module path and flags were written for (`envsetup.LEROBOT_VERSION`).

### Changed (audit)
- `DataRecorder`'s message-to-sample encoding moved to `ui/record/message_encoding.py`; the ROS-free helpers of `ObsBuilder` (`inputs_in_sync`, `quat_to_rot_matrix`, `strip_trig`, `read_scalar`) moved to `utils/numerics.py` and are tested;
  `launcher.run_script` is the one place that starts a script in a terminal (training and environment setup).

### Changed (pages)
- **Record page without a config:** opening the Record page (sidebar button, or "Page shown at start") with no config loaded shows "Load a config before recording ..." and opens the Configuration page instead; the empty Record page itself
  says what to do, and pressing Start without a config now explains why nothing happens (it only logged before).
- **One look for every page** (`ui/page_style.py` + both themes): the same margins (24/20), a bold page title, a thin separator and the content below, on Record, Review, Train, Settings and Configuration (its title now sits above both tabs);
  tabs and group boxes are styled the same everywhere (they were unstyled), the Record page uses the same background as the others, and the dark theme's Settings form is readable (its scroll area had a light system background).

### Fixed (TF warning, settings, first start)
- **`TF_OLD_DATA ignoring data from the past` spam:** the TF listeners (Record page, dispatch `ObsBuilder`, custom TF topics) drop a transform
  that tf2 would reject anyway (older than the 10 s cache behind the newest of its frame) before tf2 prints a warning, and log one summary
  line naming the frames. The cause is another publisher on `/tf` with old stamps (a bag replayed without `--remap /tf:=/playback/tf`,
  a machine with a different clock): `ros2 topic info -v /tf` lists the publishers. rviz2 / robot_state_publisher print their own lines.
- **Settings apply to what is already running:** `AppAPI` no longer freezes the recordings folder at construction; the recorder re-reads
  `rec_default_*` at every start; `ConfigManager.get` reads the same store as the command-line tools; the Settings page shows values saved
  by other pages (Train's Python, Review's last URDF, ...) and no longer writes the old ones back; Review's fixed frame follows its setting
  unless it was edited.
- **Environments for training and running policies:** the Train tab builds a separate environment per format (`~/.relayd/envs/lerobot` and `~/.relayd/envs/robomimic`, Python 3.12, uv if available;
  robomimic from a pinned source commit, since PyPI stops at 0.3.0) and the button just *uses* an environment that is already built (the setup script is safe to re-run: it used to fail on an existing environment and mark
  it "failed"). The interpreter rule is the same everywhere: the `python_<format>` setting, else the built environment, else the running Python. The Train tab no longer saves its untouched default Python as a setting (that pinned
  it and hid environments built later). **`lfd-inference-node` and the generated inference script** start again in that environment when the backend's package is missing in the Python that launched them
  (ROS python packages and Relay-D passed on; guard `RELAYD_REEXEC`).
- **Robomimic `StopIteration` crash on small datasets:** robomimic only trains on complete batches (`drop_last=True`), so a dataset with fewer training frames than the batch size (default 100) makes no batch and crashes in `run_epoch`.
  The Train tab now caps a batch size nobody chose to the number of training frames, refuses an explicit one that cannot work with a clear message, and shows "N training frames: M batches per epoch". Also, robomimic catches its own crash
  and exits 0, so such a run showed as *finished*: a log containing "run failed with error" is now recorded as a failure.
- **Robomimic training without a validation split** no longer fails (`train.hdf5_validation_filter_key` is cleared when validation is turned off).
- **Train tab, LeRobot:** "'lerobot' is not installed for <python>" now says what to do, and a new **Set up LeRobot environment** button creates a separate environment
  (`~/.relayd/envs/lerobot`, with uv if available; `lerobot[training]` + `lerobot[diffusion]`) in a terminal window and uses it for LeRobot training (GUI and `relay-d-train`)
  unless "Python for LeRobot" is set. Other Python environments are not touched.
- **Settings Save button** raised `TypeError: 'bool' object is not iterable` (the `clicked` flag was taken as the list of keys to save).
- **Recordings folder:** the recorder reads the setting when a demo starts and opens a new session folder when it changed (it used a cached copy before).
- **First start:** if no recordings folder (`hdf5_save_folder`) is set, Relay-D asks for one before anything else can be used (cancelling asks to quit).

### Added (config builder)
- **Config page > "Build from ROS"**: build `acquisition_config.yaml` from the running ROS 2 graph, GUI only. Pick topics from the live
  graph (or type one), pick two TF frames, name the inputs, tick message fields to build `output.streams` (joint, quaternion, rpy,
  arithmetic specs), add cameras / point clouds, choose the action streams (order, delta), fill normalization limits by hand or from
  the URDF (file or the latched `/robot_description`), set the recording options, review the YAML and the problems, then **Save and use now**.
  "Edit loaded config" opens an existing file in the builder (unknown keys such as `metadata` are kept).
- A shared config check (`builder/config_check.py`): undefined inputs in a spec, duplicate `output_map`, limits count vs stream width,
  `rpy` needing 4 specs, unknown action names, and more. Errors block saving in the builder; loading a file on the Config page shows
  the same findings as warnings only (existing configs keep loading). The API and `load_offline_config` are unchanged: they still take a ready-made file.
- `parse_joint_limits` moved to `relay_d/.../config/builder/urdf_limits.py` (stdlib only); `scripts/extract_joint_limits.py` uses it
  (no more `xmltodict`, but it now needs `relay_d` importable). `run_in_background` moved to `qt_app/utils/background.py`.

### Fixed (audit)
- **Dispatch:** a message with a mapped field that cannot be set is no longer published; int/bool fields
  are cast correctly; a command whose send failed is retried; all outputs are computed before any is
  sent; `step()` has the same stale-input check as `run()`; `close()` stops started shell commands.
- **Inference:** stale check also covers held observations (`ObsBuilder.get_obs_ages()`); static TF
  inputs count as fresh; observations are evaluated once per `get_obs()`; the checkpoint is loaded once.
- **Subscriptions** match a best-effort publisher's QoS (`relay_d/utils/qos.py`).
- **Recording:** samples before a sensor's first message are padded, not dropped; a failed save is
  reported (and the GUI can retry it); stop waits for the sampling loop; the loop backs off on
  repeated errors; the GUI warns when the buffer is full.
- **Conversion:** a missing action key fails the demo; split fractions are validated; failed runs
  delete their half-written output; training and inference share one normalization rule
  (`relay_d/utils/numerics.py`).

### Changed (inference backends)
- `lfd-inference-node` / `InferenceSession` run exactly two backends: **robomimic** (`.pth`) and the new **LeRobot** one
  (`relay_d/dispatch/lerobot_runner.py`: ACT, Diffusion, ... from a `pretrained_model` folder). `--backend auto` (the default, and
  the new default of the `infer_backend` setting) picks it from the checkpoint. The LeRobot runner feeds `observation.state` in the
  order of the training dataset's `meta/info.json` and the cameras as RGB CHW floats, and matches LeRobot's own `select_action`
  exactly (checked for ACT and Diffusion on checkpoints trained from a Relay-D dataset). New `--state-keys` option.
- Post-process writes the `action_dispatcher/` files (obs_config, action template, inference script) for LeRobot datasets too.
- Removed: the custom backend (`model_runner.py`: BC-MLP / RNN / GMM, Diffusion, TorchScript), `--model-type`, `--obs-keys`,
  `--action-horizon`, the `infer_backend` value `custom` (an old saved one falls back to `auto`), the `dispatch` extra, and
  `debug/equivalence_test.py` + `debug/replay_parity.py` (they compared the custom backend with robomimic).

### Changed (simplification, no behaviour change)
- Removed dead code: debug dumps, unused pass-through methods and widget guards in the Record page, unused accessors,
  guards for widgets that always exist (Post-process, Review, recording buttons), duplicate constants
  (`NON_INPUT_GROUPS`, `TF_REMAP_ARGS`), the unused `sample` option of the GMM policy and `DemoValidator(thresholds=)`,
  the converter's repeated rewards / dones / next_obs / states code, unread YAML keys, and the unused imports.
- The two dispatch config templates lose their repeated and commented-out copies of entries (the live entries are
  unchanged) and the comments that contradicted the code. Module docstrings that repeated the templates are shorter.
- Tests: shared fixtures and helpers live in `tests/conftest.py` and `tests/helpers.py`.
- Fixed on the way: an empty "Recordings folder" setting made Post-process write into the current directory;
  `inference_script_template.py` ignored its `--hz` and `--obs-wait` options.

### Fixed (Ctrl+C)
- Ctrl+C in a training window ends the run and closes the window at once (it waited for Enter before); the run shows
  as "stopped". Ctrl+C in the terminal that started `RelayDApp` closes the app through its normal cleanup.

### Fixed (review)
- A zero-length quaternion in a `rotation_format: rpy` stream stops the conversion again (it had become NaN in the
  dataset when scipy was replaced by `relay_d.utils.numerics`).
- Train tab: the job is built when you click Start (and the inputs are locked while it is checked), and the run is
  started in the background. "Reset this tab" in Settings no longer saves or discards edits on other tabs; the robot
  description of the last playback is remembered. CI installs Qt and OpenCV so the page and viewer tests run.

### Fixed (audit 2)
- **Recording:** point clouds now count towards `max_buffer_mb` (they were never counted, so a scan recording could
  fill the RAM); images are written frame by frame instead of through `np.stack` (no second full copy at Stop);
  changing the Recordings folder starts a new session folder.
- **LeRobot viewer:** plain `list<float>` columns (datasets from other tools) are read; an episode is cut out of the
  data file instead of converting the whole column for every episode (1000 episodes: about 10 s to 0.24 s); each
  episode is checked once; the PyAV fallback keeps one open decoder and seeks instead of decoding from the start.
- **Train tab:** the environment check and Stop run in a background thread (they froze the window and the ROS spin timer).
- **Settings:** only values that differ from the default are stored, so a better default in a later release reaches
  everyone; the app's start-up / live-change logic is in tested pure functions (`qt_app/settings_apply.py`).
- The config files next to a dataset are chosen by the dataset's name when a folder holds several.
- Removed dead code for a settings widget that no longer exists; CI now fails on undefined names.

### Fixed (Train tab)
- A terminal that fails to open (no D-Bus, missing flag) is skipped for the next one, then the run falls back to the
  background instead of silently never starting; the run script no longer exits non-zero when it has no tty.
- LeRobot: removed the unconfirmed `--wandb.enable` flag (off by default), a camera is required for ACT / Diffusion
  (clear error instead of a LeRobot crash), docs no longer mention the non-existent `--eval_freq`.
- "Check environment" imports what the run imports, so a torch / torchvision mismatch is reported with both versions.
- Three dialogs in the recording controller had their title and message swapped.

### Removed
- The `scipy` dependency (quaternion to roll/pitch/yaw is now `relay_d.utils.numerics.quat_to_euler`).

### Added
- **Review tab opens LeRobot datasets** (`ui/review/lerobot_reader.py`): episode list with checks, camera selector
  and frame slider, state / action curves. View-only. When a folder has both recorded demos and a dataset, a
  source selector appears.
- **Complete Settings page**, generated from one table (`relay_d/utils/user_settings.py`, no Qt, also read by
  the command-line tools): theme (now persisted and applied at start), log level, startup page, ROS spin interval
  and domain id, recording defaults used when the YAML is silent (frequency, buffer, sync, warm-up, session folder
  name), HDF5 compression (replaces the dead `enable_compression`), TF / topic timeouts and QoS depth, review
  defaults, post-process defaults and LeRobot encoder settings, training and inference defaults. The old
  duplicate settings writer, the unused `auto_save` and the `recording_frequency` live override were removed.
- **Train tab and `relay-d-train`** (`relay_d/training/`): start robomimic or LeRobot (ACT, Diffusion) training
  on a converted dataset from the GUI or the command line. It opens a terminal that keeps running when the
  GUI closes, lets you edit epochs/steps, batch size, learning rate and more, checks the Python
  environment, and lists / stops / follows runs (`training_runs/` next to the dataset).
- **"Generate Defaults..." buttons** on the Config and Post-process pages: copy
  `config_template.yaml` and `postprocess_config_template.yaml` into a folder you pick. That
  folder is saved as the `config_folder` setting and is where the Insert / Load Config /
  Load Options dialogs open; when unset they use the HDF5 load folder from Settings.
- **Headless converter** `relay-d-convert` (also `scripts/convert_dataset.py`): convert recordings to
  robomimic or LeRobot without the GUI or ROS (`relay_d/acquisition/convert_cli.py`).
- A `test` job in CI running the ROS-free pytest suite; CI now runs on `main` only.
- **`postprocess_config.yaml`**: conversion options kept apart from the acquisition config
  (`postprocess.robomimic`: `metadata` env args, `training_model`, `splits`;
  `postprocess.lerobot`: `task`, `robot_type`, `state_streams`). Picked up automatically
  from the folder of the loaded config, or via "Load Options..." on the Post-process page,
  and copied into the dataset folder. The same keys inside the acquisition config still
  work but log a deprecation warning. See `relay_d/acquisition/qt_app/ui/config/templates/postprocess_config_template.yaml`;
  `AppAPI` accepts `postprocess_config_path`.
- **"Load Config..." on the Post-process page**: load an acquisition config for
  conversion only, without any live ROS topics/TF (no availability check, no
  Record-page containers; the Record page is never affected). "Use Config page"
  switches back to the Config page's config.
- **LeRobotDataset v3.0 output format** in the Post-process page and `AppAPI.convert_recording_to_dataset(output_format="lerobot")`.
  Reuses the existing acquisition config: `actions_to_extract` -> `action`,
  `output.streams` -> `observation.state`, image bridge-map entries ->
  `observation.images.<key>` mp4 videos, `recording_frequency` -> fps. Optional
  `config.lerobot.task` / `config.lerobot.state_streams`. Adds `pyarrow` and `av`
  dependencies and the first pytest tests (`tests/test_lerobot_writer.py`).
- Open-source project scaffolding: `LICENSE` (GNU GPLv3), `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub issue/PR templates, and a CI
  workflow.
- `license`, `authors`, and classifier metadata in `pyproject.toml`.
- A `## Dependencies` section in the README enumerating all pip and
  ROS 2/system dependencies in one place.

### Changed
- The config templates moved from the top-level `config/` folder into the package
  (`relay_d/acquisition/qt_app/ui/config/templates/`) so installed copies include them.
- `DataRecorder.stop_recording()` returns False (and keeps the samples in memory) when the
  HDF5 save fails; it used to report success.
- Record page: the start/pause/resume/stop logic moved from `RecordPage` into
  `RecordingController`, which also owns the Start/Pause/Stop buttons. The Pause button is
  connected once and toggles Pause/Resume (no more disconnecting/reconnecting slots).
  `RecordPage` keeps its public methods and attributes as delegates.
- `ContainerManager.create_containers` no longer freezes the window with `time.sleep`: it
  waits while processing Qt events and ignores re-entrant requests. The unused
  `wait_for_all_data` was removed.
- `pyarrow` and `av` are now an optional extra (`pip install ".[lerobot]"`) instead of base
  dependencies; they are only needed for LeRobot conversion. Anyone who relied on them
  being installed with the package must install the extra.

### Removed
- Dead code: `DataNormalizer` (`record/data_normalization.py`, never configured), the unused
  `gripper_states` recording, `DataRecorder.get_recording_status`/`cleanup`,
  `YAMLDrivenConverter.convert_dataset`, the `ACT` scaffold and `"act"` model type in
  `model_runner.py`, the unused `UI.auto_arrange_containers`/`set_forced_layout`, and
  `data_acquisition_node.py` / `interface_menu.py`.

### Fixed
- The exported `inference_script` crashed at startup (`--model-type` was never defined).
- "Remove" on the Config page left the Post-process page converting with the removed config.
- A demo that failed to write no longer corrupts the rest of a robomimic conversion, and a
  conversion with no demos now reports failure instead of success.
- A failed copy of `acquisition_config.yaml` after conversion is now reported to the user.
- A config without an `input` section no longer raises `AttributeError` in `get_obs_config()`.
- Stopping a recording no longer logs a spurious warning per TF input.
- `scripts/reprocess_recorded_data.py` handles mixed absolute/relative paths and requires `--input_dir`.
- Post-process page: selecting an output format now unchecks the other format button
  (both RoboMimic and LeRobot used to stay highlighted).
- LeRobot conversion of large camera frames uses about half the memory (no unused `next_obs`
  copy, strided image statistics).
- `get_obs_config()` no longer raises `KeyError` when the config has no
  `sync_tolerance_sec`; the `sync` section is simply omitted (check disabled).
- LeRobot conversion no longer demands PyAV (`av`) for recordings that contain no camera
  images, even if the config declares an image bridge-map entry.
- Post-processing no longer silently skips the training config and `action_dispatcher/`
  files when a config has no `training_model`: it now defaults to `bc_rnn_gmm`, and any
  remaining error in that step is shown to the user.
- Removed leftover local absolute file paths (`/home/<user>/...`) from
  `pyuic5`-generated header comments in the compiled Qt UI modules.

## [0.1.1] — 2026-10-08

### Fixed
- Startup crash under NumPy 2: removed the compiled `cv_bridge` dependency (replaced by pure-numpy `imgmsg_to_cv2`/`cv2_to_imgmsg` in `relay_d.utils.ros_media_codec`) and dropped the `numpy<2` pin.
- Qt "xcb" plugin abort when the full `opencv-python` wheel is installed: `sanitize_qt_env()` undoes cv2's Qt plugin-path override.

## [0.1.0] — 2026-07-28

### Added
- Upload of RelayD two subsystems:
  - `relay_d.acquisition` — the `RelayDApp` GUI for recording robot sensor
    data to HDF5 and converting it to Robomimic format.
  - `relay_d.dispatch` — the `lfd-inference-node` CLI for running a trained
    LfD policy live on the robot.
- Shared `relay_d.utils` module (colored console logger, config loader).
- Packaging via `pyproject.toml` (setuptools backend), with `RelayDApp` and
  `lfd-inference-node` console-script entry points.

[Unreleased]: https://github.com/INESCTEC/relay-d/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/INESCTEC/relay-d/releases/tag/v1.0.0
