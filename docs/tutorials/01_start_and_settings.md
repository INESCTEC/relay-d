# 1. Start the app, Help and Settings

[← Tutorials](README.md) · Next: [2. Write the acquisition config](02_config.md)

## Real case: start to end

*Running example of these tutorials: a UR5 with a Robotiq gripper, a front camera (OAK) and a wrist-side camera
(D415), taught to **pick a screwdriver from the table and put it in a holder**. The robot side is the
`data_collection_bringup` package. Everything goes in `~/robot_data/screwdriver/`.*

1. **Start ROS and the robot** (recording mode: the teleop drives the arm).
   ```bash
   source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash
   ros2 launch data_collection_bringup ur5_bringup.launch.py        # wait for "Teleop ready"
   ```
2. **Check the topics are alive** before opening the app.
   ```bash
   ros2 topic hz /joint_states /gripper/position /oak/rgb/image_raw /camera/d415/color/image_raw
   ```
3. **Open the app:** `RelayDApp`. On the first start choose `~/robot_data/screwdriver` as the recordings folder.
4. **Settings → General:** *ROS domain id* the same as the robot's (or `-1` to use `ROS_DOMAIN_ID`), *Ask before
   deleting / stopping* on. **Save**.
5. **Settings → Recording:** turn on *Ask success / failure after each demo* if you want to label right after each
   demo (else label later, tutorial 4). **Save**.
6. **Settings → Training:** *Default training device* `cuda`, *Open a terminal window for each run* on. **Save**.
7. **Check from the terminal** that the settings were written: `cat ~/.relayd_settings.json`.

## How each page works

### 1.1 Start the app

```bash
source /opt/ros/jazzy/setup.bash      # ROS 2 first: the app subscribes to your robot's topics
RelayDApp
```

- **First start:** the app asks for the **recordings folder**, where demos and datasets are saved. It keeps asking
  until one is chosen (Cancel offers to quit). Change it later in Settings → General.
- **Ctrl+C** in the terminal closes the window cleanly. If a recording could not be saved, the app asks before
  closing, because that demo is only in memory.

### 1.2 Help

The page shown at start (Settings → General → *Page shown at start*). The left menu leads to every page; the order
follows the pipeline.

![Help page](../../img/screenshots/tutorial/01_help.png)

**Terminal:** every command has `--help` (`relay-d-convert --help`, `relay-d-train --help`, ...).

### 1.3 Settings

One tab per area. **Save** applies the settings; the ones marked as needing a restart say so. **Reset this tab**
and **Reset all** go back to the defaults.

| Tab | What you set there |
|---|---|
| General | theme, log level, start page, *Ask before deleting / stopping*, recordings / open-files / config folders, ROS spin interval, ROS domain id |
| Recording | memory buffer, warm-up, session folder name, HDF5 compression, live view refresh, TF / topic timeouts, queue depth, *Ask success / failure after each demo* |
| Review | default RViz fixed frame, robot description timeout, playback refresh |
| Post-process | default output format, train / validation split, LeRobot video and file sizes |
| Training | the Python for robomimic, LeRobot and RL, a terminal window per run, default device, LeRobot defaults |
| Inference | device, control rate, stale input limit, wait for observations, backend (Run page and `lfd-inference-node`) |

![Settings, General](../../img/screenshots/tutorial/01_settings_general.png)

![Settings, Recording](../../img/screenshots/tutorial/01_settings_recording.png)

![Settings, Training](../../img/screenshots/tutorial/01_settings_training.png)

**Terminal:** the settings are one JSON file, `~/.relayd_settings.json`. The commands read the same values (for
example `relay-d-train` uses `python_robomimic` / `train_default_device`, `lfd-inference-node` uses `infer_*`).
Set `RELAYD_SETTINGS_FILE` to use another file:

```bash
cat ~/.relayd_settings.json
RELAYD_SETTINGS_FILE=/path/to/lab_settings.json RelayDApp
```

The ROS domain: `ROS_DOMAIN_ID` in the environment wins over the setting.
