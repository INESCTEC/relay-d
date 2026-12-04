# Relay-D tutorials

Step-by-step guides to everything the Relay-D app (`RelayDApp`) does, from the first recording to residual RL.
Each step shows the **GUI** (a screenshot) and its **terminal equivalent**. The GUI and the commands run the same
code and write the same files, so you can mix them: record in the GUI, convert on a server, train from a script.

**Each tutorial starts with the real case, start to end:** the steps in the order you do them on a real robot
(a UR5 with a Robotiq gripper and two cameras, taught to put a screwdriver in a holder), each with its GUI action
and its command. Then **How each page works** explains every button, with a screenshot.

| # | Tutorial | GUI page | Terminal |
|---|---|---|---|
| 1 | [Start the app, Help and Settings](01_start_and_settings.md) | Help, Settings | `RelayDApp`, `~/.relayd_settings.json` |
| 2 | [Write the acquisition config](02_config.md) | Import → Load / edit file, Build from ROS | a YAML file, `relay-d-convert --check` |
| 3 | [Record demos](03_record.md) | Start Recording | `AppAPI` (Python), a robot's teleop script |
| 4 | [Review and label demos](04_review_and_label.md) | Review | `relay-d-label` |
| 5 | [Convert to a training dataset](05_convert.md) | Data Post Process | `relay-d-convert` |
| 6 | [Train a policy](06_train.md) | Train | `relay-d-train` |
| 7 | [Run the policy on the robot](07_run.md) | Run | `lfd-inference-node` |
| 8 | [Measure and improve](08_measure.md) | RL → Report | `relay-d-rl report / prepare`, `relay-d-convert --outcomes` |
| 9 | [Residual RL](09_residual_rl.md) | RL → Residual learner, rl environment | `relay-d-rl env / learn` |

```
 config ──► record ──► review & label ──► convert ──► train ──► run on the robot ──► measure ──► improve
  (2)        (3)         (4)                (5)         (6)       (7)                  (8)          (8, 9)
              ▲                                                                                     │
              └────────────────────── more demos, corrections, labelled attempts ◄──────────────────┘
```

**Where files go:** everything lands in the recordings folder (Settings → General):

```
<recordings folder>/
  2026-11-02_15-00-00_Recording/     the demos of one recording session (*.h5)
  2026-11-02_15-10-00_Robomimic/     dataset_<time>_Robomimic.h5, its configs, action_dispatcher/, training_runs/
  2026-11-02_15-12-00_Lerobot/       dataset_<time>_Lerobot/ (LeRobot folder), configs, action_dispatcher/, training_runs/
```

**Robot side:** recording with teleoperation, deploying with safety, DAgger corrections and RL episodes need
robot-specific code (drivers, safety limits, keys). Relay-D stays robot-agnostic. Those parts live in your robot's
bringup package. The tutorials show the commands of one such package, `data_collection_bringup` (UR5 + Robotiq,
keyboard-driven sessions), as an example; its README has the details.

**About the screenshots:** they come from the real app, run offscreen on synthetic topics (a moving 6-joint arm,
a TF frame and two cameras) by [`scripts/docs_screenshots.py`](../../scripts/docs_screenshots.py). When the GUI
changes, run it again:

```bash
source /opt/ros/jazzy/setup.bash
ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST python3 scripts/docs_screenshots.py
```
