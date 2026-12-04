# 7. Run the policy on the robot

[← 6. Train](06_train.md) · [Tutorials](README.md) · Next: [8. Measure and improve](08_measure.md)

Runs a trained policy at the rate it was trained at: it reads the same topics as the recording, builds the
observation exactly as the converter did, and publishes the action as configured in
`action_dispatcher/action_config.yaml`.

**Before the first run:** edit `action_config.yaml` (written next to the dataset): where each action goes (topic and
message type, or a controller), its joint names, `limits` and `max_step` (the largest change per step from the
measured position).

## Real case: start to end

1. **Action config** (once): `action_dispatcher/action_config.yaml` next to the dataset says where each action
   goes. In this setup the 7 actions are split in two:
   ```yaml
   actions:
     arm:
       indices: [0, 1, 2, 3, 4, 5]
       joint_names: [elbow_joint, shoulder_lift_joint, shoulder_pan_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint]
       max_step: 0.02            # rad per tick from the measured position: start small (0.02 at 30 Hz = 0.6 rad/s)
       limits: [...]             # from the URDF: python3 scripts/extract_joint_limits.py --urdf ur5.urdf
       topic: /policy/joint_command
       msg_type: std_msgs/msg/Float64MultiArray
       mapping: {data: [0, 1, 2, 3, 4, 5]}
     gripper:
       indices: [6]
       limits: [{lower_lim: 0.0, upper_lim: 255.0}]
       topic: /policy/gripper_command
       msg_type: std_msgs/msg/Float64
       mapping: {data: 0}
   ```
2. **Robot in policy mode:** `ros2 launch data_collection_bringup ur5_bringup.launch.py launch_teleop:=false`
   (`policy_executor.py` drives the arm, with the force / workspace limits, and follows `/policy/*`).
3. **Run page:** *Checkpoint* **Folder...** → `.../checkpoints/last/pretrained_model`; *Dispatcher folder* →
   `.../action_dispatcher`; *Device* `cuda`; *Rate* blank (30 Hz, the training rate).
4. **Dry run on → Start.** In the log: the commands stay close to the current pose and change smoothly; the first
   one must not be far from where the arm is (that means the policy does not know this scene). **STOP**.
5. **The scene as in the demos**, the workspace clear, **a hand on the e-stop** → **Dry run off → Start**. Watch.
   **STOP** at any doubt (the arm holds).
6. **It behaves:** raise `max_step` to 0.05 in `action_config.yaml`.
7. **Next:** measure it over many attempts (tutorial 8).

**The same in the terminal:**

```bash
D=~/robot_data/screwdriver/datasets/screwdriver_lerobot
lfd-inference-node --checkpoint $D/training_runs/<run>/checkpoints/last/pretrained_model \
  --obs-config $D/action_dispatcher/obs_config.yaml --action-config $D/action_dispatcher/action_config.yaml \
  --device cuda --dry-run
```

In this setup the robot-side session does steps 3–5 with keys (Space start / stop, B home), see "Robot side".

## How each page works

### 7.1 The Run page

**Run**:
- **Checkpoint:** **File...** (robomimic `.pth`) or **Folder...** (LeRobot `pretrained_model`).
- **Dispatcher folder:** the `action_dispatcher/` next to the dataset (holds `obs_config.yaml` and
  `action_config.yaml`). Start says why it is disabled if a file is missing.
- **Device**, **Rate (Hz)** (blank: the rate the policy was trained at).
- **Dry run** (on by default): the whole loop runs and every command is logged, nothing is sent.

**Start** shows the command and its log below. **STOP** sends the safe stop. Closing the app stops the policy
first.

![Run, form](../../img/screenshots/tutorial/07_run_form.png)

**Terminal:** the page runs exactly this:

```bash
lfd-inference-node --checkpoint out/training_runs/<run>/models/model_epoch_2000.pth \
  --obs-config out/action_dispatcher/obs_config.yaml \
  --action-config out/action_dispatcher/action_config.yaml --device cuda --dry-run
```

Also: `--hz`, `--max-obs-age` (skip while an input is stale), `--obs-wait`, `--backend`, and for LeRobot
`--state-keys` / `--task`. A robomimic `.pth` is a pickle that runs code when loaded: only use checkpoints you
trust.

**First runs, in this order:** `--dry-run` (the commands must stay close to the current pose and change smoothly),
then a small `max_step`, the workspace clear and a hand on the e-stop.

## Robot side

Example, `data_collection_bringup` (UR5): an executor sits between the policy and the arm (force and workspace
limits, speed cap, home pose, takeover), and keyboard sessions run the policy:

```bash
# Deploy: Space start / stop the policy · B home · Q quit
ros2 run data_collection_bringup deploy_policy.py --checkpoint <model.pth> \
  --obs-config out/action_dispatcher/obs_config.yaml --dry-run
# Record and label every attempt (tutorial 8): add --record <folder> --config acquisition_config.yaml

# HG-DAgger: T take over and correct, T again gives control back; only the corrections are recorded
ros2 run data_collection_bringup dagger_session.py --checkpoint <model.pth> \
  --obs-config out/action_dispatcher/obs_config.yaml --config acquisition_config.yaml --output datasets/corrections
```

Retrain on demos + corrections: convert both folders together (tutorial 5), then train (tutorial 6).
