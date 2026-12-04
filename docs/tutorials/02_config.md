# 2. Write the acquisition config

[← 1. Start and Settings](01_start_and_settings.md) · [Tutorials](README.md) · Next: [3. Record demos](03_record.md)

One YAML file says:
- **what is recorded:** `input` (topics and TF frame pairs);
- **what a policy sees:** `output` (streams built from message fields, and cameras);
- **what it outputs:** `actions_to_extract`, the streams that form the action.

The same file is used to record, to convert and (copied next to the dataset) to run the policy. The menu entry is
**Import**.

## Real case: start to end

Create the config once, from the live robot, then just load it every session.

1. **Robot up** (tutorial 1, steps 1–2): the builder lists only live topics.
2. **Get the templates:** Import → *Load / edit file* → **Generate Defaults...** → `~/robot_data/screwdriver/config/`.
   Rename `postprocess_config_template.yaml` to `postprocess_config.yaml` and set the image size used for training:
   ```yaml
   postprocess:
     images:
       size: [320, 180]      # both cameras resized to 320x180 (sides even); the same resize is applied live
   ```
3. **Build from ROS → Start empty.**
4. **1 Sources:** select and **Add as input** each of `/joint_states` (name it `joint_states`), `/gripper/position`
   (`gripper_position`), `/oak/rgb/image_raw` (`image_oak_rgb`), `/camera/d415/color/image_raw`
   (`image_d415_color`). TF: parent `base`, child `tool0` → **Add TF input** (`tf_eef`).
5. **2 Inputs:** select `joint_states` → **Read joint names from the topic** (the UR driver's order:
   `elbow_joint, shoulder_lift_joint, shoulder_pan_joint, wrist_1_joint, ...`).
6. **3 Observations**, one **Add stream** each:
   - `joint_states` → tick `position` → name `robot_joint_pos`;
   - `gripper_position` → tick `data` → `robot_gripper_pos`;
   - `tf_eef` → tick `translation.x/y/z` → `eef_translation`; tick `rotation.x/y/z/w` → `eef_rotation`;
   - `image_oak_rgb` → name `oak_image_raw` → **Add selected input as camera**; same for `image_d415_color` →
     `d415_image_raw`.
7. **4 Actions:** tick `robot_joint_pos`, then `robot_gripper_pos` (absolute): action width 7.
8. **5 Recording:** dataset name `screwdriver_place`, **30 Hz** (the cameras' rate), sync mode `strict`.
9. **6 Review:** "No problems found" → **Save as...** `~/robot_data/screwdriver/config/acquisition_config.yaml` →
   **Save and use now**.
10. **Every next session:** Import → **Insert** → that file. Inputs whose topic is not live are rejected: start the
    robot first.

**The same in the terminal:** the result is this file; you can write it by hand, keep it in git, and use it from
every command.

```yaml
config:
  dataset_name: screwdriver_place
  recording_frequency: 30
  sync_mode: strict
  input:
    joint_states:
      topic: /joint_states
      joint_names: [elbow_joint, shoulder_lift_joint, shoulder_pan_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint]
    gripper_position: {topic: /gripper/position}
    image_oak_rgb: {topic: /oak/rgb/image_raw}
    image_d415_color: {topic: /camera/d415/color/image_raw}
    tf_eef: {parent_frame: base, child_frame: tool0}
  output:
    oak_image_raw: image_oak_rgb/images
    d415_image_raw: image_d415_color/images
    streams:
      robot_joint_pos:
        - joint_states.position[:]       # a block list: inside [ ], the [:] would break the YAML
      robot_gripper_pos: [gripper_position.data]
      eef_translation: [tf_eef.translation.x, tf_eef.translation.y, tf_eef.translation.z]
      eef_rotation: [tf_eef.rotation.x, tf_eef.rotation.y, tf_eef.rotation.z, tf_eef.rotation.w]
  actions_to_extract: [robot_joint_pos, robot_gripper_pos]
```

After the first test demo (tutorial 3): `relay-d-convert --config acquisition_config.yaml --format robomimic --input
<session> --check` confirms that it fits the recordings.

## How each page works

### 2.1 Load or edit a file

**Load / edit file** tab:
- **Generate Defaults...** copies the two templates (`config_template.yaml`, `postprocess_config_template.yaml`,
  fully commented) into a folder you pick.
- **Insert** loads a config. Inputs whose topic or TF is not live are rejected, with the reason.
- Edit the text, then **Save**. **Remove** unloads it.
- The coloured boxes count the inputs and outputs and their types.

![Config loaded](../../img/screenshots/tutorial/02_config_loaded.png)

**Terminal:** a config is a plain file. Start from the template, edit it, and use it with any command:

```bash
python3 -c "from importlib import resources; print(resources.files('relay_d.acquisition.qt_app.ui.config') / 'templates')"
cp <that folder>/config_template.yaml my_config.yaml && $EDITOR my_config.yaml
relay-d-convert --config my_config.yaml --format robomimic --input recordings/ --check   # checks it against recordings
```

The live check (topics and TF present) is done when recording starts, by the GUI or by `AppAPI(my_config.yaml)`.

### 2.2 Build from ROS

**Build from ROS** tab, with the robot's drivers running. **Edit loaded config** brings the loaded file into the
builder; **Start empty** starts over. Six steps:

**1 Sources:** the live topics with their type and kind. Select one → **Add as input** (or double-click). A topic
not listed: type it and its message type → **Add manually**. A TF pair: pick parent / child (**Refresh frames**)
→ **Add TF input**.

![Builder, Sources](../../img/screenshots/tutorial/02_builder_1_sources.png)

**2 Inputs:** each input, its modality and its `joint_names`. **Read joint names from the topic** fills them from one
live message. **Remove input** drops one.

![Builder, Inputs](../../img/screenshots/tutorial/02_builder_2_inputs.png)

**3 Observations:** pick an input, tick message fields (they become specs such as `joint_1.position[:]`), give the
stream a name → **Add stream**. Specs may use arithmetic and `sin()` / `cos()`; *Quaternion to roll / pitch / yaw*
turns 4 specs into 3 angles. For a camera or point cloud: a name → **Add selected input as camera / point cloud**.

![Builder, Observations](../../img/screenshots/tutorial/02_builder_3_observations.png)

**4 Actions:** tick the streams that form the action, in order; absolute or delta. The action width is shown.

![Builder, Actions](../../img/screenshots/tutorial/02_builder_4_actions.png)

**5 Recording:** dataset name, recording frequency, sync tolerance and mode, buffer.

![Builder, Recording](../../img/screenshots/tutorial/02_builder_5_recording.png)

**6 Review:** the YAML and its problems (errors block saving). **Save as...** writes the file; **Save and use now**
writes it and loads it.

![Builder, Review](../../img/screenshots/tutorial/02_builder_6_review.png)

**Terminal:** none for the builder: it writes the same YAML you could write by hand. To see a topic's fields:
`ros2 interface show sensor_msgs/msg/JointState`; to list topics: `ros2 topic list -t`.

## Things to know

- **An action is the next measured value:** `action[t] = stream[t+1]`. The policy learns what the robot did, not
  what it was commanded.
- **`recording_frequency` is the policy's rate too:** a demo more than 10 % off it fails the check after recording.
- **Values stay in real units** (rad, m): the training libraries normalise.
