# 4. Review and label demos

[← 3. Record](03_record.md) · [Tutorials](README.md) · Next: [5. Convert](05_convert.md)

Watch each demo, throw away the bad ones and label how it ended. The label (success / failure) is stored **inside
the recording** (attributes of `data/<demo>/metadata`), so it travels with the file. Conversion, the report and RL
read it.

## Real case: start to end

1. **Review** → **Choose Session Folder** → `~/robot_data/screwdriver/demos` (or the session folder of the GUI).
2. **Each demo, in order:**
   - the check is `[PASS]` (a `[FAIL]`: look at what failed, usually a gap or a slow rate);
   - **Images:** scrub the slider: the screwdriver is visible in both cameras, the gripper is **open at the start**
     and **released at the end**;
   - **robot_joint_pos / robot_gripper_pos:** smooth curves, no jumps, no long still stretch in the middle.
3. **Label:** **✔ Success** if the screwdriver ended in the holder, **✖ Failure** if not.
4. **Delete / Reject Demo** a demo that would teach the wrong thing (starts with the gripper closed, a long pause,
   a camera that froze).
5. **Filter → Unlabelled:** label what is left until the list is empty.
6. Optional: **Playback** with the UR5 URDF (fixed frame `base`) to watch the arm move.
7. **Check from the terminal** and keep a record of the labels:
   ```bash
   relay-d-label list ~/robot_data/screwdriver/demos            # 42 demos: 38 success, 4 failure, 0 unlabelled
   relay-d-label export ~/robot_data/screwdriver/demos --format csv --output ~/robot_data/screwdriver/labels.csv
   ```
   Fix one label without the GUI:
   `relay-d-label set ~/robot_data/screwdriver/demos/<demo>.h5 --outcome failure --note "dropped in the holder"`.

## How each page works

### 4.1 Open a session and watch a demo

**Review** opens the current session (else the recordings folder). **Choose Session Folder** opens another,
**Refresh** rereads it. Each demo shows its check result (`[PASS]` / `[WARN]` / `[FAIL]`).

The **Data** tab shows the check of the selected demo, one button per recorded stream (a plot) or the cameras
(images), and a slider to scrub through the frames.

![Review, a demo](../../img/screenshots/tutorial/04_review_demo.png)

**Terminal:** each demo and its label:

```bash
relay-d-label list recordings/                 # every demo (files and folders, searched recursively), its label, the counts
```

### 4.2 Label: success / failure

Select a demo → **✔ Success**, **✖ Failure** or **Clear**. The label shows in the list.

![Review, labelled](../../img/screenshots/tutorial/04_review_labelled.png)

**Terminal:**

```bash
relay-d-label set rec.h5 --outcome success                     # a file with one demo
relay-d-label set rec.h5::demo_1 --outcome failure --reason timeout --note "object slipped"
relay-d-label set rec.h5 --outcome none                        # remove the label
relay-d-label export recordings/ --format csv --output labels.csv
```

**How a failure ended** (`--reason`):
- `failure`: it really failed (terminal);
- `timeout`, `operator_stop`, `safety_stop`: **stopped before the end**. Not terminal: RL must not learn that those
  states are hopeless.

A label set automatically (by a script or a check) never replaces one set by a person unless `--force`.

### 4.3 Filter and delete

The filter shows **All demos / Success / Failure / Unlabelled**. **Delete / Reject Demo** removes the selected
demo's file (asks first if *Ask before deleting / stopping* is on).

![Review, filter on success](../../img/screenshots/tutorial/04_review_filter_success.png)

**Terminal:** `relay-d-label list` shows the counts; delete a demo with `rm`, or from Python with
`AppAPI.delete_demo(path)`.

### 4.4 Playback in RViz

The **Playback** tab replays the demo on the robot model: pick the URDF / xacro file (or a robot description
topic) and the fixed frame → **Play / Pause / Stop**. It starts `robot_state_publisher` and `rviz2`, so it needs ROS
and a display.

![Review, playback](../../img/screenshots/tutorial/04_review_playback.png)

**Terminal:** GUI only.
