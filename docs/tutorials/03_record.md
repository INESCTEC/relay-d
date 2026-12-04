# 3. Record demos

[← 2. Config](02_config.md) · [Tutorials](README.md) · Next: [4. Review and label](04_review_and_label.md)

Needs a loaded config (tutorial 2): without one, **Start Recording** opens the Config page instead.

## Real case: start to end

1. **Robot up** in recording mode, **config loaded** (Import → **Insert** `acquisition_config.yaml`).
2. **Start Recording:** every view moves, both cameras near 30 FPS, the gripper value changes when it closes. A
   frozen view: **Restart Subscribers**; still frozen: check the cable / driver (cameras directly on the PC, not
   behind a USB hub).
3. **One test demo:** **Start Record**, move a little, **Stop Record**. The check must pass (rate, gaps). Then
   delete it on the Review page.
4. **Set the scene for each demo:** arm at the home pose, **gripper open**, screwdriver somewhere in its ~20×20 cm
   area (vary it between demos).
5. **Record:** **Start Record** → teleoperate: approach, grasp, lift, place it in the holder, **release**, back off →
   **Stop Record**.
6. **After Stop:** read the check; answer **Success / Failure** if asked (a demo where the screwdriver fell is a
   failure: keep it labelled, do not train on it).
7. **Repeat** for 30–50 demos with the same strategy. One session folder per sitting is fine; keep one task per
   recordings folder.
8. **Done:** the demos are in `~/robot_data/screwdriver/<date>_<time>_Recording/*.h5`.

**In this setup the teleop's keys (clutch, gripper) live in `record_teleop.py`**, which records with the same
recorder (`AppAPI`), so the demos are usually recorded there and the GUI is used for steps 2–3:

```bash
ros2 run data_collection_bringup record_teleop.py --input keyboard \
  --config ~/robot_data/screwdriver/config/acquisition_config.yaml --output ~/robot_data/screwdriver/demos
# per demo: hold the tool at the start → Space (clutch) → R (record) → task, G to grip / release → S (save) → Space
# X discards the demo being recorded, D D deletes the last saved one
```

## How each page works

### 3.1 Live views

**Start Recording** shows one live view per input: joint values, TF position and orientation, camera images, each
with its rate and last message time. A config whose topics or TF are not live is refused before anything is
recorded. **Restart Subscribers** reconnects inputs that stopped.

![Record, live views](../../img/screenshots/tutorial/03_record_live.png)

### 3.2 Record a demo

**Start Record** → do the task → **Stop Record**. One `.h5` file per demo, in a session folder
`<recordings folder>/<date>_<time>_Recording/`. Images stream to disk while recording.

![Record, recording](../../img/screenshots/tutorial/03_record_recording.png)

After **Stop**:
- a **check** runs (rate, gaps, sample counts); a failed check is shown at once (the demo is kept, review it in
  tutorial 4);
- with the setting *Ask success / failure after each demo* (Settings → Recording, off by default) the app asks
  **Success / Failure / Later** and stores the answer in the demo.

![Record, after stop](../../img/screenshots/tutorial/03_record_stopped.png)

**Terminal (Python):** there is no recording command: a recording is driven by whoever controls the robot. The
same recorder is in `AppAPI`, for your own scripts:

```python
from relay_d.acquisition.api import AppAPI

api = AppAPI("my_config.yaml", output_dir="recordings/")   # refuses a config whose topics are not live
api.start_spinning()
api.start_recording()
...                                                        # the robot does the task
api.stop_recording()                                       # saves and checks the demo
api.set_outcome(api.last_saved_file(), "success")          # optional label (tutorial 4)
api.shutdown(convert=False)
```

`api.recording_health()` reports the inputs' state, `api.delete_demo(path)` removes a bad demo.

## Robot side

Example, `data_collection_bringup` (teleoperation with a tracked tool, keyboard): `record_teleop.py` uses
`AppAPI` underneath, so its demos are the same files.

```bash
ros2 run data_collection_bringup record_teleop.py --input keyboard \
  --config acquisition_config.yaml --output datasets/my_task
# Space: clutch · R: record · G: gripper · S / X: stop and save / discard · D D: delete the last demo
```

**Good demos:** 30–50, the same strategy each time, small variations of the start pose and the object's place, and
the gripper released before stopping.
