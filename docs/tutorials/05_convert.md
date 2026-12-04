# 5. Convert to a training dataset

[← 4. Review and label](04_review_and_label.md) · [Tutorials](README.md) · Next: [6. Train](06_train.md)

Turns recordings into a **robomimic** (`.h5`) or **LeRobot** (folder with videos) dataset, plus the files the
policy needs at run time. No ROS or display needed.

## Real case: start to end

1. **Data Post Process.** *Config: from Config page* (the loaded `acquisition_config.yaml`), else **Load
   Config...** it. *Options* shows `postprocess_config.yaml` (found next to the config: `images.size [320, 180]`).
2. **Output Format:** **LeRobot** to train ACT (tutorial 6), **RoboMimic** for BC-RNN / Diffusion Policy and for
   `relay-d-rl prepare` (tutorials 8–9). Convert both if you will do RL.
3. **Add folder...** → `~/robot_data/screwdriver/demos`.
4. **Convert:** *Successes only* (the failures stay recorded, but do not teach); *Unlabelled demos:* leave out.
5. **Pre-check:** every demo `✔ converts`, ~30 Hz, recorded with `acquisition_config.yaml`; the summary says how
   many will be converted. **Output** shows 2 cameras at 320×180 and a 7-value action.
6. **Convert N demos** → `~/robot_data/screwdriver/<date>_<time>_Lerobot/` with the dataset,
   the configs used and `action_dispatcher/` (`obs_config.yaml` with `resize: [320, 180]`, `action_config.yaml`).
7. **Next:** tutorial 6 with that folder.

**The same in the terminal** (on the robot PC or a training server):

```bash
cd ~/robot_data/screwdriver
relay-d-convert --config config/acquisition_config.yaml --format lerobot --input demos \
  --outcomes success --unlabelled-as exclude --check                 # the pre-check
relay-d-convert --config config/acquisition_config.yaml --format lerobot --input demos \
  --outcomes success --unlabelled-as exclude --output datasets/screwdriver_lerobot
relay-d-convert --config config/acquisition_config.yaml --format robomimic --input demos \
  --outcomes success --unlabelled-as exclude --output datasets/screwdriver_robomimic/screwdriver.h5
```

## How each page works

### 5.1 Choose what to convert

**Data Post Process**:
1. **Config:** the one loaded on the Config page, or **Load Config...** for another (the one the demos were
   recorded with). **Generate Defaults...** writes the templates.
2. **Options:** `postprocess_config.yaml` next to the config is loaded automatically, or **Load Options...**.
   It holds the train / validation split, the LeRobot task text, robot type and video settings, and
   `images.size` (resize every camera, e.g. `[320, 180]`).
3. **Output Format:** RoboMimic or LeRobot.
4. **Recordings:** **Add files...**, **Add folder...** (recursive), **Remove selected**, **Clear**.
5. **Convert:** all demos, successes only or failures only; **Unlabelled demos:** count as success, count as
   failure or leave out.

The **Pre-check** table says, per demo, its samples, rate, the config it was recorded with and whether it converts
(with its label). **Output** previews the dataset's keys and shapes.

![Data Post Process, pre-check](../../img/screenshots/tutorial/05_convert_precheck.png)

**Terminal:** the pre-check is `--check` (writes nothing):

```bash
relay-d-convert --config acquisition_config.yaml --format robomimic --input recordings/ --check
```

### 5.2 Convert

**Convert N demos**. The dataset goes to a new folder in the recordings folder
(`<date>_<time>_Robomimic/` or `_Lerobot/`) with the configs used and `action_dispatcher/` (`obs_config.yaml`,
an `action_config.yaml` template, `inference_script.py`), which running the policy needs.

**Terminal:**

```bash
relay-d-convert --config acquisition_config.yaml --format robomimic --input recordings/ --output out/dataset.h5
relay-d-convert --config acquisition_config.yaml --format lerobot   --input recordings/ --output my_lerobot_dataset
```

| GUI | Option |
|---|---|
| Load Options... | `--options postprocess_config.yaml` (default: one next to `--config`) |
| Convert: successes only | `--outcomes success` |
| Unlabelled demos | `--unlabelled-as success\|failure\|exclude` |
| `images.size` in the options | `--image-size 320x180` (overrides it) |
| LeRobot task text | `--task "put the cube in the bowl"` |

**Things to know:**
- **Actions** are the next measured value of the action streams (`action[t] = stream[t+1]`).
- **Rewards / dones** come from the labels: a success gets reward 1 at its last step; LeRobot gets `next.reward` /
  `next.done` columns.
- **Image size:** smaller images train faster and need less GPU memory; the same resize is applied live when the
  policy runs (`resize` in `obs_config.yaml`).
