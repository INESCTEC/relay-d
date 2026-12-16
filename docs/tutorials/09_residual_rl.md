# 9. Residual RL

[← 8. Measure and improve](08_measure.md) · [Tutorials](README.md)

A small **residual actor** adds a correction δ to the imitation policy's action, and SAC learns it from real
episodes (the reward is the success / failure label) and from the demos:
- **bounded:** `|δ| ≤ max_delta` per action column;
- **starts at exactly 0:** before any learning the robot does what the imitation policy does;
- **under every safety limit:** `max_step` and the robot's own limits still apply to policy + δ.

It needs: a trained policy (tutorial 6), its demos prepared (tutorial 8.2), and robot-side episodes.

## Real case: start to end

1. **The base policy** passes tutorial 8 (a success rate you measured) and you have its **robomimic dataset**
   (tutorial 5: `prepare` reads robomimic, also for an ACT policy).
2. **The rl environment:** RL → **Set up rl environment** (once, a few GB), or `relay-d-rl env`. Then
   `relay-d-rl env --status` → *ready*.
3. **Measure the start pose:** put the arm at the start of the task and read it:
   `ros2 topic echo --once /joint_states` (the robot's joint order).
4. **Write `task.yaml`** (`~/robot_data/screwdriver/task.yaml`), **without** the `residual` section yet:
   ```yaml
   task: screwdriver_place
   instruction: put the screwdriver in the holder
   acquisition_config: config/acquisition_config.yaml
   base_policy:
     checkpoint: datasets/screwdriver_lerobot/training_runs/<run>/checkpoints/last/pretrained_model
     obs_config: datasets/screwdriver_lerobot/action_dispatcher/obs_config.yaml
   episode: {max_seconds: 20, start_joints: [1.75, -1.78, -0.10, -1.54, -1.57, -0.11]}
   safety: {max_tcp_force_n: 35, workspace_min: [-0.70, -0.40, 0.02], workspace_max: [-0.30, 0.40, 0.40]}
   ```
   Or let Relay-D write it from the training dataset and the checkpoint (start pose, time limit, `episode.end`,
   `residual`; it runs step 6 too): `relay-d-rl task --dataset datasets/screwdriver_lerobot/<dataset folder>
   --checkpoint <pretrained_model> --output task.yaml`. Review it; comment out `residual:` for steps 5–6.
5. **Episodes with δ = 0 first** (robot side, below): ~10 episodes to check the reset to the start pose, the labels
   (S / F), the timeout and the safety stops. RL → Report on `episodes/` shows them.
6. **The demos as learner data:**
   `relay-d-rl prepare --dataset datasets/screwdriver_robomimic/screwdriver.h5 --checkpoint <pretrained_model>`.
7. **Add the `residual` section** to `task.yaml`:
   ```yaml
   residual:
     # max_delta: auto (default) is small; a number or one per column also works
     folder: rl/
     offline: [datasets/screwdriver_robomimic/screwdriver.prepare.h5]
     eval_every: 5
   ```
8. **RL → Choose task.yaml...** → the line under it shows `max_delta auto, folder .../rl, 1 offline file(s)`.
   *Device* `cuda` (the default) → **Start Learner**. The run appears as *running*; its log shows the pre-training, then
   "actor 1". Only one learner per `residual.folder`: Start refuses while one runs (e.g. the one a robot session
   started), and the robot session reuses yours.
9. **Episodes with the residual** (robot side, the same command as step 5): each uses the newest actor; every 5th
   is an evaluation (no exploration). Correct with a takeover (T) when it is about to fail: it learns from that too.
10. **Watch:** RL → Report on `episodes/` → the success rate; compare the evaluation episodes over time. The learner
    saves a new actor after each episode.
11. **Stop:** **Stop** the learner run (it resumes from where it stopped when started again), quit the session.

**The same in the terminal** (from `~/robot_data/screwdriver`):

```bash
relay-d-rl env --status
relay-d-rl task --dataset datasets/screwdriver_robomimic/screwdriver.h5 --checkpoint <pretrained_model> --output task.yaml
relay-d-rl prepare --dataset datasets/screwdriver_robomimic/screwdriver.h5 --checkpoint <pretrained_model> --device cuda
relay-d-rl learn --task task.yaml --device cuda                    # terminal 3: the learner
ros2 run data_collection_bringup rl_session.py --task task.yaml --output episodes/   # terminal 2: the episodes
relay-d-rl report episodes/
relay-d-train --folder rl/ --list
relay-d-train --folder rl/ --stop <run>
```

## How each page works

### 9.1 The task file

Everything specific to one task is one `task.yaml`: the base policy (checkpoint + `obs_config`), the start pose of
every episode, the time limit, the safety limits, and the `residual` section:

```yaml
task: pick_and_place
instruction: put the cube in the bowl
acquisition_config: acquisition_config.yaml               # paths are relative to this file, ~ allowed
base_policy:
  checkpoint: out/training_runs/<run>/models/model_epoch_2000.pth
  obs_config: out/action_dispatcher/obs_config.yaml
episode:
  max_seconds: 20                                         # then it ends as a timeout (stopped, not terminal)
  start_joints: [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]     # measure it on the robot
safety:
  max_tcp_force_n: 35
residual:
  # max_delta: auto                                       # default: 2% of each action column's range in offline
  folder: rl/                                             # actors/, steps/, episodes/, training_runs/ (the learner)
  offline: [out/dataset.prepare.h5]                       # the demos (relay-d-rl prepare)
  eval_every: 5                                           # every 5th episode: no exploration
```

A missing file or an unknown key is refused before the arm moves.

### 9.2 The rl environment

The actor and the learner need torch. **RL** → **rl environment** shows whether it is built and which Python runs
RL. **Set up rl environment** builds it (a few GB, asks first); once built the button updates it.

**Terminal:**

```bash
relay-d-rl env --status      # ready? which Python runs RL
relay-d-rl env               # build or update it
```

Or set your own interpreter: Settings → Training → *Python for RL*, or `python:` in the `residual` section.

### 9.3 Start and follow the learner

**RL** → **Residual learner** → **Choose task.yaml...** shows the task's residual settings (a task without a
`residual` section cannot start). Set **Device**, **Updates on the demos before actor version 1** and **Updates
per new episode step** → **Start Learner**. **Device** starts at the inference device (Settings → Inference,
`cuda`): on the GPU the learner leaves the CPU to the robot's loop; without CUDA it learns on the CPU. The learner pre-trains on the demos (actor 1), then learns from each
new episode and saves a new actor version each time. It runs at low CPU priority, so the robot's inference keeps
its rate, and it resumes after a crash. The table follows its runs: **Stop**, **Follow log in terminal**, **Open
run folder**.

![RL, learner](../../img/screenshots/tutorial/09_rl_learner.png)

**Terminal:**

```bash
relay-d-rl learn --task task.yaml --device cuda --pretrain 1000 --utd 4
relay-d-train --folder rl/ --list               # the learner is a run like a training
relay-d-train --folder rl/ --stop <run>
```

### 9.4 Watch it improve

Each episode uses the newest actor and explores, except every `eval_every`-th, which runs the actor without
exploration: **watch those**. The label records the actor version. **RL → Report** on the episodes folder (or
`relay-d-rl report episodes/`) gives the success rate of the policy alone (`delta0`) and of each actor version, its
evaluation episodes apart from the exploring ones. To measure one actor, run the robot session in evaluation mode
(`rl_session.py --evaluate`: no learner, so the actor stays the same, no exploration) for 10–20 episodes: the report
then starts with each measured actor's success rate, its likely range (95%), and a verdict against the policy alone
(better / worse / not clearly different yet).

## Robot side

Example, `data_collection_bringup`: `rl_session.py` runs the episodes (start pose, policy + δ, recording, your
label). Run it first **without** the `residual` section: the policy runs unchanged, to check resets, labels and
safety.

```bash
ros2 run data_collection_bringup rl_session.py --task task.yaml --output episodes/
# Space next episode · T take over / give back · S / F success / failure · X discard · H success rate · Q quit
```

**On a real robot:** a small `max_delta`, the force limit on, and watch the evaluation episodes.

**GPU:** the base policy runs on the inference device (Settings → Inference, `cuda`), as in tutorial 7. On the CPU a
camera policy at 320x180 takes ~27 ms a step: with the learner beside it, a 30 Hz loop drops to ~20 Hz. The residual
actor is small and runs on the CPU.
