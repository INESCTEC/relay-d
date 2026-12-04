# 6. Train a policy

[← 5. Convert](05_convert.md) · [Tutorials](README.md) · Next: [7. Run](07_run.md)

Trains robomimic (BC-RNN-GMM, BC-Transformer-GMM, Diffusion Policy) or LeRobot (ACT, Diffusion, SmolVLA) on a
converted dataset. Each training library runs in its own Python environment, made by the app.

## Real case: start to end

1. **Train → Choose Folder...** → the `_Lerobot` folder of tutorial 5. The summary: 38 episodes, ~16 000 frames,
   30 fps, 2 cameras.
2. **Policy:** `act`. Parameters for a first run on an 8 GB GPU: steps `10000`, batch size `8`; the hint says how
   many epochs that is. **Augment images while training** on (lighting and framing change between days).
3. **Python environment:** the first time, **Set up lerobot environment** (several GB, a few minutes, its own
   terminal), then **Check environment** → "OK: lerobot found, torch ..., CUDA available".
4. **Start Training** → a terminal window shows the log; the run appears in **Runs** as *running*.
5. **Follow it:** the loss must go down (it reached ~0.1 from ~7 in our runs). **Follow log in terminal** reopens
   the log; **Open run folder** shows the checkpoints.
6. **Finished:** the policy is
   `training_runs/<run>/checkpoints/last/pretrained_model/`: that folder is what you run (tutorial 7).
7. **Before the robot:** check that it learned the task and not the trajectories. Train once more leaving one demo
   out of the dataset and compare its predictions with that demo; a policy worse than "stand still" on the unseen
   demo needs more (and more varied) demos.

**The same in the terminal:**

```bash
cd ~/robot_data/screwdriver/datasets/screwdriver_lerobot
relay-d-train --folder . --format lerobot --policy act --steps 10000 --batch-size 8 --augment --dry-run   # look first
relay-d-train --folder . --format lerobot --policy act --steps 10000 --batch-size 8 --augment
relay-d-train --folder . --list
tail -f training_runs/<run>/train.log
relay-d-train --folder . --stop <run>                                  # if needed
```

## How each page works

### 6.1 Dataset, policy and parameters

**Train** → **Choose Folder...**: the folder written by Data Post Process (or the dataset itself). The summary
shows episodes and frames. Pick the **Policy**; the main parameters follow it (epochs or steps, batch size,
learning rate, sequence length, checkpoint interval, seed, device). The hint below them says how many batches per
epoch that gives. **Augment images while training** adds random crop / colour changes (fewer demos needed);
**extra arguments** go to the training command as written.

![Train, form](../../img/screenshots/tutorial/06_train_form.png)

**Python environment:** the Python that has the training library.
- **Set up ... environment** builds one (several GB, torch with CUDA) in `~/.relayd/envs/<library>` and uses it;
  **Use ...** picks an already built one.
- **Check environment** imports the library and says whether CUDA is available.
- **Browse...** picks your own interpreter instead.

**Terminal:**

```bash
relay-d-train --folder out/ --policy bc_rnn_gmm --epochs 2000 --batch-size 16 --device cuda --augment --dry-run   # print the command only
relay-d-train --folder out/ --format lerobot --policy act --steps 100000
relay-d-train --folder out/ --python ~/.relayd/envs/robomimic/bin/python   # a given interpreter
```

The environment itself is built from the GUI (the command uses the one it made, or `--python`).

### 6.2 Start and follow runs

**Start Training** checks the environment, then starts the run in a terminal window (or in the background:
Settings → Training). Runs keep going when the app is closed. The **Runs** table follows them from disk:
**Stop**, **Follow log in terminal**, **Open run folder**.

![Train, runs](../../img/screenshots/tutorial/06_train_runs.png)

**Terminal:**

```bash
relay-d-train --folder out/ --list                # runs and their status
relay-d-train --folder out/ --stop <run>          # its folder name or path
tail -f out/training_runs/<run>/train.log
```

**Where the checkpoint is:** `out/training_runs/<run>/`; robomimic writes `models/model_epoch_*.pth`, LeRobot
`checkpoints/<step>/pretrained_model/`.
