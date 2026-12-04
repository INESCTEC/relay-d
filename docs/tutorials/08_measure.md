# 8. Measure and improve

[← 7. Run](07_run.md) · [Tutorials](README.md) · Next: [9. Residual RL](09_residual_rl.md)

Record the policy's attempts, label them (tutorial 4, or the robot session's keys) and measure. The success rate
per checkpoint is the number every next step must improve.

## Real case: start to end

1. **Record every attempt** of the policy, labelled (robot side, below): 20 attempts per checkpoint, the
   screwdriver in different places of its area.
   ```bash
   ros2 run data_collection_bringup deploy_policy.py --checkpoint <pretrained_model> \
     --obs-config <dataset>/action_dispatcher/obs_config.yaml \
     --record ~/robot_data/screwdriver/attempts --config ~/robot_data/screwdriver/config/acquisition_config.yaml
   # after Space stops an attempt: S success · F failure · T stopped before the end · X delete
   ```
2. **RL → Report → Choose Folder...** → `~/robot_data/screwdriver/attempts`. The summary: *checkpoint …: 20
   attempts, 9 success, 8 failed, 3 stopped → 53 %*, the time of a success, the peak force. This is the number to
   beat.
3. **Look at the failures** in the table (and in Review): where did they fail? Missed grasp, dropped, hit the
   holder?
4. **Where the policy disagrees with the demos** (terminal only; needs the robomimic dataset):
   ```bash
   relay-d-rl prepare --dataset ~/robot_data/screwdriver/datasets/screwdriver_robomimic/screwdriver.h5 \
     --checkpoint <pretrained_model> --device cuda
   relay-d-rl report ~/robot_data/screwdriver/demos \
     --prepared ~/robot_data/screwdriver/datasets/screwdriver_robomimic/screwdriver.prepare.h5
   ```
   A large disagreement late in the episode (the last tenths) = the place / release phase is not learned yet.
5. **Improve**, one of:
   - **more demos** of the failing situations (tutorial 3);
   - **DAgger:** let the policy run and correct it when it is about to fail (tutorial 7, robot side);
   - **filtered BC:** add the successful attempts to the demos: Data Post Process → add `demos/` **and**
     `attempts/` → *Convert: Successes only*, or
     `relay-d-convert ... --input demos attempts --outcomes success --unlabelled-as exclude`.
6. **Retrain** (tutorial 6), **measure again** (step 1 with the new checkpoint): the report lists both
   checkpoints side by side.
7. **Plateau** (more demos / corrections no longer help): residual RL, tutorial 9.

## How each page works

### 8.1 The report

**RL** → **Report** → **Choose Folder...** with recordings: demos, labelled attempts, corrections, RL episodes.
**Refresh** reads it again.
- **Summary:** attempts per checkpoint (success, failed, stopped, unlabelled → success rate, time of a success,
  peak force, safety stops) and the demos without a checkpoint (teleoperated, corrections).
- **Table:** one row per demo: file, outcome, how it ended, checkpoint, duration, peak force, issues.
- **Suspicious demos:** a pause in the middle (the streams stay still for over 1 s) or much longer than the
  successes. Files that cannot be read are listed.

![RL, report](../../img/screenshots/tutorial/08_rl_report.png)

**Terminal:**

```bash
relay-d-rl report attempts/ demos/              # the same report as text
relay-d-rl report attempts/ --json > report.json
relay-d-rl report demos/ --pause 2.0            # a pause = still for over 2 s
```

### 8.2 Where the policy disagrees with the demos

Replays the policy over a converted dataset and says where its actions differ from the recorded ones (per tenth of
an episode and per action column): where it has not learned the task yet.

**Terminal only:**

```bash
relay-d-rl prepare --dataset out/dataset.h5 --checkpoint <model.pth>       # -> out/dataset.prepare.h5
relay-d-rl report demos/ --prepared out/dataset.prepare.h5
```

The `.prepare.h5` file is also the demo data for residual RL (tutorial 9).

### 8.3 Improve

- **More demos** where the report shows failures.
- **DAgger corrections** (tutorial 7, robot side), converted together with the demos.
- **Filtered BC:** retrain only on what worked, demos + successful attempts:
  - GUI: Data Post Process → **Convert: Successes only** (tutorial 5);
  - terminal: `relay-d-convert --config acquisition_config.yaml --format robomimic --input demos/ attempts/ --outcomes success`.

Then measure again.

## Robot side

Example, `data_collection_bringup`: `deploy_policy.py ... --record attempts/ --config acquisition_config.yaml`
records each attempt; after **Space** stops it, **S** success / **F** failure / **T** stopped before the end /
**X** delete. The label, duration, checkpoint, peak force and safety stops go into the recording.
