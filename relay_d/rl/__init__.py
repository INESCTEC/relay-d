"""Reinforcement learning on top of an imitation policy (see the design in the robot bringup's RL_DESIGN.md).

So far (step 3): analysis that needs no RL and no robot.
  report.py   what the recordings say: success rate per checkpoint, how attempts ended, suspicious demos,
              and (with a prepare file) where the policy disagrees with the recorded actions
  prepare.py  replay a trained policy over a converted dataset: a_base and delta = action - a_base per step
  cli.py      relay-d-rl report | prepare
Step 4, the episode loop on a robot (with the policy unchanged, delta = 0):
  config.py   task.yaml: everything specific to one task (start pose, time limit, safety, base policy)
  episode.py  phases, timeout, takeover intervals, and the outcome label each end gives (no robot code)
Importing this package needs neither ROS nor torch (the policy runs in its own worker process, as for inference).
"""
