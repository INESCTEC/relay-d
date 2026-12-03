"""Reinforcement learning on top of an imitation policy (see the design in the robot bringup's RL_DESIGN.md).

So far (step 3): analysis that needs no RL and no robot.
  report.py   what the recordings say: success rate per checkpoint, how attempts ended, suspicious demos,
              and (with a prepare file) where the policy disagrees with the recorded actions
  prepare.py  replay a trained policy over a converted dataset: a_base and delta = action - a_base per step
  cli.py      relay-d-rl report | prepare
Importing this package needs neither ROS nor torch (the policy runs in its own worker process, as for inference).
"""
