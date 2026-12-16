"""Inference with a residual actor: a = a_base + delta (python -m relay_d.rl.residual_node, instead of
lfd-inference-node). The base policy and the actor each run in their own worker (the actor in the rl environment).

Services, for the robot's RL session:
  /rl/start_episode (SetBool, data = explore): both policies reset at the next tick, the actor loads its newest
                    version, the step log starts empty. explore false = the actor's mean (evaluation episodes).
  /rl/end_episode   (SetBool): the step log is saved as <log-dir>/segment_<time>.npz; its path is the reply's message.
Each logged step: ROS time, state (what the actor saw), a_base, delta, actor version (relay_d.rl.buffer reads it).
The dispatcher's limits and max_step, and the robot's own safety, still apply to a_base + delta.
"""

import argparse
import collections
import os
import sys
import threading

import numpy as np

from relay_d.dispatch.api import InferenceSession
from relay_d.rl.buffer import state_keys
from relay_d.rl.config import parse_max_delta

MAX_ROWS = 200_000  # ~1.8 h at 30 Hz: the log between episodes must not grow without end


class ResidualSession(InferenceSession):
    def __init__(self, actor_dir: str, max_delta: float, log_dir: str, rl_python=None, **kwargs):
        super().__init__(**kwargs)
        try:
            if self._chunked:
                raise ValueError("a residual needs one action per tick: remove the trajectory: entries of the "
                                 "action config")
            from relay_d.dispatch.remote_runner import SubprocessPolicyRunner

            self.actor = SubprocessPolicyRunner(
                backend="relay_d.rl.actor_worker:ResidualActor", checkpoint=actor_dir, env="rl",
                python_executable=rl_python, options={"action_dim": self.model.action_dim, "max_delta": max_delta})
        except BaseException:
            super().close()
            raise
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self._init_episode_log()
        from std_srvs.srv import SetBool

        self.obs_node.create_service(SetBool, "/rl/start_episode", self._on_start)
        self.obs_node.create_service(SetBool, "/rl/end_episode", self._on_end)

    def _init_episode_log(self) -> None:
        self._lock = threading.Lock()
        self._rows = collections.deque(maxlen=MAX_ROWS)
        self._explore, self._pending, self._keys = True, None, None

    # --- services (ROS's thread)
    def _on_start(self, req, res):
        with self._lock:
            self._pending = bool(req.data)
        res.success, res.message = True, "explore" if req.data else "evaluate"
        return res

    def _on_end(self, req, res):
        with self._lock:
            rows, self._rows = list(self._rows), collections.deque(maxlen=MAX_ROWS)
            explore = self._explore
        if not rows:
            res.success, res.message = False, "no steps since the episode started"
            return res
        path = os.path.join(self.log_dir, f"segment_{rows[0][0]}.npz")
        t, state, a_base, delta, version = (np.array(c) for c in zip(*rows, strict=True))
        np.savez(path + ".partial.npz", t_ns=t, state=state, a_base=a_base, delta=delta, version=version,
                 state_keys=np.array(self._keys), explore=np.array(explore))
        os.replace(path + ".partial.npz", path)
        res.success, res.message = True, path
        return res

    # --- the inference loop's thread
    def predict(self, obs=None):
        t_obs = self.obs_node.get_clock().now().nanoseconds  # the step's time: its observation's, before inference
        if obs is None:
            obs = self.get_observation()
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is not None:  # a new episode: no state from the last one, the newest actor
            self.reset()
            self.actor.reset()
            with self._lock:
                self._rows.clear()
                self._explore = pending
        a_base = np.asarray(super().predict(obs), np.float32)
        if self._keys is None:
            self._keys = state_keys(self.model.obs_keys, obs)
        state = np.concatenate([np.asarray(obs[k], np.float32).reshape(-1) for k in self._keys] + [a_base])
        out = self.actor.get_action({"state": state, "explore": np.array([float(self._explore)], np.float32)})
        delta, version = out[:-1], int(out[-1])
        with self._lock:
            self._rows.append((t_obs, state, a_base, delta, version))
        return a_base + delta

    def close(self) -> None:
        actor = getattr(self, "actor", None)
        if actor is not None:
            actor.close()
        super().close()


def main(argv=None):
    from relay_d.dispatch.inference_node import signals_run_the_safe_stop

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="the base (imitation) policy")
    p.add_argument("--obs-config", required=True)
    p.add_argument("--action-config", required=True)
    p.add_argument("--actor-dir", required=True, help="where the learner saves actor versions")
    p.add_argument("--max-delta", type=parse_max_delta, required=True, help="largest correction per action column")
    p.add_argument("--log-dir", required=True, help="where the episodes' step logs go")
    p.add_argument("--rl-python", default=None, help="Python with torch for the actor (default: the rl environment)")
    p.add_argument("--device", default=None, help="the base policy's torch device (default: the infer_device setting, "
                   "as lfd-inference-node: cuda; on the CPU a camera policy can miss the control rate)")
    p.add_argument("--state-keys", default=None, help="lerobot only: comma-separated observations that form "
                   "observation.state, in order (default: read from the dataset the policy was trained on)")
    p.add_argument("--hz", type=float, default=None, help="control rate (default: the rate the policy was trained at, "
                   "else the infer_hz setting)")
    p.add_argument("--exit-with-parent", action="store_true")
    args = p.parse_args(argv)
    state_keys = [k.strip() for k in args.state_keys.split(",")] if args.state_keys else None
    session = ResidualSession(actor_dir=args.actor_dir, max_delta=args.max_delta, log_dir=args.log_dir,
                              rl_python=args.rl_python, checkpoint=args.checkpoint, obs_config=args.obs_config,
                              action_config=args.action_config, device=args.device, state_keys=state_keys)
    try:
        signals_run_the_safe_stop()
        ok = session.run(hz=args.hz, parent_pid=os.getppid() if args.exit_with_parent else None)
    finally:
        session.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
