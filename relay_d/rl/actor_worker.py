"""The residual actor as a policy-worker runner (backend "relay_d.rl.actor_worker:ResidualActor", env "rl").

Observations: "state" (the vector the residual node builds: base-policy vector observations + a_base) and
"explore" ([1] = sample, [0] = the mean, for evaluation episodes). get_action returns delta (one value per action
column, |delta| <= max_delta) followed by the actor version that produced it (0 = no actor yet: delta is 0).
reset() loads the newest version the learner saved in the actor folder (the ``checkpoint``).
"""

import numpy as np


class ResidualActor:
    def __init__(self, checkpoint, device="cpu", action_dim=None, max_delta=None):
        if not action_dim or not max_delta:
            raise ValueError("ResidualActor needs action_dim and max_delta (options)")
        import torch

        # one thread: fastest for this small network, and torch's default (every core, spinning) fights the learner
        # and the base policy for the CPU: inference fell to under 1 Hz while the learner trained
        torch.set_num_threads(1)
        self.folder, self.device = checkpoint, device
        self.max_delta = np.asarray(max_delta, dtype=np.float32)  # one value, or one per action column
        self.obs_keys = ["state", "explore"]
        self.action_dim = int(action_dim) + 1  # delta + version
        self.fps, self.chunk_steps = None, 0
        self._actor, self.version = None, 0
        self.reset()

    def reset(self):
        from relay_d.rl.sac import load_actor

        self._actor, self.version = load_actor(self.folder, self.device)

    def get_action(self, obs):
        n = self.action_dim - 1
        if self._actor is None:
            return np.zeros(n + 1, np.float32)
        import torch

        with torch.no_grad():
            state = torch.as_tensor(np.asarray(obs["state"], np.float32)[None], device=self.device)
            a, _ = self._actor(state, explore=bool(np.asarray(obs["explore"]).reshape(-1)[0]))
        delta = a[0].cpu().numpy() * self.max_delta
        return np.append(delta, np.float32(self.version)).astype(np.float32)

    def get_action_chunk(self, obs):
        return self.get_action(obs)[None]
