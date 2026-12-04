"""SAC for the residual actor (needs torch: the rl environment, relay-d-rl env).

The actor sees the state (the base policy's vector observations + its action a_base) and gives a correction
delta = max_delta * tanh(.) per action column, so it can never move further than max_delta from the base policy.
Its mean starts at exactly 0 (zero last layer): before learning, the robot runs the imitation policy unchanged.
Actions are kept normalised (delta / max_delta, in [-1, 1]) inside the networks.
"""

import json
import os
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOG_STD_MIN, LOG_STD_MAX, LOG_STD_INIT = -5.0, 0.0, -2.0  # exploration starts at ~13% of max_delta
NORM_CLIP = 10.0  # a column nearly constant in the demos (std ~0) must not blow up when episodes differ


def _mlp(inp: int, out: int, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.body = _mlp(state_dim, 2 * action_dim, hidden)
        last = self.body[-1]
        nn.init.zeros_(last.weight)  # mean 0: delta 0 before learning
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[action_dim:] = LOG_STD_INIT
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))

    def normalise(self, state: torch.Tensor) -> torch.Tensor:
        return ((state - self.state_mean) / self.state_std).clamp(-NORM_CLIP, NORM_CLIP)

    def forward(self, state: torch.Tensor, explore: bool = True):
        """(normalised action in [-1, 1], its log-probability)."""
        mean, log_std = self.body(self.normalise(state)).chunk(2, dim=-1)
        if not explore:
            return torch.tanh(mean), None
        std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        u = mean + std * torch.randn_like(mean)
        logp = (-0.5 * ((u - mean) / std) ** 2 - std.log() - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)  # tanh correction
        return torch.tanh(u), logp


class Critic(nn.Module):
    """Two Q networks (the smaller one is used: clipped double Q)."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.q1, self.q2 = _mlp(state_dim + action_dim, 1, hidden), _mlp(state_dim + action_dim, 1, hidden)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class SAC:
    def __init__(self, state_dim: int, action_dim: int, device: str = "cpu", lr: float = 3e-4, gamma: float = 0.99,
                 tau: float = 0.005, hidden: int = 256):
        self.device, self.gamma, self.tau = torch.device(device), gamma, tau
        self.actor = Actor(state_dim, action_dim, hidden).to(self.device)
        self.critic = Critic(state_dim, action_dim, hidden).to(self.device)
        self.target = Critic(state_dim, action_dim, hidden).to(self.device)
        self.target.load_state_dict(self.critic.state_dict())
        self.log_alpha = torch.zeros((), device=self.device, requires_grad=True)
        self.target_entropy = -float(action_dim)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)

    def set_state_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.actor.state_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.actor.state_std.copy_(torch.as_tensor(np.maximum(std, 1e-6), dtype=torch.float32))

    def _norm(self, s):
        return self.actor.normalise(s)

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """One gradient step on a batch of transitions: state, action (normalised), reward, next_state, done."""
        b = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device) for k, v in batch.items()}
        s, a, r, s2, d = b["state"], b["action"], b["reward"], b["next_state"], b["done"]
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor(s2)
            q_next = torch.min(*self.target(self._norm(s2), a2)) - alpha * logp2
            y = r + self.gamma * (1 - d) * q_next
        q1, q2 = self.critic(self._norm(s), a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad()
        critic_loss.backward()
        self.opt_critic.step()

        a_new, logp = self.actor(s)
        actor_loss = (alpha * logp - torch.min(*self.critic(self._norm(s), a_new))).mean()
        self.opt_actor.zero_grad()
        actor_loss.backward()
        self.opt_actor.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target.parameters(), strict=True):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        return {"critic": critic_loss.item(), "actor": actor_loss.item(), "alpha": alpha.item()}


# --- actor versions on disk: actor_00001.pt, ... + latest.json (written last, so a reader never sees half a file)


def save_actor(folder: str, actor: Actor, version: int, meta: Dict) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"actor_{version:05d}.pt")
    torch.save({"state_dict": actor.state_dict(), "state_dim": actor.state_mean.numel(),
                "action_dim": actor.body[-1].out_features // 2, "meta": meta}, path + ".partial")
    os.replace(path + ".partial", path)
    with open(os.path.join(folder, "latest.json.partial"), "w") as f:
        json.dump({"version": version, "file": os.path.basename(path), **meta}, f)
    os.replace(os.path.join(folder, "latest.json.partial"), os.path.join(folder, "latest.json"))
    return path


def latest_version(folder: str) -> Optional[Dict]:
    try:
        with open(os.path.join(folder, "latest.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_actor(folder: str, device: str = "cpu"):
    """(actor, version) of the latest version in ``folder``, or (None, 0) when there is none yet."""
    latest = latest_version(folder)
    if latest is None:
        return None, 0
    data = torch.load(os.path.join(folder, latest["file"]), map_location=device, weights_only=False)
    actor = Actor(data["state_dim"], data["action_dim"]).to(device)
    actor.load_state_dict(data["state_dict"])
    actor.eval()
    return actor, int(latest["version"])
