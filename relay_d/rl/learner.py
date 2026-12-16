"""The residual learner (SAC), run in the rl environment: python -m relay_d.rl.learner ... (relay-d-rl learn starts it
as a run). It keeps going while the robot runs episodes:
  1. pre-trains on the demos (prepare files, ``--offline``) for ``--pretrain`` updates, then saves actor version 1;
  2. watches ``--online`` for new episode files (relay_d.rl.buffer.build_episode) and does ``--utd`` updates per new
     transition, half of each batch from the demos and half from the episodes (RLPD-style), then saves a version.
Versions go to ``--actor-dir`` (actor_NNNNN.pt + latest.json); the residual node loads the newest at each episode.
``learner.pt`` there holds everything needed to resume after a crash.
"""

import argparse
import glob
import os
import sys
import time
from typing import Dict

import numpy as np

from relay_d.rl.buffer import BufferError, state_keys_of, transitions
from relay_d.rl.config import parse_max_delta


def _sample(data, n, rng):
    i = rng.integers(0, len(data["state"]), n)
    return {k: v[i] for k, v in data.items()}


def _batch(offline, online, size, rng):
    if len(online["state"]) and len(offline["state"]):
        half = size // 2
        a, b = _sample(offline, half, rng), _sample(online, size - half, rng)
        return {k: np.concatenate([a[k], b[k]]) for k in a}
    return _sample(online if len(online["state"]) else offline, size, rng)


def _widths(t: Dict[str, np.ndarray]):
    """(state width, action width) of some transitions: files that differ cannot be trained together."""
    return t["state"].shape[1:], t["action"].shape[1:]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--actor-dir", required=True)
    p.add_argument("--max-delta", type=parse_max_delta, required=True, help="the same as the residual node's")
    p.add_argument("--offline", nargs="*", default=[], help="prepare files of the demos")
    p.add_argument("--online", help="folder the episode files arrive in")
    p.add_argument("--pretrain", type=int, default=1000, help="updates on the demos before version 1")
    p.add_argument("--utd", type=int, default=4, help="updates per new episode transition")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for training: leave the rest to the robot's "
                   "inference (torch's default takes every core)")
    p.add_argument("--poll", type=float, default=2.0, help="seconds between looks at --online")
    p.add_argument("--max-versions", type=int, default=0, help="stop after this many versions (0 = run until stopped)")
    args = p.parse_args(argv)

    import torch

    from relay_d.rl.sac import SAC, save_actor

    torch.set_num_threads(max(1, args.threads))
    if args.device.startswith("cuda") and not torch.cuda.is_available():  # the default on a machine without a GPU
        print(f"--device {args.device}: CUDA is not available here, learning on the CPU", flush=True)
        args.device = "cpu"

    rng = np.random.default_rng(0)
    offline = transitions(args.offline, args.max_delta)
    keys = state_keys_of(args.offline)
    seen, skipped, online = [], set(), transitions([], args.max_delta)
    resume = os.path.join(args.actor_dir, "learner.pt")
    sac, version, updates = None, 0, 0
    if os.path.exists(resume):
        state = torch.load(resume, map_location=args.device, weights_only=False)
        sac = SAC(state["state_dim"], state["action_dim"], args.device)
        for name in ("actor", "critic", "target"):
            getattr(sac, name).load_state_dict(state[name])
        sac.log_alpha.data.fill_(state["log_alpha"])
        version, updates = state["version"], state["updates"]
        seen = [f for f in state["seen"] if os.path.exists(f)]  # an episode file deleted since: leave it out
        online = transitions(seen, args.max_delta)
        print(f"Resumed at version {version} ({updates} updates, {len(seen)} episodes)", flush=True)

    def save(note):
        nonlocal version
        version += 1
        meta = {"max_delta": args.max_delta, "updates": updates, "episodes": len(seen), "note": note}
        save_actor(args.actor_dir, sac.actor, version, meta)
        torch.save({"state_dim": sac.actor.state_mean.numel(), "action_dim": sac.actor.body[-1].out_features // 2,
                    "actor": sac.actor.state_dict(), "critic": sac.critic.state_dict(),
                    "target": sac.target.state_dict(), "log_alpha": float(sac.log_alpha), "version": version,
                    "updates": updates, "seen": seen}, resume + ".partial")
        os.replace(resume + ".partial", resume)
        print(f"Actor version {version}: {note}; {updates} updates, {len(offline['state'])} demo + "
              f"{len(online['state'])} episode transitions ({len(seen)} episodes)", flush=True)

    def train(n):
        nonlocal updates
        last = {}
        for _ in range(n):
            last = sac.update(_batch(offline, online, args.batch, rng))
            updates += 1
        return last

    while True:
        found = sorted(set(glob.glob(os.path.join(args.online, "*.h5"))) - set(seen) - skipped) if args.online else []
        new = []
        ref = offline if len(offline["state"]) else online
        widths = _widths(ref) if len(ref["state"]) else None  # every file must fit them: they are trained together
        for f in found:
            try:
                file_keys = state_keys_of([f])
                if keys is not None and file_keys != keys:
                    raise BufferError(f"its state {file_keys} is not the demos' {keys}")
                file_widths = _widths(transitions([f], args.max_delta))
                if widths is not None and file_widths != widths:
                    raise BufferError(f"its (state, action) widths {file_widths} are not the others' {widths}")
            except (BufferError, OSError, KeyError, ValueError) as e:  # a bad file must not stop the learning
                print(f"Skipped episode file {f}: {e}", flush=True)
                skipped.add(f)
                continue
            keys, widths = keys or file_keys, widths or file_widths
            new.append(f)
        if new:
            seen += new
            online = transitions(seen, args.max_delta)
        data = offline if len(offline["state"]) else online
        if sac is None and len(data["state"]):
            both = np.concatenate([x["state"] for x in (offline, online) if len(x["state"])])
            sac = SAC(both.shape[1], data["action"].shape[1], args.device)
            sac.set_state_stats(both.mean(axis=0), both.std(axis=0))
            if len(offline["state"]):
                losses = train(args.pretrain)
                save(f"pre-trained on {len(args.offline)} demo file(s), critic loss {losses['critic']:.4f}")
        if sac is not None and new:
            steps = sum(len(transitions([f], args.max_delta)["state"]) for f in new)
            losses = train(args.utd * steps)
            save(f"+{len(new)} episode(s), {steps} steps, critic loss {losses['critic']:.4f}")
        if args.max_versions and version >= args.max_versions:
            return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
