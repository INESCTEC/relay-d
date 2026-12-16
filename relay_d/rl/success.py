"""Success classifier: did the episode succeed, from the last camera frame? It labels RL episodes so the operator only
confirms (or not even that, above a threshold).

Training data: the last frames of labelled recordings (relay-d-label / the RL session's keys). Unlabelled recordings
(teleoperated demos) count as successes, as in conversion. Episodes that were stopped before the end (timeout,
operator stop, safety stop) are left out: their end says nothing about success.

Model: a frozen ImageNet ResNet18 (512 pooled features, no training of the network) and a logistic regression on top.
It learns in seconds from tens of episodes and needs no GPU. Saved as one .npz with the camera it reads.

  relay-d-rl success-train <recordings or folders> --camera image_oak_rgb --output success.npz

Live use: backend "relay_d.rl.success:SuccessWorker" (env "rl") of a SubprocessPolicyRunner; obs {"image": the
camera frame as recorded}, action [P(success)]. Needs torch and torchvision (the rl environment).
"""

import argparse
import sys
from typing import List, Tuple

import numpy as np

FAILURE_LABEL, SUCCESS_LABEL = 0, 1
L2 = 1.0  # weight decay of the logistic regression: tens of episodes for 512 features, it must not memorise them


def last_frames(paths: List[str], camera: str, last: int = 3) -> Tuple[List[np.ndarray], np.ndarray, List[str], str]:
    """(frames (H, W, 3) uint8 as recorded, labels, the episode each frame comes from, the camera's encoding)."""
    import h5py

    from relay_d.acquisition.outcomes import FAILURE, list_outcomes

    rows, _ = list_outcomes(paths)
    frames, labels, groups, encoding = [], [], [], None
    for path, demo, outcome in rows:
        if not outcome.terminal:  # stopped before the end: the last frame shows neither result
            continue
        with h5py.File(path, "r") as f:
            group = f["data"][demo].get(camera)
            if group is None or "images" not in group or len(group["images"]) == 0:
                continue
            enc = str(group.attrs.get("image_encoding", "rgb8"))
            if encoding is not None and enc != encoding:
                raise ValueError(f"{path}: {camera} is {enc}, other recordings {encoding}")
            encoding = enc
            for img in group["images"][-last:]:
                frames.append(np.asarray(img))
                labels.append(FAILURE_LABEL if outcome.outcome == FAILURE else SUCCESS_LABEL)
                groups.append(f"{path}::{demo}")
    if not frames:
        raise ValueError(f"no finished episode in {paths} has a '{camera}' camera")
    return frames, np.asarray(labels), groups, encoding


class Encoder:
    """Frozen ResNet18 (ImageNet): (N, H, W, 3) uint8 -> (N, 512) features."""

    def __init__(self, device: str = "cpu"):
        import torch
        import torchvision

        self.torch, self.device = torch, device
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, images, encoding: str) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(images), 16):
                x = torch.as_tensor(np.stack(images[i:i + 16]), device=self.device)
                if encoding.lower().startswith("bgr"):
                    x = x.flip(-1)
                x = x.permute(0, 3, 1, 2).float() / 255.0
                h, w = x.shape[-2:]  # short side to 224, aspect kept
                size = (224, round(224 * w / h)) if h <= w else (round(224 * h / w), 224)
                x = torch.nn.functional.interpolate(x, size=size, mode="bilinear", antialias=True)
                out.append(self.net((x - self.mean) / self.std).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def fit(features: np.ndarray, labels: np.ndarray, steps: int = 500) -> dict:
    """Logistic regression on centred features with one global scale ({mean, std, w, b}; std is a scalar): a scale per
    feature would blow up the features that barely vary over a few episodes, and any new frame with them."""
    mean, std = features.mean(0), np.float32(features.std() + 1e-6)
    x, y = (features - mean) / std, labels.astype(np.float64)
    w, b = np.zeros(x.shape[1]), 0.0
    pos = max(y.mean(), 1e-3)
    weight = np.where(y == 1, 0.5 / pos, 0.5 / max(1 - pos, 1e-3))  # balanced: failures are rare
    for _ in range(steps):  # plain gradient descent: convex, small
        p = 1 / (1 + np.exp(-(x @ w + b)))
        g = weight * (p - y) / len(y)
        w -= 0.5 * (x.T @ g + L2 * w)
        b -= 0.5 * g.sum()
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "w": w.astype(np.float32),
            "b": np.float32(b)}


def predict(model: dict, features: np.ndarray) -> np.ndarray:
    z = ((features - model["mean"]) / model["std"]) @ model["w"] + model["b"]
    return 1 / (1 + np.exp(-z))


def cross_validate(features: np.ndarray, labels: np.ndarray, groups: List[str], folds: int = 5) -> float:
    """Accuracy with whole episodes held out (their frames are near copies of each other)."""
    episodes = sorted(set(groups))
    rng = np.random.default_rng(0)
    order = {e: i % folds for i, e in enumerate(rng.permutation(episodes))}
    fold = np.array([order[g] for g in groups])
    hits = []
    for k in range(min(folds, len(episodes))):
        test = fold == k
        if test.all() or len(set(labels[~test])) < 2:
            continue
        p = predict(fit(features[~test], labels[~test]), features[test])
        hits += list((p >= 0.5) == (labels[test] == SUCCESS_LABEL))
    return float(np.mean(hits)) if hits else float("nan")


def train(paths: List[str], camera: str, output: str, last: int = 3, device: str = "cpu") -> dict:
    output = output if output.endswith(".npz") else output + ".npz"  # np.savez adds it otherwise
    frames, labels, groups, encoding = last_frames(paths, camera, last)
    n_fail = len({g for g, y in zip(groups, labels) if y == FAILURE_LABEL})
    n_ok = len({g for g, y in zip(groups, labels) if y == SUCCESS_LABEL})
    if not n_fail or not n_ok:
        raise ValueError(f"needs successes and failures: {n_ok} successful and {n_fail} failed episodes")
    features = Encoder(device)(frames, encoding)
    model = fit(features, labels)
    accuracy = cross_validate(features, labels, groups)
    np.savez(output, **model, camera=camera, encoding=encoding, successes=n_ok, failures=n_fail, cv_accuracy=accuracy)
    return {"successes": n_ok, "failures": n_fail, "cv_accuracy": accuracy, "output": output}


class SuccessWorker:
    """Policy-worker backend: obs {"image"} -> [P(success)]."""

    def __init__(self, checkpoint, device="cpu"):
        with np.load(checkpoint) as f:
            self.model = {k: f[k] for k in ("mean", "std", "w", "b")}
            self.camera, self.encoding = str(f["camera"]), str(f["encoding"])
        self.encoder = Encoder(device)
        self.obs_keys, self.action_dim, self.fps, self.chunk_steps = ["image"], 1, None, 0

    def reset(self):
        pass

    def get_action(self, obs):
        features = self.encoder([np.asarray(obs["image"])], self.encoding)
        return predict(self.model, features).astype(np.float32)

    def get_action_chunk(self, obs):
        return self.get_action(obs)[None]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="labelled recordings (.h5) and/or folders, searched recursively")
    p.add_argument("--camera", required=True, help="the recording's camera group, e.g. image_oak_rgb (a scene camera)")
    p.add_argument("--output", required=True, help="the model file (.npz)")
    p.add_argument("--last", type=int, default=3, help="frames per episode from its end")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    try:
        r = train(args.paths, args.camera, args.output, args.last, args.device)
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print(f"Success classifier: {r['successes']} successful + {r['failures']} failed episodes, held-out accuracy "
          f"{100 * r['cv_accuracy']:.0f}% -> {r['output']}")
    if min(r["successes"], r["failures"]) < 10:
        print("Few episodes of one kind: that accuracy says little. Keep the operator confirming (no reward.auto_label) "
              "and train again with more labelled episodes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
