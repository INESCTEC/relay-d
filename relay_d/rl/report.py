"""What the recordings say: success rate per checkpoint, how attempts ended, suspicious demos; for RL episodes
(rl_session) the success rate of the policy alone (delta0) and of each residual actor version, evaluation apart.

Attempts recorded while a policy ran carry their checkpoint in the outcome label's extras (deploy_policy.py --record
writes it); demos without one (teleoperated demos, corrections) are counted apart. Suspicious demos:
  pause   the recorded streams stay still for over ``pause_s`` in the middle of a demo (idle at the very start or
          end is normal and not reported)
  long    over ``long_factor`` x the median duration of the successes
"""

import os
from math import sqrt
from statistics import median
from typing import Dict, Iterable, List, Optional

import h5py
import numpy as np

from relay_d.acquisition import outcomes as oc

STOPPED = ("timeout", "operator_stop", "safety_stop")


def _still_runs(streams: h5py.Group, freq: float, pause_s: float, still: float):
    """(start, length) of interior runs where every stream changes less than ``still`` of its range per step."""
    cols = [np.asarray(ds[()], np.float64).reshape(len(ds), -1) for ds in streams.values()
            if isinstance(ds, h5py.Dataset) and ds.dtype.kind == "f" and len(ds) > 1]
    if not cols:
        return []
    x = np.concatenate(cols, axis=1)
    span = np.ptp(x, axis=0)
    span[span == 0] = np.inf  # a constant column never counts as moving
    moving = (np.abs(np.diff(x, axis=0)) / span > still).any(axis=1)
    runs, start = [], None
    for i, m in enumerate(np.append(moving, True)):
        if not m and start is None:
            start = i
        elif m and start is not None:
            if start > 0 and i < len(moving) and (i - start) / freq >= pause_s:
                runs.append((start, i - start))
            start = None
    return runs


def _demo_row(path: str, name: str, group: h5py.Group, label: oc.Outcome, pause_s: float, still: float) -> Dict:
    meta = group.get("metadata")
    attrs = meta.attrs if isinstance(meta, h5py.Group) else {}
    freq = float(attrs.get("recording_frequency", 0) or 0)
    n = int(attrs.get("total_samples", 0) or 0) or (len(group["timestamps"]) if "timestamps" in group else 0)
    duration = label.extras.get("duration_s") or (float(attrs["duration"]) if "duration" in attrs else
                                                   (n / freq if freq else None))
    issues = []
    if freq and isinstance(group.get("streams"), h5py.Group):
        issues = [f"pause {length / freq:.1f} s at {100 * start / max(n, 1):.0f}%"
                  for start, length in _still_runs(group["streams"], freq, pause_s, still)]
    return {"file": path, "demo": name, "outcome": label.outcome or "unlabelled", "end_reason": label.end_reason,
            "checkpoint": label.extras.get("checkpoint"), "duration_s": round(duration, 2) if duration else None,
            "samples": n, "peak_tcp_force_n": label.extras.get("peak_tcp_force_n"),
            "safety_events": len(label.extras.get("safety_events") or []), "issues": issues,
            # RL episodes (rl_session): delta0 = the policy alone; residual episodes carry the actor and exploration
            "mode": label.extras.get("mode"), "actor_version": label.extras.get("actor_version"),
            "explore": label.extras.get("explore")}


def build(paths: Iterable[str], pause_s: float = 1.0, still: float = 0.002, long_factor: float = 2.0,
          min_eval: int = 5) -> Dict:
    rows = []
    found, unreadable = oc.list_outcomes(paths)  # files h5py cannot open are reported, not silently left out
    for path, name, label in found:
        try:
            with h5py.File(path, "r") as f:
                rows.append(_demo_row(path, name, f["data"][name], label, pause_s, still))
        except OSError:
            unreadable.append(path)
    ok_durations = [r["duration_s"] for r in rows if r["outcome"] == oc.SUCCESS and r["duration_s"]]
    if ok_durations:
        limit = long_factor * median(ok_durations)
        for r in rows:
            if r["duration_s"] and r["duration_s"] > limit:
                r["issues"].append(f"long: {r['duration_s']:.1f} s ({r['duration_s'] / median(ok_durations):.1f}x "
                                   f"the median success)")
    return {"demos": rows, "by_checkpoint": _by_checkpoint(rows), "rl": _by_actor(rows),
            "rl_summary": _summary(rows, min_eval), "unreadable": unreadable,
            "without_checkpoint": _counts([r for r in rows if not r["checkpoint"]])}


def _counts(rows: List[Dict]) -> Dict:
    c = {"total": len(rows), oc.SUCCESS: 0, "failed": 0, "stopped": 0, "unlabelled": 0}
    for r in rows:
        if r["outcome"] == oc.SUCCESS:
            c[oc.SUCCESS] += 1
        elif r["outcome"] == oc.FAILURE:
            c["stopped" if r["end_reason"] in STOPPED else "failed"] += 1
        else:
            c["unlabelled"] += 1
    return c


def _stats(mine: List[Dict]) -> Dict:
    c = _counts(mine)
    labelled = c["total"] - c["unlabelled"]
    ok = [r["duration_s"] for r in mine if r["outcome"] == oc.SUCCESS and r["duration_s"]]
    forces = [r["peak_tcp_force_n"] for r in mine if r["peak_tcp_force_n"] is not None]
    return {**c, "success_rate": round(c[oc.SUCCESS] / labelled, 3) if labelled else None,
            "mean_success_duration_s": round(sum(ok) / len(ok), 2) if ok else None,
            "max_peak_tcp_force_n": max(forces) if forces else None,
            "safety_stops": sum(r["safety_events"] for r in mine)}


def wilson(successes: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    """95% interval of a success rate from n labelled episodes (Wilson: sound for small n and 0 / 100%)."""
    if n <= 0:
        return None
    p, z2 = successes / n, z * z
    centre, half = (p + z2 / (2 * n)) / (1 + z2 / n), z * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def _verdict(actor: List[float], base: Optional[List[float]]) -> str:
    if base is None:
        return "no policy-alone episodes to compare with"
    if actor[0] > base[1]:
        return "better than the policy alone"
    if actor[1] < base[0]:
        return "worse than the policy alone"
    return "not clearly different from the policy alone yet: more episodes narrow it"


def _summary(rows: List[Dict], min_eval: int) -> List[Dict]:
    """Per checkpoint with RL episodes: the policy alone (delta0), and each actor version measured on at least
    ``min_eval`` evaluation episodes (rl_session.py --evaluate: one frozen actor, no exploration). Each with its
    success rate over labelled episodes, its 95% interval and, for the actors, a verdict against the policy alone.
    Actor versions with fewer episodes (the training session's one evaluation episode per version) are left out."""
    out = []
    for ckpt in sorted({r["checkpoint"] or "" for r in rows if r["mode"] in ("delta0", "residual")}):
        mine = [r for r in rows if (r["checkpoint"] or "") == ckpt and r["outcome"] in (oc.SUCCESS, oc.FAILURE)]

        def rate(group):
            ok = sum(r["outcome"] == oc.SUCCESS for r in group)
            return {"episodes": len(group), "success": ok, "success_rate": round(ok / len(group), 3) if group else None,
                    "interval": wilson(ok, len(group))}

        base = rate([r for r in mine if r["mode"] == "delta0"])
        versions = {}
        for r in mine:
            if r["mode"] == "residual" and r["explore"] is False and r["actor_version"] is not None:
                versions.setdefault(int(r["actor_version"]), []).append(r)
        actors = [{"actor_version": v, **rate(g)} for v, g in sorted(versions.items()) if len(g) >= min_eval]
        for a in actors:
            a["verdict"] = _verdict(a["interval"], base["interval"])
        out.append({"checkpoint": ckpt, "policy_alone": base, "actors": actors, "min_eval": min_eval})
    return out


def _by_checkpoint(rows: List[Dict]) -> Dict[str, Dict]:
    return {ckpt: _stats([r for r in rows if r["checkpoint"] == ckpt])
            for ckpt in sorted({r["checkpoint"] for r in rows if r["checkpoint"]})}


def _by_actor(rows: List[Dict]) -> List[Dict]:
    """RL episodes per checkpoint: the policy alone (delta0), then each actor version, evaluation (explore false: the
    number to compare with delta0) before exploring. Episodes without a mode (deploy attempts, demos) are left out."""
    groups = {}
    for r in rows:
        if r["mode"] == "delta0":
            key = (r["checkpoint"] or "", 0, -1, False)
        elif r["mode"] == "residual" and r["actor_version"] is not None:
            key = (r["checkpoint"] or "", 1, int(r["actor_version"]), bool(r["explore"]))
        else:
            continue
        groups.setdefault(key, []).append(r)
    return [{"checkpoint": ckpt, "mode": "residual" if residual else "delta0",
             "actor_version": version if residual else None, "explore": explore if residual else None,
             **_stats(groups[(ckpt, residual, version, explore)])}
            for ckpt, residual, version, explore in sorted(groups)]


def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def format_text(rep: Dict, disagreement: Optional[Dict] = None) -> str:
    lines = []
    if rep["by_checkpoint"]:
        lines.append("Attempts per checkpoint (success rate = successes / labelled attempts)")
        for ckpt, c in rep["by_checkpoint"].items():
            lines.append(f"  {_short(ckpt)}: {c['total']} attempts, {c['success']} success, {c['failed']} failed, "
                         f"{c['stopped']} stopped, {c['unlabelled']} unlabelled -> {_pct(c['success_rate'])}"
                         + (f"; successes take {c['mean_success_duration_s']} s" if c["mean_success_duration_s"] else "")
                         + (f"; peak force {c['max_peak_tcp_force_n']} N" if c["max_peak_tcp_force_n"] is not None else "")
                         + (f"; {c['safety_stops']} safety stops" if c["safety_stops"] else ""))
    def rate(g):
        return (f"{g['success']} of {g['episodes']} = {_pct(g['success_rate'])}  (likely between "
                f"{_pct(g['interval'][0])} and {_pct(g['interval'][1])})") if g["episodes"] else "no episodes yet"

    for summ in rep.get("rl_summary", []):
        lines.append(f"Success rate, {_short(summ['checkpoint'])} (labelled episodes; a timeout or safety stop is not a "
                     "success)")
        lines.append(f"  policy alone:      {rate(summ['policy_alone'])}")
        for a in summ["actors"]:
            lines.append(f"  residual actor {a['actor_version']}: {rate(a)} -> {a['verdict']}")
        if not summ["actors"]:
            lines.append(f"  residual: no actor measured yet (rl_session.py --evaluate, >= {summ['min_eval']} episodes)")
    if rep.get("rl"):
        lines.append("RL episodes in detail (evaluation = no exploration; exploring episodes do not measure the actor)")
        for g in rep["rl"]:
            what = ("policy alone (delta0)" if g["mode"] == "delta0" else
                    f"actor {g['actor_version']}, {'exploring' if g['explore'] else 'EVALUATION'}")
            lines.append(f"  {_short(g['checkpoint'])} {what}: {g['total']} episodes, {g['success']} success, "
                         f"{g['failed']} failed, {g['stopped']} stopped -> {_pct(g['success_rate'])}")
    w = rep["without_checkpoint"]
    if w["total"]:
        lines.append(f"Demos without a checkpoint (teleoperated, corrections): {w['total']} "
                     f"({w['success']} success, {w['failed'] + w['stopped']} failure, {w['unlabelled']} unlabelled)")
    flagged = [r for r in rep["demos"] if r["issues"]]
    lines.append(f"Suspicious demos: {len(flagged)} of {len(rep['demos'])}")
    lines += [f"  {os.path.basename(r['file'])}::{r['demo']} [{r['outcome']}]: {'; '.join(r['issues'])}" for r in flagged]
    if rep["unreadable"]:
        lines.append(f"Could not read: {', '.join(rep['unreadable'])}")
    if disagreement:
        lines.append(f"Policy vs recordings ({_short(disagreement['checkpoint'])}): |action - policy|")
        lines.append("  per tenth of an episode (% of each action's range): "
                     + " ".join(f"{100 * x:.1f}" for x in disagreement["per_tenth"]))
        lines.append("  per action column (its own units):                 "
                     + " ".join(f"{x:.3f}" for x in disagreement["per_column"]))
        for d in disagreement["demos"][:5]:
            lines.append(f"  {d['source'] or d['demo']} [{d['outcome']}]: mean {100 * d['mean']:.1f}%, "
                         f"max {100 * d['max']:.1f}%")
    return "\n".join(lines)


def _short(path: str) -> str:
    parts = os.path.normpath(path).split(os.sep)
    return os.sep.join(parts[-3:]) if len(parts) > 3 else path
