"""relay-d-rl: analysis before RL (no robot, no RL training yet).

  relay-d-rl report attempts/ demos/                    # success rate per checkpoint, how attempts ended, odd demos
  relay-d-rl prepare --dataset ds.h5 --checkpoint model.pth   # policy replayed over a converted dataset
  relay-d-rl report demos/ --prepared ds.prepare.h5     # ... plus where the policy disagrees with the recordings
  relay-d-rl env [--status]                             # build / check the rl environment (torch, for the actor)

Filtered behaviour cloning needs no command of its own: relay-d-convert --outcomes success, then relay-d-train.
Exit codes: 0 done, 1 refused (the reason is printed), 2 usage error.
"""

import argparse
import json
import os
import sys
from typing import List, Optional

EXIT_OK, EXIT_REFUSED, EXIT_USAGE = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="relay-d-rl", description=__doc__.split("\n\n")[0],
                                 epilog="\n".join(__doc__.split("\n")[2:]), formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("report", help="what the recordings say")
    r.add_argument("paths", nargs="+", help="recordings (.h5) and/or folders, searched recursively")
    r.add_argument("--prepared", help="a prepare file: adds where the policy disagrees with the recordings")
    r.add_argument("--json", action="store_true", help="the report as JSON")
    r.add_argument("--pause", type=float, default=1.0, help="a still stretch longer than this (s) is a pause")
    p = sub.add_parser("prepare", help="replay a policy over a converted dataset")
    p.add_argument("--dataset", required=True, help="robomimic dataset written by relay-d-convert")
    p.add_argument("--checkpoint", required=True, help="robomimic .pth or LeRobot pretrained_model folder")
    p.add_argument("--output", help="default: <dataset>.prepare.h5")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    e = sub.add_parser("env", help="build (or update) the rl environment: torch for the residual actor / learner")
    e.add_argument("--status", action="store_true", help="only say whether it is ready, and which Python runs RL")
    return ap


def _env(args) -> int:
    from relay_d.training import envsetup

    env_dir = envsetup.default_env_dir("rl")
    if not args.status:
        envsetup.start("rl", terminal=False)
        print(f"Building the rl environment in {env_dir} (a few GB, minutes). Follow: {envsetup._paths(env_dir)[0]}")
    print(f"rl environment: {envsetup.status(env_dir)}; RL runs with {envsetup.python_for('rl')}")
    return EXIT_OK


def _report(args) -> int:
    from . import prepare, report

    missing = [p for p in args.paths + ([args.prepared] if args.prepared else []) if not os.path.exists(p)]
    if missing:
        print(f"error: not found: {', '.join(missing)}", file=sys.stderr)
        return EXIT_USAGE
    rep = report.build(args.paths, pause_s=args.pause)
    dis = prepare.disagreement(args.prepared) if args.prepared else None
    if args.json:
        print(json.dumps({**rep, "disagreement": dis}, indent=1, default=str))
    else:
        print(report.format_text(rep, dis))
    return EXIT_OK


def _prepare(args) -> int:
    from . import prepare

    try:
        out = prepare.prepare(args.dataset, args.checkpoint, args.output, args.device, progress=print)
    except prepare.PrepareError as e:
        print(f"refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"Done: {out}  (relay-d-rl report <recordings> --prepared {out})")
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return {"report": _report, "prepare": _prepare, "env": _env}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
