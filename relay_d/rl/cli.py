"""relay-d-rl: analysis before RL (no robot, no RL training yet).

  relay-d-rl report attempts/ demos/                    # success rate per checkpoint, how attempts ended, odd demos
  relay-d-rl prepare --dataset ds.h5 --checkpoint model.pth   # policy replayed over a converted dataset (or LeRobot folder)
  relay-d-rl report demos/ --prepared ds.prepare.h5     # ... plus where the policy disagrees with the recordings
  relay-d-rl success-train attempts/ --camera image_oak_rgb --output success.npz   # label episodes from the camera
  relay-d-rl env [--status]                             # build / check the rl environment (torch, for the actor)
  relay-d-rl learn --task task.yaml                     # start the residual learner (a run: relay-d-train --list)
  relay-d-rl task --dataset ds.h5 --checkpoint model.pth   # write task.yaml from the dataset and its demos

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
    r.add_argument("--min-eval", type=int, default=5, help="residual RL: an actor version enters the success-rate "
                   "summary with at least this many evaluation episodes (rl_session.py --evaluate)")
    p = sub.add_parser("prepare", help="replay a policy over a converted dataset")
    p.add_argument("--dataset", required=True, help="dataset written by relay-d-convert: robomimic .h5 or LeRobot folder (the policy's own training "
                   "dataset is best: same frames, state order read from it)")
    p.add_argument("--checkpoint", required=True, help="robomimic .pth or LeRobot pretrained_model folder")
    p.add_argument("--output", help="default: <dataset>.prepare.h5")
    p.add_argument("--state-keys", help="lerobot only: comma-separated observations that form observation.state, in "
                   "order, when the policy's training dataset is not on this PC (else the obs_config order is guessed)")
    p.add_argument("--device", default=None, choices=["cpu", "cuda"], help="torch device (default: the infer_device setting, cuda)")
    st = sub.add_parser("success-train", help="train the success classifier (last camera frame -> success) from "
                        "labelled recordings; runs in the rl environment")
    st.add_argument("paths", nargs="+", help="labelled recordings (.h5) and/or folders, searched recursively")
    st.add_argument("--camera", required=True, help="the recording's camera group, e.g. image_oak_rgb")
    st.add_argument("--output", required=True, help="model file (.npz); task.yaml reward.success_model points to it")
    st.add_argument("--last", type=int, default=3, help="frames per episode from its end")
    st.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    learn = sub.add_parser("learn", help="start the residual learner for a task (task.yaml with a residual section)")
    learn.add_argument("--task", required=True)
    learn.add_argument("--device", default=None, choices=["cpu", "cuda"], help="torch device (default: the infer_device setting, cuda)")
    learn.add_argument("--pretrain", type=int, default=1000, help="updates on the demos before actor version 1")
    learn.add_argument("--utd", type=int, default=4, help="updates per new episode step")
    learn.add_argument("--terminal", action="store_true", help="show it in a terminal window")
    t = sub.add_parser("task", help="write a task.yaml from a converted dataset, its demos and the policy trained on it")
    t.add_argument("--dataset", required=True, help="dataset written by relay-d-convert: robomimic .h5 or LeRobot folder")
    t.add_argument("--checkpoint", required=True, help="robomimic .pth or LeRobot pretrained_model folder")
    t.add_argument("--output", help="default: task.yaml next to the dataset")
    t.add_argument("--task", help="task name (default: the dataset's name)")
    t.add_argument("--instruction", help="default: the task name")
    t.add_argument("--prepared", help="an existing prepare file to use (default: <dataset>.prepare.h5, made if missing)")
    t.add_argument("--device", default=None, choices=["cpu", "cuda"], help="torch device for prepare")
    e = sub.add_parser("env", help="build (or update) the rl environment: torch for the residual actor / learner")
    e.add_argument("--status", action="store_true", help="only say whether it is ready, and which Python runs RL")
    return ap


def learner_command(task, python: str, device: str = "cpu", pretrain: int = 1000, utd: int = 4) -> List[str]:
    """The learner's command for a task: its Python sees Relay-D through PYTHONPATH only (as the policy workers)."""
    import relay_d
    from relay_d.rl.config import max_delta_arg

    r = task.residual
    root = os.path.dirname(os.path.dirname(os.path.abspath(relay_d.__file__)))
    # low priority and few threads (torch + OpenMP + BLAS): the robot's inference runs on the same CPU and must not
    # wait for training (it paused up to 0.7 s while the learner trained without them)
    return ["env", f"PYTHONPATH={root}", "OMP_NUM_THREADS=4", "MKL_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=4",
            "nice", "-n", "10", python, "-m", "relay_d.rl.learner", "--actor-dir", r.path("actors"),
            "--max-delta", max_delta_arg(r.max_delta), "--online", r.path("episodes"), "--device", device,
            "--pretrain", str(pretrain), "--utd", str(utd), "--offline", *r.offline]


def default_device() -> str:
    """The RL device when none is given: the one inference uses (the infer_device setting), so the learner keeps
    off the CPU the robot's loop needs. The learner falls back to the CPU itself where CUDA is missing."""
    from relay_d.utils import user_settings

    return user_settings.get("infer_device") or "cuda"


def start_learner(task_path: str, device: Optional[str] = None, pretrain: int = 1000, utd: int = 4,
                  terminal: bool = False):
    """Start the residual learner for a task.yaml as a run in ``<residual.folder>/training_runs``. Returns
    (task, run folder). Raises TaskConfigError if the task cannot be used or has no residual section."""
    from relay_d.rl.config import TaskConfigError, load_task
    from relay_d.training import envsetup, launcher

    device = device or default_device()

    task = load_task(task_path)
    if task.residual is None:
        raise TaskConfigError(f"{task_path} has no residual section: nothing to learn")
    from relay_d.training import runs
    for run in runs.list_runs(task.residual.folder):  # two learners on one folder would overwrite each other's actors
        if run.meta.get("format") == "learner" and run.status in (runs.STARTING, runs.RUNNING):
            raise TaskConfigError(f"a learner already runs for {task.residual.folder}: {run.path.name} "
                                  "(stop it first, or keep using it)")
    python = task.residual.python or envsetup.python_for("rl")
    argv = learner_command(task, python, device, pretrain, utd)
    run = launcher.start_job(task.residual.folder, "learner", lambda _: argv,
                             meta={"task": task.task, "python": python}, terminal=terminal)
    return task, run


def _learn(args) -> int:
    from relay_d.rl.config import TaskConfigError

    try:
        task, run = start_learner(args.task, args.device, args.pretrain, args.utd, args.terminal)
    except TaskConfigError as e:
        print(f"refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"Learner started: {run}\n  log: {run / 'train.log'}\n"
          f"  stop: relay-d-train --folder {task.residual.folder} --stop {run.name}")
    return EXIT_OK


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
    rep = report.build(args.paths, pause_s=args.pause, min_eval=args.min_eval)
    dis = prepare.disagreement(args.prepared) if args.prepared else None
    if args.json:
        print(json.dumps({**rep, "disagreement": dis}, indent=1, default=str))
    else:
        print(report.format_text(rep, dis))
    return EXIT_OK


def _prepare(args) -> int:
    from . import prepare

    try:
        out = prepare.prepare(args.dataset, args.checkpoint, args.output, args.device or default_device(),
                              progress=print, policy_state_keys=args.state_keys.split(",") if args.state_keys else None)
    except prepare.PrepareError as e:
        print(f"refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"Done: {out}  (relay-d-rl report <recordings> --prepared {out})")
    return EXIT_OK


def _task(args) -> int:
    from . import prepare, task_init

    try:
        out = task_init.make_task(args.dataset, args.checkpoint, args.output, args.task, args.instruction,
                                  args.prepared, args.device or default_device())
    except prepare.PrepareError as e:
        print(f"refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"Done: {out}  (review it, then: rl_session / relay-d-rl learn --task {out})")
    return EXIT_OK


def _success_train(args) -> int:
    """relay_d.rl.success in the rl environment (torch, torchvision), as the learner runs."""
    import subprocess

    import relay_d
    from relay_d.training import envsetup

    root = os.path.dirname(os.path.dirname(os.path.abspath(relay_d.__file__)))
    cmd = [envsetup.python_for("rl"), "-m", "relay_d.rl.success", *args.paths, "--camera", args.camera,
           "--output", args.output, "--last", str(args.last), "--device", args.device]
    return subprocess.run(cmd, env={**os.environ, "PYTHONPATH": root}).returncode


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return {"report": _report, "prepare": _prepare, "env": _env, "learn": _learn,
            "success-train": _success_train, "task": _task}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
