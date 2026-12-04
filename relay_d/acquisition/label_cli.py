"""relay-d-label: success / failure labels of recorded demos, without the GUI (relay_d.acquisition.outcomes).

  relay-d-label set rec.h5 --outcome success                  # a file with one demo
  relay-d-label set rec.h5::demo_1 --outcome failure --reason timeout --note "RAM stuck"
  relay-d-label set rec.h5 --outcome none                     # remove the label
  relay-d-label list recordings/                              # every demo, its label, and the counts
  relay-d-label export recordings/ --format csv --output labels.csv

Exit codes: 0 done, 1 refused (the reason is printed; nothing was written), 2 usage error.
"""

import argparse
import os
import sys
from typing import List, Optional

from . import outcomes as oc

EXIT_OK, EXIT_REFUSED, EXIT_USAGE = 0, 1, 2


def _target(text: str):
    path, sep, demo = text.rpartition("::")
    return (path, demo or None) if sep else (text, None)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="relay-d-label", description=__doc__.split("\n\n")[0],
                                 epilog="\n".join(__doc__.split("\n")[2:]), formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("set", help="label one demo")
    s.add_argument("target", help="recording .h5, or file::demo when it holds several demos")
    s.add_argument("--outcome", required=True, choices=[oc.SUCCESS, oc.FAILURE, "none"], help="none removes the label")
    s.add_argument("--reason", choices=sorted({r for rs in oc.END_REASONS.values() for r in rs}),
                   help="how a failure ended (default: failure = terminal); timeout / operator_stop / safety_stop "
                        "= stopped before the end")
    s.add_argument("--note", help="free text, stored with the label")
    s.add_argument("--force", action="store_true", help="also replace a label set by a person (scripts / checks)")
    s.add_argument("--source", default="cli", choices=oc.PROTECTED_SOURCES + oc.AUTO_SOURCES, help=argparse.SUPPRESS)
    for name, text in (("list", "show every demo and its label"), ("export", "write the labels as JSON or CSV")):
        p = sub.add_parser(name, help=text)
        p.add_argument("paths", nargs="+", help=".h5 files and/or folders (searched recursively)")
        if name == "export":
            p.add_argument("--format", choices=["json", "csv"], default="json")
            p.add_argument("--output", help="file to write (default: print)")
    return ap


def _set(args) -> int:
    path, demo = _target(args.target)
    outcome = None if args.outcome == "none" else args.outcome
    if outcome is None and (args.reason or args.note):
        print("error: --reason / --note need an outcome", file=sys.stderr)
        return EXIT_USAGE
    extras = {"notes": args.note} if args.note else {}
    try:
        label = oc.set_outcome(path, outcome, args.reason, args.source, demo, args.force, **extras)
    except oc.OutcomeError as e:
        print(f"refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"{args.target}: {label.outcome or 'unlabelled'}" + (f" ({label.end_reason})" if label.end_reason not in (None, label.outcome) else ""))
    return EXIT_OK


def _rows(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print(f"error: not found: {', '.join(missing)}", file=sys.stderr)
        return None
    rows, unreadable = oc.list_outcomes(paths)
    for path in unreadable:
        print(f"warning: could not read {path}", file=sys.stderr)
    return rows


def _list(args) -> int:
    rows = _rows(args.paths)
    if rows is None:
        return EXIT_USAGE
    table = [(f"{path}::{demo}", o.outcome or "unlabelled", o.end_reason if o.end_reason not in (None, o.outcome) else "",
              o.source or "") for path, demo, o in rows]
    header = ("Demo", "Outcome", "Ended", "By")
    widths = [max(len(r[i]) for r in [header, *table]) for i in range(len(header))]
    for row in [header, *table]:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())
    c = oc.counts(rows)
    print(f"\n{len(rows)} demos: {c['success']} success, {c['failure']} failure, {c['unlabelled']} unlabelled")
    return EXIT_OK


def _export(args) -> int:
    rows = _rows(args.paths)
    if rows is None:
        return EXIT_USAGE
    text = oc.export(rows, args.format)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"{len(rows)} demos -> {args.output}")
    else:
        sys.stdout.write(text)
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return {"set": _set, "list": _list, "export": _export}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
