"""Headless dataset conversion: recorded .h5 files -> robomimic or LeRobot, no GUI, no ROS.

    relay-d-convert --config acquisition.yaml --format lerobot \\
        --input recordings/ --output my_lerobot_dataset

The acquisition config is only parsed and checked (no live topic/TF check), exactly like
"Load Config..." on the Post-process page. Format options come from ``--options`` or a
``postprocess_config.yaml`` next to the config (see relay_d/acquisition/qt_app/ui/config/templates/postprocess_config_template.yaml).

With ``--check`` nothing is written: it prints what the conversion would do (each demo's verdict, the output layout)
and exits 0 if at least one demo would be converted, else 1.

Exit codes: 0 success, 1 conversion failed, 2 bad arguments / unusable config or inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

import yaml

from .qt_app.ui.postprocess.offline_config import load_conversion_config, write_dataset_files
from .qt_app.ui.postprocess.postprocess_options import image_size_problem
from .outcomes import END_REASONS, UNLABELLED_CHOICES
from .qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter, natural_key

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2


def collect_inputs(paths: List[str]) -> List[str]:
    """Expand files and directories (searched recursively for ``*.h5``) into a sorted list."""
    found: List[str] = []
    for path in paths:
        if os.path.isdir(path):
            for root, _dirs, files in os.walk(path):
                found.extend(os.path.join(root, f) for f in files if f.endswith(".h5"))
        elif os.path.isfile(path):
            found.append(path)
        else:
            raise FileNotFoundError(path)
    return sorted(dict.fromkeys(os.path.abspath(p) for p in found), key=natural_key)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="relay-d-convert",
        description="Convert recorded .h5 files to a training dataset without the GUI.",
    )
    ap.add_argument("--config", required=True, help="acquisition config (YAML) used for the recording")
    ap.add_argument("--options", help="postprocess_config.yaml (default: one next to --config, if any)")
    ap.add_argument("--format", required=True, choices=["robomimic", "lerobot"])
    ap.add_argument("--input", required=True, nargs="+", help=".h5 files and/or directories to search")
    ap.add_argument(
        "--output",
        help="robomimic: output .h5 file; lerobot: dataset directory (must not exist or be empty)",
    )
    ap.add_argument("--task", help="LeRobot task text (overrides postprocess_config.yaml / dataset_name)")
    ap.add_argument("--image-size", type=_image_size, metavar="WxH",
                    help="resize every camera to W x H (even), e.g. 320x180; the deploy files resize live images the "
                         "same way (default: images.size of the options file, else the recorded size)")
    ap.add_argument("--check", action="store_true", help="write nothing: print what the conversion would do")
    ap.add_argument("--outcomes", type=_outcome_list, metavar="success[,failure]",
                    help="convert only demos with these outcome labels (default: all; see relay-d-label)")
    ap.add_argument("--unlabelled-as", choices=UNLABELLED_CHOICES, default="success",
                    help="what an unlabelled demo counts as (default: success, as before labels existed)")
    return ap


def _image_size(text: str):
    try:
        size = [int(v) for v in text.lower().split("x")]
    except ValueError:
        size = text
    if image_size_problem(size):
        raise argparse.ArgumentTypeError(f"'{text}': give WIDTHxHEIGHT, both even, e.g. 320x180")
    return tuple(size)


def _outcome_list(text: str):
    chosen = {t.strip() for t in text.split(",") if t.strip()}
    if not chosen or chosen - set(END_REASONS):
        raise argparse.ArgumentTypeError(f"'{text}': give success and/or failure, comma-separated")
    return chosen


def print_report(report: dict) -> None:
    """The pre-check report (YAMLDrivenConverter.precheck) as text."""
    rows = [(f"{os.path.basename(d['file'])}::{d['demo']}", str(d["samples"]),
             f"{d['rate_hz']:.1f} Hz" if d["rate_hz"] else "-", d["recorded_with"] or "-",
             ("converts" if d["ok"] else d["reason"] if d.get("excluded") else f"skipped: {d['reason']}")
             + ("" if d.get("outcome", "unlabelled") == "unlabelled" else f" [{d['outcome']}]"))
            for d in report["demos"]]
    header = ("Demo", "Samples", "Rate", "Recorded with", "Result")
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(4)]
    for row in [header, *rows]:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)) + "  " + row[4])
    if report["error"]:
        print(f"\nerror: {report['error']}")
    if report["output"]:
        print(f"\nOutput ({report['format']}):")
        width = max(len(name) for name, _ in report["output"])
        for name, detail in report["output"]:
            print(f"  {name.ljust(width)}  {detail}")
    excluded = sum(1 for d in report["demos"] if d.get("excluded"))
    print(f"\n{report['converted']} of {report['total']} demos would be converted"
          + (f" ({excluded} excluded by outcome)" if excluded else ""))


def _fail(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        parser, options = load_conversion_config(args.config, args.options)
    except ValueError as e:
        return _fail(str(e), EXIT_USAGE)
    if options.source:
        print(f"Using format options from {options.source}")

    try:
        inputs = collect_inputs(args.input)
    except FileNotFoundError as e:
        return _fail(f"input not found: {e}", EXIT_USAGE)
    if not inputs:
        return _fail("no .h5 files found in the given inputs", EXIT_USAGE)

    converter = YAMLDrivenConverter(data_config=parser.yaml_data["config"])
    converter.options = options.with_image_size(args.image_size) if args.image_size else options
    converter.outcome_filter, converter.unlabelled_as = args.outcomes, args.unlabelled_as

    if args.check:
        report = converter.precheck(args.format, inputs)
        print_report(report)
        return EXIT_OK if report["converted"] and not report["error"] else EXIT_FAILED
    if not args.output:
        return _fail("--output is required (unless --check)", EXIT_USAGE)

    output = os.path.abspath(args.output)
    if args.format == "lerobot":
        if os.path.exists(output) and (not os.path.isdir(output) or os.listdir(output)):
            return _fail(f"output must not exist or be an empty directory: {output}", EXIT_USAGE)
    else:
        if os.path.exists(output):
            return _fail(f"output already exists, refusing to overwrite: {output}", EXIT_USAGE)
        os.makedirs(os.path.dirname(output), exist_ok=True)

    # The config copies and action_dispatcher/ go next to the dataset (where the launcher and Run tab look): a folder
    # that already holds another config's copies would end up with a dataset paired with the wrong obs layout.
    dest_dir = os.path.dirname(output)
    existing = os.path.join(dest_dir, "acquisition_config.yaml")
    if os.path.isfile(existing):
        with open(existing) as f:
            if yaml.safe_load(f) != parser.yaml_data:
                return _fail(f"{dest_dir} already holds the files of a dataset converted with another config "
                             f"(acquisition_config.yaml, action_dispatcher/): use another output folder", EXIT_USAGE)
    existing = os.path.join(dest_dir, "action_dispatcher", "obs_config.yaml")
    if os.path.isfile(existing):  # the same config, but another image size: obs_config's `resize` would change
        with open(existing) as f:
            wanted = json.loads(json.dumps(parser.get_obs_config(converter.options.image_size())))  # tuples -> lists
            have = yaml.safe_load(f) or {}
            for spec in (have.get("config", {}).get("input") or {}).values():
                spec.pop("joint_order", None)  # read from the recordings: known only after converting
            if have != wanted:
                return _fail(f"{dest_dir} already holds a dataset converted with another image size or observation "
                             f"layout (action_dispatcher/obs_config.yaml): use another output folder", EXIT_USAGE)

    print(f"Converting {len(inputs)} file(s) to {args.format} -> {output}")
    if args.format == "lerobot":
        ok = converter.convert_to_lerobot(inputs, output, task=args.task)
    else:
        ok = converter.convert_multiple_files("robomimic", inputs, output)
    if not ok:
        return _fail(converter.last_error or "conversion failed (see the log above)", EXIT_FAILED)

    # The configs used and action_dispatcher/, like the GUI: next to the .h5, above the LeRobot folder.
    try:
        write_dataset_files(dest_dir, parser, options.source, converter.options.image_size(), converter.joint_order)
    except Exception as e:
        print(f"warning: the dataset was converted, but some extra files (config copies / action_dispatcher files) "
              f"could not be written: {str(e) or type(e).__name__}", file=sys.stderr)

    print(converter.conversion_summary())
    print(f"Done: {output}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
