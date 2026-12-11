"""``python -m branch.cut`` command line.

``run`` opens the cycles of a skeleton stack from its two age maps and writes
the structure stack with its provenance. ``compare`` compares two structure
stacks frame by frame. ``evaluate`` scores opened skeletons against a ground
truth with the loop-opening WMAE. ``compare`` and ``evaluate`` load no model.

Paths are never derived from the working directory: an explicit path, or a
catalog key plus a path within that dataset, and nothing else.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m branch.cut",
        description="Open the cycles of a dendritic skeleton at its least stable points.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run",
        help="open the cycles of a skeleton stack",
        description=(
            "Reads a skeleton label stack (1 skeleton, 2 soma) and two age maps, cuts "
            "every cycle at its least stable pixel, then cuts what is left with the "
            "tip-to-tip pass. Stability is min(forward age, persistence). Writes "
            "neuron_structure.tif (1 skeleton, 2 cut, 3 soma node), cuts.json and "
            "manifest.json. Each age map has 63 planes fewer than the movie."
        ),
    )
    run.add_argument("--labels", required=True,
                     help="skeleton label TIFF [T, Y, X], or a path relative to --dataset")
    run.add_argument("--forward", required=True,
                     help="forward-age map TIFF; plane i belongs to frame i + 63")
    run.add_argument("--persistence", required=True,
                     help="persistence (reverse-age) map TIFF; plane i belongs to frame i")
    run.add_argument("--dataset", help="catalog key used to resolve the three paths")
    run.add_argument("--data-root", help="override data/ for catalog resolution")
    run.add_argument("--output-dir", help="explicit output directory")
    run.add_argument("--output-root", help="override data/outputs")
    run.add_argument("--overwrite", action="store_true",
                     help="replace an existing result in the output directory")

    compare = subparsers.add_parser(
        "compare",
        help="compare two structure stacks frame by frame",
        description=(
            "Loads no model. Compares a structure stack with a reference one, for "
            "instance a neuron_structure.tif written by the original code, and reports "
            "the differing frames and the cut pixels found in only one of them. The "
            "exit status is 0 when the stacks are identical and 1 when they differ."
        ),
    )
    compare.add_argument("--result", required=True, help="structure TIFF to check")
    compare.add_argument("--reference", required=True, help="structure TIFF to check against")
    compare.add_argument("--dataset", help="catalog key used to resolve the two paths")
    compare.add_argument("--data-root", help="override data/ for catalog resolution")
    compare.add_argument("--output", help="write the report as JSON to this path")

    evaluate = subparsers.add_parser(
        "evaluate",
        help="score opened skeletons against a ground truth (WMAE)",
        description=(
            "Loads no model. Draws probe points on the ground-truth skeleton and "
            "compares, for every pair of probes, the path length along the ground "
            "truth with the path length along each predicted skeleton, loops opened. "
            "Reports the weighted mean absolute error in pixels. With the defaults, "
            "pairs up to 50 px apart are scored and every distance bin counts "
            "equally. --max-distance none scores the whole range."
        ),
    )
    evaluate.add_argument("--ground-truth", required=True,
                          help="folder of label images: 1 skeleton, 2 root region, "
                               "3 contact point")
    evaluate.add_argument("--structure", action="append", default=[], metavar="LABEL=DIR",
                          help="repeatable; a folder of Branch.Cut outputs "
                               "(1 skeleton, 2 cut, 3 root pixels)")
    evaluate.add_argument("--skeleton", action="append", default=[], metavar="LABEL=DIR",
                          help="repeatable; a folder of another method's labelled "
                               "skeletons (1 skeleton, 3 root)")
    evaluate.add_argument("--dataset", help="catalog key used to resolve the folders")
    evaluate.add_argument("--data-root", help="override data/ for catalog resolution")
    evaluate.add_argument("--weighting", choices=("equal_per_distance", "inverse_frequency"),
                          default="equal_per_distance",
                          help="equal_per_distance: every distance bin counts equally "
                               "(default). inverse_frequency: the per-distance means are "
                               "weighted by 1/n again; needs --binning integer")
    evaluate.add_argument("--max-distance", default="50",
                          help="largest ground-truth distance scored, in pixels, or "
                               "'none' for the whole range (default 50)")
    evaluate.add_argument("--binning", choices=("histogram", "integer"), default="histogram",
                          help="histogram: equal-width bins (default). integer: one bin "
                               "per rounded distance")
    evaluate.add_argument("--bins", type=int, default=50,
                          help="number of histogram bins (default 50)")
    evaluate.add_argument("--match-distance", type=float, default=5.0,
                          help="a probe further than this from the prediction is "
                               "rejected (default 5 px)")
    evaluate.add_argument("--n-probe-points", type=int, default=1000,
                          help="probes drawn per frame (default 1000)")
    evaluate.add_argument("--seed", type=int, default=12345,
                          help="seed of the probe sampling (default 12345)")
    evaluate.add_argument("--probes",
                          help="JSON file of probe points to use instead of drawing them")
    evaluate.add_argument("--write-probes", help="write the probe points as JSON to this path")
    evaluate.add_argument("--output", help="write the full report as JSON to this path")
    return parser


def _labelled(pairs: Sequence[str], flag: str) -> dict:
    """Parse repeatable ``LABEL=VALUE`` options."""
    parsed = {}
    for item in pairs:
        label, separator, value = item.partition("=")
        if not separator or not label.strip() or not value.strip():
            raise SystemExit(f"error: {flag} takes LABEL=DIR, got {item!r}")
        parsed[label.strip()] = value.strip()
    return parsed


def _resolve_path(args: argparse.Namespace, path: str) -> Path:
    if args.dataset:
        from branch.shared.paths import DataPathError, resolve_dataset, safe_child
        try:
            return safe_child(resolve_dataset(args.dataset, data_root=args.data_root), path)
        except DataPathError as exc:
            raise SystemExit(f"error: {exc}") from exc
    return Path(path).expanduser().resolve()


def _output_directory(args: argparse.Namespace, labels: Path) -> Path:
    if args.output_dir:
        return Path(args.output_dir).expanduser().resolve()
    from branch.shared.paths import DataPathError, resolve_output
    try:
        return resolve_output("cut", args.dataset or "local", labels.stem,
                              output_root=args.output_root)
    except DataPathError as exc:
        raise SystemExit(f"error: {exc}") from exc


def _cmd_run(args: argparse.Namespace) -> int:
    from .contracts import PASS_KINDS, CutError
    from .io import (
        MANIFEST_NAME,
        STRUCTURE_NAME,
        CUTS_NAME,
        describe_input,
        read_stack,
        write_cut_result,
    )
    from .pipeline import cut_movie

    paths = {"labels": _resolve_path(args, args.labels),
             "forward": _resolve_path(args, args.forward),
             "persistence": _resolve_path(args, args.persistence)}
    destination = _output_directory(args, paths["labels"])
    names = (STRUCTURE_NAME, CUTS_NAME, MANIFEST_NAME)
    existing = [str(destination / name) for name in names if (destination / name).exists()]
    if existing and not args.overwrite:
        # Checked before the run, which can take minutes per movie.
        raise SystemExit(
            "error: refusing to overwrite " + ", ".join(existing)
            + ". Pass --overwrite, or choose another output directory.")

    try:
        labels = read_stack(paths["labels"], "the skeleton label stack")
        forward = read_stack(paths["forward"], "the forward-age map")
        persistence = read_stack(paths["persistence"], "the persistence map")
        inputs = {"labels": describe_input(paths["labels"], labels),
                  "forward": describe_input(paths["forward"], forward),
                  "persistence": describe_input(paths["persistence"], persistence)}
        result = cut_movie(labels, forward, persistence)
        written = write_cut_result(destination, result, inputs=inputs,
                                   overwrite=args.overwrite)
    except CutError as exc:
        raise SystemExit(f"error: {exc}") from exc

    print(json.dumps({
        "inputs": {name: str(path) for name, path in paths.items()},
        "output_dir": str(destination),
        "frames": int(result.labels.shape[0]),
        "empty_frames": sum(1 for frame in result.frames if frame.empty),
        "cuts": {kind: sum(1 for cut in result.cuts if cut.pass_kind == kind)
                 for kind in PASS_KINDS},
        "frames_at_iteration_cap": [int(frame.frame) for frame in result.frames
                                    if frame.iteration_cap_reached],
        "outputs": sorted(path.name for path in written.values()),
    }, indent=1))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from .contracts import CutError
    from .evaluation import compare_structures
    from .io import read_stack

    result_path = _resolve_path(args, args.result)
    reference_path = _resolve_path(args, args.reference)
    try:
        report = compare_structures(read_stack(result_path, "the result stack"),
                                    read_stack(reference_path, "the reference stack"))
    except CutError as exc:
        raise SystemExit(f"error: {exc}") from exc
    report = {"result": str(result_path), "reference": str(reference_path), **report}

    text = json.dumps(report, indent=1, sort_keys=True)
    if args.output:
        target = Path(args.output).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["identical"] else 1


def _write_json(path: str, payload) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n",
                      encoding="utf-8")


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .contracts import CutError
    from .evaluation import evaluate_open_cycles, jsonable, read_probe_points
    from .metrics import WmaeOptions

    structures = _labelled(args.structure, "--structure")
    skeletons = _labelled(args.skeleton, "--skeleton")
    twice = sorted(set(structures) & set(skeletons))
    if twice:
        raise SystemExit(f"error: label(s) {twice} are given as --structure and as --skeleton")
    if not structures and not skeletons:
        raise SystemExit("error: give at least one --structure or --skeleton folder")
    predictions = {label: (_resolve_path(args, folder), "structure")
                   for label, folder in structures.items()}
    predictions.update({label: (_resolve_path(args, folder), "skeleton")
                        for label, folder in skeletons.items()})

    text = str(args.max_distance).strip().lower()
    try:
        max_distance = None if text == "none" else float(text)
    except ValueError:
        raise SystemExit(
            f"error: --max-distance takes a number or 'none', got {args.max_distance!r}")

    try:
        options = WmaeOptions(weighting=args.weighting, max_distance=max_distance,
                              binning=args.binning, bins=args.bins,
                              match_distance=args.match_distance,
                              n_probe_points=args.n_probe_points, seed=args.seed)
        probe_points = read_probe_points(args.probes) if args.probes else None
        report = evaluate_open_cycles(_resolve_path(args, args.ground_truth), predictions,
                                      options, probe_points)
    except CutError as exc:
        raise SystemExit(f"error: {exc}") from exc

    report = jsonable(report)
    if args.write_probes:
        _write_json(args.write_probes, report["probe_points"])
    if args.output:
        _write_json(args.output, report)

    # The printed summary leaves out the per-bin tables and the probe points.
    summary = {key: report[key] for key in ("schema_version", "metric", "options",
                                            "options_are_the_delivered_scheme",
                                            "legacy_quirks_kept")}
    summary["ground_truth"] = {"directory": report["ground_truth"]["directory"],
                               "frames": len(report["ground_truth"]["frames"]),
                               "probes_per_frame": report["ground_truth"]["probes_per_frame"]}
    summary["methods"] = {
        label: {**{key: method[key] for key in (
            "kind", "wmae", "weighted_std", "probes", "rejected_probes", "pairs",
            "kept_pairs", "scored_pairs", "pairs_with_zero_weight", "bins_with_pairs",
            "prop_rejected", "prop_disconnected", "prop_disconnected_total")},
            "whole_range_wmae_of_the_original_script":
                method["delivered_metrics"]["total_weighted_mean_error"]}
        for label, method in report["methods"].items()}
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
