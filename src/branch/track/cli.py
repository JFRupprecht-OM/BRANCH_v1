"""``python -m branch.track`` command line.

``preflight``, ``track``, ``render`` and ``evaluate`` are implemented. ``detect``
and ``migrate`` arrive with the milestones that implement them, so this file
grows rather than being rewritten; the subcommand names and the shared path
flags are fixed so they do not move later.

``track`` requires the three provenance parameters, which is what makes the
length series safe to write: it is measured in microns and minutes, and neither
unit can be inferred from the artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .config import GRAPH_BUILDERS
from .contracts import DETECTION_ORDERS, LabelProfile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m branch.track",
        description="Structure-aware tracking of dendritic branch tips and junctions.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser(
        "preflight",
        help="validate a skeleton stack and report the label profile it resolves to",
        description=(
            "Reads a skeleton label stack, or builds one from a binary skeleton plus "
            "soma/root/contact masks, and reports its labels and the builder flags the "
            "profile implies. Writes nothing unless --output is given."
        ),
    )
    preflight.add_argument("input", nargs="?",
                           help="skeleton label TIFF (time, row, column)")
    preflight.add_argument("--binary-skeleton",
                           help="binary skeleton TIFF; combine with --soma/--root/--contact")
    preflight.add_argument("--soma", help="soma mask or probability TIFF")
    preflight.add_argument("--soma-threshold", type=float,
                           help="required when --soma is floating point")
    preflight.add_argument("--root", help="explicit root mask TIFF")
    preflight.add_argument("--contact", help="explicit contact mask TIFF")
    preflight.add_argument("--label-profile",
                           choices=[p.value for p in LabelProfile],
                           default=LabelProfile.SOMA_MARKED.value,
                           help="what label 2 means; never inferred from the filename")
    preflight.add_argument("--output", help="write the report as JSON to this path")

    track = subparsers.add_parser(
        "track",
        help="track tips and junctions through a skeleton stack",
        description=(
            "Builds a graph per frame, extracts tips, junctions and branch bases, links "
            "them across consecutive frames, and writes tips.npz, junctions.npz, "
            "result.json and run.json. The three provenance parameters are required: the "
            "packaged artifacts do not record them and no default is safe."
        ),
    )
    track.add_argument("input", nargs="?",
                       help="skeleton label TIFF, or a path relative to --dataset")
    track.add_argument("--dataset", help="catalog key used to resolve a relative input")
    track.add_argument("--data-root", help="override data/ for catalog resolution")
    track.add_argument("--label-profile", choices=[p.value for p in LabelProfile],
                       default=LabelProfile.SOMA_MARKED.value,
                       help="what label 2 means; never inferred from the filename")
    track.add_argument("--graph-builder", choices=GRAPH_BUILDERS,
                       default="legacy_to_graph_v0",
                       help="legacy_to_graph_v0 produced the packaged artifacts; "
                            "dendrotree_mask2nx_v1 is EXPERIMENTAL and has no "
                            "reference golden")
    track.add_argument("--detection-order", choices=DETECTION_ORDERS,
                       default="reference_insertion_v0")
    track.add_argument("--frame-range", help="inclusive FIRST-LAST; changes the rescale")
    track.add_argument("--frame-interval-s", type=float, required=True,
                       help="seconds per frame; the packaged CSVs encode a wrong 1 s")
    track.add_argument("--pixels-per-um", type=float, required=True,
                       help="pixels per micron; 16 for the packaged corpus")
    track.add_argument("--min-time-points", type=int, required=True,
                       help="artifact runs used <= 3; 1, 2 and 3 all reproduce them")
    track.add_argument("--config", help="strict JSON TrackConfig; flags override it")
    track.add_argument("--output-dir", help="explicit output directory")
    track.add_argument("--output-root", help="override data/outputs")
    track.add_argument("--overwrite", action="store_true")
    track.add_argument("--no-branches", action="store_true",
                       help="stop after the trajectories, as the reference's "
                            "--do_not_do_branch does: no length series, no rasters")
    track.add_argument("--legacy-filenames", action="store_true",
                       help="also write flowtrack_tracked_trajectories.tif")

    render = subparsers.add_parser(
        "render",
        help="redraw the label stacks from a result that was already written",
        description=(
            "Rebuilds the per-frame graphs from the same skeleton stack and redraws "
            "tips.tif, roots.tif and tracked_trajectories.tif from a stored "
            "result.json. Unlike `track`, the trajectory mask is drawn WITHOUT the "
            "min_time_points gate by default -- that is draw_tracks, which shows every "
            "reconstructed branch and is therefore not the packaged artifact. Pass "
            "--min-time-points to reproduce the gated one."
        ),
    )
    render.add_argument("input", nargs="?",
                        help="the same skeleton label TIFF the result was tracked from")
    render.add_argument("--result", required=True,
                        help="directory holding result.json, or the file itself")
    render.add_argument("--dataset", help="catalog key used to resolve a relative input")
    render.add_argument("--data-root", help="override data/ for catalog resolution")
    render.add_argument("--min-time-points", type=int,
                        help="gate the trajectory mask, reproducing the artifact")
    render.add_argument("--draw-length", type=int, default=10,
                        help="pixels of each tracked edge to paint (default 10)")
    render.add_argument("--output-dir", help="explicit output directory")
    render.add_argument("--output-root", help="override data/outputs")
    render.add_argument("--overwrite", action="store_true")

    evaluate = subparsers.add_parser(
        "evaluate",
        help="score one or more predicted track tables against a ground truth",
        description=(
            "Loads no model. The ground truth is a tip-identity TIFF (each tip pixel "
            "carries its track id) or a track table; each prediction is a track table "
            "or a tip-identity TIFF. Several predictions are scored against the one "
            "ground truth in a single run, because the comparison this reproduces has "
            "two of them. Reports every metric with and without the length "
            "restriction, since the published table gives both."
        ),
    )
    evaluate.add_argument("--ground-truth", required=True,
                          help="tip_id.tif, or an .npz track table")
    evaluate.add_argument("--prediction", action="append", default=[],
                          metavar="LABEL=PATH", required=True,
                          help="repeatable; scores this table under this label")
    evaluate.add_argument("--prediction-builder", action="append", default=[],
                          metavar="LABEL=BUILDER",
                          help=f"repeatable; graph builder for a prediction supplied as "
                               f"a TIFF. One of {GRAPH_BUILDERS}. Ignored for a table, "
                               "which builds no graph")
    evaluate.add_argument("--dataset", help="catalog key used to resolve relative paths")
    evaluate.add_argument("--data-root", help="override data/ for catalog resolution")
    evaluate.add_argument("--graph-builder", choices=GRAPH_BUILDERS,
                          default="legacy_to_graph_v0",
                          help="builder for the ground truth, and the default for any "
                               "prediction supplied as a TIFF")
    evaluate.add_argument("--min-track-length", type=int, default=20,
                          help="CT filters >= on both sides; TF filters > on the "
                               "ground truth only (default 20)")
    evaluate.add_argument("--output", help="write the report as JSON to this path")
    return parser


def _read(path: str):
    import tifffile
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise SystemExit(f"error: file was not found: {target}")
    return tifffile.imread(str(target))


def _cmd_preflight(args: argparse.Namespace) -> int:
    from .labels import LabelError, describe, semantic_skeleton, validate_labels

    profile = LabelProfile(args.label_profile)
    if bool(args.input) == bool(args.binary_skeleton):
        raise SystemExit(
            "error: provide exactly one of a label stack (positional) or --binary-skeleton")

    try:
        if args.input:
            stack = validate_labels(_read(args.input))
            source = {"mode": "label_stack", "path": args.input}
        else:
            stack = semantic_skeleton(
                _read(args.binary_skeleton),
                soma=_read(args.soma) if args.soma else None,
                soma_threshold=args.soma_threshold,
                root=_read(args.root) if args.root else None,
                contact=_read(args.contact) if args.contact else None,
            )
            source = {"mode": "semantic_skeleton", "path": args.binary_skeleton,
                      "soma": args.soma, "root": args.root, "contact": args.contact}
        report = {"source": source, **describe(stack, profile)}
    except LabelError as exc:
        raise SystemExit(f"error: {exc}") from exc

    text = json.dumps(report, indent=1, sort_keys=True)
    if args.output:
        from .artifacts.serialization import write_json
        write_json(args.output, report)
    print(text)
    return 0


def _resolve_input(args) -> Path:
    """Locate the skeleton stack, through the catalog when asked.

    Paths are never derived from the working directory: a logical key plus a
    relative path, or an explicit path, and nothing else.
    """
    if args.dataset:
        from branch.shared.paths import DataPathError, resolve_dataset, safe_child
        try:
            root = resolve_dataset(args.dataset, data_root=args.data_root)
        except DataPathError as exc:
            raise SystemExit(f"error: {exc}") from exc
        if not args.input:
            raise SystemExit(
                "error: --dataset resolves a *relative* input; give the path within the "
                "dataset as the positional argument")
        try:
            return safe_child(root, args.input)
        except DataPathError as exc:
            raise SystemExit(f"error: {exc}") from exc
    if not args.input:
        raise SystemExit("error: provide a skeleton stack, or --dataset with a relative path")
    return Path(args.input).expanduser().resolve()


def _output_directory(args, source: Path) -> Path:
    if args.output_dir:
        return Path(args.output_dir).expanduser()
    from branch.shared.paths import resolve_output
    return resolve_output("track", args.dataset or "local", source.stem,
                          output_root=args.output_root)


def _cmd_track(args: argparse.Namespace) -> int:
    from .config import TrackConfig, TrackConfigError
    from .contracts import SequenceMetadata
    from .analysis.dynamics import DynamicsError
    from .artifacts.serialization import TrackIOError, sha256_file, write_track_result
    from .labels import LabelError
    from .pipeline import track_movie

    source = _resolve_input(args)
    if not source.is_file():
        raise SystemExit(f"error: skeleton stack was not found: {source}")

    try:
        config = TrackConfig.from_json(args.config) if args.config else TrackConfig()
        config = TrackConfig.from_dict({
            **config.to_dict(),
            "label_profile": args.label_profile,
            "graph_builder": args.graph_builder,
            "detection_order": args.detection_order,
            "frame_interval_s": args.frame_interval_s,
            "pixels_per_um": args.pixels_per_um,
            "min_time_points": args.min_time_points,
        })
    except TrackConfigError as exc:
        raise SystemExit(f"error: {exc}") from exc

    frame_range = None
    if args.frame_range:
        try:
            first, last = (int(x) for x in args.frame_range.split("-", 1))
            frame_range = (first, last)
        except ValueError:
            raise SystemExit(
                f"error: --frame-range must be FIRST-LAST, got {args.frame_range!r}")

    stack = _read(str(source))
    metadata = SequenceMetadata(
        sequence_id=source.stem,
        frame_indices=list(range(stack.shape[0]) if frame_range is None
                           else range(frame_range[0], frame_range[1] + 1)),
        source_uri=str(source), input_sha256=sha256_file(source),
        frame_interval_s=config.require_frame_interval_s(),
    )

    try:
        outputs = track_movie(stack, config, metadata, frame_range=frame_range,
                              with_branches=not args.no_branches)
    except (LabelError, TrackConfigError, DynamicsError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    result = outputs.result
    destination = _output_directory(args, source)
    try:
        written = write_track_result(destination, result, overwrite=args.overwrite,
                                     legacy_filenames=args.legacy_filenames,
                                     renders=outputs.renders, series=outputs.series)
    except TrackIOError as exc:
        raise SystemExit(f"error: {exc}") from exc

    tips = sum(1 for t in result.trajectories if t.kind == "tip")
    bases = sum(1 for t in result.trajectories if t.kind == "basis")
    print(json.dumps({
        "input": str(source),
        "output_dir": str(destination),
        "frames": len(result.metadata.frame_indices),
        "tip_tracks": tips,
        "basis_tracks": bases,
        "branches": len(result.branches),
        "outputs": sorted(str(p.relative_to(destination)).replace("\\", "/")
                          for p in written.values()),
    }, indent=1))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    from .config import TrackConfig, TrackConfigError
    from .graph.paths import coordinate_index
    from .artifacts.serialization import (
        RENDER_DTYPES,
        TrackIOError,
        read_track_result,
        write_label_stack,
    )
    from .labels import LabelError
    from .pipeline import prepare_sequence
    from .reporting.visualization import VisualizationError, render_artifacts

    source = _resolve_input(args)
    if not source.is_file():
        raise SystemExit(f"error: skeleton stack was not found: {source}")
    try:
        result = read_track_result(args.result)
    except TrackIOError as exc:
        raise SystemExit(f"error: {exc}") from exc

    frames = list(result.metadata.frame_indices)
    try:
        config = TrackConfig.from_dict({**result.run["config"],
                                        "min_time_points": args.min_time_points,
                                        "draw_length": args.draw_length})
    except (KeyError, TrackConfigError) as exc:
        raise SystemExit(
            f"error: {args.result} does not carry a usable config snapshot: {exc}") from exc

    stack = _read(str(source))
    try:
        selected, graphs = prepare_sequence(stack, config,
                                            frame_range=(frames[0], frames[-1]))
        indices = [coordinate_index(graph) for graph in graphs]
        renders = render_artifacts(result, indices, selected.shape, config,
                                   gate_trajectories=args.min_time_points is not None)
    except (LabelError, TrackConfigError, VisualizationError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    destination = _output_directory(args, source)
    destination.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, array in renders.stacks().items():
        target = destination / f"{name}.tif"
        if target.exists() and not args.overwrite:
            raise SystemExit(
                f"error: refusing to overwrite {target}. Pass --overwrite, or write "
                "to a new directory.")
        written[name] = write_label_stack(target, array, dtype=RENDER_DTYPES[name])

    print(json.dumps({
        "input": str(source),
        "result": str(args.result),
        "output_dir": str(destination),
        "frames": len(frames),
        "branches_drawn": len(renders.crop_boxes),
        "trajectory_mask_gated": args.min_time_points is not None,
        "outputs": sorted(p.name for p in written.values()),
    }, indent=1))
    return 0


def _labelled(pairs: Sequence[str], flag: str) -> dict:
    """Parse repeatable ``LABEL=VALUE`` options, refusing a duplicate label."""
    parsed = {}
    for item in pairs:
        label, separator, value = item.partition("=")
        if not separator or not label.strip() or not value.strip():
            raise SystemExit(
                f"error: {flag} takes LABEL=VALUE, got {item!r}")
        if label.strip() in parsed:
            raise SystemExit(
                f"error: {flag} label {label.strip()!r} was given twice; labels name "
                "the columns of the report and must be distinct")
        parsed[label.strip()] = value.strip()
    return parsed


def _resolve_path(args, path: str) -> Path:
    if args.dataset:
        from branch.shared.paths import DataPathError, resolve_dataset, safe_child
        try:
            return safe_child(resolve_dataset(args.dataset, data_root=args.data_root),
                              path)
        except DataPathError as exc:
            raise SystemExit(f"error: {exc}") from exc
    return Path(path).expanduser().resolve()


def _load_tracks(args, path: Path, builder: str, what: str):
    """A track table, from either an ``.npz`` table or a tip-identity TIFF."""
    from .config import TrackConfig, TrackConfigError
    from .contracts import LabelProfile
    from .reporting.evaluation import generate_ground_truth_tracks
    from .artifacts.serialization import TrackIOError, read_track_table
    from .labels import LabelError

    if not path.is_file():
        raise SystemExit(f"error: {what} was not found: {path}")
    if path.suffix.lower() == ".npz":
        try:
            return read_track_table(path), {"kind": "track_table", "graph_builder": None}
        except TrackIOError as exc:
            raise SystemExit(f"error: {what}: {exc}") from exc
    try:
        config = TrackConfig(label_profile=LabelProfile.BINARY, graph_builder=builder)
        table = generate_ground_truth_tracks(_read(str(path)), config)
    except (LabelError, TrackConfigError, ValueError) as exc:
        raise SystemExit(f"error: {what}: {exc}") from exc
    return table, {"kind": "tip_identity_stack", "graph_builder": builder}


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .config import GRAPH_BUILDERS as BUILDERS
    from .reporting.evaluation import EvaluationError, evaluate_tracks
    from .artifacts.serialization import sha256_file, write_json

    predictions = _labelled(args.prediction, "--prediction")
    builders = _labelled(args.prediction_builder, "--prediction-builder")
    unknown = sorted(set(builders) - set(predictions))
    if unknown:
        raise SystemExit(
            f"error: --prediction-builder names {unknown}, which no --prediction "
            f"defines. Known labels: {sorted(predictions)}")
    for label, builder in builders.items():
        if builder not in BUILDERS:
            raise SystemExit(
                f"error: --prediction-builder {label}={builder}: builder must be one "
                f"of {BUILDERS}")

    truth_path = _resolve_path(args, args.ground_truth)
    truth, truth_provenance = _load_tracks(args, truth_path, args.graph_builder,
                                           "ground truth")

    tables, provenance = {}, {}
    for label, relative in predictions.items():
        path = _resolve_path(args, relative)
        table, source = _load_tracks(args, path, builders.get(label, args.graph_builder),
                                     f"prediction {label!r}")
        tables[label] = table
        provenance[label] = {"path": str(path), "sha256": sha256_file(path),
                             "rows": int(table.shape[0]),
                             "tracks": int(len(set(table[:, 0].tolist()))), **source}

    try:
        results = evaluate_tracks(truth, tables, min_track_length=args.min_track_length)
    except EvaluationError as exc:
        raise SystemExit(f"error: {exc}") from exc

    report = {
        "schema_version": "branch.track.metrics/v1",
        "min_track_length": int(args.min_track_length),
        "ground_truth": {"path": str(truth_path), "sha256": sha256_file(truth_path),
                         "rows": int(truth.shape[0]),
                         "tracks": int(len(set(truth[:, 0].tolist()))),
                         **truth_provenance},
        "predictions": provenance,
        "metrics": {label: metrics.to_dict() for label, metrics in results.items()},
        # Stated in the report rather than left to a reader: the two track-scale
        # metrics filter differently, and both published numbers depend on it.
        "filter_conventions": {
            "complete_track": "length >= min_track_length on ground truth and prediction",
            "fraction": "length > min_track_length on ground truth only; "
                        "predictions are not filtered",
        },
    }
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "preflight":
        return _cmd_preflight(args)
    if args.command == "track":
        return _cmd_track(args)
    if args.command == "render":
        return _cmd_render(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
