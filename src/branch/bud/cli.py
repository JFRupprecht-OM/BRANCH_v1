"""Command-line boundary for independent Branch.Bud workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

import numpy as np
import tifffile

from branch.shared.paths import DataPathError, resolve_checkpoint, resolve_dataset, resolve_model, resolve_output, safe_child
from .annotations import load_annotations
from .checkpoints import BudPredictor, load_bud_checkpoint
from .config import BudConfig, EvaluationConfig, PostprocessingConfig, load_config
from .contracts import BudResult, SequenceMetadata
from .data import (
    BudDataset, inspect_manifest, legacy_training_records, load_manifest, load_splits,
    validate_splits, write_manifest,
)
from .evaluation import evaluate_events, evaluate_supplied_probability, write_evaluation
from .inference import detect_buds
from .historical import load_historical_bud_artifact, predict_historical_bud_probabilities
from .io import load_events, load_probability, load_tiff_pair, load_tiff_sequence, sha256_file, write_result
from .legacy import evaluate_legacy_dataset
from .models import build_model
from .training import train
from .visualization import write_overlay


def _floats(value: Optional[str], expected: int = None) -> Optional[Sequence[float]]:
    if value is None:
        return None
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if expected is not None and len(result) != expected:
        raise ValueError(f"Expected {expected} comma-separated values, got {len(result)}")
    return result


def _integers(value: Optional[str], count: int) -> Sequence[int]:
    if value is None:
        return list(range(count))
    result = [int(item.strip()) for item in value.split(",") if item.strip()]
    if len(result) != count:
        raise ValueError(f"Expected {count} comma-separated frame indices, got {len(result)}")
    return result


def _device(value: str) -> str:
    if value not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if value == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m branch.bud", description="Independent nascent-branch detection from consecutive raw frames")
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="detect buds directly from a raw TYX TIFF or two YX TIFFs")
    infer.add_argument("input", nargs="?", help="TYX TIFF path, optionally relative to --dataset")
    infer.add_argument("--previous", help="previous-frame YX TIFF for pair mode")
    infer.add_argument("--current", help="current-frame YX TIFF for pair mode")
    infer.add_argument("--axes", help="explicit input axes; use TYX only after verifying ambiguous TIFFs")
    infer.add_argument("--sequence-id")
    infer.add_argument("--frame-indices", help="comma-separated integer source-frame indices")
    infer.add_argument("--timestamps-s", help="comma-separated timestamps in seconds")
    infer.add_argument("--frame-interval-s", type=float)
    infer.add_argument("--pixel-size-um", help="row_um,column_um")
    infer.add_argument("--specimen-id")
    infer.add_argument("--acquisition-id")
    infer.add_argument("--dataset", help="catalog key used to resolve relative input and default output")
    infer.add_argument("--data-root")
    checkpoint = infer.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--checkpoint", help="explicit Branch.Bud model.pth or model directory")
    checkpoint.add_argument("--model", help="catalog model key")
    infer.add_argument("--config", help="strict JSON config; checkpoint model/preprocessing remain locked")
    infer.add_argument("--probability-threshold", type=float)
    infer.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    infer.add_argument("--output-dir")
    infer.add_argument("--output-root")
    infer.add_argument("--overwrite", action="store_true")

    legacy_infer = subparsers.add_parser(
        "legacy-infer",
        help="run the delivered historical ResNet BUD compatibility profile",
    )
    legacy_infer.add_argument("input", nargs="?", help="TYX TIFF path, optionally relative to --dataset")
    legacy_infer.add_argument("--previous", help="previous-frame YX TIFF for pair mode")
    legacy_infer.add_argument("--current", help="current-frame YX TIFF for pair mode")
    legacy_infer.add_argument("--axes", help="explicit input axes; verify ambiguous TIFFs before using TYX")
    legacy_infer.add_argument("--sequence-id")
    legacy_infer.add_argument("--dataset", help="catalog key for relative input and default output")
    legacy_infer.add_argument("--data-root")
    legacy_infer.add_argument(
        "--artifact",
        default="bud-default",
        help="registered historical BUD artifact ID or alias (default: bud-default)",
    )
    legacy_infer.add_argument("--registry", help="explicit strict model_registry.json path")
    legacy_infer.add_argument("--model-root", help="override the content-addressed artifact cache root")
    legacy_infer.add_argument("--margin", type=int, choices=(100, 128), default=128)
    legacy_infer.add_argument("--batch-size", type=int, default=5)
    legacy_infer.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    legacy_infer.add_argument("--output-dir")
    legacy_infer.add_argument("--output-root")

    evaluate = subparsers.add_parser("evaluate", help="evaluate supplied predictions without a checkpoint")
    evaluate.add_argument("--annotations", required=False, help="canonical annotation directory or events.json")
    source = evaluate.add_mutually_exclusive_group(required=False)
    source.add_argument("--probability", help="supplied probability TIFF")
    source.add_argument("--events", help="supplied branch.bud.events/v1 JSON")
    evaluate.add_argument("--event-labels", help="required with --events")
    evaluate.add_argument("--axes", help="explicit TYX override for supplied TIFFs")
    evaluate.add_argument("--threshold", type=float, default=0.5)
    evaluate.add_argument("--min-area-px", type=int, default=1)
    evaluate.add_argument("--profile", choices=("canonical_v1", "exact", "legacy_2025"), default="canonical_v1")
    evaluate.add_argument("--temporal-tolerance", type=int, default=1)
    evaluate.add_argument("--spatial-tolerance-px", type=float, default=5.0)
    evaluate.add_argument("--legacy-dataset", help="historical 26-movie root; required for legacy_2025")
    evaluate.add_argument(
        "--legacy-prediction-root",
        help="external output root containing newly generated per-movie probabilities",
    )
    evaluate.add_argument(
        "--legacy-prediction-name", default="probability.tif",
        help="prediction path below each external movie directory",
    )
    evaluate.add_argument("--legacy-min-size", type=int, default=11, help="strict historical area cutoff")
    evaluate.add_argument("--without-legacy-skeleton-filter", action="store_true")
    evaluate.add_argument("--output", required=True)

    preflight = subparsers.add_parser("preflight", help="validate a canonical manifest or inspect a catalog dataset")
    preflight.add_argument("--manifest")
    preflight.add_argument("--splits")
    preflight.add_argument("--dataset")
    preflight.add_argument("--data-root")
    preflight.add_argument("--verify-hashes", action="store_true")
    preflight.add_argument("--output")

    migrate = subparsers.add_parser("migrate-training", help="write a provisional, non-destructive manifest for packaged pairs")
    migrate.add_argument("--dataset", default="new_branch_training")
    migrate.add_argument("--data-root")
    migrate.add_argument("--output", required=True)

    train_parser = subparsers.add_parser("train", help="train the baseline two-channel Bud U-Net")
    train_parser.add_argument("--manifest", required=True)
    train_parser.add_argument("--splits", required=True)
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--dataset-root", help="defaults to the manifest parent")
    destination = train_parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output-dir")
    destination.add_argument("--model", help="catalog model key for output")
    train_parser.add_argument("--data-root")
    train_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train_parser.add_argument("--resume")
    train_parser.add_argument(
        "--max-training-hours", type=float,
        help="cumulative trainer-time limit across resumes; stopping occurs at an epoch boundary",
    )
    train_parser.add_argument("--allow-provisional-data", action="store_true", help="explicitly permit unresolved legacy metadata for non-production experiments")

    campaign = subparsers.add_parser(
        "campaign", help="run the fixed provisional seven-GPU-hour exploratory campaign"
    )
    campaign.add_argument("--data-root")
    campaign_destination = campaign.add_mutually_exclusive_group()
    campaign_destination.add_argument("--experiment-dir")
    campaign_destination.add_argument("--output-root")
    campaign.add_argument("--config")
    campaign.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    campaign.add_argument("--timestamp", help="stable UTC-like experiment directory label")
    campaign.add_argument(
        "--allow-provisional-data", action="store_true", required=True,
        help="required acknowledgement that the campaign cannot support production or generalization claims",
    )

    visualize = subparsers.add_parser("visualize", help="write a four-panel headless TIFF overlay")
    visualize.add_argument("--input", required=True)
    visualize.add_argument("--axes", default="TYX")
    visualize.add_argument("--result-dir", required=True)
    visualize.add_argument("--transition", type=int, default=0)
    visualize.add_argument("--output", required=True)
    return parser


def _resolve_inference_frames(args):
    pair_mode = bool(args.previous or args.current)
    if pair_mode:
        if not args.previous or not args.current or args.input:
            raise ValueError("Pair mode requires --previous and --current and no positional input")
        frames = load_tiff_pair(args.previous, args.current)
        sources = [Path(args.previous).resolve(), Path(args.current).resolve()]
        digest = hashlib.sha256("".join(sha256_file(path) for path in sources).encode("ascii")).hexdigest()
        label = args.sequence_id or f"{sources[0].stem}_to_{sources[1].stem}"
        return frames, label, ";".join(str(path) for path in sources), digest
    if not args.input:
        raise ValueError("Provide a TYX input TIFF or both --previous and --current")
    if args.dataset:
        input_path = safe_child(resolve_dataset(args.dataset, args.data_root), args.input)
    else:
        input_path = Path(args.input).expanduser().resolve()
    frames, _ = load_tiff_sequence(input_path, args.axes)
    return frames, args.sequence_id or input_path.stem, str(input_path), sha256_file(input_path)


def _run_infer(args) -> int:
    frames, sequence_id, source_uri, digest = _resolve_inference_frames(args)
    checkpoint = resolve_checkpoint(resolve_model(args.model, args.data_root)) if args.model else args.checkpoint
    predictor = load_bud_checkpoint(checkpoint, _device(args.device))
    config = predictor.config if args.config is None else load_config(args.config)
    if args.probability_threshold is not None:
        config = BudConfig.from_dict(config.to_dict())
        config.postprocessing.probability_threshold = args.probability_threshold
        config.postprocessing.__post_init__()
    metadata = SequenceMetadata(
        sequence_id=sequence_id,
        frame_indices=_integers(args.frame_indices, frames.shape[0]),
        source_uri=source_uri,
        input_sha256=digest,
        timestamps_s=_floats(args.timestamps_s),
        frame_interval_s=args.frame_interval_s,
        pixel_size_um=_floats(args.pixel_size_um, 2),
        specimen_id=args.specimen_id,
        acquisition_id=args.acquisition_id,
    )
    result = detect_buds(frames, predictor=predictor, metadata=metadata, config=config)
    dataset_label = args.dataset or "explicit"
    output = Path(args.output_dir).resolve() if args.output_dir else resolve_output(
        "bud", dataset_label, f"inference/{sequence_id}", args.output_root
    )
    write_result(output, result, overwrite=args.overwrite)
    print(f"Branch.Bud outputs written to {output}")
    return 0


def _run_legacy_infer(args) -> int:
    frames, sequence_id, source_uri, digest = _resolve_inference_frames(args)
    predictor = load_historical_bud_artifact(
        args.artifact,
        device=_device(args.device),
        registry_path=args.registry,
        model_root=args.model_root,
    )
    probability = predict_historical_bud_probabilities(
        frames,
        predictor=predictor,
        margin=args.margin,
        batch_size=args.batch_size,
    )
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else resolve_output(
        "bud",
        args.dataset or "explicit",
        f"historical_inference/{sequence_id}",
        args.output_root,
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Historical BUD output directory is not empty and will not be overwritten: {output}")
    tifffile.imwrite(
        str(output / "probability.tif"),
        probability,
        metadata={"axes": "TYX"},
        photometric="minisblack",
    )
    record = {
        "schema_version": "branch.bud.historical-inference/v1",
        "status": predictor.status,
        "artifact_id": predictor.manifest["artifact_id"],
        "artifact_sha256": predictor.artifact_sha256,
        "manifest_sha256": predictor.manifest_sha256,
        "source_uri": source_uri,
        "input_sha256": digest,
        "sequence_id": sequence_id,
        "transition_count": int(probability.shape[0]),
        "crop_size": 256,
        "margin": args.margin,
        "blend_coefficient": 5.0,
        "shared_pair_maximum_normalization": True,
        "in_model_sigmoid": True,
        "second_sigmoid": False,
    }
    with (output / "run_manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(f"Historical Branch.Bud probabilities written to {output}")
    return 0


def _run_evaluate(args) -> int:
    output = Path(args.output).expanduser().resolve()
    if args.profile == "legacy_2025":
        if not args.legacy_dataset or args.annotations or args.probability or args.events:
            raise ValueError("legacy_2025 requires only --legacy-dataset and --output")
        legacy_root = Path(args.legacy_dataset).expanduser().resolve()
        try:
            output.relative_to(legacy_root)
        except ValueError:
            pass
        else:
            raise ValueError("Legacy evaluation output must remain outside the read-only validation dataset")
        metrics = evaluate_legacy_dataset(
            legacy_root,
            prediction_relative_path=(
                args.legacy_prediction_name if args.legacy_prediction_root
                else "nn_real/new_branches_ad.tif"
            ),
            skeleton_relative_path=None if args.without_legacy_skeleton_filter else "skeleton/skel_stack.tif",
            prediction_root=args.legacy_prediction_root,
            threshold=args.threshold,
            min_size=args.legacy_min_size,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            json.dump(metrics, stream, sort_keys=True, indent=2)
            stream.write("\n")
        print(f"Legacy Branch.Bud characterization written to {output}")
        return 0
    if not args.annotations or (not args.probability and not args.events):
        raise ValueError("Canonical evaluation requires --annotations and either --probability or --events")
    annotations = load_annotations(args.annotations)
    evaluation = EvaluationConfig(
        profile=args.profile,
        temporal_tolerance_frames=args.temporal_tolerance,
        spatial_tolerance_px=args.spatial_tolerance_px,
    )
    if args.probability:
        probability = load_probability(args.probability, args.axes)
        result = evaluate_supplied_probability(
            probability, annotations,
            PostprocessingConfig(probability_threshold=args.threshold, min_area_px=args.min_area_px),
            evaluation,
        )
    else:
        if not args.event_labels:
            raise ValueError("--events requires --event-labels")
        metadata, events, _ = load_events(args.events)
        labels = tifffile.imread(str(Path(args.event_labels).resolve())).astype(np.uint32)
        if labels.ndim == 2:
            labels = labels[None, ...]
        probability = np.zeros(labels.shape, dtype=np.float32)
        for event in events:
            probability[event.transition_index][labels[event.transition_index] == event.label_id] = event.confidence
        prediction = BudResult(probability, labels, events, metadata, {"event_only": True, "config": {"postprocessing": {"probability_threshold": args.threshold}}})
        result = evaluate_events(prediction, annotations, evaluation)
    write_evaluation(output, result)
    print(f"Branch.Bud evaluation written to {output}")
    return 0


def _run_preflight(args) -> int:
    if bool(args.manifest) == bool(args.dataset):
        raise ValueError("Preflight requires exactly one of --manifest or --dataset")
    if args.manifest:
        manifest_root, records = load_manifest(args.manifest)
        root = Path(args.data_root).resolve() if args.data_root else manifest_root
        inventory = inspect_manifest(root, records, verify_hashes=args.verify_hashes)
        if args.splits:
            splits = load_splits(args.splits)
            validate_splits(records, splits)
        report = inventory.to_dict()
    else:
        root = resolve_dataset(args.dataset, args.data_root)
        if args.dataset == "new_branch_training":
            _, inventory = legacy_training_records(root)
            report = inventory.to_dict()
        elif args.dataset == "new_branch_validation":
            masks = sorted(root.rglob("mask_middle_frame.tif"))
            movie_roots = [path.parent for path in masks]
            missing_movies = [str(path / "movie.tif") for path in movie_roots if not (path / "movie.tif").is_file()]
            missing_predictions = [
                str(path / "nn_real" / "new_branches_ad.tif")
                for path in movie_roots if not (path / "nn_real" / "new_branches_ad.tif").is_file()
            ]
            report = {
                "dataset": args.dataset,
                "movie_count": len(movie_roots),
                "missing_raw_movies": missing_movies,
                "missing_optional_supplied_predictions": missing_predictions,
                "is_valid": len(movie_roots) > 0 and not missing_movies,
                "warnings": [
                    "Historical characterization only; canonical label semantics and split leakage remain unresolved",
                    "TIFF time axes, timing, and spatial calibration require explicit metadata overrides",
                ],
            }
        else:
            report = {"dataset": args.dataset, "root": str(root), "is_valid": True}
    if args.output:
        target = Path(args.output).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, sort_keys=True, indent=2)
            stream.write("\n")
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0 if report.get("is_valid") else 1


def _run_migrate_training(args) -> int:
    root = resolve_dataset(args.dataset, args.data_root)
    records, inventory = legacy_training_records(root)
    target = write_manifest(args.output, records)
    print(json.dumps(inventory.to_dict(), sort_keys=True, indent=2))
    print(f"Provisional Branch.Bud manifest written to {target}; source data were not modified")
    return 0 if inventory.is_valid else 1


def _run_train(args) -> int:
    manifest_root, records = load_manifest(args.manifest)
    root = Path(args.dataset_root).resolve() if args.dataset_root else manifest_root
    splits = load_splits(args.splits)
    validate_splits(records, splits)
    train_records = [record for record in records if record.split_group in set(splits["train"])]
    validation_records = [record for record in records if record.split_group in set(splits["validation"])]
    if not train_records or not validation_records:
        raise ValueError("Training requires non-empty train and validation split groups")
    provisional = [
        record.sequence_id for record in records
        if "metadata_inferred" in record.flags
        or "time_reversed" in record.flags
        or record.specimen_id.startswith("unresolved:")
        or record.acquisition_id.startswith("unresolved:")
        or record.timestamps_s is None and record.frame_interval_s is None
        or record.pixel_size_um is None
    ]
    if provisional and not args.allow_provisional_data:
        preview = ", ".join(provisional[:5])
        raise ValueError(
            f"Training is blocked for {len(provisional)} provisional record(s) ({preview}); "
            "audit metadata/splits first or use --allow-provisional-data only for a labeled non-production experiment"
        )
    config = load_config(args.config)
    model = build_model(config.model)
    train_dataset = BudDataset(root, train_records, config, training=True)
    validation_dataset = BudDataset(root, validation_records, config, training=False)
    output = resolve_model(args.model, args.data_root, required_checkpoint=False) if args.model else Path(args.output_dir).resolve()
    summary = train(
        model, train_dataset, validation_dataset, output, config,
        device=_device(args.device), resume=None if args.resume is None else Path(args.resume).resolve(),
        max_training_hours=args.max_training_hours,
        training_provenance={
            "manifest": str(Path(args.manifest).resolve()),
            "manifest_sha256": sha256_file(args.manifest),
            "splits": str(Path(args.splits).resolve()),
            "splits_sha256": sha256_file(args.splits),
            "config_source": str(Path(args.config).resolve()),
            "config_source_sha256": sha256_file(args.config),
            "dataset_root": str(root),
            "provisional": bool(provisional),
            "allow_provisional_data": bool(args.allow_provisional_data),
        },
    )
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


def _run_visualize(args) -> int:
    frames, _ = load_tiff_sequence(args.input, args.axes)
    root = Path(args.result_dir).resolve()
    metadata, events, payload = load_events(root / "events.json")
    probability = load_probability(root / "probability.tif", "TYX")
    labels = tifffile.imread(str(root / "event_labels.tif")).astype(np.uint32)
    if labels.ndim == 2:
        labels = labels[None, ...]
    result = BudResult(probability, labels, events, metadata, payload)
    target = write_overlay(args.output, frames, result, args.transition)
    print(f"Branch.Bud visualization written to {target}")
    return 0


def _run_campaign(args) -> int:
    from .campaign import run_campaign
    summary = run_campaign(
        data_root=None if args.data_root is None else Path(args.data_root).resolve(),
        experiment_directory=None if args.experiment_dir is None else Path(args.experiment_dir).resolve(),
        output_root=None if args.output_root is None else Path(args.output_root).resolve(),
        config_path=None if args.config is None else Path(args.config).resolve(),
        device=_device(args.device),
        timestamp=args.timestamp,
    )
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "infer":
            return _run_infer(args)
        if args.command == "legacy-infer":
            return _run_legacy_infer(args)
        if args.command == "evaluate":
            return _run_evaluate(args)
        if args.command == "preflight":
            return _run_preflight(args)
        if args.command == "migrate-training":
            return _run_migrate_training(args)
        if args.command == "train":
            return _run_train(args)
        if args.command == "campaign":
            return _run_campaign(args)
        if args.command == "visualize":
            return _run_visualize(args)
        raise ValueError(f"Unknown command {args.command!r}")
    except (DataPathError, ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
