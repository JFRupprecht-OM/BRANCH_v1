"""Command-line interface for the independent Branch.Age module."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Optional, Sequence

import numpy as np
import tifffile

from branch.shared.paths import (
    DataPathError,
    require_checkout,
    resolve_checkpoint,
    resolve_dataset,
    resolve_model,
    resolve_output,
    safe_child,
)
from .baselines import fixed_pixel_propagation, translation_assisted_propagation
from .campaign import run_seven_hour_campaign
from .checkpoints import load_age_checkpoint, sha256_file
from .config import (
    AGE_RUNTIME_PROFILES,
    HISTORICAL_RUNTIME_PROFILE,
    SAFE_EVAL_RUNTIME_PROFILE,
    AgeConfig,
    load_config,
)
from .data import preflight_age_dataset, write_dataset_manifest
from .evaluation import (
    evaluate_packaged_legacy_predictions,
    evaluate_sparse_result,
    write_evaluation,
)
from .inference import (
    DEFAULT_RUNTIME_STABILITY_REFUSAL,
    HISTORICAL_RUNTIME_STABILITY_REFUSAL,
    estimate_age_movie,
    estimate_memory_bytes,
    resolve_age_runtime,
    runtime_is_promoted,
)
from .portable import load_age_artifact
from .io import DiskArrayStore, load_age_result, load_tiff_sequence, write_age_result
from .training import train_age_model


def _device(value: str) -> str:
    selected = value.lower()
    if selected not in ("cpu", "cuda"):
        raise argparse.ArgumentTypeError("device must be cpu or cuda")
    return selected


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _dataset_path(dataset: Optional[str], supplied: Optional[str], data_root: Optional[str]) -> Path:
    if dataset:
        root = resolve_dataset(dataset, data_root)
        return root if not supplied else safe_child(root, supplied)
    if not supplied:
        raise DataPathError("Provide an explicit path or --dataset")
    return Path(supplied).expanduser().resolve()


def _checkpoint_path(model: Optional[str], checkpoint: Optional[str], data_root: Optional[str]) -> Path:
    if bool(model) == bool(checkpoint):
        raise DataPathError("Provide exactly one of --model or --checkpoint")
    if model:
        return resolve_checkpoint(resolve_model(model, data_root))
    return Path(checkpoint).expanduser().resolve()


def _inference_config(predictor, config_path: Optional[str], reverse: bool, stability: bool) -> AgeConfig:
    if config_path is None:
        payload = deepcopy(predictor.config.to_dict())
    else:
        payload = load_config(config_path).to_dict()
    payload["inference"]["include_reverse"] = bool(reverse or stability)
    payload["inference"]["include_stability"] = bool(stability)
    return AgeConfig.from_dict(payload)


def _cmd_preflight(args: argparse.Namespace) -> int:
    dataset = args.dataset or ("age_training" if args.path is None else None)
    root = _dataset_path(dataset, args.path, args.data_root)
    records, splits, summary = preflight_age_dataset(
        root, hash_files=args.hash_files, content_hashes=args.content_hashes
    )
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else resolve_output("age", args.dataset or root.name, f"preflight/{_timestamp()}/dataset_manifest.json", args.output_root)
    )
    write_dataset_manifest(output, records, splits, summary)
    print(json.dumps({"manifest": str(output), **{key: summary[key] for key in ("record_count", "train_group_count", "test_group_count", "is_valid_for_provisional_training", "is_valid_for_canonical_training", "errors")}}, indent=2))
    return 0 if summary["is_valid_for_provisional_training"] else 2


def _cmd_infer(args: argparse.Namespace) -> int:
    if args.runtime == HISTORICAL_RUNTIME_PROFILE:
        if not args.artifact:
            raise ValueError(
                f"--runtime {HISTORICAL_RUNTIME_PROFILE} requires --artifact; "
                "--model and --checkpoint are refused"
            )
        if args.stability:
            raise ValueError(f"{HISTORICAL_RUNTIME_STABILITY_REFUSAL}; --stability is refused")
    input_path = _dataset_path(args.dataset, args.input, args.data_root)
    if args.artifact:
        if args.config:
            raise ValueError(
                "--config cannot override the fixed delivered AGE artifact contract"
            )
        predictor = load_age_artifact(
            args.artifact,
            device=args.device,
            allow_provisional=args.allow_provisional,
            registry_path=args.registry,
            model_root=args.model_root,
        )
    else:
        checkpoint = _checkpoint_path(args.model, args.checkpoint, args.data_root)
        predictor = load_age_checkpoint(
            checkpoint, device=args.device, allow_provisional=args.allow_provisional
        )
    runtime = resolve_age_runtime(predictor, args.runtime)
    if runtime == HISTORICAL_RUNTIME_PROFILE and args.stability:
        raise ValueError(DEFAULT_RUNTIME_STABILITY_REFUSAL)
    config = _inference_config(predictor, args.config, args.reverse, args.stability)
    frames, metadata = load_tiff_sequence(
        input_path,
        axes=args.axes,
        axis_assertion_verified=args.axis_assertion_verified,
        registration_state=args.registration_state,
        sequence_id=args.sequence_id or input_path.stem,
    )
    external_mask = None
    if args.mask:
        external_mask = np.asarray(
            tifffile.imread(str(Path(args.mask).expanduser().resolve())), dtype=bool
        )
        if external_mask.shape != frames.shape:
            raise ValueError("External AGE mask shape must match the input movie")
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else resolve_output(
            "age", args.dataset or input_path.stem, "inference", args.output_root
        )
        / _timestamp()
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.overwrite:
        raise ValueError(f"Branch.Age output exists and will not be overwritten: {output}")

    window_count = frames.shape[0] - 63
    reverse_requested = bool(args.reverse or args.stability)
    stability_planes = max(0, frames.shape[0] - 126) if args.stability else 0
    output_field_planes = window_count * (2 if reverse_requested else 1) + stability_planes
    memory = estimate_memory_bytes(
        frames.shape[-2],
        frames.shape[-1],
        config,
        output_field_planes=output_field_planes,
    )
    estimated_working_disk = 2 * memory["result_arrays"] + memory["writer_buffers"]
    free_disk = shutil.disk_usage(output.parent).free
    if free_disk < estimated_working_disk:
        raise ValueError(
            "AGE streamed inference has insufficient output-disk space: "
            f"need approximately {estimated_working_disk} bytes, have {free_disk}"
        )

    last_percent = -1

    def report_progress(event) -> None:
        nonlocal last_percent
        percent = 100 if event.total == 0 else int(100 * event.completed / event.total)
        if percent >= last_percent + 5 or event.completed == event.total:
            print(
                f"AGE {event.phase}: {event.completed}/{event.total} ({percent}%)",
                file=sys.stderr,
                flush=True,
            )
            last_percent = percent

    work_root = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.age-arrays-", dir=str(output.parent))
    )
    store = DiskArrayStore(work_root / "buffers")
    result = None
    try:
        result = estimate_age_movie(
            frames,
            predictor=predictor,
            metadata=metadata,
            config=config,
            external_mask=external_mask,
            progress=report_progress,
            include_reverse=reverse_requested,
            runtime=runtime,
            _array_allocator=store,
            _result_storage="disk_memmap",
        )
        store.flush()
        write_age_result(output, result, overwrite=args.overwrite)
        response = {
            "output": str(output),
            "planes": int(result.age_frames.shape[0]),
            "provisional": predictor.provisional,
            "promoted": predictor.promoted,
            "result_array_storage": "disk_memmap",
            "estimated_working_disk_bytes": int(estimated_working_disk),
            "allocated_working_disk_bytes": store.allocated_bytes,
            "warnings": list(result.warnings),
            "runtime_profile": runtime,
            "runtime_promoted": runtime_is_promoted(predictor, runtime),
        }
    finally:
        result = None
        gc.collect()
        store.close()
        shutil.rmtree(work_root, ignore_errors=False)
    print(json.dumps(response, indent=2))
    return 0

def _cmd_raw_maps(args: argparse.Namespace) -> int:
    from .raw_maps import BACKWARD_NAME, FORWARD_NAME, MANIFEST_NAME, write_raw_scalar_maps

    input_path = _dataset_path(args.dataset, args.input, args.data_root)
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else resolve_output("age", args.dataset or input_path.stem, "raw_maps", args.output_root)
        / _timestamp()
    )
    # Checked before the model and the movie are loaded: the run takes minutes.
    names = [FORWARD_NAME, MANIFEST_NAME] + ([] if args.forward_only else [BACKWARD_NAME])
    existing = [str(output / name) for name in names if (output / name).exists()]
    if existing and not args.overwrite:
        raise ValueError("Raw AGE maps exist and will not be overwritten: " + ", ".join(existing))
    predictor = load_age_artifact(
        args.artifact,
        device=args.device,
        allow_provisional=args.allow_provisional,
        registry_path=args.registry,
        model_root=args.model_root,
    )
    runtime = resolve_age_runtime(predictor, args.runtime)
    frames, metadata = load_tiff_sequence(
        input_path,
        axes=args.axes,
        axis_assertion_verified=args.axis_assertion_verified,
        registration_state=args.registration_state,
        sequence_id=input_path.stem,
    )
    last_percent = -1

    def report_progress(done: int, total: int) -> None:
        nonlocal last_percent
        percent = int(100 * done / total)
        if percent >= last_percent + 5 or done == total:
            print(f"AGE raw maps: window {done}/{total} ({percent}%)", file=sys.stderr, flush=True)
            last_percent = percent

    manifest = write_raw_scalar_maps(
        frames,
        output,
        predictor=predictor,
        runtime=runtime,
        include_backward=not args.forward_only,
        overwrite=args.overwrite,
        progress=report_progress,
        source_uri=str(input_path),
        input_sha256=metadata.input_sha256,
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "files": sorted(manifest["outputs"]),
                "planes": manifest["plane_count"],
                "frame_count": manifest["frame_count"],
                "runtime_profile": manifest["runtime_profile"],
                "runtime_promoted": manifest["runtime_promoted"],
                "warnings": manifest["warnings"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    if args.packaged_legacy:
        dataset = args.dataset or ("age_validation_real" if args.path is None else None)
        root = _dataset_path(dataset, args.path, args.data_root)
        report = evaluate_packaged_legacy_predictions(root, require_axes_override=args.axes == "TYX")
        label = dataset or root.name
    else:
        if not args.result or not args.truth:
            raise ValueError("Canonical evaluation requires --result and --truth")
        result = load_age_result(args.result)
        truth = np.asarray(tifffile.imread(str(Path(args.truth).expanduser().resolve())))
        report = evaluate_sparse_result(result, truth)
        label = result.metadata.sequence_id
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else resolve_output("age", label, f"evaluation/{_timestamp()}/report.json", args.output_root)
    )
    write_evaluation(output, report)
    print(json.dumps({"report": str(output), "profile": report["profile"], "metric_of_record": report.get("native_legacy", report.get("metrics", {})).get("age_category_mae"), "runtime_profile": report.get("checkpoint_status", {}).get("runtime_profile")}, indent=2))
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    mask = np.asarray(tifffile.imread(str(Path(args.mask).expanduser().resolve())), dtype=bool)
    if args.shifts:
        shifts = np.load(str(Path(args.shifts).expanduser().resolve()))
        result = translation_assisted_propagation(mask, shifts)
    else:
        result = fixed_pixel_propagation(mask)
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise ValueError(f"AGE baseline output exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(output / "age_frames.tif"),
        result.age_frames,
        metadata={"axes": "TYX"},
        photometric="minisblack",
    )
    tifffile.imwrite(
        str(output / "validity_mask.tif"),
        result.validity_mask.astype(np.uint8),
        metadata={"axes": "TYX"},
        photometric="minisblack",
    )
    tifffile.imwrite(
        str(output / "capped_mask.tif"),
        result.capped_mask.astype(np.uint8),
        metadata={"axes": "TYX"},
        photometric="minisblack",
    )
    tifffile.imwrite(
        str(output / "left_censored_mask.tif"),
        result.left_censored_mask.astype(np.uint8),
        metadata={"axes": "TYX"},
        photometric="minisblack",
    )
    with (output / "run_manifest.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump({"schema_version": "branch.age.baseline/v1", "profile": result.profile, "source_frame_indices": result.source_frame_indices.tolist()}, stream, indent=2)
        stream.write("\n")
    print(str(output))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    if not args.allow_provisional_data:
        raise ValueError("Current AGE data is provisional; pass --allow-provisional-data to train")
    dataset = args.dataset or ("age_training" if args.path is None else None)
    root = _dataset_path(dataset, args.path, args.data_root)
    # The default configuration lives in the source tree; it is resolved here, not
    # when the parser is built, so that `--help` works in an installed package.
    config = load_config(
        args.config
        or require_checkout("AGE training") / "config" / "age" / "training_v1.json"
    )
    records, splits, summary = preflight_age_dataset(root, hash_files=args.hash_files)
    if not summary["is_valid_for_provisional_training"]:
        raise ValueError(f"AGE preflight failed: {summary['errors']}")
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else resolve_output("age", "training", f"{config.model.architecture}_seed_{config.training.seed}_{_timestamp()}", args.output_root)
    )
    manifest = output / "inputs" / "dataset_manifest.json"
    write_dataset_manifest(manifest, records, splits, summary)
    split_path = output / "inputs" / "splits.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with split_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump({"schema_version": "branch.age.splits/v1", **{name: list(values) for name, values in splits.items()}}, stream, sort_keys=True, indent=2)
        stream.write("\n")
    run = train_age_model(
        dataset_root=root,
        records=records,
        splits=splits,
        config=config,
        output_directory=output,
        device=args.device,
        dataset_summary=summary,
        dataset_manifest_sha256=sha256_file(manifest),
        split_manifest_sha256=sha256_file(split_path),
        resume=args.resume,
    )
    print(json.dumps({"run": str(output), "best_checkpoint": run["best_checkpoint"], "best_age_category_mae": run["best_age_category_mae"], "provisional": run["provisional"], "promoted": run["promoted"]}, indent=2))
    return 0


def _cmd_campaign(args: argparse.Namespace) -> int:
    if not args.yes_seven_hours:
        raise ValueError("The campaign reserves up to seven hours; pass --yes-seven-hours explicitly")
    dataset = args.dataset or ("age_training" if args.path is None else None)
    root = _dataset_path(dataset, args.path, args.data_root)
    report = run_seven_hour_campaign(
        dataset_root=root,
        output_directory=args.output,
        config_path=args.config,
        device=args.device,
        hash_files=args.hash_files,
        content_hashes=args.content_hashes,
    )
    print(json.dumps({"experiment": report["experiment"], "status": report["status"], "selected": report["selected_provisional_checkpoint"], "promotion": report["promotion"]}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Independent BRANCH local-age estimation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser("preflight", help="validate AGE pairs, groups, targets, and provenance")
    preflight.add_argument("path", nargs="?", help="explicit AGE dataset root")
    preflight.add_argument("--dataset", help="dataset catalog key (default: age_training when path is omitted)")
    preflight.add_argument("--data-root")
    preflight.add_argument("--output-root")
    preflight.add_argument("--output")
    preflight.add_argument("--hash-files", action="store_true")
    preflight.add_argument("--content-hashes", action="store_true")
    preflight.set_defaults(handler=_cmd_preflight)

    infer = subparsers.add_parser("infer", help="estimate AGE for a complete movie")
    infer.add_argument("input", help="TIFF path, or a relative path when --dataset is supplied")
    infer.add_argument("--dataset")
    model = infer.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", help="model catalog key")
    model.add_argument("--checkpoint", help="explicit strict AGE checkpoint")
    model.add_argument(
        "--artifact",
        help="registered AGE artifact ID or alias (canonical default: age-default)",
    )
    infer.add_argument("--registry", help="explicit strict model_registry.json path")
    infer.add_argument("--model-root", help="override the content-addressed artifact cache root")
    infer.add_argument("--config")
    infer.add_argument("--axes", choices=("TYX",), help="explicit scientific-axis assertion")
    infer.add_argument("--axis-assertion-verified", action="store_true")
    infer.add_argument("--registration-state", choices=("registered", "unregistered", "unknown"), default="unknown")
    infer.add_argument("--sequence-id")
    infer.add_argument("--mask", help="optional aligned [T,Y,X] structure mask")
    infer.add_argument("--device", type=_device, default="cpu")
    infer.add_argument(
        "--allow-provisional",
        action="store_true",
        help="permit an explicitly addressed provisional conversion artifact; not required for age-default",
    )
    infer.add_argument("--reverse", action="store_true")
    infer.add_argument("--stability", action="store_true")
    infer.add_argument(
        "--runtime",
        choices=AGE_RUNTIME_PROFILES,
        default=None,
        help=(
            "runtime profile; default: the runtime the artifact's release record promotes "
            "(age-default: historical_train_bn_b1_v1; provisional artifacts, --model and "
            "--checkpoint: safe_eval_minimal_cover_v1); safe_eval_minimal_cover_v1 reproduces "
            "earlier outputs and is required for --stability; --reverse runs with both, and "
            "with historical_train_bn_b1_v1 it lies outside what that runtime was validated for"
        ),
    )
    infer.add_argument("--data-root")
    infer.add_argument("--output-root")
    infer.add_argument("--output")
    infer.add_argument("--overwrite", action="store_true")
    infer.set_defaults(handler=_cmd_infer)

    raw = subparsers.add_parser(
        "raw-maps",
        help="write the raw scalar maps that Branch.Cut reads",
        description=(
            "Writes age_64_forward.tif and age_64_backward.tif for a movie: the raw scalar of "
            "the delivered model for every 64-frame window, forward and in reverse time order, "
            "not clipped and not masked. Forward plane i belongs to frame i + 63; backward "
            "plane i belongs to frame i. These are the two maps python -m branch.cut run takes."
        ),
    )
    raw.add_argument("input", help="TIFF path, or a relative path when --dataset is supplied")
    raw.add_argument("--dataset")
    raw.add_argument(
        "--artifact",
        required=True,
        help="registered AGE artifact ID or alias (canonical default: age-default)",
    )
    raw.add_argument("--registry", help="explicit strict model_registry.json path")
    raw.add_argument("--model-root", help="override the content-addressed artifact cache root")
    raw.add_argument("--axes", choices=("TYX",), help="explicit scientific-axis assertion")
    raw.add_argument("--axis-assertion-verified", action="store_true")
    raw.add_argument("--registration-state", choices=("registered", "unregistered", "unknown"), default="unknown")
    raw.add_argument("--device", type=_device, default="cpu")
    raw.add_argument("--allow-provisional", action="store_true")
    raw.add_argument(
        "--runtime",
        choices=AGE_RUNTIME_PROFILES,
        default=None,
        help="runtime profile; default: the runtime the artifact's release record promotes",
    )
    raw.add_argument("--forward-only", action="store_true", help="write age_64_forward.tif only")
    raw.add_argument("--data-root")
    raw.add_argument("--output-root")
    raw.add_argument("--output", help="output directory")
    raw.add_argument("--overwrite", action="store_true")
    raw.set_defaults(handler=_cmd_raw_maps)

    evaluate = subparsers.add_parser("evaluate", help="evaluate packaged predictions or an AGE result")
    evaluate.add_argument("path", nargs="?", help="explicit validation dataset root")
    evaluate.add_argument("--dataset", help="dataset key (default: age_validation_real for --packaged-legacy)")
    evaluate.add_argument("--packaged-legacy", action="store_true")
    evaluate.add_argument("--axes", choices=("TYX",), help="required assertion for packaged ZYX movies")
    evaluate.add_argument("--result")
    evaluate.add_argument("--truth")
    evaluate.add_argument("--data-root")
    evaluate.add_argument("--output-root")
    evaluate.add_argument("--output")
    evaluate.set_defaults(handler=_cmd_evaluate)

    baseline = subparsers.add_parser("baseline", help="run explicit mask propagation")
    baseline.add_argument("mask")
    baseline.add_argument("output")
    baseline.add_argument("--shifts", help="optional NumPy [T-1,2] translation array")
    baseline.add_argument("--overwrite", action="store_true")
    baseline.set_defaults(handler=_cmd_baseline)

    train = subparsers.add_parser("train", help="train one AGE candidate")
    train.add_argument("path", nargs="?", help="explicit AGE dataset root")
    train.add_argument("--dataset", help="dataset catalog key (default: age_training when path is omitted)")
    train.add_argument("--config", help="training configuration (default: config/age/training_v1.json of the checkout)")
    train.add_argument("--device", type=_device, default="cuda")
    train.add_argument("--allow-provisional-data", action="store_true")
    train.add_argument("--hash-files", action="store_true")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--data-root")
    train.add_argument("--output-root")
    train.add_argument("--output")
    train.set_defaults(handler=_cmd_train)

    campaign = subparsers.add_parser("campaign", help="run the fixed six-run seven-hour provisional campaign")
    campaign.add_argument("path", nargs="?", help="explicit AGE dataset root")
    campaign.add_argument("--dataset", help="dataset catalog key (default: age_training when path is omitted)")
    campaign.add_argument("--config", help="base configuration (default: config/age/training_v1.json of the checkout)")
    campaign.add_argument("--device", type=_device, default="cuda")
    campaign.add_argument("--yes-seven-hours", action="store_true")
    campaign.add_argument("--hash-files", action=argparse.BooleanOptionalAction, default=True)
    campaign.add_argument("--content-hashes", action="store_true")
    campaign.add_argument("--data-root")
    campaign.add_argument("--output")
    campaign.set_defaults(handler=_cmd_campaign)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (DataPathError, ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    return 2
