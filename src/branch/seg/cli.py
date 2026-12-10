"""Command-line entry points for the independently runnable SEG stage."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from branch.shared.paths import (
    DataPathError,
    resolve_checkpoint,
    resolve_dataset,
    resolve_model,
    resolve_output,
    safe_child,
)
from branch.shared.tiff import read_tiff, write_tiff
from .checkpoints import load_checkpoint
from .data import PairedSegmentationDataset, discover_pairs, format_inventory, inference_tensor, inspect_paired_dataset, preprocess_pair
from .evaluation import evaluate_supplied_predictions, load_probe_points, write_metrics
from .inference import postprocess_probability, predict_tiled
from .models import create_model
from .portable import load_seg_artifact, predict_historical_seg_probabilities
from .retraining import (
    benchmark_checkpoint,
    create_run_manifest,
    promote_candidate,
    verify_manifest_inputs,
)
from .training import train


def _paired_path_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("dataset_path", nargs="?", help="legacy explicit paired dataset directory")
    parser.add_argument("model_path", nargs="?", help="legacy explicit model directory")
    parser.add_argument("--dataset", help="catalog dataset key")
    parser.add_argument("--model", help="catalog model key")
    parser.add_argument("--data-root", help="override data/ for catalog resolution")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m branch.seg", description="BRANCH-SEG training, inference, and evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train a SEG neural model from paired TIFFs")
    _paired_path_arguments(train_parser)
    train_parser.add_argument("--architecture", choices=("resnet", "unet"), default="resnet")
    train_parser.add_argument("--input-channels", type=int, default=1)
    train_parser.add_argument("--output-channels", type=int, default=1)
    train_parser.add_argument("--crop-size", type=int, default=256)
    train_parser.add_argument("--batch-size", type=int, default=5)
    train_parser.add_argument("--num-steps", type=int, default=10000)
    train_parser.add_argument("--learning-rate", type=float, default=1e-4)
    train_parser.add_argument("--loss-mode", choices=("separated_dice", "volumetric_dice"), default="separated_dice")
    train_parser.add_argument("--interest-value", action="append", type=int, default=[])
    train_parser.add_argument("--skeletonize-masks", action="store_true")
    train_parser.add_argument("--dilation-radius", type=int, default=0)
    train_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train_parser.add_argument("--seed", type=int, default=20260721)
    train_parser.add_argument("--sampling", choices=("reference", "indexed"), default="reference")
    train_parser.add_argument("--run-id")
    train_parser.add_argument("--checkpoint-interval", type=int, default=1000)
    train_parser.add_argument("--resume", help="resume from an extended states_dicts.pth checkpoint")
    train_parser.add_argument("--artifact-dir", help="write loss and runtime artifacts separately")
    train_parser.add_argument("--manifest", help="preflight run_manifest.json to verify before training")

    infer_parser = subparsers.add_parser("infer", help="write probability and optional binary/skeleton TIFFs")
    infer_parser.add_argument("input", help="explicit TIFF path, or a path relative to --dataset")
    infer_parser.add_argument("--output-dir", help="explicit output directory; defaults to configured SEG outputs")
    infer_parser.add_argument("--checkpoint", help="legacy explicit checkpoint file or model directory")
    infer_parser.add_argument("--model", help="catalog model key")
    infer_parser.add_argument("--artifact", help="registered portable SEG artifact ID")
    infer_parser.add_argument("--registry", help="explicit strict model_registry.json path")
    infer_parser.add_argument("--model-root", help="override the content-addressed artifact cache root")
    infer_parser.add_argument("--dataset", help="catalog dataset key for a relative input path")
    infer_parser.add_argument("--data-root", help="override data/ for catalog resolution")
    infer_parser.add_argument("--output-root", help="override data/outputs")
    infer_parser.add_argument("--threshold", type=float, help="explicit threshold for binary output")
    infer_parser.add_argument("--skeletonize", action="store_true", help="also write a skeleton (requires --threshold)")
    infer_parser.add_argument("--patch-size", type=int, default=256)
    infer_parser.add_argument("--margin", type=int, default=40)
    infer_parser.add_argument("--batch-size", type=int, default=5)
    infer_parser.add_argument("--coefficient", type=float, default=5.0)
    infer_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate supplied predictions without a checkpoint")
    evaluate_parser.add_argument("ground_truth", nargs="?", help="legacy ground-truth TIFF directory")
    evaluate_parser.add_argument("predictions", nargs="?", help="legacy prediction TIFF directory")
    evaluate_parser.add_argument("--dataset", help="catalog dataset key; skeleton_loop uses its packaged fixture layout")
    evaluate_parser.add_argument("--data-root", help="override data/ for catalog resolution")
    evaluate_parser.add_argument("--output-root", help="override data/outputs")
    evaluate_parser.add_argument("--output", help="explicit metrics JSON output")
    evaluate_parser.add_argument("--probe-points", help="probe-points JSON for explicit path mode")
    evaluate_parser.add_argument("--threshold", type=float, help="explicit probability threshold for topology evaluation")

    preflight_parser = subparsers.add_parser("preflight", help="create a guarded historical-parity run manifest")
    preflight_parser.add_argument("--run-id", required=True)
    preflight_parser.add_argument("--candidate-dir", required=True)
    preflight_parser.add_argument("--artifact-dir", required=True)
    preflight_parser.add_argument("--data-root")
    preflight_parser.add_argument("--minimum-free-gib", type=float, default=10.0)

    verify_parser = subparsers.add_parser("verify-inputs", help="recompute and compare manifest input hashes")
    verify_parser.add_argument("--manifest", required=True)

    benchmark_parser = subparsers.add_parser(
        "benchmark", help="run the fixed 19-case checkpoint topology benchmark once"
    )
    benchmark_parser.add_argument("--checkpoint", required=True)
    benchmark_parser.add_argument("--dataset", default="skeleton_loop")
    benchmark_parser.add_argument("--data-root")
    benchmark_parser.add_argument("--output-dir", required=True)
    benchmark_parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    benchmark_parser.add_argument("--patch-size", type=int, default=256)
    benchmark_parser.add_argument("--margin", type=int, default=40)
    benchmark_parser.add_argument("--batch-size", type=int, default=5)
    benchmark_parser.add_argument("--coefficient", type=float, default=5.0)
    benchmark_parser.add_argument("--manifest", help="verify input hashes after evaluation")
    benchmark_parser.add_argument("--promote", action="store_true")
    benchmark_parser.add_argument("--production-model-dir")
    return parser


def _exclusive(parser, legacy, catalog, label):
    if bool(legacy) == bool(catalog):
        parser.error(f"Provide exactly one of explicit {label}_path or --{label}")


def _device(parser, requested: str) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available; use --device cpu")
    return requested


def _run_train(args, parser) -> int:
    _exclusive(parser, args.dataset_path, args.dataset, "dataset")
    _exclusive(parser, args.model_path, args.model, "model")
    try:
        dataset_root = Path(args.dataset_path).expanduser().resolve() if args.dataset_path else resolve_dataset(args.dataset, args.data_root)
        model_root = Path(args.model_path).expanduser().resolve() if args.model_path else resolve_model(args.model, args.data_root, required_checkpoint=False)
        if args.manifest:
            verify_manifest_inputs(Path(args.manifest))
        if not args.resume and any((model_root / name).exists() for name in ("model.pth", "states_dicts.pth")):
            raise DataPathError(f"Model output already contains a checkpoint and will not be overwritten: {model_root}")
        inventory = inspect_paired_dataset(dataset_root)
        print(format_inventory(inventory, dataset_root))
        pairs = discover_pairs(dataset_root, strict=True)
        dataset = PairedSegmentationDataset(
            pairs,
            crop_size=(args.crop_size, args.crop_size),
            interest_values=args.interest_value,
            skeletonize_mask=args.skeletonize_masks,
            dilation_radius=args.dilation_radius,
            seed=args.seed,
        )
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        model = create_model(args.architecture, args.input_channels, args.output_channels, sigmoid=True)
        train(
            model,
            dataset,
            model_root,
            model_choice=args.architecture,
            num_steps=args.num_steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            loss_mode=args.loss_mode,
            device=_device(parser, args.device),
            parameters=vars(args),
            seed=args.seed,
            sampling=args.sampling,
            run_id=args.run_id,
            checkpoint_interval=args.checkpoint_interval,
            resume=Path(args.resume).resolve() if args.resume else None,
            artifact_directory=Path(args.artifact_dir).resolve() if args.artifact_dir else None,
        )
    except (DataPathError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"SEG checkpoint written to {model_root / 'states_dicts.pth'}")
    return 0


def _run_preflight(args, parser) -> int:
    candidate = Path(args.candidate_dir).expanduser().resolve()
    artifacts = Path(args.artifact_dir).expanduser().resolve()
    try:
        membrane_root = resolve_dataset("membrane_training", args.data_root)
    except DataPathError as exc:
        parser.error(str(exc))
    command = [
        sys.executable,
        "-m",
        "branch.seg",
        "train",
        str(membrane_root),
        str(candidate),
        "--architecture",
        "resnet",
        "--input-channels",
        "1",
        "--output-channels",
        "1",
        "--crop-size",
        "256",
        "--batch-size",
        "5",
        "--num-steps",
        "10000",
        "--learning-rate",
        "0.0001",
        "--loss-mode",
        "separated_dice",
        "--seed",
        "20260721",
        "--sampling",
        "reference",
        "--run-id",
        args.run_id,
        "--checkpoint-interval",
        "1000",
        "--artifact-dir",
        str(artifacts),
        "--manifest",
        str(artifacts / "run_manifest.json"),
        "--device",
        "cuda",
    ]
    try:
        target = create_run_manifest(
            args.run_id,
            candidate,
            artifacts,
            data_root=args.data_root,
            minimum_free_gib=args.minimum_free_gib,
            training_command=command,
        )
    except (DataPathError, ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(f"Retraining manifest written to {target}")
    return 0


def _run_verify_inputs(args, parser) -> int:
    try:
        results = verify_manifest_inputs(Path(args.manifest).resolve())
    except (DataPathError, ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(results, sort_keys=True, indent=2))
    return 0


def _run_benchmark(args, parser) -> int:
    output = Path(args.output_dir).expanduser().resolve()
    try:
        root = resolve_dataset(args.dataset, args.data_root)
        metrics = benchmark_checkpoint(
            Path(args.checkpoint).expanduser().resolve(),
            root,
            output,
            device=_device(parser, args.device),
            patch_size=args.patch_size,
            margin=args.margin,
            batch_size=args.batch_size,
            coefficient=args.coefficient,
        )
        promotion = {
            "requested": bool(args.promote),
            "promoted": False,
            "reason": "promotion not requested",
        }
        if args.promote:
            if not metrics["promotion_gates"]["eligible"]:
                promotion["reason"] = "candidate failed one or both topology gates"
            else:
                production = (
                    Path(args.production_model_dir).expanduser().resolve()
                    if args.production_model_dir
                    else resolve_model("membrane_segmentation", args.data_root, required_checkpoint=False)
                )
                promoted = promote_candidate(Path(args.checkpoint), production, metrics)
                promotion.update({"promoted": True, "reason": "both topology gates passed", "path": str(promoted)})
        metrics["promotion"] = promotion
        if args.manifest:
            metrics["input_immutability"] = verify_manifest_inputs(Path(args.manifest).resolve())
        with (output / "metrics.json").open("w", encoding="utf-8") as stream:
            json.dump(metrics, stream, sort_keys=True, indent=2)
    except (DataPathError, ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"SEG benchmark metrics written to {output / 'metrics.json'}")
    return 0


def _run_infer(args, parser) -> int:
    if sum(bool(value) for value in (args.checkpoint, args.model, args.artifact)) != 1:
        parser.error("Provide exactly one of --checkpoint or --model, or use --artifact instead")
    if args.skeletonize and args.threshold is None:
        parser.error("--skeletonize requires an explicit --threshold")
    try:
        if args.dataset:
            dataset_root = resolve_dataset(args.dataset, args.data_root)
            input_path = safe_child(dataset_root, args.input)
            dataset_label = args.dataset
        else:
            input_path = Path(args.input).expanduser().resolve()
            dataset_label = input_path.parent.name or "explicit"
        if not input_path.is_file():
            raise DataPathError(f"Inference input was not found: {input_path}")
        input_array = read_tiff(input_path)
        if args.artifact:
            predictor = load_seg_artifact(
                args.artifact,
                device=_device(parser, args.device),
                registry_path=args.registry,
                model_root=args.model_root,
            )
        else:
            checkpoint = resolve_checkpoint(resolve_model(args.model, args.data_root)) if args.model else resolve_checkpoint(args.checkpoint) if Path(args.checkpoint).is_dir() else Path(args.checkpoint)
            model, _, _, _, _ = load_checkpoint(checkpoint)
        output_directory = (
            Path(args.output_dir).expanduser().resolve()
            if args.output_dir
            else resolve_output("seg", dataset_label, f"inference/{input_path.stem}", args.output_root)
        )
        if args.artifact:
            probabilities = predict_historical_seg_probabilities(
                input_array,
                predictor=predictor,
                crop_size=args.patch_size,
                margin=args.margin,
                coefficient=args.coefficient,
                batch_size=args.batch_size,
            )
        else:
            probabilities = predict_tiled(
                model,
                inference_tensor(input_array),
                patch_size=(args.patch_size, args.patch_size),
                margin=(args.margin, args.margin),
                coefficient=(args.coefficient, args.coefficient),
                batch_size=args.batch_size,
                device=_device(parser, args.device),
            )[0].numpy()
        probability_output = probabilities[:, 0] if probabilities.shape[1] == 1 else probabilities
        write_tiff(output_directory / "probability.tif", probability_output.astype(np.float32))
        if args.threshold is not None:
            binary = postprocess_probability(probability_output, args.threshold)
            write_tiff(output_directory / "binary_mask.tif", binary.astype(np.uint8))
            if args.skeletonize:
                skeleton = postprocess_probability(probability_output, args.threshold, skeletonize=True)
                write_tiff(output_directory / "skeleton.tif", skeleton.astype(np.uint8))
    except (DataPathError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"SEG outputs written to {output_directory}")
    return 0


def _run_evaluate(args, parser) -> int:
    explicit = bool(args.ground_truth or args.predictions)
    if explicit == bool(args.dataset):
        parser.error("Provide either explicit GROUND_TRUTH PREDICTIONS directories or --dataset")
    if explicit and not (args.ground_truth and args.predictions):
        parser.error("Explicit evaluation requires both GROUND_TRUTH and PREDICTIONS directories")
    try:
        if args.dataset:
            root = resolve_dataset(args.dataset, args.data_root)
            ground_truth, predictions = root / "mask", root / "unet_prediction"
            probe_path = root / "topology_metrics" / "probe_points.json"
            dataset_label = args.dataset
        else:
            ground_truth, predictions = Path(args.ground_truth).resolve(), Path(args.predictions).resolve()
            probe_path = Path(args.probe_points).resolve() if args.probe_points else None
            dataset_label = ground_truth.parent.name or "explicit"
        probes = load_probe_points(probe_path) if probe_path else None
        metrics = evaluate_supplied_predictions(
            ground_truth,
            predictions,
            topology_threshold=args.threshold,
            probe_points=probes,
        )
        output = Path(args.output).resolve() if args.output else resolve_output("seg", dataset_label, "evaluation/metrics.json", args.output_root)
        write_metrics(output, metrics)
    except (DataPathError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"SEG metrics written to {output}")
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        return _run_train(args, parser)
    if args.command == "infer":
        return _run_infer(args, parser)
    if args.command == "evaluate":
        return _run_evaluate(args, parser)
    if args.command == "preflight":
        return _run_preflight(args, parser)
    if args.command == "verify-inputs":
        return _run_verify_inputs(args, parser)
    if args.command == "benchmark":
        return _run_benchmark(args, parser)
    parser.error(f"Unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
