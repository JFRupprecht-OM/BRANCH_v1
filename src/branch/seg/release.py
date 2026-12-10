"""Non-skipping release gate for the delivered historical skeleton artifact."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import morphology
import tifffile

from branch.models.errors import ReleaseValidationError
from branch.models.release import (
    FixtureSet,
    ResolvedFixtureCase,
    compare_float32,
    sha256_file,
)
from .portable import SegPortablePredictor, predict_historical_seg_probabilities

PathLike = Union[str, Path]
SEG_RELEASE_CASE_COUNT = 34
SEG_HISTORICAL_MEAN_JACCARD = 0.704124299363577
SEG_PRODUCTION_THRESHOLD = 0.3
SEG_FUNCTIONAL_MAXIMUM_DIFFERENCE_FRACTION = 0.1


def seg_release_functional_metrics(
    reference_probability: np.ndarray,
    candidate_probability: np.ndarray,
) -> Mapping[str, Any]:
    """Evaluate the locked threshold-0.3, per-case XOR/OR promotion gate."""
    reference = np.asarray(reference_probability)
    candidate = np.asarray(candidate_probability)
    if reference.shape != candidate.shape or reference.ndim < 2:
        raise ValueError("SEG functional-gate inputs must be same-shape image arrays")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(candidate)):
        raise ValueError("SEG functional-gate inputs must be finite")
    reference_mask = reference > SEG_PRODUCTION_THRESHOLD
    candidate_mask = candidate > SEG_PRODUCTION_THRESHOLD
    union = np.logical_or(reference_mask, candidate_mask)
    intersection = np.logical_and(reference_mask, candidate_mask)
    xor = np.logical_xor(reference_mask, candidate_mask)
    union_pixels = int(np.count_nonzero(union))
    intersection_pixels = int(np.count_nonzero(intersection))
    xor_pixels = int(np.count_nonzero(xor))
    reference_pixels = int(np.count_nonzero(reference_mask))
    candidate_pixels = int(np.count_nonzero(candidate_mask))
    difference_fraction = xor_pixels / union_pixels if union_pixels else 0.0
    dice_denominator = reference_pixels + candidate_pixels
    dice = 2 * intersection_pixels / dice_denominator if dice_denominator else 1.0
    iou = intersection_pixels / union_pixels if union_pixels else 1.0
    return {
        "threshold": SEG_PRODUCTION_THRESHOLD,
        "maximum_difference_fraction": SEG_FUNCTIONAL_MAXIMUM_DIFFERENCE_FRACTION,
        "reference_pixels": reference_pixels,
        "candidate_pixels": candidate_pixels,
        "intersection_pixels": intersection_pixels,
        "union_pixels": union_pixels,
        "xor_pixels": xor_pixels,
        "difference_fraction": float(difference_fraction),
        "dice": float(dice),
        "iou": float(iou),
        "passed": bool(
            difference_fraction <= SEG_FUNCTIONAL_MAXIMUM_DIFFERENCE_FRACTION
        ),
    }


def historical_asymmetric_tolerant_jaccard(
    truth: np.ndarray,
    probability: np.ndarray,
    *,
    threshold: float = 0.3,
    distance: float = 10.0,
) -> float:
    """Preserve the executable evaluator, including its dead soma subtraction."""
    ground = np.asarray(truth)
    predicted = np.asarray(probability)
    if ground.ndim != 2 or predicted.ndim != 2 or ground.shape != predicted.shape:
        raise ValueError("Historical SEG truth and probability must be same-size 2D arrays")
    if not np.all(np.isfinite(ground)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Historical SEG metric inputs must be finite")
    pred_skeleton = morphology.skeletonize(predicted > threshold)
    collapsed_ground = morphology.skeletonize(ground > 0)
    ground_skeleton = collapsed_ground == 1
    extended_ground = distance_transform_edt(1 - ground_skeleton) <= distance
    ground_soma = collapsed_ground == 2
    positive_prediction = pred_skeleton > 0
    numerator = np.sum(extended_ground * positive_prediction)
    denominator = np.sum((ground_skeleton + positive_prediction) > 0) - np.sum(
        (ground_soma * positive_prediction) > 0
    )
    return float(numerator / max(float(denominator), 1e-14))


def _read_tiff(path: Path, label: str) -> np.ndarray:
    try:
        value = np.asarray(tifffile.imread(str(path)))
    except Exception as exc:
        raise ReleaseValidationError(f"Could not read {label} TIFF {path}: {exc}") from exc
    if value.dtype.kind not in "uifb" or not np.all(np.isfinite(value)):
        raise ReleaseValidationError(f"{label} TIFF must contain finite real values: {path}")
    return value


def _write_prediction(path: Path, value: np.ndarray) -> Mapping[str, Any]:
    target = path.resolve()
    if target.exists():
        raise ReleaseValidationError(f"Refusing to overwrite release prediction {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + ".partial" + target.suffix)
    if temporary.exists():
        raise ReleaseValidationError(f"Refusing to overwrite partial release prediction {temporary}")
    try:
        tifffile.imwrite(str(temporary), np.asarray(value, dtype=np.float32), metadata=None)
        with temporary.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": target.name,
        "byte_size": target.stat().st_size,
        "sha256": sha256_file(target),
    }


def _dataset_inventory(root: Path) -> Mapping[str, Any]:
    directories = {
        "input": root / "test" / "image",
        "truth": root / "test" / "mask",
        "reference_prediction": root / "test" / "Unet",
    }
    for label, directory in directories.items():
        if not directory.is_dir():
            raise ReleaseValidationError(f"SEG release dataset is missing {label} directory: {directory}")
    names = {
        label: {path.name for path in directory.glob("*.tif") if path.is_file()}
        for label, directory in directories.items()
    }
    common = sorted(set.intersection(*(set(values) for values in names.values())))
    if len(common) != SEG_RELEASE_CASE_COUNT:
        raise ReleaseValidationError(
            f"SEG release dataset must have exactly {SEG_RELEASE_CASE_COUNT} common TIFF names, got {len(common)}"
        )
    mismatches = {
        f"{left}_minus_{right}": sorted(names[left] - names[right])
        for left in sorted(names)
        for right in sorted(names)
        if left != right
    }
    return {"common": common, "mismatches": mismatches, "counts": {key: len(value) for key, value in names.items()}}


def validate_seg_release(
    *,
    predictor: SegPortablePredictor,
    cases: Sequence[ResolvedFixtureCase],
    fixtures: FixtureSet,
    dataset_root: PathLike,
    prediction_directory: PathLike,
) -> Mapping[str, Any]:
    """Generate, cross-version compare, and score every one of the 34 cases."""
    if len(cases) != SEG_RELEASE_CASE_COUNT:
        raise ReleaseValidationError(
            f"SEG release requires {SEG_RELEASE_CASE_COUNT} cases, got {len(cases)}"
        )
    root = Path(dataset_root).expanduser().resolve()
    inventory = _dataset_inventory(root)
    if [case.case_id for case in cases] != inventory["common"]:
        raise ReleaseValidationError("SEG fixture case IDs do not equal the exact 34 common rerun filenames")
    predictions = Path(prediction_directory).expanduser().resolve()
    predictions.mkdir(parents=True, exist_ok=False)
    per_case = []
    reference_scores = []
    generated_scores = []
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for index, case in enumerate(cases):
        expected_paths = {
            "input": f"test/image/{case.case_id}",
            "truth": f"test/mask/{case.case_id}",
            "reference_prediction": f"test/Unet/{case.case_id}",
        }
        for key, expected in expected_paths.items():
            record = case.records[key]
            if record.store != "dataset" or record.path != expected:
                raise ReleaseValidationError(
                    f"SEG case {case.case_id!r} {key} must be dataset-relative {expected!r}"
                )
        image = _read_tiff(case.files["input"], "SEG input")
        truth = _read_tiff(case.files["truth"], "SEG truth")
        reference = _read_tiff(case.files["reference_prediction"], "SEG reference prediction")
        if image.ndim != 2 or truth.shape != image.shape or reference.shape != image.shape:
            raise ReleaseValidationError(
                f"SEG case {case.case_id!r} requires same-size 2D input/truth/reference arrays"
            )
        if reference.dtype != np.float32:
            raise ReleaseValidationError(
                f"SEG case {case.case_id!r} reference prediction must be float32, got {reference.dtype}"
            )
        generated = predict_historical_seg_probabilities(image, predictor=predictor)[0, 0]
        comparison = compare_float32(
            generated,
            reference,
            rtol=fixtures.rtol,
            atol=fixtures.atol,
            label=f"SEG case {case.case_id!r} cross-version prediction",
        )
        maximum_absolute = max(maximum_absolute, comparison["maximum_absolute_difference"])
        maximum_relative = max(maximum_relative, comparison["maximum_relative_difference"])
        reference_score = historical_asymmetric_tolerant_jaccard(truth, reference)
        generated_score = historical_asymmetric_tolerant_jaccard(truth, generated)
        reference_scores.append(reference_score)
        generated_scores.append(generated_score)
        output = _write_prediction(predictions / f"{index:03d}.tif", generated)
        per_case.append(
            {
                "case_id": case.case_id,
                "reference_historical_jaccard": reference_score,
                "generated_historical_jaccard": generated_score,
                "cross_version": comparison,
                "generated_prediction": output,
                "fixture_files": {
                    key: {"path": case.records[key].path, "sha256": case.records[key].sha256}
                    for key in sorted(case.records)
                },
            }
        )
    reference_mean = float(np.mean(np.asarray(reference_scores, dtype=np.float64)))
    generated_mean = float(np.mean(np.asarray(generated_scores, dtype=np.float64)))
    if not math_isclose(reference_mean, SEG_HISTORICAL_MEAN_JACCARD):
        raise ReleaseValidationError(
            f"Packaged SEG oracle changed: expected {SEG_HISTORICAL_MEAN_JACCARD}, got {reference_mean}"
        )
    if not math_isclose(generated_mean, SEG_HISTORICAL_MEAN_JACCARD):
        raise ReleaseValidationError(
            f"Generated SEG historical mean changed: expected {SEG_HISTORICAL_MEAN_JACCARD}, got {generated_mean}"
        )
    return {
        "profile": "seg_historical_skeleton_release_v1",
        "case_count": len(per_case),
        "skipped": 0,
        "cross_version": {
            "passed": True,
            "rtol": fixtures.rtol,
            "atol": fixtures.atol,
            "maximum_absolute_difference": maximum_absolute,
            "maximum_relative_difference": maximum_relative,
        },
        "historical_metric": {
            "name": "historical_asymmetric_10px_tolerant_jaccard",
            "threshold": 0.3,
            "distance_px": 10,
            "ground_truth_collapsed_before_helper": True,
            "soma_subtraction_dead_code": True,
            "reference_mean": reference_mean,
            "generated_mean": generated_mean,
            "expected_mean": SEG_HISTORICAL_MEAN_JACCARD,
        },
        "dataset_inventory": inventory,
        "per_case": per_case,
        "scientifically_promoted": False,
        "headline_claim_resolved": False,
    }


def math_isclose(actual: float, expected: float) -> bool:
    return bool(np.isclose(actual, expected, rtol=0.0, atol=1e-12))
