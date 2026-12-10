"""Non-skipping artificial-corpus release gate for the weighted AGE artifact."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import numpy as np
import tifffile

from branch.models.errors import ReleaseValidationError
from branch.models.release import (
    FixtureSet,
    ResolvedFixtureCase,
    compare_float32,
    sha256_file,
)
from .checkpoints import AgePredictor
from .portable import predict_historical_age_scalar

PathLike = Union[str, Path]
AGE_RELEASE_CASE_COUNT = 33
AGE_HISTORICAL_MASKED_MSE = 0.0753770717250928


def legacy_masked_mse(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Mean squared error on y > 0 for one example, exactly as the legacy tester."""
    target = np.asarray(truth)
    predicted = np.asarray(prediction)
    if target.ndim == 3 and target.shape[0] == 1:
        target = target[0]
    if target.ndim != 2 or predicted.ndim != 2 or target.shape != predicted.shape:
        raise ValueError("AGE legacy MSE requires same-size 2D truth and prediction")
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(predicted)):
        raise ValueError("AGE legacy MSE inputs must be finite")
    mask = target > 0
    if not np.any(mask):
        raise ValueError("AGE legacy MSE requires at least one y > 0 pixel per case")
    return float(np.mean((predicted[mask] - target[mask]) ** 2))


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
    image_directory = root / "test" / "image"
    truth_directory = root / "test" / "mask"
    if not image_directory.is_dir() or not truth_directory.is_dir():
        raise ReleaseValidationError("AGE release dataset must contain test/image and test/mask")
    images = {path.name for path in image_directory.glob("*.tif") if path.is_file()}
    truth = {path.name for path in truth_directory.glob("*.tif") if path.is_file()}
    common = sorted(images & truth)
    if len(common) != AGE_RELEASE_CASE_COUNT or images != truth:
        raise ReleaseValidationError(
            f"AGE release dataset must contain exactly {AGE_RELEASE_CASE_COUNT} matched cases; "
            f"image={len(images)}, truth={len(truth)}, common={len(common)}"
        )
    return {"case_ids": common, "image_only": sorted(images - truth), "truth_only": sorted(truth - images)}


def validate_age_release(
    *,
    predictor: AgePredictor,
    cases: Sequence[ResolvedFixtureCase],
    fixtures: FixtureSet,
    dataset_root: PathLike,
    prediction_directory: PathLike,
) -> Mapping[str, Any]:
    """Run all 33 cases with provisional opt-in already enforced by the loader."""
    if len(cases) != AGE_RELEASE_CASE_COUNT:
        raise ReleaseValidationError(
            f"AGE release requires {AGE_RELEASE_CASE_COUNT} cases, got {len(cases)}"
        )
    if not predictor.provisional or predictor.promoted:
        raise ReleaseValidationError("AGE release artifact must remain provisional and unpromoted")
    root = Path(dataset_root).expanduser().resolve()
    inventory = _dataset_inventory(root)
    if [case.case_id for case in cases] != inventory["case_ids"]:
        raise ReleaseValidationError("AGE fixture case IDs do not equal the locked 33-case test split")
    predictions = Path(prediction_directory).expanduser().resolve()
    predictions.mkdir(parents=True, exist_ok=False)
    per_case = []
    reference_mse = []
    generated_mse = []
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for index, case in enumerate(cases):
        expected_paths = {
            "input": f"test/image/{case.case_id}",
            "truth": f"test/mask/{case.case_id}",
            "reference_prediction": f"predictions/{case.case_id}",
        }
        for key, expected in expected_paths.items():
            record = case.records[key]
            expected_store = "reference" if key == "reference_prediction" else "dataset"
            if record.store != expected_store or record.path != expected:
                raise ReleaseValidationError(
                    f"AGE case {case.case_id!r} {key} must be {expected_store}-relative {expected!r}"
                )
        image = _read_tiff(case.files["input"], "AGE input")
        truth = _read_tiff(case.files["truth"], "AGE truth")
        reference = _read_tiff(case.files["reference_prediction"], "AGE reference prediction")
        if image.ndim != 3 or image.shape[0] != 64:
            raise ReleaseValidationError(f"AGE case {case.case_id!r} input must have shape [64,Y,X]")
        if truth.shape != (1,) + image.shape[1:]:
            raise ReleaseValidationError(f"AGE case {case.case_id!r} truth must have shape [1,Y,X]")
        if reference.shape == (1,) + image.shape[1:]:
            reference = reference[0]
        if reference.shape != image.shape[1:] or reference.dtype != np.float32:
            raise ReleaseValidationError(
                f"AGE case {case.case_id!r} reference must be float32 [Y,X]"
            )
        generated = predict_historical_age_scalar(image, predictor=predictor)
        comparison = compare_float32(
            generated,
            reference,
            rtol=fixtures.rtol,
            atol=fixtures.atol,
            label=f"AGE case {case.case_id!r} cross-version prediction",
        )
        maximum_absolute = max(maximum_absolute, comparison["maximum_absolute_difference"])
        maximum_relative = max(maximum_relative, comparison["maximum_relative_difference"])
        reference_value = legacy_masked_mse(truth, reference)
        generated_value = legacy_masked_mse(truth, generated)
        reference_mse.append(reference_value)
        generated_mse.append(generated_value)
        output = _write_prediction(predictions / f"{index:03d}.tif", generated)
        per_case.append(
            {
                "case_id": case.case_id,
                "reference_masked_mse": reference_value,
                "generated_masked_mse": generated_value,
                "scorable_pixels": int(np.sum(truth > 0)),
                "cross_version": comparison,
                "generated_prediction": output,
                "fixture_files": {
                    key: {"path": case.records[key].path, "sha256": case.records[key].sha256}
                    for key in sorted(case.records)
                },
            }
        )
    reference_mean = float(np.mean(np.asarray(reference_mse, dtype=np.float64)))
    generated_mean = float(np.mean(np.asarray(generated_mse, dtype=np.float64)))
    if not np.isclose(reference_mean, AGE_HISTORICAL_MASKED_MSE, rtol=0.0, atol=1e-12):
        raise ReleaseValidationError(
            f"AGE reference prediction oracle changed: expected {AGE_HISTORICAL_MASKED_MSE}, got {reference_mean}"
        )
    if not np.isclose(
        generated_mean,
        AGE_HISTORICAL_MASKED_MSE,
        rtol=fixtures.rtol,
        atol=fixtures.atol,
    ):
        raise ReleaseValidationError(
            f"AGE generated masked MSE changed: expected {AGE_HISTORICAL_MASKED_MSE}, got {generated_mean}"
        )
    return {
        "profile": "age_historical_artificial_33_case_release_v1",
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
            "name": "per_example_y_gt_0_masked_mse_then_case_mean",
            "reference_mean": reference_mean,
            "generated_mean": generated_mean,
            "expected_mean": AGE_HISTORICAL_MASKED_MSE,
        },
        "dataset_inventory": inventory,
        "per_case": per_case,
        "provisional": True,
        "selection_scope": "internal_validation_only",
        "source_independence_verified": False,
        "scientifically_promoted": False,
        "real_movie_characterization_required": False,
    }
