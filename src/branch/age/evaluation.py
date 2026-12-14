"""Checkpoint-free and model-result evaluation orchestration for Branch.Age."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import tifffile

from .baselines import unavailable_baseline
from .config import SAFE_EVAL_RUNTIME_PROFILE
from .contracts import AgeResult, EVALUATION_SCHEMA, TEMPORAL_HISTORY
from .io import sha256_file
from .metrics import binary_metrics, compute_age_metrics, probabilistic_age_metrics, young_structure_metrics
from .targets import sparse_one_based_to_canonical

PathLike = Union[str, Path]


def evaluate_age_result(
    result: AgeResult,
    truth_age: np.ndarray,
    truth_validity: np.ndarray,
    *,
    truth_capped: Optional[np.ndarray] = None,
    truth_birth_frame: Optional[np.ndarray] = None,
    dense_support_truth: Optional[np.ndarray] = None,
    age_probabilities: Optional[np.ndarray] = None,
    support_probability: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    truth = np.asarray(truth_age)
    valid = np.asarray(truth_validity, dtype=bool)
    if truth.shape != result.age_frames.shape or valid.shape != truth.shape:
        raise ValueError("AGE result and truth arrays must have identical [N,Y,X] shapes")
    scorable = valid & result.validity_mask
    metrics = compute_age_metrics(
        truth,
        result.age_frames,
        scorable,
        truth_capped=truth_capped,
        prediction_capped=result.capped_mask if truth_capped is not None else None,
        truth_birth_frame=truth_birth_frame,
        prediction_birth_frame=result.birth_frame_map if truth_birth_frame is not None else None,
    )
    support = None
    support_truth = None
    if dense_support_truth is not None:
        support_truth = np.asarray(dense_support_truth, dtype=bool)
        if support_truth.shape != truth.shape:
            raise ValueError("Dense support truth must match AGE result")
        support = binary_metrics(support_truth, result.validity_mask)
    probabilistic = None
    young = None
    if age_probabilities is not None:
        support_kwargs: Dict[str, Any] = {}
        if support_probability is not None and support_truth is not None:
            support_kwargs = {
                "support_probability": support_probability,
                "support_truth": support_truth,
                "support_validity": np.ones(valid.shape, dtype=bool),
            }
        probabilistic = probabilistic_age_metrics(
            age_probabilities,
            np.rint(truth).astype(np.int64),
            valid,
            **support_kwargs,
        )
        young = young_structure_metrics(
            age_probabilities,
            truth,
            valid,
            support_probability=support_probability,
            support_truth=support_truth,
            evaluation_mask=(
                np.ones(valid.shape, dtype=bool) if support_truth is not None else valid
            ),
        )
    elif support_probability is not None:
        raise ValueError("support_probability requires age_probabilities")
    return {
        "schema_version": EVALUATION_SCHEMA,
        "profile": "canonical_result_v1",
        "metrics": metrics,
        "support_metrics": support,
        "probabilistic_metrics": probabilistic,
        "young_structure_thresholds_0_to_7": young,
        "source_frame_indices": result.source_frame_indices.tolist(),
        "checkpoint_status": {
            "provisional": result.run_manifest.get("checkpoint", {}).get("provisional"),
            "promoted": result.run_manifest.get("checkpoint", {}).get("promoted"),
            "selection_scope": result.run_manifest.get("checkpoint", {}).get("selection_scope"),
            # A manifest without runtime_profile predates 2026-10-28 and ran the safe runtime;
            # historical-runtime manifests have always recorded their runtime_profile.
            "runtime_profile": result.run_manifest.get("runtime_profile", SAFE_EVAL_RUNTIME_PROFILE),
            "runtime_profile_recorded": "runtime_profile" in result.run_manifest,
            "runtime_promoted": result.run_manifest.get("runtime_promoted"),
        },
        "warnings": list(result.warnings),
    }

def _legacy_movie_records(dataset_root: Path) -> Sequence[Dict[str, Path]]:
    records = []
    for truth in sorted(dataset_root.rglob("sparse_age.tif")):
        if truth.parent.name != "flow_track_opened_skel":
            continue
        movie_root = truth.parent.parent
        prediction = movie_root / "ij_sift" / "age_64_forward.tif"
        movie = movie_root / "movie_dt60s_ij_sift.tif"
        records.append({"root": movie_root, "truth": truth, "prediction": prediction, "movie": movie})
    return records


def evaluate_packaged_legacy_predictions(
    dataset_root: PathLike,
    *,
    require_axes_override: bool = True,
) -> Dict[str, Any]:
    """Characterize packaged predictions without loading an AGE checkpoint."""

    root = Path(dataset_root).expanduser().resolve()
    records = _legacy_movie_records(root)
    if not records:
        raise ValueError(f"No packaged sparse AGE truth found under {root}")
    if require_axes_override is not True:
        raise ValueError("Packaged real movies require an explicit ZYX -> TYX assertion")
    native_truth_parts = []
    native_prediction_parts = []
    canonical_truth_parts = []
    one_based_prediction_parts = []
    zero_based_prediction_parts = []
    per_movie = []
    errors = []
    for record in records:
        missing = [name for name in ("truth", "prediction", "movie") if not record[name].is_file()]
        if missing:
            errors.append(
                {"movie": record["root"].relative_to(root).as_posix(), "missing": missing}
            )
            continue
        with tifffile.TiffFile(str(record["movie"])) as tif:
            storage_axes = str(tif.series[0].axes).upper()
            movie_shape = tuple(int(item) for item in tif.series[0].shape)
        if storage_axes != "ZYX":
            raise ValueError(
                f"Packaged real AGE movie unexpectedly declares {storage_axes!r}: {record['movie']}"
            )
        truth = np.asarray(tifffile.imread(str(record["truth"])))
        prediction = np.asarray(tifffile.imread(str(record["prediction"])), dtype=np.float32)
        if truth.ndim != 3 or prediction.ndim != 3:
            raise ValueError("Packaged AGE truth and prediction must be three-dimensional")
        expected = truth.shape[0] - TEMPORAL_HISTORY + 1
        if prediction.shape != (expected,) + truth.shape[1:]:
            raise ValueError(
                f"AGE prediction {record['prediction']} shape {prediction.shape} does not match "
                f"truth-aligned {(expected,) + truth.shape[1:]}"
            )
        if movie_shape != truth.shape:
            raise ValueError("Packaged AGE movie and sparse truth shapes do not match")
        aligned_truth = truth[TEMPORAL_HISTORY - 1 :]
        valid = aligned_truth > 0
        native_truth = np.minimum(aligned_truth[valid].astype(np.float64), 64.0)
        stored_prediction = np.clip(prediction[valid].astype(np.float64) * 64.0, 0.0, 64.0)
        canonical_truth = np.minimum(aligned_truth[valid].astype(np.float64) - 1.0, 63.0)
        one_based_prediction = np.clip(stored_prediction - 1.0, 0.0, 63.0)
        zero_based_prediction = np.clip(stored_prediction, 0.0, 63.0)
        native_truth_parts.append(native_truth)
        native_prediction_parts.append(stored_prediction)
        canonical_truth_parts.append(canonical_truth)
        one_based_prediction_parts.append(one_based_prediction)
        zero_based_prediction_parts.append(zero_based_prediction)
        per_movie.append(
            {
                "movie": record["root"].relative_to(root).as_posix(),
                "storage_declared_axes": storage_axes,
                "asserted_scientific_axes": "TYX",
                "axis_assertion_verified": False,
                "sampling_status": "asserted",
                "prediction_to_source_offset": 63,
                "scorable_pixels": int(valid.sum()),
                "native_legacy": compute_age_metrics(native_truth, stored_prediction),
                "one_based_source_diagnostic": compute_age_metrics(
                    canonical_truth, one_based_prediction
                ),
                "zero_based_source_diagnostic": compute_age_metrics(
                    canonical_truth, zero_based_prediction
                ),
                "files": {
                    name: {"path": str(path), "sha256": sha256_file(path)}
                    for name, path in record.items()
                    if name != "root"
                },
            }
        )
    if not per_movie:
        raise ValueError(f"No complete packaged AGE movie records were available; errors={errors}")
    native_truth = np.concatenate(native_truth_parts)
    native_prediction = np.concatenate(native_prediction_parts)
    canonical_truth = np.concatenate(canonical_truth_parts)
    one_based_prediction = np.concatenate(one_based_prediction_parts)
    zero_based_prediction = np.concatenate(zero_based_prediction_parts)
    return {
        "schema_version": EVALUATION_SCHEMA,
        "profile": "packaged_legacy_real_v1",
        "checkpoint_required": False,
        "movie_count": len(per_movie),
        "scorable_pixels": int(native_truth.size),
        "metric_of_record": "age_category_mae",
        "native_legacy": compute_age_metrics(native_truth, native_prediction),
        "one_based_source_diagnostic": compute_age_metrics(
            canonical_truth, one_based_prediction
        ),
        "zero_based_source_diagnostic": compute_age_metrics(
            canonical_truth, zero_based_prediction
        ),
        "per_movie": per_movie,
        "excluded_records": errors,
        "propagation_baseline": unavailable_baseline(
            "Packaged ij_sift/unet_membrane.tif files are absent",
            ["aligned binary membrane mask for every real movie"],
        ),
        "limitations": [
            "artificial target base remains unknown",
            "signed bias cannot detect newborn pixels suppressed from predicted support",
            "sparse zero is unknown rather than background",
            "dense support metrics are unavailable",
            "physical frame intervals are unverified; metrics are in frames",
            "the packaged files ij_sift/age_64_forward.tif date from July 2024 and are not the output "
            "of age-default; the article's experimental value 7.3 is age-default with its default "
            "runtime (7.25)",
        ],
    }


def evaluate_sparse_result(
    result: AgeResult,
    sparse_one_based: np.ndarray,
    *,
    sparse_source_frame_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    labels = np.asarray(sparse_one_based)
    if labels.ndim != 3:
        raise ValueError("Sparse AGE truth must have shape [T,Y,X]")
    if sparse_source_frame_indices is None:
        sparse_source_frame_indices = np.arange(labels.shape[0], dtype=np.int64)
    indices = np.asarray(sparse_source_frame_indices, dtype=np.int64)
    if indices.shape != (labels.shape[0],):
        raise ValueError("Sparse source indices must match truth planes")
    lookup = {int(value): index for index, value in enumerate(indices)}
    try:
        positions = [lookup[int(value)] for value in result.source_frame_indices]
    except KeyError as exc:
        raise ValueError(f"Sparse truth lacks result source frame {exc.args[0]}") from exc
    aligned = labels[positions]
    converted = sparse_one_based_to_canonical(aligned)
    scorable = converted["validity_mask"] & result.validity_mask
    report = evaluate_age_result(
        result,
        converted["age_frames"],
        scorable,
        truth_capped=converted["capped_mask"],
    )
    report["profile"] = "real_sparse_one_based_v1"
    report["limitations"] = [
        "sparse zero is unknown",
        "dense support/background metrics are unavailable",
        "support-eroded newborn pixels cannot be scored",
    ]
    return report


def write_evaluation(path: PathLike, report: Mapping[str, Any]) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(dict(report), stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return target
