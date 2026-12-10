"""Non-skipping release gate for the delivered historical BUD artifact."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import numpy as np
import tifffile
from skimage import measure

from branch.models.errors import ReleaseValidationError
from branch.models.release import (
    FixtureSet,
    ResolvedFixtureCase,
    compare_float32,
    sha256_file,
)
from .config import EvaluationConfig, PostprocessingConfig
from .contracts import SequenceMetadata
from .historical import (
    BUD_HISTORICAL_ARTIFACT_ID,
    HistoricalBudPredictor,
    predict_historical_bud_probabilities,
)
from .legacy import (
    evaluate_legacy_dataset,
    legacy_component_metrics,
    legacy_filtered_prediction,
)
from .metrics import match_events
from .postprocessing import extract_events

PathLike = Union[str, Path]
BUD_RELEASE_CASE_COUNT = 26
BUD_REAUDITED_COUNTS = (242, 51, 64)
BUD_REAUDITED_F1 = 0.8080133555926544
BUD_SHIPPED_IMPLICIT_COUNTS = (242, 51, 62)
BUD_SHIPPED_IMPLICIT_F1 = 0.8107202680067002
_OVERLAP_PREFIXES = (
    "23.11.24 221NG overnight 30s Roper_movie-2",
    "23.12.07 221NG overnight 30s-cut_1",
    "23.12.07 221NG overnight 30s-cut_2",
)
BUD_EVAL_FUNCTIONAL_GATE_ID = "bud-eval-functional-gate-20260731-v1"
BUD_EVAL_FUNCTIONAL_GATE_SHA256 = (
    "3dcf34175e45a2940fb469bb87909f91367b42e35b714ca94121e89178b2c5c5"
)
BUD_FUNCTIONAL_SPATIAL_TOLERANCE_PX = 5.0
BUD_NORMAL_MIN_AREA_PX = 12
BUD_NORMAL_THRESHOLD = 0.5
_STRICTLY_GREATER_THAN_HALF = float(
    np.nextafter(np.float32(0.5), np.float32(1.0))
)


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
        "path": target.as_posix(),
        "byte_size": target.stat().st_size,
        "sha256": sha256_file(target),
    }


def _dataset_inventory(root: Path) -> Mapping[str, Any]:
    masks = sorted(root.rglob("mask_middle_frame.tif"))
    case_ids = [path.parent.relative_to(root).as_posix() for path in masks]
    if len(case_ids) != BUD_RELEASE_CASE_COUNT or len(case_ids) != len(set(case_ids)):
        raise ReleaseValidationError(
            f"BUD release dataset must contain exactly {BUD_RELEASE_CASE_COUNT} unique movies, got {len(case_ids)}"
        )
    required = {
        "input": "movie.tif",
        "truth": "mask_middle_frame.tif",
        "skeleton": "skeleton/skel_stack.tif",
        "reference_prediction": "nn_real/new_branches_ad.tif",
    }
    missing = []
    for case_id in case_ids:
        movie = root / Path(*case_id.split("/"))
        for key, relative in required.items():
            if not (movie / Path(*relative.split("/"))).is_file():
                missing.append(f"{case_id}:{key}")
    if missing:
        raise ReleaseValidationError("BUD release dataset is incomplete: " + ", ".join(missing))
    overlap = sorted(
        case_id for case_id in case_ids if any(case_id.startswith(prefix) for prefix in _OVERLAP_PREFIXES)
    )
    if len(overlap) != 7:
        raise ReleaseValidationError(
            f"BUD same-acquisition overlap inventory changed: expected 7 cases, got {len(overlap)}"
        )
    return {"case_ids": case_ids, "same_acquisition_overlap": overlap, "clean_cases": sorted(set(case_ids) - set(overlap))}


def _assert_oracle(report: Mapping[str, Any], expected: tuple[int, int, int], f1: float, label: str) -> None:
    actual = (report["tp"], report["fp"], report["fn"])
    if actual != expected or not np.isclose(report["f1"], f1, rtol=0.0, atol=1e-12):
        raise ReleaseValidationError(
            f"{label} BUD oracle changed: expected counts={expected}, f1={f1}; "
            f"got counts={actual}, f1={report['f1']}"
        )


def _metric_counts(tp: int, fp: int, fn: int) -> Mapping[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _event_equivalence(
    *,
    candidate_labels: np.ndarray,
    candidate_events: Sequence[Any],
    reference_labels: np.ndarray,
    reference_events: Sequence[Any],
) -> Mapping[str, Any]:
    matching = match_events(
        candidate_events,
        candidate_labels,
        reference_events,
        reference_labels,
        EvaluationConfig(
            profile="canonical_v1",
            temporal_tolerance_frames=0,
            spatial_tolerance_px=BUD_FUNCTIONAL_SPATIAL_TOLERANCE_PX,
        ),
    )
    matched = []
    for item in matching.matches:
        candidate = candidate_events[item.prediction_index]
        reference = reference_events[item.truth_index]
        centroid_distance = float(
            np.linalg.norm(
                np.asarray(candidate.centroid_rc, dtype=np.float64)
                - np.asarray(reference.centroid_rc, dtype=np.float64)
            )
        )
        matched.append(
            {
                "candidate_event_id": candidate.event_id,
                "reference_event_id": reference.event_id,
                "transition_index": int(candidate.transition_index),
                "candidate_centroid_rc": list(candidate.centroid_rc),
                "reference_centroid_rc": list(reference.centroid_rc),
                "centroid_distance_px": centroid_distance,
                "minimum_mask_distance_px": float(item.spatial_error_px),
                "iou": float(item.iou),
                "candidate_area_px": int(candidate.area_px),
                "reference_area_px": int(reference.area_px),
            }
        )
    counts = _metric_counts(
        len(matching.matches),
        len(matching.unmatched_predictions),
        len(matching.unmatched_truths),
    )
    return {
        **counts,
        "candidate_event_count": len(candidate_events),
        "reference_event_count": len(reference_events),
        "matched": matched,
        "additional_candidate_detections": [
            candidate_events[index].to_dict()
            for index in matching.unmatched_predictions
        ],
        "missed_reference_detections": [
            reference_events[index].to_dict()
            for index in matching.unmatched_truths
        ],
        "matched_candidate_indices": [
            int(item.prediction_index) for item in matching.matches
        ],
        "matched_reference_indices": [
            int(item.truth_index) for item in matching.matches
        ],
    }


def _ground_assignment(
    ground_truth: np.ndarray,
    event_labels: np.ndarray,
) -> Mapping[str, Any]:
    ground_labels, ground_count = measure.label(
        np.asarray(ground_truth, dtype=bool),
        return_num=True,
        connectivity=1,
    )
    prediction_labels = np.asarray(event_labels)
    if prediction_labels.ndim == 3:
        if prediction_labels.shape[0] != 1:
            raise ValueError("BUD biological event labels must contain one transition")
        prediction_labels = prediction_labels[0]
    working = prediction_labels.copy()
    matches = []
    missed_ground_labels = []
    for ground_label in range(1, ground_count + 1):
        intersecting, counts = np.unique(
            working[ground_labels == ground_label],
            return_counts=True,
        )
        keep = intersecting != 0
        intersecting = intersecting[keep]
        counts = counts[keep]
        if not intersecting.size:
            missed_ground_labels.append(int(ground_label))
            continue
        selected = int(intersecting[int(np.argmax(counts))])
        matches.append(
            {
                "ground_label": int(ground_label),
                "prediction_label": selected,
                "overlap_px": int(np.max(counts)),
            }
        )
        working[working == selected] = 0
    false_positive_labels = sorted(int(value) for value in np.unique(working) if value)
    return {
        "ground_component_count": int(ground_count),
        "prediction_component_count": int(np.max(event_labels)) if np.size(event_labels) else 0,
        "matches": matches,
        "matched_ground_labels": [item["ground_label"] for item in matches],
        "matched_prediction_labels": [item["prediction_label"] for item in matches],
        "missed_ground_labels": missed_ground_labels,
        "false_positive_prediction_labels": false_positive_labels,
    }


def _raw_probability_comparison(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> Mapping[str, Any]:
    left = np.asarray(candidate, dtype=np.float32)
    right = np.asarray(reference, dtype=np.float32)
    difference = np.abs(left - right)
    denominator = np.maximum(np.abs(right), np.finfo(np.float32).tiny)
    return {
        "passed_locked_float_tolerance": bool(
            np.allclose(left, right, rtol=rtol, atol=atol, equal_nan=False)
        ),
        "rtol": float(rtol),
        "atol": float(atol),
        "maximum_absolute_difference": float(np.max(difference)),
        "mean_absolute_difference": float(np.mean(difference, dtype=np.float64)),
        "maximum_relative_difference": float(
            np.max(difference.astype(np.float64) / denominator.astype(np.float64))
        ),
        "threshold_crossings_reference_only": int(
            np.logical_and(right >= BUD_NORMAL_THRESHOLD, left < BUD_NORMAL_THRESHOLD).sum()
        ),
        "threshold_crossings_candidate_only": int(
            np.logical_and(left >= BUD_NORMAL_THRESHOLD, right < BUD_NORMAL_THRESHOLD).sum()
        ),
        "pixel_count": int(difference.size),
        "absolute_difference_sum": float(
            np.sum(difference, dtype=np.float64)
        ),
        "candidate_below_zero_count": int(np.sum(left < 0.0)),
        "candidate_above_one_count": int(np.sum(left > 1.0)),
        "candidate_maximum_overshoot": float(
            np.max(left[left > 1.0] - 1.0)
        ) if np.any(left > 1.0) else 0.0,
    }


def audit_bud_eval_functional_equivalence(
    *,
    predictor: HistoricalBudPredictor,
    cases: Sequence[ResolvedFixtureCase],
    fixtures: FixtureSet,
    dataset_root: PathLike,
    prediction_directory: PathLike,
    use_existing_predictions: bool = False,
) -> Mapping[str, Any]:
    """Evaluate the corrected eval-mode artifact without gating on raw float equality."""
    if len(cases) != BUD_RELEASE_CASE_COUNT:
        raise ReleaseValidationError(
            f"BUD functional audit requires {BUD_RELEASE_CASE_COUNT} cases, got {len(cases)}"
        )
    if predictor.model.training:
        raise ReleaseValidationError("Corrected BUD functional audit requires model.eval()")
    root = Path(dataset_root).expanduser().resolve()
    inventory = _dataset_inventory(root)
    if [case.case_id for case in cases] != inventory["case_ids"]:
        raise ReleaseValidationError("BUD fixture case IDs do not equal the exact 26 movie manifest")
    predictions = Path(prediction_directory).expanduser().resolve()
    if use_existing_predictions:
        if not predictions.is_dir():
            raise ReleaseValidationError(
                f"Retained BUD prediction directory was not found: {predictions}"
            )
    else:
        predictions.mkdir(parents=True, exist_ok=False)

    normal_postprocessing = PostprocessingConfig(
        probability_threshold=BUD_NORMAL_THRESHOLD,
        min_area_px=BUD_NORMAL_MIN_AREA_PX,
        connectivity=2,
        temporal_deduplication=False,
    )
    biological_postprocessing = PostprocessingConfig(
        probability_threshold=_STRICTLY_GREATER_THAN_HALF,
        min_area_px=BUD_NORMAL_MIN_AREA_PX,
        connectivity=2,
        temporal_deduplication=False,
    )

    per_case = []
    normal_totals = {"tp": 0, "fp": 0, "fn": 0, "candidate": 0, "reference": 0}
    biological_reference = {"tp": 0, "fp": 0, "fn": 0}
    biological_candidate = {"tp": 0, "fp": 0, "fn": 0}
    raw_maximum_absolute = 0.0
    raw_maximum_relative = 0.0
    raw_absolute_sum = 0.0
    raw_pixel_count = 0
    reference_only_crossings = 0
    candidate_only_crossings = 0
    postprocessing_clip_below_zero_count = 0
    postprocessing_clip_above_one_count = 0
    postprocessing_maximum_overshoot = 0.0
    normal_centroid_distances = []
    normal_mask_distances = []
    normal_per_case_count_match = True
    lost_true_detection_count = 0
    new_false_positive_count = 0
    recovered_true_detection_count = 0
    removed_false_positive_count = 0

    for case in cases:
        expected_paths = {
            "input": f"{case.case_id}/movie.tif",
            "truth": f"{case.case_id}/mask_middle_frame.tif",
            "skeleton": f"{case.case_id}/skeleton/skel_stack.tif",
            "reference_prediction": f"{case.case_id}/nn_real/new_branches_ad.tif",
        }
        for key, expected in expected_paths.items():
            record = case.records[key]
            if record.store != "dataset" or record.path != expected:
                raise ReleaseValidationError(
                    f"BUD case {case.case_id!r} {key} must be dataset-relative {expected!r}"
                )
        movie = _read_tiff(case.files["input"], "BUD movie")
        truth = _read_tiff(case.files["truth"], "BUD truth")
        skeleton = _read_tiff(case.files["skeleton"], "BUD skeleton")
        reference = _read_tiff(
            case.files["reference_prediction"],
            "BUD reference prediction",
        )
        if movie.ndim != 3 or movie.shape[0] != 11:
            raise ReleaseValidationError(
                f"BUD case {case.case_id!r} movie must have shape [11,Y,X]"
            )
        if truth.shape != movie.shape[1:] or skeleton.shape != movie.shape:
            raise ReleaseValidationError(
                f"BUD case {case.case_id!r} truth/skeleton geometry mismatch"
            )
        if reference.shape != (10,) + movie.shape[1:] or reference.dtype != np.float32:
            raise ReleaseValidationError(
                f"BUD case {case.case_id!r} reference must be float32 [10,Y,X]"
            )

        destination = predictions / Path(*case.case_id.split("/")) / "probability.tif"
        if use_existing_predictions:
            generated = _read_tiff(destination, "retained BUD eval-mode prediction")
            if generated.shape != reference.shape or generated.dtype != np.float32:
                raise ReleaseValidationError(
                    f"BUD case {case.case_id!r} retained prediction must be "
                    f"float32 {reference.shape}, got {generated.dtype} {generated.shape}"
                )
            output = {
                "path": destination.relative_to(predictions).as_posix(),
                "byte_size": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        else:
            generated = predict_historical_bud_probabilities(
                movie,
                predictor=predictor,
                crop_size=256,
                margin=128,
                coefficient=5.0,
                batch_size=5,
            )
            output = _write_prediction(destination, generated)
            output = {
                **output,
                "path": destination.relative_to(predictions).as_posix(),
            }
        raw = _raw_probability_comparison(
            generated,
            reference,
            rtol=fixtures.rtol,
            atol=fixtures.atol,
        )
        raw_maximum_absolute = max(
            raw_maximum_absolute,
            raw["maximum_absolute_difference"],
        )
        raw_maximum_relative = max(
            raw_maximum_relative,
            raw["maximum_relative_difference"],
        )
        raw_absolute_sum += raw["absolute_difference_sum"]
        raw_pixel_count += raw["pixel_count"]
        reference_only_crossings += raw["threshold_crossings_reference_only"]
        candidate_only_crossings += raw["threshold_crossings_candidate_only"]
        postprocessing_clip_below_zero_count += raw["candidate_below_zero_count"]
        postprocessing_clip_above_one_count += raw["candidate_above_one_count"]
        postprocessing_maximum_overshoot = max(
            postprocessing_maximum_overshoot,
            raw["candidate_maximum_overshoot"],
        )
        generated_for_postprocessing = np.clip(
            generated,
            0.0,
            1.0,
        ).astype(np.float32, copy=False)
        reference_for_postprocessing = np.clip(
            reference,
            0.0,
            1.0,
        ).astype(np.float32, copy=False)

        metadata = SequenceMetadata(case.case_id, list(range(movie.shape[0])))
        reference_labels, reference_events = extract_events(
            reference_for_postprocessing,
            metadata,
            normal_postprocessing,
        )
        candidate_labels, candidate_events = extract_events(
            generated_for_postprocessing,
            metadata,
            normal_postprocessing,
        )
        normal = _event_equivalence(
            candidate_labels=candidate_labels,
            candidate_events=candidate_events,
            reference_labels=reference_labels,
            reference_events=reference_events,
        )
        for key in ("tp", "fp", "fn"):
            normal_totals[key] += normal[key]
        normal_totals["candidate"] += normal["candidate_event_count"]
        normal_totals["reference"] += normal["reference_event_count"]
        normal_per_case_count_match &= (
            normal["candidate_event_count"] == normal["reference_event_count"]
        )
        normal_centroid_distances.extend(
            item["centroid_distance_px"] for item in normal["matched"]
        )
        normal_mask_distances.extend(
            item["minimum_mask_distance_px"] for item in normal["matched"]
        )

        reference_biological_probability = legacy_filtered_prediction(
            reference,
            skeleton,
            transition_indices=(5,),
            background_distance=20.0,
        )
        candidate_biological_probability = legacy_filtered_prediction(
            generated,
            skeleton,
            transition_indices=(5,),
            background_distance=20.0,
        )
        biological_metadata = SequenceMetadata(
            f"{case.case_id}-middle-transition",
            [5, 6],
        )
        reference_biological_labels, reference_biological_events = extract_events(
            np.clip(
                reference_biological_probability,
                0.0,
                1.0,
            ).astype(np.float32, copy=False),
            biological_metadata,
            biological_postprocessing,
        )
        candidate_biological_labels, candidate_biological_events = extract_events(
            np.clip(
                candidate_biological_probability,
                0.0,
                1.0,
            ).astype(np.float32, copy=False),
            biological_metadata,
            biological_postprocessing,
        )
        biological_equivalence = _event_equivalence(
            candidate_labels=candidate_biological_labels,
            candidate_events=candidate_biological_events,
            reference_labels=reference_biological_labels,
            reference_events=reference_biological_events,
        )
        ground = np.isin(truth, (1, 2))
        reference_ground = legacy_component_metrics(
            ground,
            reference_biological_probability,
            threshold=0.5,
            min_size=11,
            ground_connectivity=1,
        )
        candidate_ground = legacy_component_metrics(
            ground,
            candidate_biological_probability,
            threshold=0.5,
            min_size=11,
            ground_connectivity=1,
        )
        reference_assignment = _ground_assignment(
            ground,
            reference_biological_labels,
        )
        candidate_assignment = _ground_assignment(
            ground,
            candidate_biological_labels,
        )
        for key in ("tp", "fp", "fn"):
            biological_reference[key] += int(reference_ground[key])
            biological_candidate[key] += int(candidate_ground[key])

        reference_matched_ground = set(
            reference_assignment["matched_ground_labels"]
        )
        candidate_matched_ground = set(
            candidate_assignment["matched_ground_labels"]
        )
        lost_ground_labels = sorted(reference_matched_ground - candidate_matched_ground)
        recovered_ground_labels = sorted(candidate_matched_ground - reference_matched_ground)

        matched_candidate_to_reference = {}
        for match_index, item in enumerate(biological_equivalence["matched"]):
            candidate_index = biological_equivalence["matched_candidate_indices"][match_index]
            reference_index = biological_equivalence["matched_reference_indices"][match_index]
            matched_candidate_to_reference[
                candidate_biological_events[candidate_index].label_id
            ] = reference_biological_events[reference_index].label_id
        reference_false_positive_labels = set(
            reference_assignment["false_positive_prediction_labels"]
        )
        candidate_false_positive_labels = set(
            candidate_assignment["false_positive_prediction_labels"]
        )
        new_false_positive_labels = sorted(
            label
            for label in candidate_false_positive_labels
            if matched_candidate_to_reference.get(label)
            not in reference_false_positive_labels
        )
        matched_reference_labels = set(matched_candidate_to_reference.values())
        removed_false_positive_labels = sorted(
            label
            for label in reference_false_positive_labels
            if label not in matched_reference_labels
        )
        lost_true_detection_count += len(lost_ground_labels)
        recovered_true_detection_count += len(recovered_ground_labels)
        new_false_positive_count += len(new_false_positive_labels)
        removed_false_positive_count += len(removed_false_positive_labels)

        per_case.append(
            {
                "case_id": case.case_id,
                "generated_prediction": output,
                "raw_probability": raw,
                "normal_pipeline": normal,
                "biological_oracle": {
                    "reference": {
                        key: reference_ground[key]
                        for key in ("tp", "fp", "fn", "precision", "recall", "f1")
                    },
                    "candidate": {
                        key: candidate_ground[key]
                        for key in ("tp", "fp", "fn", "precision", "recall", "f1")
                    },
                    "candidate_reference_events": biological_equivalence,
                    "lost_true_ground_labels": lost_ground_labels,
                    "recovered_true_ground_labels": recovered_ground_labels,
                    "new_false_positive_labels": new_false_positive_labels,
                    "removed_false_positive_labels": removed_false_positive_labels,
                    "threshold_crossing_changes_biological_interpretation": bool(
                        lost_ground_labels
                        or recovered_ground_labels
                        or new_false_positive_labels
                        or removed_false_positive_labels
                    ),
                },
                "fixture_files": {
                    key: {
                        "path": case.records[key].path,
                        "sha256": case.records[key].sha256,
                    }
                    for key in sorted(case.records)
                },
            }
        )

    reference_metrics = _metric_counts(**biological_reference)
    candidate_metrics = _metric_counts(**biological_candidate)
    normal_metrics = _metric_counts(
        normal_totals["tp"],
        normal_totals["fp"],
        normal_totals["fn"],
    )
    normal_metrics.update(
        {
            "candidate_event_count": normal_totals["candidate"],
            "reference_event_count": normal_totals["reference"],
            "per_case_event_count_match": bool(normal_per_case_count_match),
            "maximum_centroid_distance_px": max(
                normal_centroid_distances,
                default=0.0,
            ),
            "mean_centroid_distance_px": float(
                np.mean(normal_centroid_distances, dtype=np.float64)
            ) if normal_centroid_distances else 0.0,
            "maximum_minimum_mask_distance_px": max(
                normal_mask_distances,
                default=0.0,
            ),
            "transition_count": sum(
                int(case["raw_probability"]["pixel_count"] > 0) * 10
                for case in per_case
            ),
        }
    )

    reference_oracle_exact = (
        (
            reference_metrics["tp"],
            reference_metrics["fp"],
            reference_metrics["fn"],
        )
        == BUD_REAUDITED_COUNTS
        and np.isclose(
            reference_metrics["f1"],
            BUD_REAUDITED_F1,
            rtol=0.0,
            atol=1e-12,
        )
    )
    normal_gate = (
        normal_metrics["precision"] == 1.0
        and normal_metrics["recall"] == 1.0
        and normal_metrics["f1"] == 1.0
        and normal_metrics["per_case_event_count_match"]
        and normal_metrics["transition_count"] == 260
        and normal_metrics["maximum_minimum_mask_distance_px"]
        <= BUD_FUNCTIONAL_SPATIAL_TOLERANCE_PX
    )
    biological_non_inferiority = (
        candidate_metrics["tp"] >= reference_metrics["tp"]
        and candidate_metrics["fp"] <= reference_metrics["fp"]
        and candidate_metrics["fn"] <= reference_metrics["fn"]
        and candidate_metrics["precision"] >= reference_metrics["precision"]
        and candidate_metrics["recall"] >= reference_metrics["recall"]
        and candidate_metrics["f1"] >= reference_metrics["f1"]
    )
    interpretation_gate = (
        lost_true_detection_count == 0 and new_false_positive_count == 0
    )
    gate_passed = bool(
        reference_oracle_exact
        and normal_gate
        and biological_non_inferiority
        and interpretation_gate
    )
    return {
        "schema_version": "branch.bud-functional-audit/v1",
        "audit_id": "bud-eval-functional-audit-20260731-v1",
        "predeclared_gate": {
            "gate_id": BUD_EVAL_FUNCTIONAL_GATE_ID,
            "gate_record_sha256": BUD_EVAL_FUNCTIONAL_GATE_SHA256,
            "defined_before_candidate_evaluation": True,
        },
        "artifact": {
            "artifact_id": BUD_HISTORICAL_ARTIFACT_ID,
            "sha256": predictor.artifact_sha256,
            "manifest_sha256": predictor.manifest_sha256,
            "runtime_mode": "eval",
        },
        "fixture_set": {
            "fixture_set_id": fixtures.fixture_set_id,
            "sha256": fixtures.sha256,
            "case_count": len(per_case),
        },
        "prediction_source": {
            "mode": (
                "retained_eval_mode_outputs"
                if use_existing_predictions
                else "generated_in_this_audit"
            ),
            "directory": str(predictions),
            "case_count": len(per_case),
            "all_files_sha256_recorded": True,
        },
        "pipeline": {
            "inference": {
                "crop_size": 256,
                "margin": 128,
                "blend_coefficient": 5.0,
                "preprocessing": "legacy_pair_max_v1",
                "tiling": "legacy_sigmoid_stitch_v1",
            },
            "normal_postprocessing": {
                "threshold_rule": "probability >= 0.5",
                "minimum_component_rule": "area >= 12",
                "connectivity": 2,
                "temporal_deduplication": False,
                "skeleton_filter": False,
            },
            "biological_oracle": {
                "transition_index": 5,
                "threshold_rule": "probability > 0.5",
                "minimum_component_rule": "area > 11",
                "prediction_connectivity": 2,
                "ground_connectivity": 1,
                "next_frame_skeleton_filter": True,
                "background_distance_px": 20.0,
                "skeleton_class_2_excluded": True,
            },
        },
        "raw_probability": {
            "locked_float_tolerance_passed_all_cases": all(
                case["raw_probability"]["passed_locked_float_tolerance"]
                for case in per_case
            ),
            "rtol": fixtures.rtol,
            "atol": fixtures.atol,
            "maximum_absolute_difference": raw_maximum_absolute,
            "mean_absolute_difference": raw_absolute_sum / raw_pixel_count,
            "maximum_relative_difference": raw_maximum_relative,
            "threshold_crossings_reference_only": reference_only_crossings,
            "threshold_crossings_candidate_only": candidate_only_crossings,
            "pixel_count": raw_pixel_count,
            "postprocessing_probability_contract": {
                "profile": "canonical_clip_0_1_v1",
                "raw_prediction_preserved": True,
                "below_zero_pixel_count": postprocessing_clip_below_zero_count,
                "above_one_pixel_count": postprocessing_clip_above_one_count,
                "maximum_overshoot": postprocessing_maximum_overshoot,
                "threshold_decisions_affected": False,
            },
            "not_a_functional_gate": True,
        },
        "normal_pipeline": normal_metrics,
        "biological_oracle": {
            "reference": reference_metrics,
            "candidate": candidate_metrics,
            "lost_true_detection_count": lost_true_detection_count,
            "recovered_true_detection_count": recovered_true_detection_count,
            "new_false_positive_count": new_false_positive_count,
            "removed_false_positive_count": removed_false_positive_count,
        },
        "gate": {
            "reference_oracle_exact": bool(reference_oracle_exact),
            "normal_pipeline_compatibility": bool(normal_gate),
            "biological_non_inferiority": bool(biological_non_inferiority),
            "no_adverse_interpretation_changes": bool(interpretation_gate),
            "passed": gate_passed,
        },
        "case_count": len(per_case),
        "skipped": 0,
        "dataset_inventory": inventory,
        "per_case": per_case,
        "train_mode_provenance_diagnostic": {
            "separately_named": True,
            "used_for_promotion": False,
            "evidence_record": "data/outputs/model_release/audits/bud-release-20260729-001-investigation.json",
            "likely_explanation": "The delivered producer omitted model.eval() for a BatchNorm-bearing architecture.",
        },
        "scientifically_promoted": False,
    }


def validate_bud_release(
    *,
    predictor: HistoricalBudPredictor,
    cases: Sequence[ResolvedFixtureCase],
    fixtures: FixtureSet,
    dataset_root: PathLike,
    prediction_directory: PathLike,
) -> Mapping[str, Any]:
    """Generate and compare all 26 maps, then run both explicit connectivity audits."""
    if len(cases) != BUD_RELEASE_CASE_COUNT:
        raise ReleaseValidationError(
            f"BUD release requires {BUD_RELEASE_CASE_COUNT} cases, got {len(cases)}"
        )
    root = Path(dataset_root).expanduser().resolve()
    inventory = _dataset_inventory(root)
    if [case.case_id for case in cases] != inventory["case_ids"]:
        raise ReleaseValidationError("BUD fixture case IDs do not equal the exact 26 movie manifest")
    predictions = Path(prediction_directory).expanduser().resolve()
    predictions.mkdir(parents=True, exist_ok=False)
    per_case = []
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for case in cases:
        expected_paths = {
            "input": f"{case.case_id}/movie.tif",
            "truth": f"{case.case_id}/mask_middle_frame.tif",
            "skeleton": f"{case.case_id}/skeleton/skel_stack.tif",
            "reference_prediction": f"{case.case_id}/nn_real/new_branches_ad.tif",
        }
        for key, expected in expected_paths.items():
            record = case.records[key]
            if record.store != "dataset" or record.path != expected:
                raise ReleaseValidationError(
                    f"BUD case {case.case_id!r} {key} must be dataset-relative {expected!r}"
                )
        movie = _read_tiff(case.files["input"], "BUD movie")
        truth = _read_tiff(case.files["truth"], "BUD truth")
        skeleton = _read_tiff(case.files["skeleton"], "BUD skeleton")
        reference = _read_tiff(case.files["reference_prediction"], "BUD reference prediction")
        if movie.ndim != 3 or movie.shape[0] != 11:
            raise ReleaseValidationError(f"BUD case {case.case_id!r} movie must have shape [11,Y,X]")
        if truth.shape != movie.shape[1:] or skeleton.shape != movie.shape:
            raise ReleaseValidationError(f"BUD case {case.case_id!r} truth/skeleton geometry mismatch")
        if reference.shape != (10,) + movie.shape[1:] or reference.dtype != np.float32:
            raise ReleaseValidationError(
                f"BUD case {case.case_id!r} reference must be float32 [10,Y,X]"
            )
        generated = predict_historical_bud_probabilities(
            movie,
            predictor=predictor,
            crop_size=256,
            margin=128,
            coefficient=5.0,
            batch_size=5,
        )
        comparison = compare_float32(
            generated,
            reference,
            rtol=fixtures.rtol,
            atol=fixtures.atol,
            label=f"BUD case {case.case_id!r} cross-version prediction",
        )
        maximum_absolute = max(maximum_absolute, comparison["maximum_absolute_difference"])
        maximum_relative = max(maximum_relative, comparison["maximum_relative_difference"])
        destination = predictions / Path(*case.case_id.split("/")) / "probability.tif"
        output = _write_prediction(destination, generated)
        output = {**output, "path": destination.relative_to(predictions).as_posix()}
        per_case.append(
            {
                "case_id": case.case_id,
                "cross_version": comparison,
                "generated_prediction": output,
                "fixture_files": {
                    key: {"path": case.records[key].path, "sha256": case.records[key].sha256}
                    for key in sorted(case.records)
                },
            }
        )
    reference_reaudit = evaluate_legacy_dataset(root, ground_connectivity=1)
    _assert_oracle(reference_reaudit, BUD_REAUDITED_COUNTS, BUD_REAUDITED_F1, "Re-audited reference")
    generated_reaudit = evaluate_legacy_dataset(
        root,
        prediction_relative_path="probability.tif",
        prediction_root=predictions,
        ground_connectivity=1,
    )
    _assert_oracle(generated_reaudit, BUD_REAUDITED_COUNTS, BUD_REAUDITED_F1, "Generated")
    shipped_implicit = evaluate_legacy_dataset(root, ground_connectivity=2)
    _assert_oracle(
        shipped_implicit,
        BUD_SHIPPED_IMPLICIT_COUNTS,
        BUD_SHIPPED_IMPLICIT_F1,
        "Shipped implicit-connectivity diagnostic",
    )
    return {
        "profile": "bud_historical_26_movie_release_v1",
        "case_count": len(per_case),
        "skipped": 0,
        "cross_version": {
            "passed": True,
            "rtol": fixtures.rtol,
            "atol": fixtures.atol,
            "maximum_absolute_difference": maximum_absolute,
            "maximum_relative_difference": maximum_relative,
        },
        "release_oracle": {
            "ground_connectivity": 1,
            "prediction_connectivity": 2,
            "tp": generated_reaudit["tp"],
            "fp": generated_reaudit["fp"],
            "fn": generated_reaudit["fn"],
            "f1": generated_reaudit["f1"],
            "expected_tp_fp_fn": list(BUD_REAUDITED_COUNTS),
            "expected_f1": BUD_REAUDITED_F1,
        },
        "reference_release_oracle": reference_reaudit,
        "shipped_executable_diagnostic": {
            "ground_connectivity": 2,
            "tp": shipped_implicit["tp"],
            "fp": shipped_implicit["fp"],
            "fn": shipped_implicit["fn"],
            "f1": shipped_implicit["f1"],
            "not_release_oracle": True,
        },
        "dataset_inventory": inventory,
        "per_case": per_case,
        "status": "legacy_compatibility_only",
        "scientifically_promoted": False,
        "headline_scope_owner_decision_open": True,
    }
