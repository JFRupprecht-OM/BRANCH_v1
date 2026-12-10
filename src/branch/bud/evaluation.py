"""Canonical Branch.Bud evaluation independent of model checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .annotations import AnnotationSet
from .config import EvaluationConfig, PostprocessingConfig
from .contracts import BudResult, EvaluationResult
from .metrics import (
    calibration_metrics,
    event_average_precision,
    event_metrics,
    match_events,
    pixel_metrics,
)
from .postprocessing import extract_events

PathLike = Union[str, Path]


def _overlap_fraction(labels: np.ndarray, event: Any, region: np.ndarray) -> float:
    mask = labels[event.transition_index] == event.label_id
    area = int(mask.sum())
    return 0.0 if not area else float(np.logical_and(mask, region[event.transition_index]).sum() / area)


def _effective_config(config: Optional[EvaluationConfig]) -> EvaluationConfig:
    settings = config or EvaluationConfig()
    if settings.profile == "exact":
        return EvaluationConfig(
            profile="exact",
            temporal_tolerance_frames=0,
            spatial_tolerance_px=0.0,
            uncertainty_overlap_fraction=settings.uncertainty_overlap_fraction,
        )
    if settings.profile == "legacy_2025":
        raise ValueError("Use branch.bud.legacy for the legacy_2025 component metric")
    return settings


def evaluate_events(
    result: BudResult,
    annotations: AnnotationSet,
    config: Optional[EvaluationConfig] = None,
) -> EvaluationResult:
    """Evaluate one result with uncertainty-aware one-to-one event matching."""
    settings = _effective_config(config)
    if result.metadata.sequence_id != annotations.metadata.sequence_id:
        raise ValueError("Prediction and annotation sequence IDs differ")
    if result.probability.shape != annotations.event_labels.shape:
        raise ValueError("Prediction and annotation grids differ")
    confirmed = [event for event in annotations.events if event.status == "confirmed"]
    uncertain = [event for event in annotations.events if event.status == "uncertain"]
    ignored_events = [event for event in annotations.events if event.status == "ignore"]
    uncertain_region = np.isin(annotations.event_labels, [event.label_id for event in uncertain + ignored_events])
    if annotations.ignore_mask is not None:
        uncertain_region |= annotations.ignore_mask
    kept, excluded = [], []
    for event in result.events:
        fraction = _overlap_fraction(result.event_labels, event, uncertain_region)
        if fraction >= settings.uncertainty_overlap_fraction and fraction > 0:
            excluded.append({"event_id": event.event_id, "overlap_fraction": fraction})
        else:
            kept.append(event)
    matching = match_events(kept, result.event_labels, confirmed, annotations.event_labels, settings)
    events = event_metrics(matching)
    events["average_precision"] = event_average_precision(
        kept, result.event_labels, confirmed, annotations.event_labels, settings
    )
    matched_prediction_indices = {match.prediction_index for match in matching.matches}
    events["calibration"] = calibration_metrics(
        [event.confidence for event in kept],
        [index in matched_prediction_indices for index in range(len(kept))],
    )
    events["count_error"] = len(kept) - len(confirmed)
    target, scorable = annotations.target_and_scorable_mask()
    if result.run_manifest.get("event_only"):
        dense = None
    else:
        threshold = result.run_manifest.get("config", {}).get("postprocessing", {}).get("probability_threshold", 0.5)
        dense = pixel_metrics(result.probability, target, scorable, float(threshold))

    lenient_truth = confirmed + uncertain
    lenient_matching = match_events(kept, result.event_labels, lenient_truth, annotations.event_labels, settings)
    lenient = event_metrics(lenient_matching)
    strict_region = uncertain_region.copy()
    strict_scorable = scorable & ~strict_region
    sensitivity = {}
    for temporal in (0, 1, 2):
        for spatial in (0.0, 3.0, 5.0, 10.0):
            profile = EvaluationConfig(
                profile="canonical_v1",
                temporal_tolerance_frames=temporal,
                spatial_tolerance_px=spatial,
                uncertainty_overlap_fraction=settings.uncertainty_overlap_fraction,
            )
            key = f"t{temporal}_s{spatial:g}"
            sensitivity[key] = event_metrics(
                match_events(kept, result.event_labels, confirmed, annotations.event_labels, profile)
            )
    metrics = {
        "event": events,
        "pixel": dense,
        "uncertainty_bounds": {"strict": events, "lenient": lenient},
        "tolerance_grid": sensitivity,
        "annotation_counts": {
            "confirmed": len(confirmed), "uncertain": len(uncertain),
            "ignored": len(ignored_events), "rejected": sum(event.status == "rejected" for event in annotations.events),
        },
    }
    exclusions = {
        "prediction_count": len(excluded), "predictions": excluded,
        "unscored_pixel_count": int((~strict_scorable).sum()),
    }
    per_sequence = [{
        "sequence_id": result.metadata.sequence_id,
        "event": events,
        "pixel": dense,
        "excluded_predictions": len(excluded),
    }]
    return EvaluationResult(settings.profile, metrics, per_sequence, exclusions)


def evaluate_supplied_probability(
    probability: np.ndarray,
    annotations: AnnotationSet,
    postprocessing: PostprocessingConfig,
    evaluation: Optional[EvaluationConfig] = None,
) -> EvaluationResult:
    """Evaluate supplied dense predictions without constructing or loading a model."""
    labels, events = extract_events(probability, annotations.metadata, postprocessing)
    result = BudResult(
        np.asarray(probability, dtype=np.float32), labels, events, annotations.metadata,
        run_manifest={"config": {"postprocessing": {"probability_threshold": postprocessing.probability_threshold}}},
    )
    return evaluate_events(result, annotations, evaluation)


def write_evaluation(path: PathLike, result: EvaluationResult) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        json.dump(result.to_dict(), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return target
