"""Array-level exact, capped, category-balanced, and uncertainty AGE metrics."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np


def _scorable(truth: np.ndarray, prediction: np.ndarray, validity: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observed = np.asarray(truth, dtype=np.float64)
    measured = np.asarray(prediction, dtype=np.float64)
    if observed.shape != measured.shape:
        raise ValueError("AGE truth and prediction shapes must match")
    if validity is None:
        valid = np.ones(observed.shape, dtype=bool)
    else:
        valid = np.asarray(validity, dtype=bool)
        if valid.shape != observed.shape:
            raise ValueError("AGE metric validity must match truth")
    valid &= np.isfinite(observed) & np.isfinite(measured)
    return observed, measured, valid


def age_category_mae(truth: np.ndarray, prediction: np.ndarray, validity: Optional[np.ndarray] = None) -> Optional[float]:
    """Executable metric of record: unweighted mean of per-observed-age MAE."""

    observed, measured, valid = _scorable(truth, prediction, validity)
    if not np.any(valid):
        return None
    categories = np.unique(observed[valid])
    per_category = [
        float(np.mean(np.abs(observed[valid & (observed == category)] - measured[valid & (observed == category)])))
        for category in categories
    ]
    return float(np.mean(per_category))


def age_metric_interpretations(
    truth: np.ndarray,
    prediction: np.ndarray,
    validity: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    observed, measured, valid = _scorable(truth, prediction, validity)
    if not np.any(valid):
        return {
            "age_category_mae": None,
            "manuscript_formula_inverse_frequency_category_mae": None,
            "manuscript_prose_pixel_mae": None,
        }
    categories, counts = np.unique(observed[valid], return_counts=True)
    errors = np.asarray(
        [
            np.mean(np.abs(observed[valid & (observed == category)] - measured[valid & (observed == category)]))
            for category in categories
        ],
        dtype=np.float64,
    )
    inverse = 1.0 / counts.astype(np.float64)
    return {
        "age_category_mae": float(errors.mean()),
        "manuscript_formula_inverse_frequency_category_mae": float(np.average(errors, weights=inverse)),
        "manuscript_prose_pixel_mae": float(np.average(errors, weights=counts)),
    }


def compute_age_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    validity: Optional[np.ndarray] = None,
    *,
    truth_capped: Optional[np.ndarray] = None,
    prediction_capped: Optional[np.ndarray] = None,
    truth_birth_frame: Optional[np.ndarray] = None,
    prediction_birth_frame: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    observed, measured, valid = _scorable(truth, prediction, validity)
    count = int(valid.sum())
    result: Dict[str, Any] = {"scorable_pixels": count}
    result.update(age_metric_interpretations(observed, measured, valid))
    if not count:
        result.update({"mae": None, "rmse": None, "median_absolute_error": None, "signed_bias": None})
        return result
    difference = measured[valid] - observed[valid]
    absolute = np.abs(difference)
    result.update(
        {
            "mae": float(absolute.mean()),
            "rmse": float(np.sqrt(np.mean(np.square(difference)))),
            "median_absolute_error": float(np.median(absolute)),
            "signed_bias": float(difference.mean()),
        }
    )
    clipped_truth = np.minimum(observed[valid], 63.0)
    clipped_prediction = np.minimum(measured[valid], 63.0)
    result["capped_mae"] = float(np.mean(np.abs(clipped_prediction - clipped_truth)))
    exact = valid & (observed < 63)
    if truth_capped is not None:
        cap_for_exact = np.asarray(truth_capped, dtype=bool)
        if cap_for_exact.shape != observed.shape:
            raise ValueError("truth_capped must match AGE arrays")
        exact = valid & ~cap_for_exact
    result["exact_only"] = {
        "pixels": int(exact.sum()),
        "mae": None if not np.any(exact) else float(np.mean(np.abs(measured[exact] - observed[exact]))),
        "rmse": None if not np.any(exact) else float(np.sqrt(np.mean(np.square(measured[exact] - observed[exact])))),
    }
    strata = ((0, 7), (8, 15), (16, 31), (32, 62), (63, np.inf))
    result["age_strata"] = {}
    for low, high in strata:
        selected = valid & (observed >= low) & (observed <= high)
        label = f"{low}-{int(high)}" if np.isfinite(high) else ">=63"
        result["age_strata"][label] = {
            "pixels": int(selected.sum()),
            "mae": None
            if not np.any(selected)
            else float(np.mean(np.abs(measured[selected] - observed[selected]))),
        }
    if truth_capped is not None and prediction_capped is not None:
        true_cap = np.asarray(truth_capped, dtype=bool)
        pred_cap = np.asarray(prediction_capped, dtype=bool)
        if true_cap.shape != observed.shape or pred_cap.shape != observed.shape:
            raise ValueError("Capped masks must match AGE arrays")
        tp = int(np.count_nonzero(valid & true_cap & pred_cap))
        fp = int(np.count_nonzero(valid & ~true_cap & pred_cap))
        fn = int(np.count_nonzero(valid & true_cap & ~pred_cap))
        result["terminal_bin"] = {
            "precision": None if tp + fp == 0 else float(tp / (tp + fp)),
            "recall": None if tp + fn == 0 else float(tp / (tp + fn)),
            "lower_bound_violation_rate": None
            if not np.any(valid & true_cap)
            else float(np.mean(measured[valid & true_cap] < 63)),
            "lower_bound_coverage": None
            if not np.any(valid & true_cap)
            else float(np.mean(measured[valid & true_cap] >= 63)),
        }
    if truth_birth_frame is not None and prediction_birth_frame is not None:
        truth_birth = np.asarray(truth_birth_frame, dtype=np.float64)
        predicted_birth = np.asarray(prediction_birth_frame, dtype=np.float64)
        exact = valid & np.isfinite(truth_birth) & np.isfinite(predicted_birth)
        result["birth_frame"] = {
            "pixels": int(exact.sum()),
            "mae": None if not np.any(exact) else float(np.mean(np.abs(predicted_birth[exact] - truth_birth[exact]))),
            "bias": None if not np.any(exact) else float(np.mean(predicted_birth[exact] - truth_birth[exact])),
        }
    return result


def binary_metrics(truth: np.ndarray, prediction: np.ndarray, validity: Optional[np.ndarray] = None) -> Dict[str, Any]:
    expected = np.asarray(truth, dtype=bool)
    measured = np.asarray(prediction, dtype=bool)
    if expected.shape != measured.shape:
        raise ValueError("Binary AGE metric shapes must match")
    valid = np.ones(expected.shape, dtype=bool) if validity is None else np.asarray(validity, dtype=bool)
    if valid.shape != expected.shape:
        raise ValueError("Binary AGE metric validity must match")
    tp = int(np.count_nonzero(valid & expected & measured))
    fp = int(np.count_nonzero(valid & ~expected & measured))
    fn = int(np.count_nonzero(valid & expected & ~measured))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": None if tp + fp == 0 else float(tp / (tp + fp)),
        "recall": None if tp + fn == 0 else float(tp / (tp + fn)),
        "dice": None if 2 * tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn)),
    }


def expected_calibration_error(
    confidence: np.ndarray,
    correct: np.ndarray,
    validity: Optional[np.ndarray] = None,
    bins: int = 10,
) -> Optional[float]:
    score = np.asarray(confidence, dtype=np.float64)
    outcome = np.asarray(correct, dtype=bool)
    if score.shape != outcome.shape or np.any((score < 0) | (score > 1)) or not np.all(np.isfinite(score)):
        raise ValueError("Calibration confidence must be finite in [0,1] and match outcomes")
    valid = np.ones(score.shape, dtype=bool) if validity is None else np.asarray(validity, dtype=bool)
    if valid.shape != score.shape or not np.any(valid):
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = int(valid.sum())
    error = 0.0
    for index in range(bins):
        selected = valid & (score >= edges[index]) & (
            score <= edges[index + 1] if index == bins - 1 else score < edges[index + 1]
        )
        if np.any(selected):
            error += selected.sum() / total * abs(float(score[selected].mean()) - float(outcome[selected].mean()))
    return float(error)


def risk_coverage(confidence: np.ndarray, absolute_error: np.ndarray, validity: np.ndarray) -> Sequence[Mapping[str, float]]:
    score = np.asarray(confidence, dtype=np.float64)
    error = np.asarray(absolute_error, dtype=np.float64)
    valid = np.asarray(validity, dtype=bool)
    if score.shape != error.shape or score.shape != valid.shape:
        raise ValueError("Risk-coverage arrays must match")
    order = np.argsort(score[valid])[::-1]
    errors = error[valid][order]
    if errors.size == 0:
        return []
    return [
        {"coverage": float(fraction), "mae": float(errors[: max(1, int(np.ceil(errors.size * fraction)))].mean())}
        for fraction in (0.25, 0.5, 0.75, 1.0)
    ]


def _validate_age_probabilities(
    age_probabilities: np.ndarray,
    truth_shape: Sequence[int],
) -> np.ndarray:
    probabilities = np.asarray(age_probabilities, dtype=np.float64)
    expected_shape = (truth_shape[0], 64, *truth_shape[1:])
    if probabilities.shape != expected_shape:
        raise ValueError(f"AGE probabilities must have shape {expected_shape}")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("AGE probabilities must be finite and nonnegative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("AGE probabilities must sum to one along the class axis")
    return probabilities


def probabilistic_age_metrics(
    age_probabilities: np.ndarray,
    truth_class: np.ndarray,
    age_validity: np.ndarray,
    *,
    support_probability: Optional[np.ndarray] = None,
    support_truth: Optional[np.ndarray] = None,
    support_validity: Optional[np.ndarray] = None,
    calibration_bins: int = 10,
) -> Dict[str, Any]:
    truth = np.asarray(truth_class)
    valid = np.asarray(age_validity, dtype=bool)
    if truth.shape != valid.shape or truth.ndim != 3:
        raise ValueError("AGE probabilistic truth must have shape [N,Y,X]")
    if np.any(truth != np.floor(truth)) or np.any((truth < 0) | (truth > 63)):
        raise ValueError("AGE truth classes must be integers in [0,63]")
    probabilities = _validate_age_probabilities(age_probabilities, truth.shape)
    truth_indices = truth.astype(np.int64)
    selected_probability = np.take_along_axis(
        probabilities, truth_indices[:, None, :, :], axis=1
    )[:, 0]
    if np.any(valid):
        age_nll = float(-np.log(np.maximum(selected_probability[valid], np.finfo(float).tiny)).mean())
        confidence = probabilities.max(axis=1)
        correct = probabilities.argmax(axis=1) == truth_indices
        age_ece = expected_calibration_error(confidence, correct, valid, bins=calibration_bins)
    else:
        age_nll = None
        age_ece = None
    result: Dict[str, Any] = {
        "age_negative_log_likelihood": age_nll,
        "age_class_expected_calibration_error": age_ece,
        "age_scorable_pixels": int(valid.sum()),
    }
    if support_probability is not None or support_truth is not None:
        if support_probability is None or support_truth is None:
            raise ValueError("Support probability and truth must be supplied together")
        probability = np.asarray(support_probability, dtype=np.float64)
        expected = np.asarray(support_truth, dtype=bool)
        support_valid = (
            np.ones(expected.shape, dtype=bool)
            if support_validity is None
            else np.asarray(support_validity, dtype=bool)
        )
        if probability.shape != truth.shape or expected.shape != truth.shape or support_valid.shape != truth.shape:
            raise ValueError("Support probability, truth, and validity must match AGE truth")
        if not np.all(np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
            raise ValueError("Support probabilities must be finite in [0,1]")
        result["support_brier_score"] = (
            None
            if not np.any(support_valid)
            else float(np.mean(np.square(probability[support_valid] - expected[support_valid])))
        )
        result["support_expected_calibration_error"] = expected_calibration_error(
            probability, expected, support_valid, bins=calibration_bins
        )
    return result


def _average_precision(scores: np.ndarray, truth: np.ndarray) -> Optional[float]:
    labels = np.asarray(truth, dtype=bool)
    values = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-values, kind="mergesort")
    ordered = labels[order]
    true_positive = np.cumsum(ordered)
    precision = true_positive / np.arange(1, ordered.size + 1)
    return float(precision[ordered].sum() / positives)


def young_structure_metrics(
    age_probabilities: np.ndarray,
    truth_age: np.ndarray,
    age_validity: np.ndarray,
    *,
    support_probability: Optional[np.ndarray] = None,
    support_truth: Optional[np.ndarray] = None,
    evaluation_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    truth = np.asarray(truth_age, dtype=np.float64)
    valid_age = np.asarray(age_validity, dtype=bool)
    if truth.shape != valid_age.shape or truth.ndim != 3:
        raise ValueError("Young-structure truth must have shape [N,Y,X]")
    probabilities = _validate_age_probabilities(age_probabilities, truth.shape)
    support_score = np.ones(truth.shape, dtype=np.float64)
    if support_probability is not None:
        support_score = np.asarray(support_probability, dtype=np.float64)
        if support_score.shape != truth.shape or not np.all(np.isfinite(support_score)) or np.any((support_score < 0) | (support_score > 1)):
            raise ValueError("Young-structure support probability must be finite in [0,1]")
    support = valid_age if support_truth is None else np.asarray(support_truth, dtype=bool)
    if support.shape != truth.shape:
        raise ValueError("Young-structure support truth must match AGE truth")
    evaluated = valid_age if evaluation_mask is None else np.asarray(evaluation_mask, dtype=bool)
    if evaluated.shape != truth.shape:
        raise ValueError("Young-structure evaluation mask must match AGE truth")
    result: Dict[str, Any] = {}
    cumulative = np.cumsum(probabilities[:, :8], axis=1)
    for threshold in range(8):
        score = support_score * cumulative[:, threshold]
        expected = support & valid_age & (truth <= threshold)
        labels = expected[evaluated]
        scores = score[evaluated]
        predicted = scores >= 0.5
        tp = int(np.count_nonzero(labels & predicted))
        fp = int(np.count_nonzero(~labels & predicted))
        fn = int(np.count_nonzero(labels & ~predicted))
        result[str(threshold)] = {
            "evaluated_pixels": int(labels.size),
            "positive_pixels": int(labels.sum()),
            "precision_at_0_5": None if tp + fp == 0 else float(tp / (tp + fp)),
            "recall_at_0_5": None if tp + fn == 0 else float(tp / (tp + fn)),
            "auprc": _average_precision(scores, labels),
        }
    return result

def paired_group_bootstrap(
    candidate_by_group: Mapping[str, float],
    baseline_by_group: Mapping[str, float],
    *,
    repetitions: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    groups = sorted(set(candidate_by_group) & set(baseline_by_group))
    if not groups:
        raise ValueError("Paired bootstrap needs at least one shared source group")
    differences = np.asarray(
        [float(candidate_by_group[group]) - float(baseline_by_group[group]) for group in groups],
        dtype=np.float64,
    )
    rng = np.random.RandomState(seed)
    samples = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        samples[index] = rng.choice(differences, size=differences.size, replace=True).mean()
    return {
        "groups": groups,
        "mean_difference": float(differences.mean()),
        "ci95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))],
        "standard_error": float(samples.std(ddof=1)),
        "repetitions": int(repetitions),
        "seed": int(seed),
    }
