"""Exact-legacy and support-aware losses for Branch.Age."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as functional


def _zero(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def legacy_masked_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Reproduce ``MSE_volumetric_mask``, including NaN on an empty mask."""

    if prediction.shape != target.shape:
        raise ValueError("legacy scalar prediction and target shapes must match")
    valid = target > 0
    return functional.mse_loss(prediction[valid].flatten(), target[valid].flatten(), reduction="mean")


def legacy_weighted_masked_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Reproduce the batch-local weighted legacy MSE with empty-safe zero."""

    if prediction.shape != target.shape:
        raise ValueError("legacy scalar prediction and target shapes must match")
    valid = target > 0
    predicted = prediction[valid].flatten()
    truth = target[valid].flatten()
    if truth.numel() == 0:
        return _zero(prediction)
    _, inverse, counts = torch.unique(truth, return_inverse=True, return_counts=True)
    weights = 1.0 / (counts.to(dtype=prediction.dtype) + 1e-7)
    pixel_weights = weights[inverse]
    pixel_weights = pixel_weights / (pixel_weights.sum() + 1e-7)
    return torch.sum(pixel_weights * torch.square(predicted - truth))


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    supervision: torch.Tensor,
    *,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    if logits.shape != targets.shape or logits.shape != supervision.shape:
        raise ValueError("support logits, targets, and supervision masks must match")
    mask = supervision.to(dtype=logits.dtype)
    if mask.sum() <= 0:
        return _zero(logits)
    weight = torch.tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    loss = functional.binary_cross_entropy_with_logits(
        logits, targets.to(dtype=logits.dtype), reduction="none", pos_weight=weight
    )
    return (loss * mask).sum() / mask.sum()


def masked_soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    supervision: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    if logits.shape != targets.shape or logits.shape != supervision.shape:
        raise ValueError("support logits, targets, and supervision masks must match")
    mask = supervision.to(dtype=logits.dtype)
    if mask.sum() <= 0:
        return _zero(logits)
    probability = torch.sigmoid(logits) * mask
    truth = targets.to(dtype=logits.dtype) * mask
    dimensions = tuple(range(1, logits.ndim))
    numerator = 2.0 * (probability * truth).sum(dim=dimensions) + epsilon
    denominator = probability.sum(dim=dimensions) + truth.sum(dim=dimensions) + epsilon
    return 1.0 - (numerator / denominator).mean()


def masked_age_cross_entropy(
    logits: torch.Tensor,
    target_class: torch.Tensor,
    validity: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if logits.ndim != 4 or logits.shape[1] != 64:
        raise ValueError("AGE class logits must have shape [B,64,Y,X]")
    if target_class.shape != logits.shape[:1] + logits.shape[2:] or validity.shape != target_class.shape:
        raise ValueError("AGE class target and validity must have shape [B,Y,X]")
    valid = validity.bool()
    if valid.sum() <= 0:
        return _zero(logits)
    per_pixel = functional.cross_entropy(
        logits,
        target_class.long(),
        weight=class_weights,
        reduction="none",
    )
    return per_pixel[valid].mean()


def expected_age_smooth_l1(
    logits: torch.Tensor,
    target_class: torch.Tensor,
    validity: torch.Tensor,
    censored: torch.Tensor,
) -> torch.Tensor:
    if target_class.shape != validity.shape or target_class.shape != censored.shape:
        raise ValueError("AGE expected-value masks must match")
    exact = validity.bool() & ~censored.bool()
    if exact.sum() <= 0:
        return _zero(logits)
    probabilities = torch.softmax(logits, dim=1)
    classes = torch.arange(64, device=logits.device, dtype=logits.dtype)[None, :, None, None]
    expected = (probabilities * classes).sum(dim=1) / 63.0
    target = target_class.to(dtype=logits.dtype) / 63.0
    return functional.smooth_l1_loss(expected[exact], target[exact], reduction="mean")


def support_aware_age_loss(
    support_logits: torch.Tensor,
    age_logits: torch.Tensor,
    support_target: torch.Tensor,
    support_supervision: torch.Tensor,
    age_class: torch.Tensor,
    age_validity: torch.Tensor,
    censored_mask: torch.Tensor,
    *,
    pos_weight: float = 1.0,
    class_weights: Optional[torch.Tensor] = None,
    support_bce_weight: float = 1.0,
    support_dice_weight: float = 1.0,
    age_cross_entropy_weight: float = 1.0,
    expected_age_weight: float = 0.25,
) -> Dict[str, torch.Tensor]:
    if support_logits.ndim != 4 or support_logits.shape[1] != 1:
        raise ValueError("support_logits must have shape [B,1,Y,X]")
    support_target = support_target[:, None] if support_target.ndim == 3 else support_target
    support_supervision = (
        support_supervision[:, None] if support_supervision.ndim == 3 else support_supervision
    )
    bce = masked_bce_with_logits(
        support_logits, support_target, support_supervision, pos_weight=pos_weight
    )
    dice = masked_soft_dice_loss(support_logits, support_target, support_supervision)
    cross_entropy = masked_age_cross_entropy(age_logits, age_class, age_validity, class_weights)
    expected = expected_age_smooth_l1(age_logits, age_class, age_validity, censored_mask)
    total = (
        support_bce_weight * bce
        + support_dice_weight * dice
        + age_cross_entropy_weight * cross_entropy
        + expected_age_weight * expected
    )
    return {
        "total": total,
        "support_bce": bce,
        "support_dice": dice,
        "age_cross_entropy": cross_entropy,
        "expected_age_smooth_l1": expected,
    }


def inverse_sqrt_class_weights(counts: torch.Tensor) -> torch.Tensor:
    values = counts.to(dtype=torch.float32)
    present = values > 0
    weights = torch.ones_like(values)
    if present.any():
        weights[present] = torch.rsqrt(values[present])
        weights[present] /= weights[present].mean()
    return torch.clamp(weights, 0.25, 4.0)
