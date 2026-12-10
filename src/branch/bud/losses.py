"""Ignore-aware dense losses for Branch.Bud training."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as functional


def masked_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, pos_weight: float = 1.0) -> torch.Tensor:
    if logits.shape != targets.shape or logits.shape != valid.shape:
        raise ValueError("logits, targets, and valid masks must have identical shapes")
    weights = torch.tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    loss = functional.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=weights)
    mask = valid.to(dtype=loss.dtype)
    denominator = mask.sum()
    if denominator <= 0:
        raise ValueError("Loss batch has no scorable pixels")
    return (loss * mask).sum() / denominator


def masked_soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    if logits.shape != targets.shape or logits.shape != valid.shape:
        raise ValueError("logits, targets, and valid masks must have identical shapes")
    mask = valid.to(dtype=logits.dtype)
    probability = torch.sigmoid(logits) * mask
    truth = targets * mask
    dimensions = tuple(range(1, logits.ndim))
    intersection = (probability * truth).sum(dim=dimensions)
    denominator = probability.sum(dim=dimensions) + truth.sum(dim=dimensions)
    dice = (2 * intersection + epsilon) / (denominator + epsilon)
    return 1 - dice.mean()


def bud_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    *,
    pos_weight: float = 1.0,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
) -> Dict[str, torch.Tensor]:
    bce = masked_bce_with_logits(logits, targets, valid, pos_weight)
    dice = masked_soft_dice_loss(logits, targets, valid)
    total_weight = bce_weight + dice_weight
    if total_weight <= 0:
        raise ValueError("At least one Bud loss weight must be positive")
    total = (bce_weight * bce + dice_weight * dice) / total_weight
    return {"total": total, "bce": bce, "dice": dice}
