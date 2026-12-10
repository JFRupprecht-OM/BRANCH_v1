"""Losses preserved from the reference SEG trainer."""

import torch

SMOOTH = 1e-10


def dice_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared-denominator Dice loss used by the reference trainer."""
    return 1 - 2 * (torch.sum(source * target) + SMOOTH) / (
        torch.sum(source ** 2) + torch.sum(target ** 2) + 2 * SMOOTH
    )
