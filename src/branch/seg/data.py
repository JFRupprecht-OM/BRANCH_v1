"""Paired TIFF discovery and preprocessing for SEG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from skimage import morphology
import torch
from torch.utils.data import Dataset

from branch.shared.tiff import read_tiff


def inference_tensor(array: np.ndarray) -> "torch.Tensor":
    """Coerce an inference TIFF array into the ``T,C,H,W`` tensor SEG predicts on.

    These are the existing CLI coercion rules, preserved verbatim from what was
    ``branch.seg.cli._inference_tensor`` -- not a new general-purpose axis API.
    The heuristics are historical: a trailing dimension of 3 or 4 is treated as
    channels of one image, and every other three-dimensional array is treated as
    grayscale time. Shape alone cannot distinguish ``TYX`` from ``ZYX``, so a
    caller that has axis metadata should check it before calling.

    Each frame is normalized independently by its own maximum, so frames of one
    movie are not on a common intensity scale.
    """
    array = np.asarray(array)
    if array.ndim == 2:
        frames = [array]
    elif array.ndim == 3 and array.shape[-1] in (3, 4):
        normalized, _ = preprocess_pair(array)
        return torch.from_numpy(normalized[None, ...])
    elif array.ndim == 3:
        frames = list(array)
    else:
        raise ValueError(f"Inference TIFF must be H,W; T,H,W; or H,W,C, got {array.shape}")
    normalized = [preprocess_pair(frame)[0] for frame in frames]
    return torch.from_numpy(np.stack(normalized).astype(np.float32))


@dataclass(frozen=True)
class PairInventory:
    pairs: Tuple[Tuple[Path, Path], ...]
    image_only: Tuple[str, ...]
    mask_only: Tuple[str, ...]
    shape_mismatches: Tuple[str, ...]

    @property
    def is_consistent(self) -> bool:
        return not (self.image_only or self.mask_only or self.shape_mismatches)


def _as_channels(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 2:
        return array[None, ...]
    if array.ndim == 3:
        return np.moveaxis(array, -1, 0) if array.shape[-1] in (3, 4) else array
    raise ValueError(f"SEG TIFF arrays must be 2D or 3D, got shape {array.shape}")


def inspect_paired_dataset(root: Path) -> PairInventory:
    """Inventory matched ``image/`` and ``mask/`` files without hiding defects."""
    root = Path(root)
    image_dir, mask_dir = root / "image", root / "mask"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise ValueError(f"Paired SEG dataset must contain image/ and mask/ directories: {root}")
    images = {path.name: path for path in image_dir.iterdir() if path.is_file()}
    masks = {path.name: path for path in mask_dir.iterdir() if path.is_file()}
    common = sorted(images.keys() & masks.keys())
    mismatches: List[str] = []
    for name in common:
        image_shape = _as_channels(read_tiff(images[name])).shape[-2:]
        mask_shape = _as_channels(read_tiff(masks[name])).shape[-2:]
        if image_shape != mask_shape:
            mismatches.append(f"{name}: image {image_shape}, mask {mask_shape}")
    mismatch_names = {item.split(":", 1)[0] for item in mismatches}
    pairs = tuple((images[name], masks[name]) for name in common if name not in mismatch_names)
    return PairInventory(
        pairs=pairs,
        image_only=tuple(sorted(images.keys() - masks.keys())),
        mask_only=tuple(sorted(masks.keys() - images.keys())),
        shape_mismatches=tuple(mismatches),
    )


def discover_pairs(root: Path, strict: bool = True) -> Tuple[Tuple[Path, Path], ...]:
    inventory = inspect_paired_dataset(root)
    if not inventory.pairs:
        raise ValueError(f"No valid image/mask pairs found under {root}")
    if strict and not inventory.is_consistent:
        raise ValueError(format_inventory(inventory, root))
    return inventory.pairs


def format_inventory(inventory: PairInventory, root: Path) -> str:
    parts = [f"SEG dataset inventory for {root}: {len(inventory.pairs)} valid pair(s)"]
    if inventory.image_only:
        parts.append(f"image-only: {', '.join(inventory.image_only)}")
    if inventory.mask_only:
        parts.append(f"mask-only: {', '.join(inventory.mask_only)}")
    if inventory.shape_mismatches:
        parts.append(f"shape mismatches: {'; '.join(inventory.shape_mismatches)}")
    return "; ".join(parts)


def preprocess_pair(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    interest_values: Sequence[int] = (),
    skeletonize_mask: bool = False,
    dilation_radius: int = 0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply the reference SEG normalization and binary-mask treatment."""
    image = _as_channels(image).astype(np.float32, copy=False) / 255.0
    image = image / (float(np.max(image)) + 1e-10)
    if mask is None:
        return image, None
    raw_mask = _as_channels(mask)
    treated = np.isin(raw_mask, interest_values) if interest_values else raw_mask > 0
    for channel in range(treated.shape[0]):
        if skeletonize_mask:
            treated[channel] = morphology.skeletonize(treated[channel])
        if dilation_radius > 0:
            treated[channel] = morphology.dilation(treated[channel], morphology.disk(dilation_radius))
    return image, treated.astype(np.float32)


def _crop_or_pad(array: np.ndarray, shape: Tuple[int, int], rng: np.random.RandomState) -> np.ndarray:
    height, width = array.shape[-2:]
    target_h, target_w = shape
    pad_h, pad_w = max(0, target_h - height), max(0, target_w - width)
    if pad_h or pad_w:
        array = np.pad(array, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
        height, width = array.shape[-2:]
    top = 0 if height == target_h else rng.randint(0, height - target_h + 1)
    left = 0 if width == target_w else rng.randint(0, width - target_w + 1)
    return array[:, top : top + target_h, left : left + target_w]


class PairedSegmentationDataset(Dataset):
    """Finite paired dataset suitable for deterministic local tests and training."""

    def __init__(
        self,
        pairs: Iterable[Tuple[Path, Path]],
        crop_size: Optional[Tuple[int, int]] = (256, 256),
        interest_values: Sequence[int] = (),
        skeletonize_mask: bool = False,
        dilation_radius: int = 0,
        seed: int = 0,
    ):
        self.pairs = tuple(pairs)
        if not self.pairs:
            raise ValueError("PairedSegmentationDataset requires at least one pair")
        self.crop_size = crop_size
        self.interest_values = tuple(interest_values)
        self.skeletonize_mask = skeletonize_mask
        self.dilation_radius = dilation_radius
        self.seed = seed

    def __len__(self) -> int:
        return len(self.pairs)

    def sample(self, index: int, rng) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load one pair and draw one fresh aligned crop with the supplied RNG."""
        image_path, mask_path = self.pairs[index]
        image, mask = preprocess_pair(
            read_tiff(image_path),
            read_tiff(mask_path),
            interest_values=self.interest_values,
            skeletonize_mask=self.skeletonize_mask,
            dilation_radius=self.dilation_radius,
        )
        if self.crop_size is not None:
            combined = _crop_or_pad(np.concatenate([image, mask], axis=0), self.crop_size, rng)
            image, mask = combined[: image.shape[0]], combined[image.shape[0] :]
        return torch.from_numpy(np.ascontiguousarray(image)), torch.from_numpy(np.ascontiguousarray(mask))

    def __getitem__(self, index: int):
        # Preserve deterministic indexed behavior for conventional DataLoaders.
        # Historical-parity training calls sample with an evolving RNG.
        return self.sample(index, np.random.RandomState(self.seed + index))


class ReferenceBatchSampler:
    """Legacy SEG sampling: uniform pairs with replacement and fresh crops."""

    def __init__(self, dataset: PairedSegmentationDataset, batch_size: int, rng=None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.batch_size = batch_size
        self.rng = np.random if rng is None else rng

    def next_batch(self, return_indices: bool = False):
        indices = self.rng.choice(len(self.dataset), size=self.batch_size, replace=True)
        samples = [self.dataset.sample(int(index), self.rng) for index in indices]
        inputs = torch.stack([sample[0] for sample in samples])
        targets = torch.stack([sample[1] for sample in samples])
        if return_indices:
            return inputs, targets, np.asarray(indices, dtype=np.int64)
        return inputs, targets
