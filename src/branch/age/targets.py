"""Canonical, legacy, and explicitly provisional Branch.Age target adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy import ndimage

from .contracts import MAX_AGE_FRAMES

AMBIGUITY_RING_R2_FOOTPRINT = np.asarray(
    [
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
    ],
    dtype=bool,
)


@dataclass
class AgeTrainingTarget:
    """All target planes needed by scalar and support-aware AGE losses."""

    stored_scalar: np.ndarray
    age_class: np.ndarray
    support_target: np.ndarray
    support_supervision: np.ndarray
    age_validity: np.ndarray
    censored_mask: np.ndarray
    unknown_mask: np.ndarray
    target_base: str
    age_target_profile: str
    support_rule: str
    provisional: bool

    def __post_init__(self) -> None:
        self.stored_scalar = np.asarray(self.stored_scalar, dtype=np.float32)
        self.age_class = np.asarray(self.age_class, dtype=np.uint8)
        self.support_target = np.asarray(self.support_target, dtype=bool)
        self.support_supervision = np.asarray(self.support_supervision, dtype=bool)
        self.age_validity = np.asarray(self.age_validity, dtype=bool)
        self.censored_mask = np.asarray(self.censored_mask, dtype=bool)
        self.unknown_mask = np.asarray(self.unknown_mask, dtype=bool)
        shape = self.stored_scalar.shape
        if self.stored_scalar.ndim != 2:
            raise ValueError("AGE target planes must be two-dimensional")
        for name in (
            "age_class",
            "support_target",
            "support_supervision",
            "age_validity",
            "censored_mask",
            "unknown_mask",
        ):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must match stored_scalar")
        if not np.all(np.isfinite(self.stored_scalar)) or np.any(
            (self.stored_scalar < 0) | (self.stored_scalar > 1)
        ):
            raise ValueError("stored_scalar must be finite and in [0,1]")
        if np.any(self.age_validity & ~self.support_target):
            raise ValueError("Age-valid pixels must be structure support")
        if np.any(self.censored_mask & ~self.age_validity):
            raise ValueError("Censored pixels must be age-valid")
        if np.any(self.unknown_mask & self.support_supervision):
            raise ValueError("Unknown pixels cannot contribute to support supervision")

    def statistics(self) -> Dict[str, Any]:
        pixels = int(self.stored_scalar.size)
        youngest = int(np.count_nonzero(self.age_validity & (self.age_class == 0)))
        unknown = int(self.unknown_mask.sum())
        return {
            "pixel_count": pixels,
            "observed_support_pixels": int(self.support_target.sum()),
            "youngest_observed_pixels": youngest,
            "unknown_pixels": unknown,
            "known_background_pixels": int((self.support_supervision & ~self.support_target).sum()),
            "supervised_positive_fraction": float(self.support_target.sum() / pixels),
            "supervised_negative_fraction": float(
                (self.support_supervision & ~self.support_target).sum() / pixels
            ),
            "unknown_fraction": float(unknown / pixels),
            "unknown_to_youngest_ratio": None if youngest == 0 else float(unknown / youngest),
            "age_bin_counts": np.bincount(
                self.age_class[self.age_validity].astype(np.int64), minlength=64
            ).astype(int).tolist(),
        }


def _target_plane(target: np.ndarray) -> np.ndarray:
    values = np.asarray(target)
    if values.ndim == 3:
        if values.shape[0] != 1:
            raise ValueError(f"AGE target stack must have singleton leading axis, got {values.shape}")
        values = values[0]
    if values.ndim != 2 or values.dtype.kind not in "uif":
        raise ValueError("AGE target must have shape [Y,X] or [1,Y,X] and a real dtype")
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("AGE target must contain finite values in [0,1]")
    return values


def legacy_index_from_target(target: np.ndarray, atol: float = 1e-7) -> np.ndarray:
    values = _target_plane(target)
    scaled = values * 64.0
    rounded = np.rint(scaled)
    if not np.allclose(scaled, rounded, rtol=0.0, atol=atol):
        maximum_error = float(np.max(np.abs(scaled - rounded)))
        raise ValueError(f"AGE target is off the exact 1/64 grid (max scaled error {maximum_error:.3g})")
    index = rounded.astype(np.int16)
    if np.any((index < 0) | (index > 64)):
        raise ValueError("AGE legacy index must lie in [0,64]")
    return index


def ambiguity_ring_r2(legacy_index: np.ndarray) -> Dict[str, np.ndarray]:
    index = np.asarray(legacy_index)
    if index.ndim != 2:
        raise ValueError("legacy_index must be two-dimensional")
    observed_support = index > 0
    youngest_observed = index == 1
    dilation = ndimage.binary_dilation(
        youngest_observed,
        structure=AMBIGUITY_RING_R2_FOOTPRINT,
        border_value=0,
    )
    unknown_ring = dilation & ~observed_support
    known_background = (index == 0) & ~unknown_ring
    if np.any(observed_support & unknown_ring) or np.any(observed_support & known_background):
        raise RuntimeError("AGE ambiguity-ring masks overlap")
    if not np.all(observed_support | unknown_ring | known_background):
        raise RuntimeError("AGE ambiguity-ring masks are not exhaustive")
    return {
        "observed_support": observed_support,
        "youngest_observed": youngest_observed,
        "unknown_ring": unknown_ring,
        "known_background": known_background,
    }


def provisional_legacy_target(target: np.ndarray) -> AgeTrainingTarget:
    values = _target_plane(target)
    index = legacy_index_from_target(values)
    masks = ambiguity_ring_r2(index)
    observed = masks["observed_support"]
    age_class = np.clip(index - 1, 0, MAX_AGE_FRAMES).astype(np.uint8)
    return AgeTrainingTarget(
        stored_scalar=values.astype(np.float32),
        age_class=age_class,
        support_target=observed,
        support_supervision=observed | masks["known_background"],
        age_validity=observed,
        censored_mask=observed & (index == 64),
        unknown_mask=masks["unknown_ring"],
        target_base="unknown",
        age_target_profile="legacy_index_v1",
        support_rule="ambiguity_ring_r2_provisional",
        provisional=True,
    )


def confirmed_legacy_target(
    target: np.ndarray,
    *,
    target_base: str,
    independent_support: Optional[np.ndarray] = None,
) -> AgeTrainingTarget:
    values = _target_plane(target)
    index = legacy_index_from_target(values)
    if target_base == "one_based":
        support = index > 0
        age_class = np.clip(index - 1, 0, MAX_AGE_FRAMES).astype(np.uint8)
        censored = support & (index == 64)
        support_rule = "source_zero_background_v1"
    elif target_base == "zero_based":
        if independent_support is None:
            raise ValueError(
                "zero_based targets require an independent support raster to separate newborn age 0 from background"
            )
        support = np.asarray(independent_support, dtype=bool)
        if support.shape != index.shape:
            raise ValueError("independent_support must match the AGE target plane")
        age_class = np.clip(index, 0, MAX_AGE_FRAMES).astype(np.uint8)
        censored = support & (index >= MAX_AGE_FRAMES)
        support_rule = "independent_support_v1"
    else:
        raise ValueError("target_base must be one_based or zero_based")
    unknown = np.zeros(index.shape, dtype=bool)
    return AgeTrainingTarget(
        stored_scalar=values.astype(np.float32),
        age_class=age_class,
        support_target=support,
        support_supervision=np.ones(index.shape, dtype=bool),
        age_validity=support,
        censored_mask=censored,
        unknown_mask=unknown,
        target_base=target_base,
        age_target_profile="canonical_v1",
        support_rule=support_rule,
        provisional=False,
    )


def sparse_one_based_to_canonical(labels: np.ndarray) -> Dict[str, np.ndarray]:
    values = np.asarray(labels)
    if values.dtype.kind not in "uif" or not np.all(np.isfinite(values)):
        raise ValueError("Sparse AGE labels must be finite and numeric")
    if np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError("Sparse AGE labels must be nonnegative integers")
    valid = values > 0
    age = np.zeros(values.shape, dtype=np.float32)
    age[valid] = np.minimum(values[valid] - 1, MAX_AGE_FRAMES)
    capped = valid & (values >= MAX_AGE_FRAMES + 1)
    return {"age_frames": age, "validity_mask": valid, "capped_mask": capped}


def target_from_birth_map(
    support: np.ndarray,
    birth_frame: np.ndarray,
    current_frame: int,
    *,
    uncertain: Optional[np.ndarray] = None,
) -> AgeTrainingTarget:
    structure = np.asarray(support, dtype=bool)
    births = np.asarray(birth_frame, dtype=np.float64)
    if structure.shape != births.shape or structure.ndim != 2:
        raise ValueError("support and birth_frame must be aligned two-dimensional arrays")
    unknown = np.zeros(structure.shape, dtype=bool) if uncertain is None else np.asarray(uncertain, dtype=bool)
    if unknown.shape != structure.shape:
        raise ValueError("uncertain mask must match support")
    valid = structure & ~unknown & np.isfinite(births)
    raw_age = float(current_frame) - births
    if np.any(raw_age[valid] < 0):
        raise ValueError("birth_frame cannot be later than current_frame")
    classes = np.zeros(structure.shape, dtype=np.uint8)
    classes[valid] = np.minimum(raw_age[valid], MAX_AGE_FRAMES).astype(np.uint8)
    censored = valid & (raw_age >= MAX_AGE_FRAMES)
    scalar = classes.astype(np.float32) / 64.0
    return AgeTrainingTarget(
        stored_scalar=scalar,
        age_class=classes,
        support_target=structure,
        support_supervision=~unknown,
        age_validity=valid,
        censored_mask=censored,
        unknown_mask=unknown,
        target_base="zero_based",
        age_target_profile="canonical_v1",
        support_rule="independent_support_v1",
        provisional=False,
    )
