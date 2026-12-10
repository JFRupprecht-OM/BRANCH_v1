"""Headless visualization helpers for Branch.Age results."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence, Tuple, Union

import numpy as np
import tifffile

from .contracts import MAX_AGE_FRAMES, AgeResult

PathLike = Union[str, Path]


def _display_plane(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    low, high = np.percentile(values, (1.0, 99.8))
    if high <= low:
        return np.zeros(values.shape, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def create_age_overlay(frames: np.ndarray, result: AgeResult, output_index: int = 0) -> np.ndarray:
    movie = np.asarray(frames)
    if movie.ndim != 3 or movie.shape[0] != result.metadata.frame_count:
        raise ValueError("AGE visualization frames must align to result metadata")
    if output_index < 0 or output_index >= result.age_frames.shape[0]:
        raise ValueError("AGE output_index is outside the result")
    source_frame = int(result.source_frame_indices[output_index])
    position = int(np.where(result.metadata.frame_indices == source_frame)[0][0])
    image = _display_plane(movie[position])
    if image.shape != result.age_frames.shape[1:]:
        raise ValueError("AGE visualization spatial dimensions must align to the result")
    age = result.age_frames[output_index] / 63.0
    confidence = result.confidence_map[output_index]
    valid = result.validity_mask[output_index]
    base = np.stack((image, image, image), axis=-1)
    colored = np.stack((age, 1.0 - np.abs(2.0 * age - 1.0), 1.0 - age), axis=-1)
    alpha = (0.75 * confidence * valid)[..., None]
    overlay = base * (1.0 - alpha) + colored * alpha
    return np.clip(np.concatenate((base, overlay), axis=1), 0.0, 1.0)


def write_age_overlay(path: PathLike, frames: np.ndarray, result: AgeResult, output_index: int = 0) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    image = np.round(create_age_overlay(frames, result, output_index) * 255).astype(np.uint8)
    tifffile.imwrite(str(target), image, photometric="rgb")
    return target


# --------------------------------------------------------------------------
# AGE on the membrane (owner decisions D60-D67): one composite for the napari
# AGE dock and the supplementary movies S7, S8 and S10. create_age_overlay and
# write_age_overlay above keep the former colour ramp and are not used by them.
# --------------------------------------------------------------------------

#: Version of the composite arithmetic below; recorded with every saved display.
AGE_MEMBRANE_COMPOSITE_PROFILE = "branch.age.membrane-composite/v1"

#: The AGE colour lookup: viridis, 256 entries rounded to uint8, nearest entry.
AGE_COLORMAP_ID = "viridis_256_rint_u8_nearest_v1"

#: Maximum opacity of the AGE colour over the grey membrane (the S10 value).
AGE_COMPOSITE_MAX_ALPHA = 0.32

#: Contrast percentiles of the grey membrane, taken over every frame of the movie.
MEMBRANE_CONTRAST_PERCENTILES = (1.0, 99.8)

#: ``rint(255 * _viridis_data)`` of matplotlib 3.10.9 (``matplotlib/_cm_listed.py``,
#: identical in vispy 0.15.2 and napari 0.6.6): 256 RGB entries as hexadecimal
#: bytes, eight entries per string. Embedded so that this module needs no
#: plotting dependency; no entry of ``255 * _viridis_data`` is an exact .5 tie.
_VIRIDIS_RGB_U8_HEX = (
    "44015444025645045745055946075a46085c460a5d460b5e",
    "470d60470e61471063471164471365481467481668481769",
    "48186a481a6c481b6d481c6e481d6f481f70482071482173",
    "482374482475482576482677482878482979472a7a472c7a",
    "472d7b472e7c472f7d46307e46327e46337f463480453581",
    "453781453882443983443a83443b84433d84433e85423f85",
    "4240864241864142874144874045884046883f47883f4889",
    "3e49893e4a893e4c8a3d4d8a3d4e8a3c4f8a3c508b3b518b",
    "3b528b3a538b3a548c39558c39568c38588c38598c375a8c",
    "375b8d365c8d365d8d355e8d355f8d34608d34618d33628d",
    "33638d32648e32658e31668e31678e31688e30698e306a8e",
    "2f6b8e2f6c8e2e6d8e2e6e8e2e6f8e2d708e2d718e2c718e",
    "2c728e2c738e2b748e2b758e2a768e2a778e2a788e29798e",
    "297a8e297b8e287c8e287d8e277e8e277f8e27808e26818e",
    "26828e26828e25838e25848e25858e24868e24878e23888e",
    "23898e238a8d228b8d228c8d228d8d218e8d218f8d21908d",
    "21918c20928c20928c20938c1f948c1f958b1f968b1f978b",
    "1f988b1f998a1f9a8a1e9b8a1e9c891e9d891f9e891f9f88",
    "1fa0881fa1881fa1871fa28720a38620a48621a58521a685",
    "22a78522a88423a98324aa8325ab8225ac8226ad8127ad81",
    "28ae8029af7f2ab07f2cb17e2db27d2eb37c2fb47c31b57b",
    "32b67a34b67935b77937b87838b9773aba763bbb753dbc74",
    "3fbc7340bd7242be7144bf7046c06f48c16e4ac16d4cc26c",
    "4ec36b50c46a52c56954c56856c66758c7655ac8645cc863",
    "5ec96260ca6063cb5f65cb5e67cc5c69cd5b6ccd5a6ece58",
    "70cf5773d05675d05477d1537ad1517cd2507fd34e81d34d",
    "84d44b86d54989d5488bd6468ed64590d74393d74195d840",
    "98d83e9bd93c9dd93ba0da39a2da37a5db36a8db34aadc32",
    "addc30b0dd2fb2dd2db5de2bb8de29bade28bddf26c0df25",
    "c2df23c5e021c8e020cae11fcde11dd0e11cd2e21bd5e21a",
    "d8e219dae319dde318dfe318e2e418e5e419e7e419eae51a",
    "ece51befe51cf1e51df4e61ef6e620f8e621fbe723fde725",
)

#: The viridis lookup table, uint8 ``[256, 3]``, read-only (a view of immutable bytes).
VIRIDIS_RGB_U8 = np.frombuffer(bytes.fromhex("".join(_VIRIDIS_RGB_U8_HEX)), dtype=np.uint8).reshape(256, 3)

#: SHA-256 of the 768 bytes of :data:`VIRIDIS_RGB_U8`.
VIRIDIS_RGB_U8_SHA256 = "18545f7c72a02f02a54f2e3f6ff9dcf357e0190ab9117a1f8fae44c6eaf179e0"


def viridis_age_rgb(age_values: np.ndarray) -> np.ndarray:
    """Viridis colour of AGE values in frames, as float32 ``[..., 3]`` in 0..255.

    Ages are clipped to ``[0, 63]`` and mapped to the nearest of the 256 entries
    (``rint``, half to even). Non-finite ages are refused, never coloured.
    """
    values = np.asarray(age_values, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("AGE values must be finite to be coloured")
    t = np.clip(values / np.float32(MAX_AGE_FRAMES), 0.0, 1.0)
    index = np.rint(t * np.float32(255)).astype(np.intp)
    return VIRIDIS_RGB_U8[index].astype(np.float32)


def membrane_contrast_limits(
    frames: np.ndarray,
    percentiles: Sequence[float] = MEMBRANE_CONTRAST_PERCENTILES,
) -> Tuple[float, float]:
    """One ``(low, high)`` contrast for a whole movie: the supplementary movies' rule.

    The percentiles run over every frame on the native dtype; a constant movie
    gets ``high = low + 1``.
    """
    values = np.asarray(frames)
    if values.ndim != 3 or values.size == 0:
        raise ValueError(f"Membrane movie must be non-empty TYX, got {values.shape}")
    if len(percentiles) != 2:
        raise ValueError("Exactly two contrast percentiles are required")
    low_p, high_p = (float(item) for item in percentiles)
    if not 0 <= low_p < high_p <= 100:
        raise ValueError("Contrast percentiles must be increasing values in [0, 100]")
    low, high = (float(item) for item in np.percentile(values, (low_p, high_p)))
    if high <= low:
        high = low + 1.0
    return low, high


def membrane_grey_u8(frame: np.ndarray, contrast_limits: Sequence[float]) -> np.ndarray:
    """The grey membrane of one frame, uint8 ``[Y, X]``, under fixed contrast limits."""
    low, high = (float(item) for item in contrast_limits)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError("Contrast limits must be finite and strictly increasing")
    value = np.asarray(frame, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(f"Membrane frame must be YX, got {value.shape}")
    scaled = np.clip((value - low) / (high - low), 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


def dimmed_membrane_u8(grey: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """A uint8 grey membrane drawn at ``opacity`` over black; 1.0 returns it unchanged."""
    value = float(opacity)
    if not 0 < value <= 1:
        raise ValueError("Membrane opacity must be in (0, 1]")
    if value == 1.0:
        return grey
    return np.round(np.asarray(grey, dtype=np.float32) * value).astype(np.uint8)


def compose_age_membrane_rgb(
    membrane_frame: np.ndarray,
    contrast_limits: Sequence[float],
    age: np.ndarray,
    validity: np.ndarray,
    confidence: np.ndarray,
    membrane_mask: np.ndarray,
    *,
    max_alpha: float = AGE_COMPOSITE_MAX_ALPHA,
    age_rgb: Callable[[np.ndarray], np.ndarray] = viridis_age_rgb,
    membrane_opacity: float = 1.0,
) -> np.ndarray:
    """The AGE map over the grey membrane, uint8 RGB ``[Y, X, 3]``.

    The membrane frame is drawn grey under ``contrast_limits``. The AGE colour is
    blended in at opacity ``max_alpha * confidence`` (clipped to ``[0, max_alpha]``)
    only where AGE is valid, the membrane mask is on and the age is finite; every
    other pixel stays the grey membrane. The napari AGE dock's "AGE on membrane"
    layer and the supplementary movies S7, S8 and S10 are drawn by this function,
    so they are bitwise equal for identical inputs.

    ``membrane_opacity`` draws the grey membrane at that opacity over black
    (``round(grey * membrane_opacity)``) before the AGE colour is blended in. The
    default 1.0 leaves the grey untouched, as the napari docks use it; the
    supplementary movies use 0.5 since 2026-10-31 (owner decision).
    """
    grey = dimmed_membrane_u8(membrane_grey_u8(membrane_frame, contrast_limits), membrane_opacity)
    rgb = np.repeat(grey[..., None], 3, axis=-1)
    values = np.asarray(age)
    valid = np.asarray(validity, dtype=bool)
    weights = np.asarray(confidence, dtype=np.float32)
    membrane = np.asarray(membrane_mask, dtype=bool)
    if (
        values.shape != grey.shape
        or valid.shape != grey.shape
        or weights.shape != grey.shape
        or membrane.shape != grey.shape
    ):
        raise ValueError("AGE planes and the membrane mask must align with the membrane frame")
    if not 0 < float(max_alpha) <= 1:
        raise ValueError("AGE max_alpha must be in (0, 1]")
    alpha = np.clip(float(max_alpha) * weights, 0.0, float(max_alpha))
    selected = valid & membrane & np.isfinite(values)
    if np.any(selected):
        if not np.all(np.isfinite(alpha[selected])):
            raise ValueError("AGE confidence must be finite on displayed pixels")
        opacity = alpha[selected, None]
        current = rgb[selected].astype(np.float32)
        colours = np.asarray(age_rgb(values[selected]), dtype=np.float32)
        rgb[selected] = np.round(current * (1.0 - opacity) + colours * opacity).astype(np.uint8)
    return rgb


def compose_age_membrane_planes(
    frames: np.ndarray,
    contrast_limits: Sequence[float],
    age_frames: np.ndarray,
    validity: np.ndarray,
    confidence: np.ndarray,
    membrane_masks: np.ndarray,
    *,
    max_alpha: float = AGE_COMPOSITE_MAX_ALPHA,
    age_rgb: Callable[[np.ndarray], np.ndarray] = viridis_age_rgb,
) -> np.ndarray:
    """:func:`compose_age_membrane_rgb` plane by plane, uint8 ``[N, Y, X, 3]``.

    ``frames`` are the membrane frames aligned with the AGE planes (plane *i* is
    drawn over ``frames[i]``), so they share the planes' ``[N, Y, X]`` shape.
    """
    movie = np.asarray(frames)
    ages = np.asarray(age_frames)
    valid = np.asarray(validity)
    weights = np.asarray(confidence)
    masks = np.asarray(membrane_masks)
    if (
        movie.ndim != 3
        or movie.shape != ages.shape
        or valid.shape != ages.shape
        or weights.shape != ages.shape
        or masks.shape != ages.shape
    ):
        raise ValueError("Membrane frames, AGE planes and membrane masks must align plane by plane")
    composite = np.zeros(ages.shape + (3,), dtype=np.uint8)
    for index in range(ages.shape[0]):
        composite[index] = compose_age_membrane_rgb(
            movie[index],
            contrast_limits,
            ages[index],
            valid[index],
            weights[index],
            masks[index],
            max_alpha=max_alpha,
            age_rgb=age_rgb,
        )
    return composite
