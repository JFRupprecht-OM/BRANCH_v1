"""Skeleton label validation, profile adaptation, and the SEG boundary.

The whole of the label-2 ambiguity lives here. Elsewhere in the package a
skeleton is already a ``DendroTreeLabelArray`` with known semantics.

Alphabet: ``0`` background, ``1`` ordinary skeleton, ``2`` contact **or** soma,
``3`` root. Which meaning ``2`` carries is fixed by the ``LabelProfile``, never
inferred from a filename -- the legacy pipeline switched on substrings of the
input path, and reproducing that would carry the trap forward.

Numpy only. No networkx, no skan, no ``branch.seg``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .contracts import LabelProfile

BACKGROUND = 0
SKELETON = 1
CONTACT = 2
ROOT = 3
VALID_LABELS = (BACKGROUND, SKELETON, CONTACT, ROOT)


class LabelError(ValueError):
    """Raised for a stack that is not a valid ``DendroTreeLabelArray``."""


def validate_labels(stack: np.ndarray, *, allow_2d: bool = False) -> np.ndarray:
    """Check shape, dtype and alphabet. Returns the array unchanged."""
    array = np.asarray(stack)
    if array.ndim == 2 and allow_2d:
        pass
    elif array.ndim != 3:
        raise LabelError(
            f"a skeleton stack must be 3-D (time, row, column); got shape {array.shape}")
    if array.dtype.kind not in "ui":
        raise LabelError(
            f"skeleton labels must be an integer dtype, got {array.dtype}. "
            "A probability map is not a label array; threshold it first.")
    present = np.unique(array)
    invalid = sorted(int(v) for v in present if int(v) not in VALID_LABELS)
    if invalid:
        raise LabelError(
            f"labels {invalid} are outside the DendroTreeLabelArray alphabet {VALID_LABELS}; "
            "0=background, 1=skeleton, 2=contact-or-soma, 3=root")
    return array


def track_id_mask(stack: np.ndarray) -> np.ndarray:
    """Binarise a tip-identity stack so a graph can be built from it.

    ``tip_id.tif`` labels every tip pixel with its **track id**, so its alphabet
    is unbounded and :func:`validate_labels` rightly rejects it -- a track id of
    2 is not a soma. The reference sidesteps this with an inline ``> 0``
    (``validation_tracking.py:14``), which is correct but leaves nothing to
    check the input against.

    This is that ``> 0``, made an explicit entry point: the identities are
    dropped here on purpose, because the graph only needs the geometry, and
    :func:`reporting.evaluation.generate_ground_truth_tracks` reads each track id back out
    of the *original* stack at the tip coordinate the graph found. Widening the
    alphabet instead would have let a genuine label stack with a stray 7 through
    every other path in the package.
    """
    array = np.asarray(stack)
    if array.ndim != 3:
        raise LabelError(
            f"a tip-identity stack is 3-D (time, row, column); got shape {array.shape}")
    if array.dtype.kind not in "ui":
        raise LabelError(
            f"tip identities must be an integer dtype, got {array.dtype}. A float "
            "stack is not an identity map; 0 is background and every other value "
            "names a track.")
    if array.dtype.kind == "i" and np.any(array < 0):
        raise LabelError("tip identities are non-negative; 0 is background")
    return array > 0


def adapt_frame(frame: np.ndarray, profile: LabelProfile) -> np.ndarray:
    """Apply the profile's preprocessing to one frame, without mutating input.

    ``soma_marked_v1`` reproduces ``script_tracking.py:146-151``: the rim of the
    soma that touches skeleton becomes root, and the soma itself is erased. This
    is the profile that produced the packaged 26-movie artifacts.

    The other two profiles pass the frame through: the graph builder itself
    handles contact deletion under ``has_contact``, and ``binary_v1`` carries no
    label 2 to interpret.
    """
    from scipy.ndimage import binary_dilation  # local: keeps import cost off module load

    array = np.asarray(frame)
    if array.ndim != 2:
        raise LabelError(f"adapt_frame works on one frame; got shape {array.shape}")
    if profile is not LabelProfile.SOMA_MARKED:
        return array.copy()
    adapted = array.copy()
    soma = adapted == CONTACT
    if not soma.any():
        return adapted
    adapted[binary_dilation(soma) & (adapted == SKELETON)] = ROOT
    adapted[soma] = BACKGROUND
    return adapted


def semantic_skeleton(
    binary_skeleton: np.ndarray,
    *,
    soma: Optional[np.ndarray] = None,
    soma_threshold: Optional[float] = None,
    root: Optional[np.ndarray] = None,
    contact: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build a ``DendroTreeLabelArray`` from a binary skeleton plus masks.

    This is the SEG boundary. ``branch.seg`` stops at a *binary* skeleton and
    states that semantic labels are outside its scope, while Branch.Track needs
    a labelled array -- so somebody has to own the conversion, and
    ``BRANCH_REFACTOR_PLAN.md:76`` accepted it as a tested adapter.

    Deliberately a pure array function: it imports nothing from ``branch.seg``
    and takes arrays rather than a SEG result, mirroring how Bud stays
    SEG-independent. A boundary test enforces that.

    ``soma`` may be a probability map -- ``skeleton/soma.tif`` in the packaged
    corpus is ``float32`` with continuous values -- in which case
    ``soma_threshold`` is required rather than guessed.

    Root takes precedence over contact where the two overlap, per
    ``BRANCH_REFACTOR_PLAN.md:120``.
    """
    skeleton = np.asarray(binary_skeleton)
    if skeleton.ndim not in (2, 3):
        raise LabelError(
            f"binary_skeleton must be (row, column) or (time, row, column); got {skeleton.shape}")
    labels = np.where(skeleton != 0, SKELETON, BACKGROUND).astype(np.uint8)

    def _mask(array: np.ndarray, name: str, threshold: Optional[float]) -> np.ndarray:
        values = np.asarray(array)
        if values.dtype.kind == "f":
            if threshold is None:
                raise LabelError(
                    f"{name} is floating point, so it is a probability map rather than a mask. "
                    f"Pass {name}_threshold explicitly -- guessing a cutoff would silently "
                    "change the graph.")
            if not np.isfinite(threshold):
                raise LabelError(f"{name}_threshold must be finite, got {threshold!r}")
            values = values > float(threshold)
        elif threshold is not None:
            raise LabelError(
                f"{name}_threshold was supplied but {name} is {values.dtype}, not floating point")
        else:
            values = values != 0
        # Check the trailing shape before broadcasting, so a wrong mask raises
        # LabelError naming both shapes rather than numpy's stride-tricks error.
        if values.ndim == skeleton.ndim - 1 and values.shape == skeleton.shape[1:]:
            values = np.broadcast_to(values, skeleton.shape)
        if values.shape != skeleton.shape:
            raise LabelError(
                f"{name} has shape {values.shape}, which does not match the skeleton "
                f"{skeleton.shape} and is not a single frame broadcastable over it")
        return values

    # Contact first, so an overlapping root overwrites it.
    if contact is not None:
        labels[_mask(contact, "contact", None) & (labels == SKELETON)] = CONTACT
    if soma is not None:
        labels[_mask(soma, "soma", soma_threshold) & (labels == SKELETON)] = CONTACT
    if root is not None:
        labels[_mask(root, "root", None) & (labels != BACKGROUND)] = ROOT
    return labels


def describe(stack: np.ndarray, profile: LabelProfile) -> dict:
    """Summarise a stack for preflight output and ``run.json``."""
    array = validate_labels(stack)
    has_contact, has_root = profile.builder_flags
    counts = {int(v): int(c) for v, c in zip(*np.unique(array, return_counts=True))}
    return {
        "shape": [int(x) for x in array.shape],
        "dtype": str(array.dtype),
        "label_counts": {str(k): counts.get(k, 0) for k in VALID_LABELS},
        "label_profile": profile.value,
        "has_contact": has_contact,
        "has_root": has_root,
        "contact_semantics": profile.contact_semantics,
    }
