"""Label conventions and result types of Branch.Cut.

Two label maps meet in this module and they do not agree on what ``2`` and
``3`` mean, so both are named here and never written as bare integers:

* **input** skeleton stacks: ``1`` skeleton, ``2`` soma region;
* **output** structure stacks: ``1`` skeleton, ``2`` cut pixel, ``3`` soma node.

This file imports numpy only, so the schema can be read where the graph stack
(skan, networkx) is absent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

#: Input label stack (``skel_stack.tif``).
INPUT_SKELETON = 1
INPUT_SOMA = 2

#: Output label stack (``neuron_structure.tif``), ``uint8``.
OUTPUT_BACKGROUND = 0
OUTPUT_SKELETON = 1
OUTPUT_CUT = 2
OUTPUT_SOMA_NODE = 3
OUTPUT_LABELS = (OUTPUT_BACKGROUND, OUTPUT_SKELETON, OUTPUT_CUT, OUTPUT_SOMA_NODE)

#: The two kinds of pass, in the order they run.
PASS_STABILITY = "stability"
PASS_TIP2TIP = "tip2tip"
PASS_KINDS = (PASS_STABILITY, PASS_TIP2TIP)

CUTS_SCHEMA = "branch.cut.cuts/v1"
RUN_SCHEMA = "branch.cut.run/v1"
COMPARE_SCHEMA = "branch.cut.compare/v1"


class CutError(ValueError):
    """An input Branch.Cut cannot process, reported instead of guessed around."""


def json_number(value: float) -> Any:
    """A float as JSON: a number when finite, else ``"inf"``, ``"-inf"`` or ``"nan"``.

    A cut can legitimately carry an infinite value (a one-pixel cycle that has
    no stability value), and strict JSON has no literal for it.
    """
    value = float(value)
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


@dataclass(frozen=True)
class CutPoint:
    """One pixel removed from a cycle.

    ``order`` counts the cuts of one frame from 0, across passes, in the order
    the algorithm made them. ``pass_index`` counts the passes of one frame from
    0: the stability passes first, then the tip-to-tip pass. ``value`` is the
    scalar that selected the pixel: the stability value in a stability pass,
    the tip-to-tip path count in the tip-to-tip pass.
    """

    frame: int
    order: int
    pass_index: int
    pass_kind: str
    row: int
    column: int
    value: float

    def __post_init__(self) -> None:
        if self.pass_kind not in PASS_KINDS:
            raise CutError(f"pass_kind must be one of {PASS_KINDS}, got {self.pass_kind!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame": int(self.frame),
            "order": int(self.order),
            "pass_index": int(self.pass_index),
            "pass_kind": self.pass_kind,
            "row": int(self.row),
            "column": int(self.column),
            "value": json_number(self.value),
        }


@dataclass(frozen=True, eq=False)
class CutFrameResult:
    """The structure of one frame.

    ``labels`` is ``uint8`` with the output label map. ``soma_node_pixels`` are
    the pixels written as label 3 (the soma centroid is truncated to integers,
    so it can lie off the skeleton). ``iteration_cap_reached`` is true when a
    pass stopped at the iteration cap with cycles left, which the delivered
    code does silently.
    """

    frame: int
    labels: np.ndarray
    cuts: Tuple[CutPoint, ...]
    soma_node_pixels: Tuple[Tuple[int, int], ...]
    empty: bool
    iteration_cap_reached: bool


@dataclass(frozen=True, eq=False)
class CutMovieResult:
    """The structure of a movie: ``labels`` is ``uint8`` ``[T, Y, X]``."""

    labels: np.ndarray
    frames: Tuple[CutFrameResult, ...]
    config: Dict[str, Any]

    @property
    def cuts(self) -> Tuple[CutPoint, ...]:
        return tuple(cut for frame in self.frames for cut in frame.cuts)

    def cuts_payload(self) -> Dict[str, Any]:
        """The ``cuts.json`` document."""
        return {
            "schema_version": CUTS_SCHEMA,
            "labels": {"background": OUTPUT_BACKGROUND, "skeleton": OUTPUT_SKELETON,
                       "cut": OUTPUT_CUT, "soma_node": OUTPUT_SOMA_NODE},
            "frame_count": int(self.labels.shape[0]),
            "cut_count": len(self.cuts),
            "empty_frames": [int(f.frame) for f in self.frames if f.empty],
            "frames_at_iteration_cap": [int(f.frame) for f in self.frames
                                        if f.iteration_cap_reached],
            "soma_node_pixels": {str(int(f.frame)): [[int(r), int(c)] for r, c in
                                                     f.soma_node_pixels]
                                 for f in self.frames if f.soma_node_pixels},
            "cuts": [cut.to_dict() for cut in self.cuts],
        }
