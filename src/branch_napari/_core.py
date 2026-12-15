"""Pure, Qt-free logic for the BRANCH Napari plugin.

Nothing in this module imports napari, magicgui, or any Qt binding, so every
rule that matters scientifically -- supported input, memory envelope, temporal
coordinates, provenance verification state -- is unit-testable without a GUI.

The plugin is deliberately thin: this module validates, measures, and describes.
It never reimplements preprocessing, tiling, or post-processing.
"""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
import re
import shutil
import weakref
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]

SEG_MANIFEST_SCHEMA = "branch_napari.seg.run/v1"
SEG_DUAL_MODEL_MANIFEST_SCHEMA = "branch_napari.seg.run/v2"

#: Bytes per float32 plane element.
_FLOAT32 = 4

#: Concurrent full-size arrays each pipeline holds live, per §3.3 of the plan.
#: SEG keeps the normalized input stack, membrane probability, soma probability,
#: and postprocessed soma mask (4 conservative float32-equivalent planes per
#: frame). BUD keeps the two-channel pair stack, the logits, the probability, and
#: the uint32 event labels (5 planes per transition).
SEG_PLANES_PER_FRAME = 4
BUD_PLANES_PER_TRANSITION = 5

#: AGE consumes 64 frames per output plane, so ``T`` frames give ``T - 63``
#: planes. Mirrors ``branch.age.contracts.TEMPORAL_HISTORY``; duplicated as a
#: literal so this module stays importable without ``branch.age``.
AGE_TEMPORAL_HISTORY = 64

#: Bytes one AGE output plane holds per pixel: values f32 + validity u8 +
#: confidence f32 + capped u8 + birth f32. This reproduces the ``result_arrays``
#: term of ``branch.age.inference.estimate_memory_bytes`` exactly, which is
#: ``output_field_planes * pixels * (float_result_planes * 4 + 2)`` with
#: ``float_result_planes = 3`` when the birth-frame map is included.
AGE_RESULT_BYTES_PER_PIXEL = 14

#: The colormap of the numeric AGE layers (age map, reverse survival, stability):
#: napari's stock ``viridis``, young = dark purple, old = yellow (owner decisions
#: D65 and D66 of 2026-10-28, viridis only). The visible "AGE on membrane" picture
#: uses its own lookup, ``branch.age.visualization.VIRIDIS_RGB_U8`` (the same 256
#: entries rounded to uint8, nearest entry), while napari interpolates the float
#: table linearly, so the two agree only to about 1.8/255 per channel; display only.
AGE_COLORMAP_NAME = "viridis"

#: The stages the BRANCH.TOT dock can run, in run order. TRACK and AGE need SEG
#: (TRACK tracks its skeleton; AGE is drawn on its membrane mask), so SEG joins
#: them whenever either is chosen and runs once for all of them.
TOT_STAGES = ("SEG", "TRACK", "BUD", "AGE")

#: Bytes per pixel of one plane of TOT's RGB overall-dynamics picture.
TOT_COMPOSITE_BYTES_PER_PIXEL = 3

#: Bytes allowed for TOT's ``run_manifest.json`` in the disk estimate; the two
#: real manifests of 2026-10-30 were 37,490 and 42,312 bytes.
TOT_MANIFEST_BYTES = 50_000

#: Share of the uncompressed RGB picture that the lossless deflate TIFF keeps on
#: disk, low and high. Measured (size on disk / uncompressed) on the four
#: overall-dynamics TIFFs of 2026-10-30: S10 v1 0.340 (1464 x 956), S10 v2 0.210,
#: TOT 0-96 0.198 and TOT 0-70 0.196 (1456 x 863). The range covers them all.
TOT_DEFLATE_RATIO_RANGE = (0.19, 0.35)

#: Bytes per tracked point in TRACK's table format (four float64 values).
TOT_TRACK_POINT_BYTES = 32
#: Tracked points (tips plus bases) per frame allowed for in the upper bound of
#: the disk estimate. CIV06 over 0-96 had 7,998 tip and 34,916 base points, 442
#: per frame; the allowance is more than twice that.
TOT_TRACK_POINTS_PER_FRAME_HIGH = 1000
#: Bytes per new-branch event in BUD's ``events.json`` (765-781 measured on
#: fourteen saved BUD runs, 2026-10-30).
TOT_BUD_EVENT_BYTES = 800
#: New-branch events per frame pair allowed for in the upper bound. CIV06 over
#: 0-96 had 1,264 events in 96 pairs (13 per pair); the densest saved BUD run had
#: 22 per pair.
TOT_BUD_EVENTS_PER_PAIR_HIGH = 30


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------


def sha256_file(path: PathLike) -> str:
    """Hash a file in blocks.

    Kept local rather than imported from ``branch.bud.io`` so a shared SEG/plugin
    code path does not depend on a BUD module.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Devices
# --------------------------------------------------------------------------


def available_devices() -> Tuple[str, ...]:
    """Return the inference devices this PyTorch can name: the CPU, and CUDA when it sees a card.

    Seeing a card is not being able to compute on it. The docks only use this
    to decide whether to offer a GPU choice and to check the card
    (:mod:`branch_napari._device`); the device of a run comes from that check.
    ``predict_tiled`` and ``predict_logits_tiled`` do not check CUDA
    availability, so the caller must gate it.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a core dependency
        return ("cpu",)
    if torch.cuda.is_available():
        return ("cpu", "cuda")
    return ("cpu",)


# Docks that want to hear that models were installed (by the "Get models..."
# dialog of any dock), so that every open dock reloads without a restart.
_MODEL_LISTENERS: List[Any] = []


def register_models_listener(method: Any) -> None:
    """Remember a bound method to call when models have been installed.

    Held weakly: a closed dock is forgotten without having to unregister.
    """
    _MODEL_LISTENERS.append(weakref.WeakMethod(method))


def notify_models_installed() -> int:
    """Call every live listener; return how many were called. One failing dock does not stop the others."""
    called = 0
    for reference in list(_MODEL_LISTENERS):
        method = reference()
        if method is None:
            _MODEL_LISTENERS.remove(reference)
            continue
        try:
            method()
        except RuntimeError:
            # The Qt object behind the dock was deleted; forget it.
            _MODEL_LISTENERS.remove(reference)
            continue
        called += 1
    return called


def format_gigabytes(byte_count: int) -> str:
    """Decimal gigabytes with two digits, the unit the record and file managers show."""
    return f"{byte_count / 1e9:.2f} GB"


def configured_model_roots() -> Tuple[Path, ...]:
    """Return the model roots that the plugin may trust without prompting.

    ``VALIDATION_MODEL_ROOT`` takes precedence. Otherwise the model root follows
    ``VALIDATION_DATA_ROOT`` when set, matching :func:`branch.shared.paths.resolve_model`.
    """
    from branch.shared.paths import default_data_root

    explicit = os.environ.get("VALIDATION_MODEL_ROOT")
    if explicit:
        return (Path(explicit).expanduser().resolve(),)
    data_root = os.environ.get("VALIDATION_DATA_ROOT")
    data = (
        Path(data_root).expanduser().resolve()
        if data_root else default_data_root()
    )
    return ((data / "models").resolve(),)


# --------------------------------------------------------------------------
# Supported input (plan §0.1, §0.2)
# --------------------------------------------------------------------------

SEG_ACCEPTED = "grayscale YX or grayscale TYX"
BUD_ACCEPTED = "grayscale TYX with at least two frames"
AGE_ACCEPTED = f"grayscale TYX with at least {AGE_TEMPORAL_HISTORY} frames"
TOT_ACCEPTED = "grayscale TYX (the frames needed depend on the stages ticked)"

#: tifffile axis letters that positively identify non-time third axes.
#:
#: ``S``/``C`` are a hard rejection everywhere: colour and channel samples are
#: positively not time, and no operator assertion can make them so.
#:
#: ``Z`` is **not** a rejection in any of the three validators -- it demands the
#: operator's assertion instead. All ten movies of the real evaluation corpus
#: declare ``ZYX`` while genuinely being time series, so refusing a declared ``Z``
#: makes the corpus unopenable. That was AGE's documented reasoning from the start;
#: SEG and BUD refused it until the pickers began offering those same ten movies,
#: at which point the stricter gate was simply wrong. Nothing downstream depends on
#: the declaration: the widgets read the array with ``tifffile`` and hand the
#: ``(T, Y, X)`` numpy array to the pipelines, never the TIFF's axes string. The
#: assertion checkbox is the designed mechanism for a claim no code can verify, and
#: it is recorded as unverifiable in every run manifest.
_SAMPLE_AXES = frozenset("SC")
_DEPTH_AXES = frozenset("Z")


class InputKind(str, Enum):
    SINGLE_PLANE = "yx"
    TIME_SERIES = "tyx"
    COLOUR_IMAGE = "yxc"


@dataclass(frozen=True)
class InputVerdict:
    """Whether an array may enter a pipeline, and what still needs asserting."""

    accepted: bool
    reason: str = ""
    kind: Optional[InputKind] = None
    frame_count: int = 0
    frame_shape: Tuple[int, ...] = ()
    detected_axes: Optional[str] = None
    #: True when the third axis cannot be shown to be time from shape alone, so
    #: an operator must assert it. Shape can never distinguish TYX from ZYX.
    requires_axis_assertion: bool = False
    #: True when the trailing dimension is 3 or 4 and the axes are ambiguous, so
    #: the array may really be colour rather than a narrow movie.
    possible_colour: bool = False

    def __bool__(self) -> bool:  # pragma: no cover - convenience only
        return self.accepted


def _normalize_axes(detected_axes: Optional[str]) -> Optional[str]:
    if detected_axes is None:
        return None
    return str(detected_axes).upper()


def _ambiguous_third_axis(axes: Optional[str]) -> bool:
    """True when the axes string does not positively identify the third axis."""
    if axes is None:
        return True
    return "Q" in axes or "T" not in axes


def validate_seg_input(shape: Sequence[int], detected_axes: Optional[str] = None) -> InputVerdict:
    """Apply the canonical portable SEG input contract as an up-front gate.

    The promoted artifact accepts grayscale ``YX`` or ``TYX`` only. In
    particular, the older CLI's RGB coercion is not part of this production
    contract; refusing it here prevents the portable ``TYX`` path from
    misinterpreting image rows as time.
    """
    axes = _normalize_axes(detected_axes)
    dims = tuple(int(value) for value in shape)
    if len(dims) == 2:
        return InputVerdict(True, kind=InputKind.SINGLE_PLANE, frame_count=1,
                            frame_shape=dims, detected_axes=axes)
    if len(dims) == 3:
        if dims[-1] in (3, 4):
            return InputVerdict(
                False,
                f"Canonical portable SEG accepts {SEG_ACCEPTED}; colour YXC is not supported",
                detected_axes=axes,
                possible_colour=True,
            )
        return InputVerdict(True, kind=InputKind.TIME_SERIES, frame_count=dims[0],
                            frame_shape=dims[1:], detected_axes=axes,
                            requires_axis_assertion=_ambiguous_third_axis(axes)
                            or bool(axes is not None and set(axes) & _DEPTH_AXES))
    return InputVerdict(False, f"SEG accepts {SEG_ACCEPTED}; got shape {dims}", detected_axes=axes)


def validate_bud_input(shape: Sequence[int], detected_axes: Optional[str] = None) -> InputVerdict:
    """Gate BUD input independently of the bare ``--axes`` string comparison.

    ``branch.bud.io.load_tiff_sequence`` compares the declared axes string
    literally, so passing ``TYX`` for an RGB image or a Z volume slips through.
    This checks the array itself.
    """
    axes = _normalize_axes(detected_axes)
    dims = tuple(int(value) for value in shape)
    if len(dims) == 2:
        return InputVerdict(False, "BUD needs a time sequence; a single plane is not one",
                            detected_axes=axes)
    if len(dims) != 3:
        return InputVerdict(False, f"BUD accepts {BUD_ACCEPTED}; got shape {dims}", detected_axes=axes)
    if axes is not None and set(axes) & _SAMPLE_AXES:
        return InputVerdict(False,
                            f"BUD accepts {BUD_ACCEPTED}; axes {axes!r} declare colour or channel samples",
                            detected_axes=axes)
    possible_colour = dims[-1] in (3, 4) and _ambiguous_third_axis(axes)
    if possible_colour:
        return InputVerdict(False,
                            f"Trailing dimension {dims[-1]} with axes {axes!r} may be colour rather than "
                            f"{dims[0]} frames of width {dims[-1]}; confirm through the CLI if it truly is a movie",
                            detected_axes=axes, possible_colour=True)
    if dims[0] < 2:
        return InputVerdict(False, f"BUD requires at least two frames, got {dims[0]}", detected_axes=axes)
    return InputVerdict(True, kind=InputKind.TIME_SERIES, frame_count=dims[0],
                        frame_shape=dims[1:], detected_axes=axes,
                        requires_axis_assertion=_ambiguous_third_axis(axes)
                        or bool(axes is not None and set(axes) & _DEPTH_AXES))


def validate_age_input(shape: Sequence[int], detected_axes: Optional[str] = None) -> InputVerdict:
    """Gate AGE input, whose frame minimum is the whole temporal window.

    Two deliberate differences from :func:`validate_bud_input`.

    A declared ``Z`` axis is **not** a rejection here, only a demand for an
    assertion. ``branch.age.io.load_tiff_sequence`` accepts a TIFF declaring
    ``ZYX`` or ``QYX`` when the caller passes ``axes='TYX'`` explicitly, and
    refuses it otherwise (``io.py:103-110``). Every packaged AGE movie declares
    ``ZYX``, so rejecting Z outright -- which is right for BUD -- would make the
    module unusable on its own corpus. Colour and sample axes stay rejected,
    because those are positively not time.

    The frame floor is 64, not 2. Below it there is no window at all, and three
    separate library guards refuse the array (``io.py:111``,
    ``contracts.py:84``, and a negative ``window_count`` in ``inference.py``), so
    catching it here is what turns a mid-run traceback into a disabled button.
    """
    axes = _normalize_axes(detected_axes)
    dims = tuple(int(value) for value in shape)
    if len(dims) == 2:
        return InputVerdict(False, "AGE needs a time sequence; a single plane is not one",
                            detected_axes=axes)
    if len(dims) != 3:
        return InputVerdict(False, f"AGE accepts {AGE_ACCEPTED}; got shape {dims}", detected_axes=axes)
    if axes is not None and set(axes) & _SAMPLE_AXES:
        return InputVerdict(False,
                            f"AGE accepts {AGE_ACCEPTED}; axes {axes!r} declare colour or channel samples",
                            detected_axes=axes)
    possible_colour = dims[-1] in (3, 4) and _ambiguous_third_axis(axes)
    if possible_colour:
        return InputVerdict(False,
                            f"Trailing dimension {dims[-1]} with axes {axes!r} may be colour rather than "
                            f"{dims[0]} frames of width {dims[-1]}; confirm through the CLI if it truly is a movie",
                            detected_axes=axes, possible_colour=True)
    if dims[0] < AGE_TEMPORAL_HISTORY:
        return InputVerdict(
            False,
            f"AGE needs at least {AGE_TEMPORAL_HISTORY} frames to fill one temporal window, "
            f"got {dims[0]}. This movie is too short for AGE at any setting.",
            detected_axes=axes,
        )
    return InputVerdict(True, kind=InputKind.TIME_SERIES, frame_count=dims[0],
                        frame_shape=dims[1:], detected_axes=axes,
                        requires_axis_assertion=_ambiguous_third_axis(axes)
                        or bool(axes is not None and set(axes) & _DEPTH_AXES))


def validate_tot_input(shape: Sequence[int], detected_axes: Optional[str] = None) -> InputVerdict:
    """Gate TOT input: AGE's movie contract without AGE's frame floor.

    A grayscale ``TYX`` stack, with a declared ``Z`` axis needing the operator's
    assertion as in AGE (every packaged real movie declares ``ZYX``), and colour
    or sample axes refused. The frame floor depends on the stages ticked (64 for
    AGE, 2 for TRACK or BUD, 1 for SEG alone), so it is applied to the frame
    range, not here.
    """
    axes = _normalize_axes(detected_axes)
    dims = tuple(int(value) for value in shape)
    if len(dims) == 2:
        return InputVerdict(False, "TOT needs a time sequence; a single plane is not one",
                            detected_axes=axes)
    if len(dims) != 3:
        return InputVerdict(False, f"TOT accepts {TOT_ACCEPTED}; got shape {dims}", detected_axes=axes)
    if axes is not None and set(axes) & _SAMPLE_AXES:
        return InputVerdict(False,
                            f"TOT accepts {TOT_ACCEPTED}; axes {axes!r} declare colour or channel samples",
                            detected_axes=axes)
    if dims[-1] in (3, 4) and _ambiguous_third_axis(axes):
        return InputVerdict(False,
                            f"Trailing dimension {dims[-1]} with axes {axes!r} may be colour rather than "
                            f"{dims[0]} frames of width {dims[-1]}",
                            detected_axes=axes, possible_colour=True)
    if dims[0] < 1:
        return InputVerdict(False, "TOT needs at least one frame", detected_axes=axes)
    return InputVerdict(True, kind=InputKind.TIME_SERIES, frame_count=dims[0],
                        frame_shape=dims[1:], detected_axes=axes,
                        requires_axis_assertion=_ambiguous_third_axis(axes)
                        or bool(axes is not None and set(axes) & _DEPTH_AXES))


def age_output_planes(frame_count: int) -> int:
    """Forward AGE output planes for ``frame_count`` input frames."""
    return max(int(frame_count) - AGE_TEMPORAL_HISTORY + 1, 0)


# --------------------------------------------------------------------------
# Temporal range selection
# --------------------------------------------------------------------------

#: What an operator types to mean "the whole movie".
FRAME_RANGE_ENTIRE_TEXT = "-1"

#: Frames a freshly loaded movie defaults to processing in SEG and BUD, as the
#: inclusive interval ``0-10`` (owner decision 2026-10-30, replacing the shared
#: 360-frame window). The default is always a time interval: a first run is a
#: short preview whatever the movie's length, and the operator chooses "Entire
#: movie" explicitly on the range selector.
DEFAULT_FRAME_WINDOW = 11

#: AGE's own default interval, ``0-128``: 129 frames, which is one 64-frame
#: temporal window plus 65 more frames, so a default run yields 66 age planes
#: rather than one (owner decision 2026-10-30).
AGE_DEFAULT_FRAME_WINDOW = 129

#: TOT's default interval, ``0-96`` (owner decision 2026-10-30): 97 frames, enough
#: for AGE's 64-frame window when AGE is ticked (34 age planes).
TOT_DEFAULT_FRAME_WINDOW = 97

#: Accepted range separators. The en and em dashes are here because a range
#: pasted from a document or a chat client carries them, and rejecting
#: ``10–20`` as malformed would be a pointless obstacle.
_RANGE_PATTERN = re.compile(r"^(\d+)\s*[-:–—]\s*(\d+)$")
_SINGLE_PATTERN = re.compile(r"^(\d+)$")
_NEGATIVE_PATTERN = re.compile(r"^-\d+$")


@dataclass(frozen=True)
class FrameRange:
    """A validated, inclusive span of source-movie frames to process.

    ``start`` and ``stop`` are **zero-based indices into the loaded stack**, and
    ``stop`` is inclusive, because that is how an operator reads "10-20". The
    absolute frame numbers written into a result are ``first_frame_index + start
    ... first_frame_index + stop``, so a partial run keeps the identity of the
    frames it actually consumed instead of renumbering them from zero.
    """

    accepted: bool
    start: int = 0
    stop: int = -1
    frame_count: int = 0
    entire: bool = True
    reason: str = ""
    text: str = FRAME_RANGE_ENTIRE_TEXT

    @property
    def count(self) -> int:
        """Frames selected, or 0 when the range is not usable."""
        return max(self.stop - self.start + 1, 0) if self.accepted else 0

    def as_slice(self) -> slice:
        """The slice to take from a ``[T,Y,X]`` stack. Inclusive ``stop`` + 1."""
        return slice(int(self.start), int(self.stop) + 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested": self.text,
            "entire_movie": bool(self.entire),
            "first_frame": int(self.start),
            "last_frame": int(self.stop),
            "frames_selected": int(self.count),
            "frames_available": int(self.frame_count),
        }


def movie_frame_count_text(path: PathLike, minimum_frames: int = 1) -> str:
    """Describe a movie's length for a picker entry, without loading its pixels.

    Reads the TIFF header only. The frame count decides both whether a module can
    run at all and what a default run will cost, so it belongs in the list rather
    than being discovered after a failed load.

    ``tifffile`` is imported lazily to keep this module importable in an
    environment that has only numpy.
    """
    try:
        import tifffile

        with tifffile.TiffFile(str(path)) as handle:
            shape = handle.series[0].shape
    except (OSError, ValueError, IndexError, ImportError):
        return "frame count unavailable"
    if len(shape) < 3:
        return "single plane"
    frames = int(shape[0])
    suffix = "" if frames >= int(minimum_frames) else "  (TOO SHORT)"
    return f"{frames} frames{suffix}"


def default_frame_range_text(
    frame_count: int, minimum_frames: int = 1, window: int = DEFAULT_FRAME_WINDOW
) -> str:
    """The interval a newly loaded movie starts on, capped to what it actually holds.

    One rule for all three widgets; the window is the only per-module input
    (:data:`DEFAULT_FRAME_WINDOW` for SEG and BUD, :data:`AGE_DEFAULT_FRAME_WINDOW`
    for AGE):

    * a movie of at least ``window`` frames defaults to its first ``window``
      frames as an explicit span;
    * a shorter movie defaults to the span covering all of its frames;
    * no movie (``frame_count <= 0``) yields the nominal span, which is what the
      range selector shows before anything is loaded.

    The default is always a time interval, never :data:`FRAME_RANGE_ENTIRE_TEXT`:
    the operator opts into the entire movie on the selector (owner decision
    2026-10-30). The span is ``0-10``, not ``0-11``: :func:`parse_frame_range`
    treats both endpoints as inclusive, so ``0-10`` is exactly 11 frames, and
    this function exists so that off-by-one cannot be written by hand at three
    call sites.

    ``minimum_frames`` is accepted for symmetry with :func:`parse_frame_range` and
    deliberately does *not* widen the window: a movie too short for the module's
    floor cannot be fixed by choosing a different range, and inventing a wider
    default would hide that. Such a movie gets its capped span and is refused by
    validation, which reports the real problem.
    """
    total = int(frame_count)
    span = int(window) if total <= 0 else min(int(window), total)
    return f"0-{max(span, 1) - 1}"


def parse_frame_range(
    text: str,
    frame_count: int,
    minimum_frames: int = 1,
    module: str = "This module",
) -> FrameRange:
    """Resolve a typed temporal range against a loaded movie.

    Accepts ``-1`` for the whole movie, ``A-B`` inclusive, and a bare ``A`` for a
    single frame. Everything else is refused with a reason an operator can act
    on, because the alternative -- silently clamping -- would run a different
    experiment from the one that was asked for.

    ``minimum_frames`` is the module's own floor (1 for SEG, 2 for BUD, 64 for
    AGE). A syntactically perfect range that cannot fill one temporal window is
    still an error, and saying so here is what turns a mid-run traceback into a
    disabled Run button.
    """
    raw = str(text).strip()
    total = int(frame_count)
    floor = max(int(minimum_frames), 1)
    if total <= 0:
        return FrameRange(False, reason="Load a movie before choosing a frame range.", text=raw)
    if not raw:
        return FrameRange(
            False,
            reason=f"Enter {FRAME_RANGE_ENTIRE_TEXT} for the entire movie, or a range like 10-20.",
            text=raw,
        )
    if raw == FRAME_RANGE_ENTIRE_TEXT:
        if total < floor:
            return FrameRange(
                False,
                reason=f"{module} needs at least {floor} frames; this movie has {total}.",
                text=raw,
            )
        return FrameRange(True, 0, total - 1, total, entire=True, text=raw)
    if _NEGATIVE_PATTERN.match(raw):
        return FrameRange(
            False,
            reason=(
                f"Only {FRAME_RANGE_ENTIRE_TEXT} means the entire movie; frame indices "
                "cannot be negative."
            ),
            text=raw,
        )
    match = _RANGE_PATTERN.match(raw)
    single = _SINGLE_PATTERN.match(raw)
    if match is None and single is None:
        return FrameRange(
            False,
            reason=(
                f"{raw!r} is not a frame range. Use {FRAME_RANGE_ENTIRE_TEXT} for the whole "
                "movie, 10-20 for an inclusive span, or 10 for a single frame."
            ),
            text=raw,
        )
    if single is not None:
        start = stop = int(single.group(1))
    else:
        start, stop = int(match.group(1)), int(match.group(2))
    if stop < start:
        return FrameRange(
            False,
            reason=f"Range {start}-{stop} is reversed; give the first frame first.",
            text=raw,
        )
    if stop >= total:
        return FrameRange(
            False,
            reason=(
                f"This movie has frames 0-{total - 1}; {stop} is past its end."
            ),
            text=raw,
        )
    selected = stop - start + 1
    if selected < floor:
        return FrameRange(
            False,
            reason=(
                f"{module} needs at least {floor} frames; {start}-{stop} selects {selected}."
            ),
            text=raw,
        )
    return FrameRange(True, start, stop, total, entire=selected == total, text=raw)


@dataclass(frozen=True)
class AxisAssertion:
    """An operator's unverifiable claim that a third axis is time.

    Recorded in the run manifest because the plugin cannot check it: no code can
    distinguish a time series from a Z stack by shape.
    """

    asserted: bool
    detected_axes: Optional[str]
    frame_count: int
    note: str = "operator asserted the third axis is time; not verifiable from shape"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asserted_time_axis": bool(self.asserted),
            "detected_axes": self.detected_axes,
            "frame_count": int(self.frame_count),
            "verifiable": False,
            "note": self.note,
        }


# --------------------------------------------------------------------------
# Memory envelope (plan §3.3)
# --------------------------------------------------------------------------


class MemoryVerdict(str, Enum):
    PROCEED = "proceed"
    WARN = "warn"
    REFUSE = "refuse"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class MemoryEstimate:
    verdict: MemoryVerdict
    required_bytes: int
    available_bytes: Optional[int]
    fraction: Optional[float]
    max_frames: Optional[int]
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "required_bytes": int(self.required_bytes),
            "available_bytes": None if self.available_bytes is None else int(self.available_bytes),
            "fraction_of_available": None if self.fraction is None else round(float(self.fraction), 6),
            "max_frames_at_this_size": None if self.max_frames is None else int(self.max_frames),
            "message": self.message,
        }


WARN_FRACTION = 0.25
REFUSE_FRACTION = 0.60

#: Share of the available RAM above which a dock shows its RAM estimate (owner
#: request, 2026-10-30: only when the run needs more than 20%). Below it the run
#: is small next to the machine and nothing is shown; the verdicts above are
#: unchanged, so WARN still asks for confirmation and REFUSE still blocks Run.
MEMORY_ALERT_FRACTION = 0.20


def memory_alert_needed(estimate: Optional[MemoryEstimate]) -> bool:
    """Whether the RAM estimate is shown: above 20% of the available RAM, or unknown."""
    if estimate is None:
        return False
    if estimate.verdict is not MemoryVerdict.PROCEED:
        return True  # WARN, REFUSE, and UNKNOWN (available RAM not measurable)
    return estimate.fraction is not None and estimate.fraction > MEMORY_ALERT_FRACTION


def available_host_bytes() -> Optional[int]:
    """Best-effort available physical memory, or ``None`` when undeterminable.

    Deliberately dependency-free: ``psutil`` is not part of the environment and
    adding it for one number is not worth the surface.
    """
    if os.name == "nt":
        class _Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except (AttributeError, OSError):
            return None
        return None
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return None


def seg_required_bytes(frame_count: int, frame_shape: Sequence[int]) -> int:
    """Host bytes SEG holds live, excluding the model."""
    pixels = int(np.prod([int(value) for value in frame_shape])) if len(frame_shape) else 0
    return int(SEG_PLANES_PER_FRAME * max(int(frame_count), 0) * pixels * _FLOAT32)


def bud_required_bytes(frame_count: int, frame_shape: Sequence[int]) -> int:
    """Host bytes BUD holds live, excluding the model."""
    pixels = int(np.prod([int(value) for value in frame_shape])) if len(frame_shape) else 0
    transitions = max(int(frame_count) - 1, 0)
    return int(BUD_PLANES_PER_TRANSITION * transitions * pixels * _FLOAT32)


def age_required_bytes(frame_count: int, frame_shape: Sequence[int]) -> int:
    """Host bytes AGE result arrays hold, excluding the model.

    Equal by construction to the ``result_arrays`` term of
    ``branch.age.inference.estimate_memory_bytes``; ``tests/napari/test_core.py``
    asserts the two agree so they cannot drift apart.
    """
    pixels = int(np.prod([int(value) for value in frame_shape])) if len(frame_shape) else 0
    return int(age_output_planes(frame_count) * pixels * AGE_RESULT_BYTES_PER_PIXEL)


def tot_stage_set(stages: Iterable[str]) -> Tuple[str, ...]:
    """The TOT stages to run, in run order, with SEG added when TRACK or AGE needs it."""
    chosen = {str(stage).strip().upper() for stage in stages}
    unknown = chosen - set(TOT_STAGES)
    if unknown:
        raise ValueError(f"Unknown TOT stage(s) {sorted(unknown)}; expected {TOT_STAGES}")
    if chosen & {"TRACK", "AGE"}:
        chosen.add("SEG")
    return tuple(stage for stage in TOT_STAGES if stage in chosen)


def tot_frame_floor(stages: Iterable[str]) -> int:
    """Fewest frames the chosen TOT stages can run on.

    AGE needs one whole 64-frame window; TRACK links frame pairs and BUD reads
    transitions, so both need two; SEG alone segments a single frame.
    """
    chosen = set(tot_stage_set(stages))
    if "AGE" in chosen:
        return AGE_TEMPORAL_HISTORY
    if chosen & {"TRACK", "BUD"}:
        return 2
    return 1


def tot_picture_planes(frame_count: int, stages: Iterable[str]) -> int:
    """Planes of TOT's picture: the AGE planes when AGE runs, else every frame."""
    if "AGE" in tot_stage_set(stages):
        return age_output_planes(frame_count)
    return max(int(frame_count), 0)


def tot_picture_bytes(
    frame_count: int,
    frame_shape: Sequence[int],
    stages: Iterable[str] = TOT_STAGES,
) -> int:
    """Uncompressed bytes of TOT's uint8 RGB picture: planes x pixels x 3."""
    pixels = int(np.prod([int(value) for value in frame_shape])) if len(frame_shape) else 0
    return int(tot_picture_planes(frame_count, stages) * pixels * TOT_COMPOSITE_BYTES_PER_PIXEL)


def tot_required_bytes(
    frame_count: int,
    frame_shape: Sequence[int],
    stages: Iterable[str] = TOT_STAGES,
) -> int:
    """Host bytes a TOT run holds, excluding the models.

    The sum of the chosen stages' own estimates (nothing is freed between stages,
    because the dock keeps every result for its hidden layers) plus the RGB
    picture. TRACK has no estimate of its own: its tables are small next to the
    SEG stack it reads, and no measurement exists to size it honestly.
    """
    chosen = tot_stage_set(stages)
    required = 0
    if "SEG" in chosen:
        required += seg_required_bytes(frame_count, frame_shape)
    if "BUD" in chosen:
        required += bud_required_bytes(frame_count, frame_shape)
    if "AGE" in chosen:
        required += age_required_bytes(frame_count, frame_shape)
    required += tot_picture_bytes(frame_count, frame_shape, chosen)
    return int(required)


@dataclass(frozen=True)
class DiskEstimate:
    """What saving one TOT run writes to disk, as a range."""

    raw_bytes: int
    low_bytes: int
    high_bytes: int
    message: str
    detail: str
    range_text: str = ""


#: Share of the free space on the output disk above which TOT shows what a save
#: would write, in orange (owner request, 2026-10-30: only when it becomes
#: comparable to what is left on disk). The upper bound of the estimate is used.
DISK_ALERT_FRACTION = 0.20


def available_disk_bytes(path: Optional[PathLike]) -> Optional[int]:
    """Free bytes on the disk that holds ``path``, or ``None`` when undeterminable.

    The nearest existing ancestor is measured, so a folder not yet created is
    measured on the disk it will be created on. Nothing is created.
    """
    if path is None:
        return None
    try:
        candidate = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return None
    for folder in (candidate, *candidate.parents):
        if folder.exists():
            try:
                return int(shutil.disk_usage(str(folder)).free)
            except OSError:
                return None
    return None


def disk_alert(estimate: Optional[DiskEstimate], free_bytes: Optional[int]) -> Optional[str]:
    """The disk line TOT shows, or ``None`` while a save is small next to the free space.

    Shown when the estimate's upper bound exceeds :data:`DISK_ALERT_FRACTION` of
    the free space on the output disk; nothing is shown when either is unknown.
    """
    if estimate is None or free_bytes is None:
        return None
    if estimate.high_bytes <= DISK_ALERT_FRACTION * max(int(free_bytes), 0):
        return None
    free_unit = "GiB" if free_bytes >= _GIB else "MiB"
    free_text = f"{_format_binary(int(free_bytes), free_unit)} {free_unit}"
    if estimate.high_bytes > free_bytes:
        return (
            f"Saving writes about {estimate.range_text} to disk, more than the {free_text} "
            "free on the output disk."
        )
    return (
        f"Saving writes about {estimate.range_text} to disk; only {free_text} is free on the "
        "output disk."
    )


_MIB = 1024 ** 2
_GIB = 1024 ** 3


def _format_binary(value: int, unit: str) -> str:
    """``value`` bytes in ``unit`` ("MiB" or "GiB"), without the unit name.

    GiB with two decimals; MiB with none from 10 MiB up and one decimal below.
    """
    if unit == "GiB":
        return f"{value / _GIB:.2f}"
    mib = value / _MIB
    return f"{mib:.0f}" if mib >= 10 else f"{mib:.1f}"


def tot_disk_estimate(
    frame_count: int,
    frame_shape: Sequence[int],
    stages: Iterable[str] = TOT_STAGES,
) -> Optional[DiskEstimate]:
    """Disk space one saved TOT run takes, or ``None`` when nothing would be drawn.

    A save writes ``overall_dynamics.tif`` (the uint8 RGB picture, a TIFF with
    lossless deflate compression inside), ``run_manifest.json``, and, for the
    stages that run, TRACK's two trajectory tables and BUD's ``events.json``.
    Deflate's gain depends on the movie, so the picture counts as its
    uncompressed size times :data:`TOT_DEFLATE_RATIO_RANGE`. The tables' size
    depends on how many tips, bases and new branches the movie has, which is
    known only after the run: the lower bound counts none, the upper bound the
    allowances above.
    """
    chosen = tot_stage_set(stages)
    if not chosen:
        return None
    planes = tot_picture_planes(frame_count, chosen)
    raw = tot_picture_bytes(frame_count, frame_shape, chosen)
    if planes <= 0 or raw <= 0:
        return None
    frames = max(int(frame_count), 0)
    track_high = (
        frames * TOT_TRACK_POINTS_PER_FRAME_HIGH * TOT_TRACK_POINT_BYTES if "TRACK" in chosen else 0
    )
    bud_high = (
        max(frames - 1, 0) * TOT_BUD_EVENTS_PER_PAIR_HIGH * TOT_BUD_EVENT_BYTES
        if "BUD" in chosen else 0
    )
    low_ratio, high_ratio = TOT_DEFLATE_RATIO_RANGE
    low = int(raw * low_ratio) + TOT_MANIFEST_BYTES
    high = int(raw * high_ratio) + TOT_MANIFEST_BYTES + track_high + bud_high
    unit = "GiB" if high >= _GIB else "MiB"
    raw_unit = "GiB" if raw >= _GIB else "MiB"
    range_text = f"{_format_binary(low, unit)}–{_format_binary(high, unit)} {unit}"
    message = (
        f"Saving writes about {range_text} to disk; the picture is a losslessly compressed TIFF "
        f"({_format_binary(raw, raw_unit)} {raw_unit} uncompressed)."
    )
    size = " x ".join(str(int(value)) for value in frame_shape)
    parts = [
        f"overall_dynamics.tif: {planes} uint8 RGB planes of {size} px, "
        f"{_format_binary(raw, raw_unit)} {raw_unit} uncompressed; the TIFF's lossless deflate "
        f"compression kept {100 * low_ratio:.0f}–{100 * high_ratio:.0f}% of that on the "
        "measured movies."
    ]
    if "TRACK" in chosen:
        parts.append(
            f"tip_trajectories.npz and basis_trajectories.npz: {TOT_TRACK_POINT_BYTES} bytes per "
            f"tracked point, up to about {_format_binary(track_high, 'MiB')} MiB at "
            f"{TOT_TRACK_POINTS_PER_FRAME_HIGH} points per frame."
        )
    if "BUD" in chosen:
        parts.append(
            f"events.json: about {TOT_BUD_EVENT_BYTES} bytes per new branch, up to about "
            f"{_format_binary(bud_high, 'MiB')} MiB at {TOT_BUD_EVENTS_PER_PAIR_HIGH} per frame pair."
        )
    parts.append(f"run_manifest.json: about {TOT_MANIFEST_BYTES // 1000} kB.")
    return DiskEstimate(raw, low, high, message, " ".join(parts), range_text)


def _tot_unit_bytes(stages: Iterable[str]) -> int:
    """Conservative bytes per pixel per frame of a TOT run, for the frame limit.

    Every stage is charged per *frame* (BUD's transitions and AGE's planes are
    each one fewer per frame), so the limit derived from it never overshoots.
    """
    chosen = tot_stage_set(stages)
    unit = TOT_COMPOSITE_BYTES_PER_PIXEL
    if "SEG" in chosen:
        unit += SEG_PLANES_PER_FRAME * _FLOAT32
    if "BUD" in chosen:
        unit += BUD_PLANES_PER_TRANSITION * _FLOAT32
    if "AGE" in chosen:
        unit += AGE_RESULT_BYTES_PER_PIXEL
    return int(unit)


def _max_frames(bytes_per_unit_pixel: int, pixels: int, budget_bytes: int, offset: int) -> Optional[int]:
    """Largest frame count fitting in ``budget_bytes``.

    ``bytes_per_unit_pixel`` is per output unit, and ``offset`` converts unit
    count back to frame count: SEG has one unit per frame (offset 0), BUD one per
    transition (offset 1), AGE one per 64-frame window (offset 63). AGE's 14
    bytes per pixel is not a float32 multiple, which is why this takes bytes
    rather than a plane count.
    """
    per_unit = int(bytes_per_unit_pixel) * pixels
    if per_unit <= 0:
        return None
    return max(int(budget_bytes // per_unit) + offset, 0)


def memory_preflight(
    module: str,
    frame_count: int,
    frame_shape: Sequence[int],
    available_bytes: Optional[int] = None,
    *,
    stages: Optional[Iterable[str]] = None,
) -> MemoryEstimate:
    """Decide whether a run of this size may proceed.

    Refusing up front is the honest alternative to exhausting host memory
    part-way through, which is where cleanup and cancellation are least
    reliable. Streaming is a separate, deferred stage.

    ``module`` is ``"seg"``, ``"bud"``, ``"age"`` or ``"tot"``; for ``"tot"``,
    ``stages`` names the TOT stages chosen (all four when omitted) and the
    estimate is :func:`tot_required_bytes`.
    """
    module = module.lower()
    if module not in ("seg", "bud", "age", "tot"):
        raise ValueError(f"module must be 'seg', 'bud', 'age', or 'tot', got {module!r}")
    pixels = int(np.prod([int(value) for value in frame_shape])) if len(frame_shape) else 0
    if module == "seg":
        required = seg_required_bytes(frame_count, frame_shape)
        unit_bytes, offset = SEG_PLANES_PER_FRAME * _FLOAT32, 0
    elif module == "bud":
        required = bud_required_bytes(frame_count, frame_shape)
        unit_bytes, offset = BUD_PLANES_PER_TRANSITION * _FLOAT32, 1
    elif module == "age":
        required = age_required_bytes(frame_count, frame_shape)
        unit_bytes, offset = AGE_RESULT_BYTES_PER_PIXEL, AGE_TEMPORAL_HISTORY - 1
    else:
        chosen = tot_stage_set(TOT_STAGES if stages is None else stages)
        required = tot_required_bytes(frame_count, frame_shape, chosen)
        unit_bytes, offset = _tot_unit_bytes(chosen), 0
    if available_bytes is None:
        available_bytes = available_host_bytes()
    gib = required / (1024 ** 3)
    if available_bytes is None:
        return MemoryEstimate(
            MemoryVerdict.UNKNOWN, required, None, None, None,
            f"{module.upper()} needs about {gib:.2f} GiB of RAM. Available RAM could not be "
            "determined on this platform, so the run is not blocked -- watch it.",
        )
    fraction = required / available_bytes if available_bytes else float("inf")
    available_gib = available_bytes / (1024 ** 3)
    if fraction <= WARN_FRACTION:
        verdict = MemoryVerdict.PROCEED
        message = (
            f"{module.upper()} needs about {gib:.2f} GiB of RAM; {available_gib:.2f} GiB available."
        )
    elif fraction <= REFUSE_FRACTION:
        verdict = MemoryVerdict.WARN
        message = (
            f"{module.upper()} needs about {gib:.2f} GiB of RAM, "
            f"{100 * fraction:.0f}% of the {available_gib:.2f} GiB available. Confirm to continue."
        )
    else:
        verdict = MemoryVerdict.REFUSE
        limit = _max_frames(unit_bytes, pixels, int(REFUSE_FRACTION * available_bytes), offset)
        message = (
            f"Refusing: {module.upper()} needs about {gib:.2f} GiB of RAM, "
            f"{100 * fraction:.0f}% of the {available_gib:.2f} GiB available. "
            f"At this frame size the limit is about {limit} frames. "
            "Bounded-memory streaming is not implemented yet."
        )
        return MemoryEstimate(verdict, required, available_bytes, fraction, limit, message)
    limit = _max_frames(unit_bytes, pixels, int(REFUSE_FRACTION * available_bytes), offset)
    return MemoryEstimate(verdict, required, available_bytes, fraction, limit, message)


# --------------------------------------------------------------------------
# Temporal and spatial coordinates (plan §0.4)
# --------------------------------------------------------------------------


def layer_scale(
    pixel_size_um: Optional[Sequence[float]] = None,
    frame_interval_s: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Build a ``(time, row, column)`` Napari layer scale."""
    time_scale = 1.0 if frame_interval_s is None else float(frame_interval_s)
    if pixel_size_um is None:
        row_scale = column_scale = 1.0
    else:
        row_scale, column_scale = (float(pixel_size_um[0]), float(pixel_size_um[1]))
    for value in (time_scale, row_scale, column_scale):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Layer scale components must be finite and positive")
    return (time_scale, row_scale, column_scale)


def _time_translate(scale: Sequence[float], planes: float) -> Tuple[float, float, float]:
    """A pure time-axis offset of ``planes`` frames, in world units."""
    time_scale = float(scale[0])
    if not math.isfinite(time_scale) or time_scale <= 0:
        raise ValueError("Time scale must be finite and positive")
    return (float(planes) * time_scale, 0.0, 0.0)


def plane_translate(
    scale: Sequence[float], frame_offset: int = 0
) -> Tuple[float, float, float]:
    """Offset a frame-aligned result stack onto the movie it came from.

    SEG output plane *i* describes source frame *i*, so a whole-movie run needs
    no offset at all. A run over a selected range does: plane 0 then describes
    frame ``frame_offset``, and without this the whole result renders on top of
    the start of the movie.
    """
    return _time_translate(scale, int(frame_offset))


def transition_translate(
    scale: Sequence[float], frame_offset: int = 0
) -> Tuple[float, float, float]:
    """Offset a ``[T-1,Y,X]`` transition stack onto a ``[T,Y,X]`` movie.

    Plane *i* of a BUD result describes the transition whose onset is frame
    *i+1*, so the stack must render one frame later. Napari composes world
    coordinates as ``scale * data + translate``, meaning ``translate`` is in
    *world* units -- so a one-frame offset is ``1 * time_scale``, not a bare 1.
    Hardcoding 1 breaks silently as soon as a frame interval is supplied.

    ``frame_offset`` is the first selected frame when the run covered only part
    of the movie; it adds to the structural one-frame offset rather than
    replacing it.
    """
    return _time_translate(scale, 1 + int(frame_offset))


def age_translate(
    scale: Sequence[float], frame_offset: int = 0
) -> Tuple[float, float, float]:
    """Offset a ``[T-63,Y,X]`` AGE stack onto a ``[T,Y,X]`` movie.

    Forward output plane *i* describes source frame *i+63* -- the endpoint of its
    64-frame window -- so the stack renders 63 frames later. Same world-unit
    reasoning as :func:`transition_translate`: the offset is ``63 * time_scale``,
    not a bare 63. Omitting it makes every displayed age 63 frames early, which
    looks plausible and is wrong.

    ``frame_offset`` is the first selected frame of a partial run, added to the
    structural 63.
    """
    return _time_translate(scale, (AGE_TEMPORAL_HISTORY - 1) + int(frame_offset))


def points_time_index(transition_index: int) -> int:
    """Local display time for a transition event.

    ``BudEvent.onset_frame`` is an *absolute* source-frame identifier taken from
    ``metadata.frame_indices[i + 1]``; it coincides with the local plane index
    only when the indices start at zero. Points must use the local value or they
    land off-stack whenever a caller supplies real frame indices.
    """
    return int(transition_index) + 1


def event_points(events: Sequence[Any]) -> Tuple[np.ndarray, Dict[str, List[Any]]]:
    """Build a Napari Points array and feature table from ``BudEvent`` records.

    Coordinates are local (``transition_index + 1``). The absolute
    ``onset_frame`` and ``onset_time_s`` survive as features so nothing is lost.
    """
    coordinates: List[Tuple[float, float, float]] = []
    features: Dict[str, List[Any]] = {
        "event_id": [], "label_id": [], "transition_index": [],
        "onset_frame": [], "previous_frame": [], "onset_time_s": [],
        "area_px": [], "confidence": [], "confidence_kind": [],
    }
    for event in events:
        row, column = event.centroid_rc
        coordinates.append((float(points_time_index(event.transition_index)), float(row), float(column)))
        features["event_id"].append(event.event_id)
        features["label_id"].append(int(event.label_id))
        features["transition_index"].append(int(event.transition_index))
        features["onset_frame"].append(int(event.onset_frame))
        features["previous_frame"].append(int(event.previous_frame))
        features["onset_time_s"].append(event.onset_time_s)
        features["area_px"].append(int(event.area_px))
        features["confidence"].append(float(event.confidence))
        features["confidence_kind"].append(event.confidence_kind)
    array = np.asarray(coordinates, dtype=np.float64) if coordinates else np.zeros((0, 3), dtype=np.float64)
    return array, features


def percentile_contrast_limits(array: np.ndarray, low: float = 1.0, high: float = 99.8) -> Tuple[float, float]:
    """Percentile contrast limits, ported from ``branch.bud.visualization``."""
    values = np.asarray(array, dtype=np.float32)
    if values.size == 0:
        return (0.0, 1.0)
    lower, upper = np.percentile(values, (low, high))
    if upper <= lower:
        lower, upper = float(values.min()), float(values.max())
    if upper <= lower:
        return (float(lower), float(lower) + 1.0)
    return (float(lower), float(upper))


def absolute_track_table(
    table: np.ndarray,
    frame_indices: Optional[Sequence[int]],
    frame_offset: int = 0,
) -> np.ndarray:
    """A TRACK ``[track_id, frame, row, column]`` table with absolute frames.

    TRACK numbers frames locally (0 is the first frame it was given). napari's
    tracks layer has no translate, so the frame column is rewritten to the
    source frames: through ``frame_indices`` when the result carries them, else
    by adding ``frame_offset``. A local frame outside the indices is refused.
    """
    values = np.asarray(table, dtype=np.float64).copy()
    if not values.size:
        return values.reshape(0, 4) if values.ndim != 2 else values
    local_frames = values[:, 1].astype(np.int64)
    if frame_indices is not None:
        absolute = np.asarray(frame_indices, dtype=np.int64)
        if np.any(local_frames < 0) or np.any(local_frames >= absolute.size):
            raise ValueError("TRACK table contains a local frame outside its metadata")
        values[:, 1] = absolute[local_frames]
    else:
        values[:, 1] += int(frame_offset)
    return values


def membrane_mean_age(
    age_frames: np.ndarray,
    validity_mask: np.ndarray,
    source_frame_indices: Sequence[int],
    membrane_mask: np.ndarray,
    frame_indices: Sequence[int],
) -> Optional[float]:
    """Mean AGE, in frames, over the valid pixels of the SEG membrane mask.

    AGE plane *j* is read against the membrane mask of the frame whose absolute
    index is ``source_frame_indices[j]``, the pairing the overall-dynamics
    picture colours, and the mean pools those pixels over every plane. Age is 0
    outside validity, so invalid pixels are left out rather than read as
    newborn. Class 63 means "63 frames or older" and counts as 63, so where ages
    are capped the mean is a lower bound. ``None`` when no pixel qualifies.
    """
    ages = np.asarray(age_frames)
    valid = np.asarray(validity_mask, dtype=bool)
    membrane = np.asarray(membrane_mask, dtype=bool)
    sources = [int(frame) for frame in source_frame_indices]
    if valid.shape != ages.shape or len(sources) != ages.shape[0]:
        raise ValueError("AGE values, validity and source frames must have one plane each")
    if membrane.ndim != 3 or membrane.shape[1:] != ages.shape[1:]:
        raise ValueError("The membrane mask must be [T, Y, X] over the AGE frame size")
    position = {int(frame): index for index, frame in enumerate(frame_indices)}
    total = 0.0
    count = 0
    for plane, source_frame in enumerate(sources):
        local = position.get(source_frame)
        if local is None or local >= membrane.shape[0]:
            raise ValueError(f"AGE source frame {source_frame} has no membrane mask")
        keep = valid[plane] & membrane[local]
        count += int(np.count_nonzero(keep))
        total += float(ages[plane][keep].sum(dtype=np.float64))
    return total / count if count else None


def bud_sequence_metadata(
    *,
    sequence_id: str,
    first_frame: int,
    count: int,
    source_path: PathLike,
    input_sha256: str,
    frame_interval_s: Optional[float],
    pixel_size_um: Optional[Tuple[float, float]],
    axis_assertion: "AxisAssertion",
) -> Any:
    """The ``branch.bud`` metadata of the frames a run processes.

    ``frame_indices`` start at ``first_frame``, so a partial run keeps its
    absolute frame numbers and every exported ``onset_frame`` still points at
    the frame it came from. Imported lazily: ``branch.bud`` is only needed when
    a run is built.
    """
    from branch.bud.contracts import SequenceMetadata

    first = int(first_frame)
    return SequenceMetadata(
        sequence_id=str(sequence_id),
        frame_indices=list(range(first, first + int(count))),
        source_uri=str(source_path),
        input_sha256=str(input_sha256),
        frame_interval_s=frame_interval_s,
        pixel_size_um=pixel_size_um,
        extras={
            "axis_assertion": axis_assertion.to_dict(),
            "produced_by": "branch_napari",
        },
    )


def age_sequence_metadata(
    *,
    sequence_id: str,
    first_frame: int,
    count: int,
    storage_axes: str,
    source_path: PathLike,
    input_sha256: str,
    frame_interval_s: Optional[float],
    pixel_size_um: Optional[Tuple[float, float]],
    axis_assertion: "AxisAssertion",
) -> Any:
    """The ``branch.age`` metadata of the frames a run processes.

    ``source_frame_indices`` derive from ``frame_indices[63:]``, so starting the
    indices at ``first_frame`` is what keeps every reported source and birth
    frame absolute. The operator asserted the time axis and nothing verified it;
    the library records that distinction in every result.
    """
    from branch.age.contracts import AgeSequenceMetadata

    first = int(first_frame)
    return AgeSequenceMetadata(
        sequence_id=str(sequence_id),
        frame_indices=list(range(first, first + int(count))),
        axes="TYX",
        storage_axes=storage_axes or "TYX",
        axis_assertion_verified=False,
        sampling_verified=False,
        registration_state="unknown",
        source_uri=str(source_path),
        input_sha256=str(input_sha256),
        frame_interval=frame_interval_s,
        time_unit="s" if frame_interval_s is not None else None,
        pixel_size=pixel_size_um,
        pixel_unit="um" if pixel_size_um is not None else None,
        provenance={
            "axis_assertion": axis_assertion.to_dict(),
            "produced_by": "branch_napari",
        },
    )


# --------------------------------------------------------------------------
# Provenance (plan §3.4)
# --------------------------------------------------------------------------


class Verification(str, Enum):
    VERIFIED = "verified"
    NOT_VERIFIED = "not verified"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProvenanceStatement:
    """One line of the checkpoint banner."""

    label: str
    value: str
    warning: bool = False
    verification: Verification = Verification.UNKNOWN

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label, "value": self.value,
            "warning": bool(self.warning), "verification": self.verification.value,
        }


# --------------------------------------------------------------------------
# Relation between the selected movie and the selected model's training data
# --------------------------------------------------------------------------

#: Title of the one box that answers "did this model see this movie?".
TRAINING_RELATION_TITLE = "Relation to training data"


class TrainingRelation(str, Enum):
    """The four answers, kept distinct because they carry different risk.

    ``UNKNOWN`` is deliberately not folded into ``OUTSIDE``. "No record says this
    movie was used" and "records show it was not" look the same in a summary and
    mean opposite things when reading a metric off the screen.
    """

    OUTSIDE = "outside"
    INSIDE_TRAINING = "inside_training"
    INSIDE_SELECTION = "inside_selection"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TrainingRelationReport:
    """What the box shows: one verdict, its evidence, and whether to warn."""

    relation: TrainingRelation
    headline: str
    evidence: str = ""
    warning: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relation": self.relation.value,
            "headline": self.headline,
            "evidence": self.evidence,
            "warning": bool(self.warning),
        }


#: One wording per verdict, shared by SEG, BUD, and AGE so the same situation
#: never reads differently depending on which dock is open. Only the *evidence*
#: line below varies by module.
_TRAINING_RELATION_HEADLINE = {
    TrainingRelation.OUTSIDE: (
        "Outside the training and selection data.", False,
    ),
    TrainingRelation.INSIDE_TRAINING: (
        "INSIDE the training data — metrics on this movie are not held out.", True,
    ),
    TrainingRelation.INSIDE_SELECTION: (
        "INSIDE the model-selection data — this movie helped choose this model.", True,
    ),
    TrainingRelation.UNKNOWN: (
        "Unknown — this cannot be verified from the selected model.", True,
    ),
}


def training_relation_report(
    relation: TrainingRelation,
    evidence: str = "",
) -> TrainingRelationReport:
    """Build the box contents for one verdict, with module-specific evidence."""
    headline, warning = _TRAINING_RELATION_HEADLINE[relation]
    return TrainingRelationReport(relation, headline, evidence, warning)


def _referenced_file_state(entry: Any) -> Tuple[Verification, str]:
    """Verify a ``{path, sha256}`` provenance entry against the filesystem."""
    if not isinstance(entry, Mapping):
        return Verification.UNKNOWN, "unknown"
    recorded = entry.get("sha256")
    raw_path = entry.get("path")
    if not recorded or not raw_path:
        return Verification.UNKNOWN, "unknown"
    target = Path(str(raw_path))
    if not target.is_file():
        return Verification.NOT_VERIFIED, f"not verified (recorded file absent: {target.name})"
    try:
        actual = sha256_file(target)
    except OSError:
        return Verification.NOT_VERIFIED, f"not verified (unreadable: {target.name})"
    if actual == str(recorded).lower():
        return Verification.VERIFIED, f"verified ({target.name})"
    return Verification.NOT_VERIFIED, f"MISMATCH against recorded hash ({target.name})"


def bud_provenance_statements(
    payload: Mapping[str, Any],
    sidecar: Optional[Mapping[str, Any]] = None,
) -> List[ProvenanceStatement]:
    """Describe a BUD checkpoint from its own metadata, never from its path.

    Distinguishes ``unknown`` (field absent) from ``not verified`` (field present,
    referenced file missing or unreadable) from ``verified``. A missing field is
    never rendered as a clean ``false``.

    Aggregate multi-run statistics appear only when ``sidecar`` supplies them.
    They live in an external selection report, not in any checkpoint, so
    inferring them would mean guessing a directory layout.
    """
    statements: List[ProvenanceStatement] = []
    if payload.get("artifact_id"):
        statements.append(ProvenanceStatement(
            "Format", "verified safetensors (legacy checkpoint is never loaded)"
        ))
        statements.append(ProvenanceStatement(
            "Status",
            "PROMOTED safe eval runtime -- functional gate exception accepted",
            True,
        ))
        statements.append(ProvenanceStatement(
            "Functional gate",
            "FAILED -- owner accepted near-equal aggregate biological F1 with changed identities",
            True,
        ))
        statements.append(ProvenanceStatement(
            "Frozen biological F1",
            f"candidate {float(payload.get('candidate_biological_f1')):.6f}; "
            f"reference {float(payload.get('reference_biological_f1')):.6f}",
            True,
        ))
        statements.append(ProvenanceStatement(
            "Changed detections",
            f"{payload.get('changed_biological_case_count')} of 26 cases; "
            f"{payload.get('lost_true_components')} prior true components lost; "
            f"{payload.get('new_false_positive_components')} new false positives",
            True,
        ))
        statements.append(ProvenanceStatement(
            "Normalization", "consecutive-pair shared-maximum normalization"
        ))
        distribution = (
            "verified local cache; remote publication owner-blocked"
            if payload.get("remote_publication") == "owner_blocked"
            else "registry-approved remote publication"
        )
        statements.append(ProvenanceStatement("Distribution", distribution))
        return statements
    provenance = payload.get("training_provenance")
    provenance = provenance if isinstance(provenance, Mapping) else {}

    if "provisional" not in provenance:
        statements.append(ProvenanceStatement("Status", "unknown -- no promotion status recorded", True))
    elif provenance.get("provisional"):
        statements.append(ProvenanceStatement("Status", "PROVISIONAL -- not a promoted model", True))
    else:
        statements.append(ProvenanceStatement("Status", "not marked provisional"))

    metric = provenance.get("best_metric")
    metric_name = payload.get("metrics", {})
    metric_name = metric_name.get("best_metric_name") if isinstance(metric_name, Mapping) else None
    if metric is None:
        statements.append(ProvenanceStatement("Best metric", "unknown"))
    else:
        label = str(metric_name or "event_f1")
        statements.append(ProvenanceStatement("Best metric", f"{label} = {float(metric):.4f}"))

    if "calibration" not in payload:
        statements.append(ProvenanceStatement("Calibration", "unknown", True))
    else:
        calibration = payload.get("calibration") or {}
        if not calibration:
            statements.append(ProvenanceStatement(
                "Calibration", "uncalibrated -- confidences are raw component means", True))
        else:
            temperature = calibration.get("temperature", 1.0)
            statements.append(ProvenanceStatement("Calibration", f"temperature {float(temperature):g}"))

    reference_parts: List[str] = []
    reference_levels: List[Verification] = []
    for label, key in (("manifest", "manifest"), ("splits", "splits")):
        if key not in provenance:
            reference_parts.append(f"{label}: unknown")
            reference_levels.append(Verification.UNKNOWN)
            continue
        level, description = _referenced_file_state(provenance.get(key))
        reference_parts.append(f"{label}: {description}")
        reference_levels.append(level)
    if all(level is Verification.VERIFIED for level in reference_levels):
        reference_verification = Verification.VERIFIED
    elif any(level is Verification.NOT_VERIFIED for level in reference_levels):
        reference_verification = Verification.NOT_VERIFIED
    else:
        reference_verification = Verification.UNKNOWN
    statements.append(ProvenanceStatement(
        "Training references",
        "; ".join(reference_parts),
        warning=reference_verification is not Verification.VERIFIED,
        verification=reference_verification,
    ))

    if sidecar:
        spread = sidecar.get("metric_spread")
        if spread:
            statements.append(ProvenanceStatement("Seed spread", str(spread)))
        source = sidecar.get("aggregate_source")
        if source:
            statements.append(ProvenanceStatement("Aggregate source", str(source)))
    return statements


def seg_provenance_statements(
    checkpoint_path: PathLike,
    metadata: Optional[Mapping[str, Any]] = None,
    sidecar: Optional[Mapping[str, Any]] = None,
) -> List[ProvenanceStatement]:
    """Describe verified portable SEG provenance without inferring missing facts.

    Production metadata comes from the shared promotion record. A bare file
    suffix is never treated as proof that a safetensors artifact is canonical.
    """
    statements: List[ProvenanceStatement] = []
    target = Path(checkpoint_path)
    fields = dict(metadata or {})
    if target.suffix.lower() == ".safetensors" and not fields.get("artifact_id"):
        return [ProvenanceStatement(
            "Format", "unverified safetensors metadata -- refused", True
        )]
    if fields.get("artifact_id"):
        statements.append(ProvenanceStatement(
            "Format", "verified safetensors (legacy checkpoint is never loaded)"
        ))
        decision = str(fields.get("promotion_decision") or "unknown")
        if decision == "promote_with_documented_provenance_outliers":
            outliers = fields.get("provenance_outlier_count", "unknown")
            statements.append(ProvenanceStatement(
                "Status",
                f"PROMOTED -- canonical with {outliers} documented provenance outliers",
            ))
        else:
            statements.append(ProvenanceStatement(
                "Status", f"promotion decision: {decision}", decision == "unknown"
            ))
        passed = fields.get("functional_passing_case_count")
        total = fields.get("functional_case_count")
        statements.append(ProvenanceStatement(
            "Functional gate",
            f"{passed}/{total} frozen cases passed the fixed 10% mask criterion at threshold 0.3",
            passed is None or total is None or passed != total,
        ))
        statements.append(ProvenanceStatement(
            "Historical float parity",
            "not exact -- accepted historical producer/runtime limitation",
            True,
        ))
        divisor = fields.get("normalization_divisor", 255)
        statements.append(ProvenanceStatement(
            "Normalization",
            f"divide input values by {divisor}; sample-maximum normalization is disabled",
        ))
        if fields.get("remote_publication") == "owner_blocked":
            statements.append(ProvenanceStatement(
                "Distribution", "verified local cache; remote publication owner-blocked"
            ))
        return statements
    if target.name == "model.pth":
        statements.append(ProvenanceStatement(
            "Format", "pickled module -- refused; supply states_dicts.pth", True))
        return statements
    statements.append(ProvenanceStatement("Format", "states_dicts.pth"))
    if "candidates" in target.parts:
        statements.append(ProvenanceStatement(
            "Status", "CANDIDATE -- not a promoted model", True))
    elif sidecar and sidecar.get("promotion_status"):
        statements.append(ProvenanceStatement("Status", str(sidecar["promotion_status"]),
                                              warning=sidecar["promotion_status"] != "promoted"))
    else:
        statements.append(ProvenanceStatement("Status", "unknown -- no promotion record found", True))
    if sidecar and sidecar.get("gate_result"):
        statements.append(ProvenanceStatement("Promotion gates", str(sidecar["gate_result"]),
                                              warning="fail" in str(sidecar["gate_result"]).lower()))
    # Architecture, channel counts, and the sigmoid flag are deliberately *not*
    # shown. They are wiring, not provenance: they tell an operator nothing about
    # whether this checkpoint may be trusted for this movie, and they crowded out
    # the promotion and normalization lines that do. They are still recorded in
    # ``seg_manifest_payload``'s ``checkpoint.architecture``, so nothing is lost
    # from the saved run -- only from the dock.
    for label, key in (("Completed steps", "n_steps"),):
        statements.append(
            ProvenanceStatement(label, str(fields[key])) if key in fields and fields[key] is not None
            else ProvenanceStatement(label, "unknown")
        )
    statements.append(ProvenanceStatement(
        "Normalization", "each frame scaled by its own maximum; frames are not on a common scale", True))
    return statements


#: Warnings ``branch.age.inference`` emits that carry a scientific limitation
#: rather than an operational one, mapped to operator-facing wording.
_AGE_WARNING_TEXT = {
    "provisional_checkpoint": "checkpoint is provisional",
    "internal_validation_only": "selected on internal validation only",
    "artificial_target_base_unknown": "artificial target base unresolved",
    "newborn_support_not_verified": "newborn support unverified",
    "stabilized_runtime_not_historical_reproduction":
        "stabilized runtime is not an exact historical reproduction",
    "historical_runtime_batch_composition_dependent":
        "outputs depend on the tile grid and batch composition (historical runtime)",
    "historical_runtime_not_promoted":
        "historical runtime is not the promoted runtime of this model",
    "safe_runtime_superseded_by_release_default":
        "superseded safe runtime selected explicitly",
    "incomplete_historical_reference_set":
        "historical reference coverage is incomplete (31/33 cases)",
    "scalar_legacy_one_based_display_conversion_is_diagnostic":
        "age conversion assumes one-based storage (diagnostic)",
    "axis_assertion_not_independently_verified": "time axis asserted, not verified",
    "sampling_contiguity_asserted_not_verified": "frame contiguity asserted, not verified",
}


def age_provenance_statements(
    checkpoint_metadata: Mapping[str, Any],
    warnings: Sequence[str] = (),
) -> List[ProvenanceStatement]:
    """Describe an AGE checkpoint from its own recorded metadata.

    The canonical portable artifact is promoted either with the historical runtime
    ``historical_train_bn_b1_v1`` (release record V2 of 2026-10-28: it reproduces
    the stored historical outputs at class R, not bitwise) or, under the July
    record, as a safe stabilized runtime that is not an exact historical numerical
    reproduction; the recorded ``runtime_contract_kind`` decides which. Operator-
    selected legacy checkpoints remain provisional. Absent fields render as
    ``unknown`` rather than as a clean default.
    """
    fields = dict(checkpoint_metadata)
    statements: List[ProvenanceStatement] = []

    if "provisional" not in fields or "promoted" not in fields:
        statements.append(ProvenanceStatement("Status", "unknown -- no promotion status recorded", True))
    elif fields.get("promoted") and fields.get("runtime_contract_kind") == (
        "historical_runtime_reproduces_stored_outputs_class_r_not_bitwise"
    ):
        statements.append(ProvenanceStatement(
            "Status",
            "PROMOTED historical runtime historical_train_bn_b1_v1 -- reproduces the stored "
            "historical outputs (class R), not bitwise",
            True,
        ))
    elif fields.get("promoted") and fields.get("runtime_contract_kind") == (
        "new_stabilized_runtime_not_historical_reproduction"
    ):
        statements.append(ProvenanceStatement(
            "Status",
            "PROMOTED stabilized runtime -- not exact historical numerical reproduction",
            True,
        ))
    elif fields.get("provisional"):
        statements.append(ProvenanceStatement(
            "Status", "PROVISIONAL -- not promoted; experimental use only", True))
    elif fields.get("promoted"):
        statements.append(ProvenanceStatement("Status", "promoted"))
    else:
        statements.append(ProvenanceStatement("Status", "not provisional, not promoted", True))

    # Selection scope, architecture, target base, and source independence are
    # deliberately not shown. Each is either implied by the PROVISIONAL status
    # line above (an unpromoted checkpoint is internally selected, with an
    # unresolved target base and unverified source independence) or is wiring
    # rather than provenance (the architecture). Together they were four of eight
    # rows saying nothing an operator acts on, which buried the two that matter:
    # the status and the support rule. All four remain in the checkpoint payload
    # and in every saved run manifest; only the dock drops them.

    metrics = fields.get("metrics")
    metric = metrics.get("age_category_mae") if isinstance(metrics, Mapping) else None
    if metric is None:
        statements.append(ProvenanceStatement("Best metric", "unknown"))
    else:
        statements.append(ProvenanceStatement(
            "Best metric", f"age_category_mae = {float(metric):.4f} frames (internal validation)"))

    rule = fields.get("support_rule")
    if rule is None:
        statements.append(ProvenanceStatement("Support rule", "unknown", True))
    elif str(rule) == "none":
        statements.append(ProvenanceStatement(
            "Support rule", "none -- no support head; confidence equals validity", True))
    else:
        statements.append(ProvenanceStatement("Support rule", str(rule),
                                              warning="provisional" in str(rule)))

    calibration = fields.get("calibration")
    if not isinstance(calibration, Mapping):
        statements.append(ProvenanceStatement("Calibration", "unknown", True))
    else:
        scope_value = calibration.get("scope")
        if scope_value:
            statements.append(ProvenanceStatement(
                "Calibration", str(scope_value),
                warning="not_applicable" in str(scope_value)))
        else:
            statements.append(ProvenanceStatement(
                "Calibration",
                "support {:g} / age {:g} temperature, threshold {:g}".format(
                    float(calibration.get("support_temperature", 1.0)),
                    float(calibration.get("age_temperature", 1.0)),
                    float(calibration.get("support_threshold", 0.5)),
                ),
            ))

    limitations = [_AGE_WARNING_TEXT[name] for name in warnings if name in _AGE_WARNING_TEXT]
    if limitations:
        statements.append(ProvenanceStatement(
            "Recorded limitations", "; ".join(sorted(limitations)), True))
    return statements


def read_model_card(checkpoint_path: PathLike) -> Optional[Dict[str, Any]]:
    """Read a non-executable ``model_card.json`` beside a checkpoint, if present.

    This is how the banner learns anything that is not inside the checkpoint --
    without deserializing a pickle to find out.
    """
    target = Path(checkpoint_path)
    for candidate in (target.with_suffix(".model_card.json"), target.parent / "model_card.json"):
        if candidate.is_file():
            try:
                with candidate.open("r", encoding="utf-8") as stream:
                    payload = json.load(stream)
            except (OSError, ValueError):
                return None
            if isinstance(payload, Mapping):
                result = dict(payload)
                result.setdefault("_source", str(candidate))
                return result
    return None


# --------------------------------------------------------------------------
# Checkpoint trust (plan §3.5)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TrustDecision:
    """Whether a checkpoint may be deserialized without asking first.

    Both loaders execute arbitrary Python: ``branch.bud.checkpoints`` calls
    ``torch.load(..., weights_only=False)`` explicitly, and the SEG loader
    accepts a fully pickled module. Reading a file merely to populate a banner
    is therefore a code-execution boundary, and hashing afterwards does not
    mitigate it.
    """

    trusted: bool
    source: str
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"trusted": bool(self.trusted), "trust_source": self.source, "message": self.message}


def classify_checkpoint_trust(path: PathLike, trusted_roots: Sequence[PathLike]) -> TrustDecision:
    """Trust catalog and model-root checkpoints; require confirmation elsewhere."""
    target = Path(path).expanduser().resolve()
    for root in trusted_roots:
        try:
            resolved = Path(root).expanduser().resolve()
        except OSError:
            continue
        try:
            target.relative_to(resolved)
        except ValueError:
            continue
        return TrustDecision(True, "configured_model_root",
                             f"Inside the configured model root {resolved}")
    return TrustDecision(
        False, "requires_operator_confirmation",
        f"{target} is outside the configured model roots. Loading it executes code contained "
        "in the file. Confirm only if you trust its origin.",
    )


# --------------------------------------------------------------------------
# SEG run manifest (plan §3.10)
# --------------------------------------------------------------------------


def seg_manifest_payload(
    *,
    input_path: PathLike,
    input_sha256: str,
    checkpoint_path: PathLike,
    checkpoint_sha256: str,
    checkpoint_metadata: Mapping[str, Any],
    device: str,
    patch_size: Sequence[int],
    margin: Sequence[int],
    coefficient: Sequence[float],
    batch_size: int,
    threshold: Optional[float],
    skeletonize: bool,
    input_shape: Sequence[int],
    axis_assertion: Optional[AxisAssertion],
    memory: Optional[MemoryEstimate],
    trust: Optional[TrustDecision],
    outputs: Mapping[str, PathLike],
    warnings: Sequence[str] = (),
    frame_range: Optional[FrameRange] = None,
    soma_checkpoint_path: Optional[PathLike] = None,
    soma_checkpoint_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the plugin-authored SEG manifest.

    Clearly marked plugin-authored: ``branch.seg infer`` writes no JSON at all,
    and this is not a SEG CLI product. Portable runs record the verified shared
    registry and promotion identity. The compatibility branch records older
    architecture fields only when they were actually read, using ``unknown``
    rather than inventing absent metadata.
    """
    import torch

    fields = dict(checkpoint_metadata)
    portable = bool(fields.get("artifact_id"))
    if portable:
        required = (
            "artifact_version",
            "artifact_sha256",
            "manifest_sha256",
            "production_alias",
            "release_record_sha256",
            "promotion_decision",
            "historical_float_parity",
            "preprocessing_profile",
            "normalization_divisor",
            "sample_max_normalization",
        )
        missing = [key for key in required if key not in fields]
        if missing:
            raise ValueError(
                "Portable SEG run metadata is incomplete: " + ", ".join(missing)
            )
        if str(fields["artifact_sha256"]).lower() != str(checkpoint_sha256).lower():
            raise ValueError("Portable SEG artifact digest disagrees with the saved model path")
        if fields["normalization_divisor"] != 255:
            raise ValueError("Canonical portable SEG normalization divisor must remain 255")
        if fields["sample_max_normalization"] is not False:
            raise ValueError("Canonical portable SEG must not use sample-maximum normalization")
    if (soma_checkpoint_path is None) != (soma_checkpoint_metadata is None):
        raise ValueError("Soma checkpoint path and metadata must be supplied together")
    soma_fields = dict(soma_checkpoint_metadata or {})
    if soma_checkpoint_path is not None:
        required_soma = (
            "artifact_id",
            "artifact_version",
            "artifact_sha256",
            "manifest_sha256",
            "production_alias",
            "release_record_sha256",
            "promotion_decision",
            "role",
            "preprocessing_profile",
            "sample_max_normalization",
            "rescale_factor",
            "threshold",
            "postprocessing_rule",
            "postprocessing_comparison",
            "postprocessing_connectivity",
            "empty_later_frame",
            "empty_first_frame",
            "raw_probability_preserved",
        )
        missing = [key for key in required_soma if key not in soma_fields]
        if missing:
            raise ValueError(
                "Portable soma run metadata is incomplete: " + ", ".join(missing)
            )
        soma_digest = sha256_file(soma_checkpoint_path)
        if str(soma_fields["artifact_sha256"]).lower() != soma_digest:
            raise ValueError("Portable soma artifact digest disagrees with the saved model path")
        fixed_soma = {
            "role": "soma_segmentation",
            "preprocessing_profile": "legacy_per_frame_sample_max_v1",
            "sample_max_normalization": True,
            "rescale_factor": 0.33,
            "threshold": 0.25,
            "postprocessing_rule": "remove_small_objects_min_size_largest_area_minus_1",
            "postprocessing_comparison": "greater_than_or_equal",
            "postprocessing_connectivity": 2,
            "empty_later_frame": "reuse_previous_postprocessed_soma_mask",
            "empty_first_frame": "error_historical_behavior_undefined",
            "raw_probability_preserved": True,
        }
        for key, expected in fixed_soma.items():
            if soma_fields[key] != expected:
                raise ValueError(
                    f"Portable soma metadata {key} must remain {expected!r}"
                )
    architecture = {
        key: fields.get(key, None)
        for key in ("model_choice", "n_inputs", "n_outputs", "sigmoid", "window_size", "n_steps")
    }
    payload: Dict[str, Any] = {
        "schema_version": (
            SEG_DUAL_MODEL_MANIFEST_SCHEMA
            if soma_checkpoint_path is not None
            else SEG_MANIFEST_SCHEMA
        ),
        "authored_by": "branch_napari",
        "note": (
            "Written by the Napari plugin, not by `python -m branch.seg infer`, which writes no "
            "JSON. The model identity below is copied from the verified loader metadata."
        ),
        "input": {
            "path": str(input_path),
            "sha256": input_sha256,
            "shape": [int(value) for value in input_shape],
        },
        # SEG writes a bare TIFF with no per-plane metadata, so this is the only
        # place a partial run's frame identity can be recorded. Output plane *i*
        # is source frame ``first_frame + i`` of the input above.
        "frame_range": None if frame_range is None else frame_range.to_dict(),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_sha256,
            "architecture": architecture,
        },
        "portable_artifact": ({
            "artifact_id": fields.get("artifact_id"),
            "artifact_version": fields.get("artifact_version"),
            "sha256": fields.get("artifact_sha256"),
            "manifest_sha256": fields.get("manifest_sha256"),
            "production_alias": fields.get("production_alias"),
            "release_record_sha256": fields.get("release_record_sha256"),
            "promotion_decision": fields.get("promotion_decision"),
            "historical_float_parity": fields.get("historical_float_parity"),
        } if portable else None),
        "parameters": {
            "patch_size": [int(value) for value in patch_size],
            "margin": [int(value) for value in margin],
            "coefficient": [float(value) for value in coefficient],
            "batch_size": int(batch_size),
            "probability_threshold": None if threshold is None else float(threshold),
            "skeletonize": bool(skeletonize),
            "device": device,
        },
        "preprocessing": ({
            "profile": fields.get("preprocessing_profile"),
            "normalization": "divide_by_255",
            "divisor": fields.get("normalization_divisor"),
            "sample_maximum": fields.get("sample_max_normalization"),
            "note": (
                "Canonical portable SEG preprocessing divides input values by 255 and does not "
                "normalize by the sample maximum."
            ),
        } if portable else {
            "normalization": "per_frame_maximum",
            "note": (
                "Each frame is divided by its own maximum, so probabilities are not strictly "
                "comparable across frames of one movie. This matches the legacy SEG CLI."
            ),
        }),
        "axis_assertion": None if axis_assertion is None else axis_assertion.to_dict(),
        "memory_preflight": None if memory is None else memory.to_dict(),
        "trust": None if trust is None else trust.to_dict(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "outputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in sorted(outputs.items())
        },
        "warnings": sorted(set(warnings)),
    }
    if soma_checkpoint_path is not None:
        payload["soma_model"] = {
            "checkpoint": {
                "path": str(soma_checkpoint_path),
                "sha256": soma_fields["artifact_sha256"],
            },
            "portable_artifact": {
                "artifact_id": soma_fields["artifact_id"],
                "artifact_version": soma_fields["artifact_version"],
                "sha256": soma_fields["artifact_sha256"],
                "manifest_sha256": soma_fields["manifest_sha256"],
                "production_alias": soma_fields["production_alias"],
                "release_record_sha256": soma_fields["release_record_sha256"],
                "promotion_decision": soma_fields["promotion_decision"],
            },
            "preprocessing": {
                "profile": soma_fields["preprocessing_profile"],
                "normalization": "per_frame_sample_maximum",
                "sample_maximum": soma_fields["sample_max_normalization"],
                "rescale_factor": soma_fields["rescale_factor"],
            },
            "postprocessing": {
                "threshold": soma_fields["threshold"],
                "comparison": soma_fields["postprocessing_comparison"],
                "connectivity": soma_fields["postprocessing_connectivity"],
                "selection_rule": soma_fields["postprocessing_rule"],
                "empty_later_frame": soma_fields["empty_later_frame"],
                "empty_first_frame": soma_fields["empty_first_frame"],
                "raw_probability_preserved": soma_fields["raw_probability_preserved"],
            },
        }
    return payload


# --------------------------------------------------------------------------
# Output locations
# --------------------------------------------------------------------------


NAPARI_OUTPUT_WORKFLOW = "napari"

#: Stems that identify a dataset convention rather than an acquisition. Every
#: clip in a packaged corpus shares one of these, so using the stem would give
#: every movie the same layer name and the same output directory. The AGE corpus
#: names all ten of its acquisitions ``movie_dt60s_ij_sift.tif``, which is why
#: that stem is listed alongside the plainly generic ones.
_GENERIC_MOVIE_STEMS = frozenset({
    "image", "images", "movie", "stack", "frames", "movie_dt60s_ij_sift",
})


def _output_component(value: str, fallback: str) -> str:
    """Return one filesystem-safe output component without changing its meaning."""
    rendered = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("._")
    return rendered or fallback


def movie_name_for_path(path: PathLike) -> str:
    """Derive one human-readable identity for a movie layer and its outputs.

    Packaged inputs are commonly named only ``movie.tif``. In that case the
    acquisition directory carries the useful identity, so using the bare stem
    would make every layer and output folder indistinguishable. Non-generic
    filenames retain their own stem.
    """
    target = Path(path)
    stem = target.stem.strip()
    parent = target.parent.name.strip()
    if not stem or stem.casefold() in _GENERIC_MOVIE_STEMS:
        return parent or stem or "movie"
    return stem


# The results folder chosen in a dock, for this napari session and for every
# BRANCH dock. ``None`` means the default: the VALIDATION_OUTPUT_ROOT variable,
# else ``<checkout>/data/outputs`` or ``~/BRANCH/outputs``.
_RESULTS_FOLDER: Optional[Path] = None


def check_writable_folder(folder: PathLike) -> Path:
    """Create ``folder`` if needed and prove that a file can be written in it.

    Raises ``OSError`` in plain words otherwise, so that an unusable results
    folder is refused when it is chosen or before a run starts, not after it.
    """
    path = Path(folder).expanduser().resolve()
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".branch-write-test-{os.getpid()}"
        with open(probe, "wb") as stream:
            stream.write(b"")
        probe.unlink()
    except OSError as exc:
        raise OSError(f"The results folder cannot be written to: {path} ({exc.strerror or exc})") from exc
    return path


def results_folder() -> Optional[Path]:
    """The results folder chosen in a dock for this session, or ``None`` for the default."""
    return _RESULTS_FOLDER


def set_results_folder(folder: Optional[PathLike]) -> Optional[Path]:
    """Choose the folder under which every dock saves, after checking it is writable; ``None`` restores the default."""
    global _RESULTS_FOLDER
    _RESULTS_FOLDER = None if folder is None else check_writable_folder(folder)
    return _RESULTS_FOLDER


def default_output_root(module: str, movie_name: str) -> Path:
    """Return the dedicated directory under which this movie's runs are stored.

    The shared resolver creates this parent directory. Individual run directories
    remain absent until :class:`branch_napari._worker.StagedOutput` publishes a
    complete result. The final persistent parent is the sanitized Napari movie
    layer name, so the input shown in the layer list and the output location
    cannot silently diverge.
    """
    from branch.shared.paths import resolve_output

    normalized_module = str(module).lower()
    if normalized_module not in ("seg", "bud", "age", "tot"):
        raise ValueError(f"module must be 'seg', 'bud', 'age', or 'tot', got {module!r}")
    safe_movie = _output_component(movie_name, "movie")
    root = resolve_output(
        NAPARI_OUTPUT_WORKFLOW,
        normalized_module,
        safe_movie,
        _RESULTS_FOLDER,
    )
    return check_writable_folder(root)


def default_output_dir(
    module: str,
    movie_name: str,
    run_label: Optional[str] = None,
) -> Path:
    """Return a unique, not-yet-created directory for one successful plugin run.

    Outputs use the fixed hierarchy
    ``data/outputs/napari/<module>/<movie-layer-name>/<movie-layer-name>__<UTC-run>/``
    (or the ``VALIDATION_OUTPUT_ROOT`` equivalent). Repeating the movie identity
    in the published run directory prevents a copied run from becoming an
    anonymous timestamp. A unique child is essential: ``StagedOutput`` refuses
    to publish into a directory that already exists.
    """
    base = default_output_root(module, movie_name)
    label_value = run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    safe_run = _output_component(label_value, "run")
    safe_movie = _output_component(movie_name, "movie")
    run_name = f"{safe_movie}__{safe_run}"
    candidate = base / run_name
    suffix = 2
    while candidate.exists():
        candidate = base / f"{run_name}-{suffix:02d}"
        suffix += 1
    return candidate


@dataclass(frozen=True)
class ProgressRecord:
    """One progress tick yielded by a worker."""

    completed: int
    total: int
    message: str = ""

    @property
    def fraction(self) -> float:
        return 0.0 if self.total <= 0 else min(max(self.completed / self.total, 0.0), 1.0)
