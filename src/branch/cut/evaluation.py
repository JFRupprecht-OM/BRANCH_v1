"""File-oriented checks of Branch.Cut. They load no model.

:func:`compare_structures` compares two structure stacks frame by frame, for
instance a result of this package and a ``neuron_structure.tif`` written by the
delivered code.

:func:`evaluate_open_cycles` scores folders of predictions against a folder of
ground-truth frames with the loop-opening WMAE of :mod:`branch.cut.metrics`.
The metric module, which needs skan, is imported only when it is called.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from branch.shared.tiff import read_tiff

from .contracts import (
    COMPARE_SCHEMA,
    OUTPUT_CUT,
    OUTPUT_LABELS,
    OUTPUT_SOMA_NODE,
    CutError,
)

PathLike = Union[str, Path]


def _check_structure(array: np.ndarray, name: str) -> None:
    if getattr(array, "ndim", None) != 3:
        raise CutError(
            f"{name} must have shape [T, Y, X], got {getattr(array, 'shape', None)}")
    extra = sorted(set(np.unique(array).tolist()) - set(OUTPUT_LABELS))
    if extra:
        raise CutError(f"{name} holds labels outside {OUTPUT_LABELS}: {extra}")


def compare_structures(result: np.ndarray, reference: np.ndarray,
                       max_listed: int = 50) -> Dict[str, Any]:
    """Compare two structure stacks (1 skeleton, 2 cut, 3 soma node).

    Returns a report with, for every differing frame, the number of differing
    pixels and the cut pixels found in only one of the two stacks. At most
    ``max_listed`` cut coordinates are listed per frame and side; the counts
    are always complete.
    """
    _check_structure(result, "the result")
    _check_structure(reference, "the reference")
    if result.shape != reference.shape:
        raise CutError(
            f"the two stacks differ in shape: {result.shape} and {reference.shape}")

    frames: List[Dict[str, Any]] = []
    differing_pixels_total = 0
    for t in range(result.shape[0]):
        a, b = result[t], reference[t]
        differing = int(np.count_nonzero(a != b))
        if not differing:
            continue
        differing_pixels_total += differing
        cut_a, cut_b = a == OUTPUT_CUT, b == OUTPUT_CUT
        only_result = np.argwhere(cut_a & ~cut_b)
        only_reference = np.argwhere(cut_b & ~cut_a)
        frames.append({
            "frame": t,
            "differing_pixels": differing,
            "cuts_in_both": int(np.count_nonzero(cut_a & cut_b)),
            "cuts_only_in_result": int(only_result.shape[0]),
            "cuts_only_in_reference": int(only_reference.shape[0]),
            "cuts_only_in_result_listed": only_result[:max_listed].tolist(),
            "cuts_only_in_reference_listed": only_reference[:max_listed].tolist(),
            "soma_node_pixels_differ": bool(np.any((a == OUTPUT_SOMA_NODE)
                                                   != (b == OUTPUT_SOMA_NODE))),
        })

    return {
        "schema_version": COMPARE_SCHEMA,
        "shape": [int(item) for item in result.shape],
        "dtypes": {"result": str(result.dtype), "reference": str(reference.dtype)},
        "identical": not frames,
        "frames": int(result.shape[0]),
        "differing_frames": len(frames),
        "differing_pixels": differing_pixels_total,
        "cuts": {"result": int(np.count_nonzero(result == OUTPUT_CUT)),
                 "reference": int(np.count_nonzero(reference == OUTPUT_CUT))},
        "differences": frames,
    }


def frame_names(ground_truth_dir: PathLike) -> List[str]:
    """The ground-truth file names, sorted; names starting with ``_`` are left out.

    The delivered script takes ``os.listdir`` order, which the file system
    decides. The order fixes which probes each frame receives, so it is made
    explicit here. On the packaged dataset the two orders are the same.
    """
    root = Path(ground_truth_dir)
    if not root.is_dir():
        raise CutError(f"the ground-truth folder was not found: {root}")
    names = sorted(name for name in os.listdir(root)
                   if not name[0] == '_' and (root / name).is_file())
    if not names:
        raise CutError(f"the ground-truth folder holds no frame: {root}")
    return names


def read_probe_points(path: PathLike) -> Dict[str, np.ndarray]:
    """Probe points saved as JSON: file name to a list of ``[row, column]``."""
    import json

    target = Path(path)
    if not target.is_file():
        raise CutError(f"the probe-point file was not found: {target}")
    with target.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict):
        raise CutError(f"{target} must map a file name to its probe points")
    return {name: np.asarray(points) for name, points in raw.items()}


def jsonable(value: Any) -> Any:
    """Arrays as lists and non-finite numbers as ``None``, for strict JSON."""
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def evaluate_open_cycles(ground_truth_dir: PathLike,
                         predictions: Mapping[str, Tuple[PathLike, str]],
                         options=None,
                         probe_points: Optional[Mapping[str, np.ndarray]] = None
                         ) -> Dict[str, Any]:
    """Score prediction folders against a ground-truth folder. Loads no model.

    ``ground_truth_dir`` holds one label image per frame: 1 skeleton, 2 root
    region, 3 contact point. ``predictions`` maps a method label to
    ``(folder, kind)``; each folder holds a file of the same name for every
    ground-truth frame. ``kind`` is ``structure`` for Branch.Cut outputs
    (1 skeleton, 2 cut, 3 root pixels) and ``skeleton`` for another method's
    labelled skeleton. The probes are drawn once and shared by all methods.

    Returns the report as a dictionary holding numpy arrays; pass it through
    :func:`jsonable` before writing it.
    """
    from .metrics import METRICS_SCHEMA, WmaeOptions, probe_ground_truth, score_method

    options = options or WmaeOptions()
    if not predictions:
        raise CutError("give at least one prediction folder to score")
    root = Path(ground_truth_dir)
    names = frame_names(root)
    masks = [read_tiff(root / name) for name in names]
    frames = probe_ground_truth(names, masks, options, probe_points)

    methods: Dict[str, Any] = {}
    for label, (folder, kind) in predictions.items():
        directory = Path(folder)
        missing = [name for name in names if not (directory / name).is_file()]
        if missing:
            raise CutError(
                f"prediction {label!r} lacks {len(missing)} of the {len(names)} frames in "
                f"{directory}, first: {missing[0]}")
        stacks = [read_tiff(directory / name) for name in names]
        result = score_method(frames, stacks, kind, options)
        result["directory"] = str(directory)
        methods[label] = result

    return {
        "schema_version": METRICS_SCHEMA,
        "metric": "loop-opening weighted mean absolute error of path lengths, in pixels",
        "options": options.to_dict(),
        "options_are_the_delivered_scheme": options.is_delivered_scheme,
        "legacy_quirks_kept": ["empty root mask on 'skeleton' predictions",
                               "pairs at the right edge of the last bin weigh 0"],
        "ground_truth": {"directory": str(root), "frames": names,
                         "probes_per_frame": int(frames[0].coordinates.shape[0]),
                         "probes_given": probe_points is not None},
        "probe_points": {frame.name: frame.coordinates for frame in frames},
        "methods": methods,
    }
