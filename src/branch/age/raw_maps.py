"""Raw scalar maps of the delivered AGE model, in the layout of the original scripts.

``estimate_age_movie`` returns ages in frames: the raw output of the scalar
model is scaled, shifted by one, clipped at 0, and set to 0 with a false
validity where it is not positive. That is the right quantity to display, and
the wrong one for a consumer that ranks pixels: every non-positive raw value
becomes the same 0.

Branch.Cut is such a consumer. It reads the two maps the original scripts
wrote, ``age_64_forward.tif`` and ``age_64_backward.tif``, which hold the raw
scalar itself, in units of the 64-frame window, negative values included. This
module writes those two files from a movie:

* **forward**: plane ``i`` is the raw scalar of frames ``i .. i + 63`` and
  belongs to frame ``i + 63``;
* **backward** (persistence): plane ``i`` is the raw scalar of the same 64
  frames taken in reverse time order, and belongs to frame ``i``. This equals
  running the forward inference on the time-reversed movie and flipping the
  result back.

Each map has 63 planes fewer than the movie. No value is clipped or masked.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import tifffile

from .checkpoints import AgePredictor, sha256_file
from .config import HISTORICAL_RUNTIME_PROFILE
from .contracts import TEMPORAL_HISTORY

PathLike = Union[str, Path]

FORWARD_NAME = "age_64_forward.tif"
BACKWARD_NAME = "age_64_backward.tif"
MANIFEST_NAME = "raw_scalar_maps.json"
RAW_MAPS_SCHEMA = "branch.age.raw_scalar_maps/v1"

_BIGTIFF_BYTES = 4 * 1024 ** 3 - 128 * 1024 ** 2


def _partial(target: Path) -> Path:
    return target.with_name(target.stem + ".partial" + target.suffix)


def write_raw_scalar_maps(
    frames: np.ndarray,
    output_directory: PathLike,
    *,
    predictor: AgePredictor,
    runtime: Optional[str] = None,
    include_backward: bool = True,
    overwrite: bool = False,
    progress: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    source_uri: Optional[str] = None,
    input_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Write ``age_64_forward.tif`` and ``age_64_backward.tif`` for a ``[T, Y, X]`` movie.

    ``predictor`` must be the delivered scalar artifact (``load_age_artifact``);
    ``runtime`` selects its runtime profile as in ``predict_historical_age_scalar``
    (``None``: the runtime the release record promotes). Planes are written one
    by one, so memory stays at one window. Files are written under a
    ``.partial`` name and renamed when complete; an existing output is refused
    unless ``overwrite`` is set. Returns the manifest, also written as
    ``raw_scalar_maps.json``.

    One loaded model must never run two inferences at once: see the package
    README, Limits.
    """
    from .inference import resolve_age_runtime, runtime_is_promoted
    from .portable import predict_historical_age_scalar

    values = np.asarray(frames)
    if values.ndim != 3:
        raise ValueError(f"Raw AGE maps need a [T,Y,X] movie, got shape {values.shape}")
    if values.shape[0] < TEMPORAL_HISTORY:
        raise ValueError(f"Raw AGE maps need at least {TEMPORAL_HISTORY} frames, got {values.shape[0]}")
    if values.dtype.kind not in "uif":
        raise ValueError("Raw AGE maps need a real numeric movie")
    runtime = resolve_age_runtime(predictor, runtime)

    root = Path(output_directory).expanduser().resolve()
    names = [FORWARD_NAME] + ([BACKWARD_NAME] if include_backward else [])
    targets = {name: root / name for name in names}
    manifest_path = root / MANIFEST_NAME
    existing = [str(path) for path in (*targets.values(), manifest_path) if path.exists()]
    if existing and not overwrite:
        raise ValueError(
            "Raw AGE maps exist and will not be overwritten: " + ", ".join(existing)
        )
    root.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        # A stale manifest must not vouch for files that are being replaced.
        manifest_path.unlink()

    count = values.shape[0] - TEMPORAL_HISTORY + 1
    shape = (count, int(values.shape[1]), int(values.shape[2]))
    bigtiff = int(np.prod(shape, dtype=np.int64)) * 4 >= _BIGTIFF_BYTES
    maps = {}
    for name, target in targets.items():
        partial = _partial(target)
        if partial.exists():
            partial.unlink()
        # photometric is stated: without it a map of 3 or 4 planes would be stored as RGB.
        maps[name] = tifffile.memmap(str(partial), shape=shape, dtype=np.float32, bigtiff=bigtiff,
                                     photometric="minisblack")
    try:
        for index in range(count):
            if should_cancel is not None and should_cancel():
                raise RuntimeError(f"Raw AGE maps cancelled before window {index} of {count}")
            window = values[index : index + TEMPORAL_HISTORY]
            maps[FORWARD_NAME][index] = predict_historical_age_scalar(
                window, predictor=predictor, runtime=runtime
            )
            if include_backward:
                maps[BACKWARD_NAME][index] = predict_historical_age_scalar(
                    np.ascontiguousarray(window[::-1]), predictor=predictor, runtime=runtime
                )
            if progress is not None:
                progress(index + 1, count)
        for name in names:
            maps[name].flush()
    finally:
        # Release the memory maps before any rename: Windows refuses to move a mapped
        # file. No other name may still be bound to one of them here.
        maps.clear()
    for target in targets.values():
        os.replace(str(_partial(target)), str(target))

    warnings = []
    if runtime == HISTORICAL_RUNTIME_PROFILE:
        warnings.append("historical_runtime_batch_composition_dependent")
        if include_backward:
            warnings.append("historical_runtime_reverse_not_covered_by_validation")
    manifest: Dict[str, Any] = {
        "schema_version": RAW_MAPS_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quantity": "raw scalar of the model, in units of the 64-frame window; not clipped, not masked",
        "alignment": {
            FORWARD_NAME: "plane i belongs to frame i + 63",
            BACKWARD_NAME: "plane i belongs to frame i (the same 64 frames in reverse time order)",
        },
        "window": TEMPORAL_HISTORY,
        "frame_count": int(values.shape[0]),
        "plane_count": count,
        "frame_shape": [shape[1], shape[2]],
        "input": {"source_uri": source_uri, "sha256": input_sha256, "dtype": str(values.dtype)},
        "checkpoint": {
            "artifact_id": predictor.checkpoint_metadata.get("artifact_id"),
            "production_alias": predictor.checkpoint_metadata.get("production_alias"),
            "sha256": predictor.checkpoint_sha256,
        },
        "runtime_profile": runtime,
        "runtime_promoted": runtime_is_promoted(predictor, runtime),
        "device": str(predictor.device),
        "warnings": warnings,
        "outputs": {
            name: {"sha256": sha256_file(target), "shape": list(shape), "dtype": "float32"}
            for name, target in targets.items()
        },
    }
    partial_manifest = manifest_path.with_name(manifest_path.name + ".partial")
    partial_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(str(partial_manifest), str(manifest_path))
    return manifest
