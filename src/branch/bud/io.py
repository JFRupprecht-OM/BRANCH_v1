"""Strict TIFF/JSON boundaries and atomic result export for Branch.Bud."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import tifffile

from .contracts import BudEvent, BudResult, EVENTS_SCHEMA, SequenceMetadata

PathLike = Union[str, Path]


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_tiff(path: PathLike) -> Tuple[np.ndarray, str]:
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise ValueError(f"TIFF input was not found: {target}")
    if target.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError(f"Branch.Bud v1 accepts TIFF input, got {target.suffix!r}")
    with tifffile.TiffFile(str(target)) as tif:
        if not tif.series:
            raise ValueError(f"TIFF contains no image series: {target}")
        series = tif.series[0]
        array = np.asarray(series.asarray())
        axes = str(series.axes).upper()
    return array, axes


def load_tiff_sequence(path: PathLike, axes: Optional[str] = None) -> Tuple[np.ndarray, str]:
    array, detected = _read_tiff(path)
    declared = detected if axes is None else axes.upper()
    if declared == "YX" and array.ndim == 2:
        raise ValueError("A single-plane TIFF is not a temporal sequence; provide a two-frame stack or pair mode")
    if declared != "TYX" or array.ndim != 3:
        if axes is None and "Q" in detected:
            raise ValueError(
                f"TIFF axes {detected!r} are ambiguous; pass --axes TYX only after verifying the time axis"
            )
        raise ValueError(f"Branch.Bud sequence input must be declared TYX and three-dimensional, got {declared!r} {array.shape}")
    if array.shape[0] < 2:
        raise ValueError("Branch.Bud requires at least two frames")
    return array, declared


def load_tiff_pair(previous: PathLike, current: PathLike) -> np.ndarray:
    first, first_axes = _read_tiff(previous)
    second, second_axes = _read_tiff(current)
    if first.ndim != 2 or second.ndim != 2 or first_axes != "YX" or second_axes != "YX":
        raise ValueError("Pair mode requires two single-plane YX TIFFs")
    if first.shape != second.shape:
        raise ValueError(f"Pair TIFF shapes do not match: {first.shape} versus {second.shape}")
    return np.stack((first, second), axis=0)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_tiff(path: Path, array: np.ndarray, axes: str = "TYX") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        tifffile.imwrite(str(temporary), np.asarray(array), metadata={"axes": axes})
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def write_result(output_directory: PathLike, result: BudResult, overwrite: bool = False) -> Path:
    directory = Path(output_directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {
        "probability": directory / "probability.tif",
        "event_labels": directory / "event_labels.tif",
        "events": directory / "events.json",
        "run_manifest": directory / "run_manifest.json",
    }
    present = [path for path in outputs.values() if path.exists()]
    if present and not overwrite:
        raise ValueError("Branch.Bud output exists and will not be overwritten: " + ", ".join(str(path) for path in present))
    _atomic_tiff(outputs["probability"], result.probability.astype(np.float32), "TYX")
    _atomic_tiff(outputs["event_labels"], result.event_labels.astype(np.uint32), "TYX")
    _atomic_json(outputs["events"], result.events_payload())
    manifest = dict(result.run_manifest)
    manifest["outputs"] = {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in outputs.items()
        if name != "run_manifest"
    }
    _atomic_json(outputs["run_manifest"], manifest)
    return directory


def load_events(path: PathLike) -> Tuple[SequenceMetadata, Sequence[BudEvent], Dict[str, Any]]:
    target = Path(path).expanduser().resolve()
    try:
        with target.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as exc:
        raise ValueError(f"Event file was not found: {target}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid event JSON {target}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != EVENTS_SCHEMA:
        raise ValueError(f"Event file must use schema {EVENTS_SCHEMA}")
    metadata = SequenceMetadata.from_dict(payload.get("sequence", {}))
    events = [BudEvent.from_dict(item) for item in payload.get("events", [])]
    return metadata, events, payload


def load_probability(path: PathLike, axes: Optional[str] = None) -> np.ndarray:
    array, detected = _read_tiff(path)
    declared = detected if axes is None else axes.upper()
    if array.ndim == 2:
        array = array[None, ...]
        declared = "TYX" if axes is not None else declared
    if array.ndim != 3 or declared != "TYX":
        if axes is None and "Q" in detected:
            raise ValueError(f"Probability TIFF axes {detected!r} are ambiguous; pass --axes TYX")
        raise ValueError(f"Probability TIFF must be TYX, got {declared!r} {array.shape}")
    value = np.asarray(array, dtype=np.float32)
    if not np.all(np.isfinite(value)) or np.any(value < 0) or np.any(value > 1):
        raise ValueError("Probability TIFF must contain finite values in [0, 1]")
    return value
