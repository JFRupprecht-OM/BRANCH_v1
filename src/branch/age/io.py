"""Strict TIFF/JSON boundaries and atomic result export for Branch.Age."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import re
from typing import Any, Dict, Mapping, Optional, Tuple, Union
import uuid

import numpy as np
import tifffile

from .contracts import AgeField, AgeResult, AgeSequenceMetadata, RESULT_SCHEMA, RUN_SCHEMA, TEMPORAL_HISTORY

PathLike = Union[str, Path]


class DiskArrayStore:
    """Allocate named disk-backed arrays for bounded CLI result assembly."""

    def __init__(self, directory: PathLike):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self._arrays: Dict[str, np.memmap] = {}

    def __call__(
        self, name: str, shape: Tuple[int, ...], dtype: np.dtype
    ) -> np.ndarray:
        if not re.fullmatch(r"[a-z][a-z0-9_.]*", name):
            raise ValueError(f"Invalid AGE disk-array name {name!r}")
        if name in self._arrays:
            raise ValueError(f"AGE disk-array name was allocated twice: {name!r}")
        path = self.directory / (name.replace(".", "_") + ".raw")
        array = np.memmap(path, mode="w+", dtype=np.dtype(dtype), shape=shape)
        self._arrays[name] = array
        return array

    @property
    def allocated_bytes(self) -> int:
        return int(sum(array.nbytes for array in self._arrays.values()))

    def flush(self) -> None:
        for array in self._arrays.values():
            array.flush()

    def close(self) -> None:
        for array in self._arrays.values():
            try:
                array.flush()
            finally:
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    mapping.close()
        self._arrays.clear()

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
        raise ValueError(f"Branch.Age v1 accepts TIFF input, got {target.suffix!r}")
    with tifffile.TiffFile(str(target)) as tif:
        if not tif.series:
            raise ValueError(f"TIFF contains no image series: {target}")
        series = tif.series[0]
        axes = str(series.axes).upper()
        try:
            values = tifffile.memmap(str(target), series=0, mode="r")
        except (OSError, TypeError, ValueError):
            values = np.asarray(series.asarray())
    return values, axes


def load_tiff_sequence(
    path: PathLike,
    *,
    axes: Optional[str] = None,
    axis_assertion_verified: bool = False,
    registration_state: str = "unknown",
    sequence_id: Optional[str] = None,
    frame_indices: Optional[np.ndarray] = None,
    timestamps: Optional[np.ndarray] = None,
    frame_interval: Optional[float] = None,
    time_unit: Optional[str] = None,
    sampling_verified: bool = False,
) -> Tuple[np.ndarray, AgeSequenceMetadata]:
    target = Path(path).expanduser().resolve()
    values, detected = _read_tiff(target)
    asserted = detected if axes is None else str(axes).upper()
    if values.ndim != 3 or asserted != "TYX":
        if axes is None and detected in ("QYX", "ZYX"):
            raise ValueError(
                f"TIFF declares {detected!r}; pass axes='TYX' only after verifying that the leading axis is time"
            )
        raise ValueError(
            f"Branch.Age movie input must be asserted TYX and three-dimensional, got {asserted!r} {values.shape}"
        )
    if values.shape[0] < TEMPORAL_HISTORY:
        raise ValueError(f"Branch.Age requires at least {TEMPORAL_HISTORY} frames")
    if values.dtype.kind not in "uif" or not np.all(np.isfinite(values)):
        raise ValueError("AGE movie TIFF must contain finite real numeric values")
    bare_tiff_sampling = frame_indices is None
    if bare_tiff_sampling:
        frame_indices = np.arange(values.shape[0], dtype=np.int64)
        sampling_verified = False
    metadata = AgeSequenceMetadata(
        sequence_id=sequence_id or target.stem,
        frame_indices=frame_indices,
        storage_axes=detected,
        axis_assertion_verified=bool(axis_assertion_verified),
        sampling_verified=sampling_verified,
        registration_state=registration_state,
        source_uri=str(target),
        input_sha256=sha256_file(target),
        timestamps=timestamps,
        frame_interval=frame_interval,
        time_unit=time_unit,
        provenance={
            "storage_declared_axes": detected,
            "asserted_scientific_axes": asserted,
            "axis_assertion_verified": bool(axis_assertion_verified),
            "bare_tiff_sampling": bare_tiff_sampling,
            "input_access": "memmap" if isinstance(values, np.memmap) else "materialized",
        },
    )
    return values, metadata


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _write_tiff(path: Path, array: np.ndarray, axes: str = "TYX") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(path), np.asarray(array), metadata={"axes": axes}, photometric="minisblack"
    )


def _field_files(prefix: str, field: AgeField, directory: Path) -> Dict[str, Path]:
    names = {
        "values": "age_frames.tif" if prefix == "forward" else f"{prefix}_frames.tif",
        "validity_mask": "validity_mask.tif" if prefix == "forward" else f"{prefix}_validity_mask.tif",
        "confidence_map": "confidence_map.tif" if prefix == "forward" else f"{prefix}_confidence_map.tif",
        "capped_mask": "capped_mask.tif" if prefix == "forward" else f"{prefix}_capped_mask.tif",
        "source_frame_indices": "source_frame_indices.json"
        if prefix == "forward"
        else f"{prefix}_source_frame_indices.json",
    }
    if field.birth_frame_map is not None:
        names["birth_frame_map"] = (
            "birth_frame_map.tif" if prefix == "forward" else f"{prefix}_birth_frame_map.tif"
        )
    return {name: directory / filename for name, filename in names.items()}


def _write_field(prefix: str, field: AgeField, directory: Path) -> Dict[str, Path]:
    files = _field_files(prefix, field, directory)
    _write_tiff(files["values"], field.values.astype(np.float32))
    _write_tiff(files["validity_mask"], field.validity_mask.astype(np.uint8))
    _write_tiff(files["confidence_map"], field.confidence_map.astype(np.float32))
    _write_tiff(files["capped_mask"], field.capped_mask.astype(np.uint8))
    if field.birth_frame_map is not None:
        _write_tiff(files["birth_frame_map"], field.birth_frame_map.astype(np.float32))
    _write_json(
        files["source_frame_indices"],
        {"kind": field.kind, "source_frame_indices": field.source_frame_indices.tolist()},
    )
    return files


def write_age_result(output_directory: PathLike, result: AgeResult, overwrite: bool = False) -> Path:
    """Stage and publish a complete AGE result directory atomically."""

    directory = Path(output_directory).expanduser().resolve()
    parent = directory.parent
    parent.mkdir(parents=True, exist_ok=True)
    if directory.exists() and not overwrite:
        raise ValueError(f"Branch.Age output exists and will not be overwritten: {directory}")
    staging = parent / f".{directory.name}.staging-{uuid.uuid4().hex}"
    backup = parent / f".{directory.name}.backup-{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    published = False
    try:
        files: Dict[str, Path] = {}
        for key, value in _write_field("forward", result.forward, staging).items():
            files[f"forward.{key}"] = value
        if result.reverse_survival is not None:
            for key, value in _write_field("reverse_survival", result.reverse_survival, staging).items():
                files[f"reverse_survival.{key}"] = value
        if result.stability is not None:
            for key, value in _write_field("stability", result.stability, staging).items():
                files[f"stability.{key}"] = value
        manifest = result.manifest_payload()
        manifest["schema_version"] = RUN_SCHEMA
        manifest["result_schema_version"] = RESULT_SCHEMA
        manifest["outputs"] = {
            name: {
                "path": path.relative_to(staging).as_posix(),
                "sha256": sha256_file(path),
            }
            for name, path in sorted(files.items())
        }
        _write_json(staging / "run_manifest.json", manifest)
        # Read every staged artifact through memory maps before publication.
        validated = load_age_result(staging, memory_map=True)
        del validated
        gc.collect()
        if directory.exists():
            os.replace(str(directory), str(backup))
        try:
            os.replace(str(staging), str(directory))
            published = True
        except Exception:
            if backup.exists() and not directory.exists():
                os.replace(str(backup), str(directory))
            raise
        if backup.exists():
            shutil.rmtree(backup)
        return directory
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if backup.exists() and published:
            shutil.rmtree(backup)


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as exc:
        raise ValueError(f"AGE result file was not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid AGE JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"AGE JSON must contain an object: {path}")
    return payload


def _read_field(
    directory: Path,
    prefix: str,
    field_manifest: Mapping[str, Any],
    *,
    memory_map: bool,
) -> AgeField:
    kind = str(field_manifest["kind"])
    dummy_shape = tuple(field_manifest["shape"])
    filenames = {
        "values": "age_frames.tif" if prefix == "forward" else f"{prefix}_frames.tif",
        "validity": "validity_mask.tif" if prefix == "forward" else f"{prefix}_validity_mask.tif",
        "confidence": "confidence_map.tif" if prefix == "forward" else f"{prefix}_confidence_map.tif",
        "capped": "capped_mask.tif" if prefix == "forward" else f"{prefix}_capped_mask.tif",
        "indices": "source_frame_indices.json"
        if prefix == "forward"
        else f"{prefix}_source_frame_indices.json",
        "birth": "birth_frame_map.tif" if prefix == "forward" else f"{prefix}_birth_frame_map.tif",
    }
    def read_array(name: str) -> np.ndarray:
        path = directory / filenames[name]
        if memory_map:
            try:
                return tifffile.memmap(str(path), series=0, mode="r")
            except (OSError, TypeError, ValueError):
                pass
        return tifffile.imread(str(path))

    values = read_array("values")
    validity = read_array("validity")
    confidence = read_array("confidence")
    capped = read_array("capped")
    if tuple(np.asarray(values).shape) != dummy_shape:
        raise ValueError(f"AGE result field {prefix} shape disagrees with manifest")
    indices = _load_json(directory / filenames["indices"])
    birth_path = directory / filenames["birth"]
    birth = read_array("birth") if birth_path.is_file() else None
    return AgeField(
        values=values,
        validity_mask=validity,
        confidence_map=confidence,
        capped_mask=capped,
        birth_frame_map=birth,
        source_frame_indices=indices.get("source_frame_indices", []),
        kind=kind,
    )


def _required_output_keys(manifest: Mapping[str, Any]) -> set[str]:
    required: set[str] = set()
    for prefix, manifest_key in (
        ("forward", "forward"),
        ("reverse_survival", "reverse_survival"),
        ("stability", "stability"),
    ):
        field_manifest = manifest.get(manifest_key)
        if field_manifest is None:
            continue
        required.update(
            f"{prefix}.{name}"
            for name in (
                "values",
                "validity_mask",
                "confidence_map",
                "capped_mask",
                "source_frame_indices",
            )
        )
        if bool(field_manifest.get("has_birth_frame_map")):
            required.add(f"{prefix}.birth_frame_map")
    return required


def _verify_output_manifest(root: Path, manifest: Mapping[str, Any]) -> None:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping):
        raise ValueError("AGE result manifest must contain hashed outputs")
    missing = _required_output_keys(manifest) - set(outputs)
    if missing:
        raise ValueError(f"AGE result manifest lacks output hashes: {', '.join(sorted(missing))}")
    for name, record in outputs.items():
        if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
            raise ValueError(f"AGE output manifest entry {name!r} is invalid")
        candidate = (root / record["path"]).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"AGE output path escapes its result directory: {record['path']!r}") from exc
        expected = str(record.get("sha256", "")).lower()
        if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
            raise ValueError(f"AGE output manifest entry {name!r} has an invalid SHA-256")
        if not candidate.is_file() or sha256_file(candidate) != expected:
            raise ValueError(f"AGE output hash mismatch for {name!r}: {candidate}")


def load_age_result(directory: PathLike, *, memory_map: bool = False) -> AgeResult:
    root = Path(directory).expanduser().resolve()
    manifest = _load_json(root / "run_manifest.json")
    if manifest.get("schema_version") != RUN_SCHEMA or manifest.get("result_schema_version") != RESULT_SCHEMA:
        raise ValueError("AGE result manifest schema is unsupported")
    _verify_output_manifest(root, manifest)
    metadata = AgeSequenceMetadata.from_dict(manifest.get("sequence", {}))
    forward = _read_field(
        root, "forward", manifest.get("forward", {}), memory_map=memory_map
    )
    reverse_manifest = manifest.get("reverse_survival")
    stability_manifest = manifest.get("stability")
    reverse = (
        None
        if reverse_manifest is None
        else _read_field(
            root, "reverse_survival", reverse_manifest, memory_map=memory_map
        )
    )
    stability = (
        None
        if stability_manifest is None
        else _read_field(root, "stability", stability_manifest, memory_map=memory_map)
    )
    reserved = {
        "schema_version",
        "result_schema_version",
        "sequence",
        "forward",
        "reverse_survival",
        "stability",
        "warnings",
        "outputs",
    }
    run_manifest = {key: value for key, value in manifest.items() if key not in reserved}
    return AgeResult(
        forward=forward,
        metadata=metadata,
        reverse_survival=reverse,
        stability=stability,
        run_manifest=run_manifest,
        warnings=manifest.get("warnings", []),
    )
