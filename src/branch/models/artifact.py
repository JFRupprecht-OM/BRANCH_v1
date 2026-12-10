"""Bounded, integrity-checked safetensors artifact reader."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any, Dict, Mapping, Optional, Union

import torch

from .errors import ArtifactIntegrityError, ManifestError
from .manifest import (
    MANIFEST_DIGEST_METADATA_KEY,
    MANIFEST_METADATA_KEY,
    manifest_sha256,
    parse_canonical_manifest,
)

PathLike = Union[str, Path]

_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class ArtifactLimits:
    maximum_header_bytes: int = 4 * 1024 * 1024
    maximum_manifest_bytes: int = 1024 * 1024
    maximum_tensor_count: int = 2048
    maximum_tensor_bytes: int = 3 * 1024 * 1024 * 1024
    maximum_total_bytes: int = 6 * 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"Artifact limit {name} must be a positive integer")


@dataclass(frozen=True)
class ArtifactExpectation:
    artifact_id: str
    artifact_version: str
    module: str
    role: str
    architecture_profile: str
    byte_size: int
    sha256: str
    manifest_sha256: str


@dataclass
class VerifiedArtifact:
    path: Path
    byte_size: int
    sha256: str
    manifest_sha256: str
    manifest: Mapping[str, Any]
    tensor_headers: Mapping[str, Mapping[str, Any]]
    tensors: Optional[Mapping[str, torch.Tensor]] = None


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_object_without_duplicates(raw: bytes, label: str) -> Mapping[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ArtifactIntegrityError(f"{label} is not UTF-8: {exc}") from exc

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ArtifactIntegrityError(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ArtifactIntegrityError(f"{label} contains forbidden constant {value}")

    try:
        payload = json.loads(
            text,
            object_pairs_hook=pairs,
            parse_constant=invalid_constant,
        )
    except ArtifactIntegrityError:
        raise
    except json.JSONDecodeError as exc:
        raise ArtifactIntegrityError(f"{label} is invalid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ArtifactIntegrityError(f"{label} must contain a JSON object")
    return payload


def _shape_bytes(dtype: str, shape: Any, label: str) -> int:
    if dtype not in _DTYPE_BYTES:
        raise ArtifactIntegrityError(f"{label} uses unsupported safetensors dtype {dtype!r}")
    if not isinstance(shape, list) or any(type(size) is not int or size <= 0 for size in shape):
        if shape != []:
            raise ArtifactIntegrityError(f"{label}.shape must contain only positive integers")
    elements = math.prod(shape) if shape else 1
    return elements * _DTYPE_BYTES[dtype]


def _read_and_validate_header(
    path: Path,
    *,
    limits: ArtifactLimits,
    file_size: int,
) -> tuple[Mapping[str, Any], Mapping[str, Mapping[str, Any]], int]:
    if file_size < 10:
        raise ArtifactIntegrityError(f"Artifact {path} is too short for a safetensors header")
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ArtifactIntegrityError(f"Artifact {path} has a truncated header length")
        header_bytes = struct.unpack("<Q", prefix)[0]
        if header_bytes <= 1 or header_bytes > limits.maximum_header_bytes:
            raise ArtifactIntegrityError(
                f"Artifact {path} header length {header_bytes} exceeds the safe limit "
                f"{limits.maximum_header_bytes}"
            )
        if header_bytes > file_size - 8:
            raise ArtifactIntegrityError(f"Artifact {path} declares a truncated header")
        raw_header = stream.read(header_bytes)
        if len(raw_header) != header_bytes:
            raise ArtifactIntegrityError(f"Artifact {path} has a truncated JSON header")
    header = _json_object_without_duplicates(raw_header, f"Artifact {path} header")
    metadata = header.get("__metadata__")
    if not isinstance(metadata, Mapping):
        raise ArtifactIntegrityError(f"Artifact {path} is missing string metadata")
    if set(metadata) != {MANIFEST_METADATA_KEY, MANIFEST_DIGEST_METADATA_KEY}:
        raise ArtifactIntegrityError(
            f"Artifact {path} metadata must contain exactly {MANIFEST_METADATA_KEY!r} and "
            f"{MANIFEST_DIGEST_METADATA_KEY!r}"
        )
    if not all(isinstance(value, str) for value in metadata.values()):
        raise ArtifactIntegrityError(f"Artifact {path} metadata values must be strings")

    tensor_headers: Dict[str, Mapping[str, Any]] = {}
    for key, value in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(key, str) or not key or key.startswith("__"):
            raise ArtifactIntegrityError(f"Artifact {path} has invalid tensor name {key!r}")
        if not isinstance(value, Mapping) or set(value) != {"dtype", "shape", "data_offsets"}:
            raise ArtifactIntegrityError(f"Artifact tensor {key!r} has an invalid header record")
        dtype = value["dtype"]
        if not isinstance(dtype, str):
            raise ArtifactIntegrityError(f"Artifact tensor {key!r} dtype must be a string")
        expected_bytes = _shape_bytes(dtype, value["shape"], f"Artifact tensor {key!r}")
        offsets = value["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int or offset < 0 for offset in offsets)
            or offsets[1] <= offsets[0]
        ):
            raise ArtifactIntegrityError(f"Artifact tensor {key!r} has invalid data offsets")
        if offsets[1] - offsets[0] != expected_bytes:
            raise ArtifactIntegrityError(
                f"Artifact tensor {key!r} byte range disagrees with dtype and shape"
            )
        if expected_bytes > limits.maximum_tensor_bytes:
            raise ArtifactIntegrityError(
                f"Artifact tensor {key!r} exceeds the {limits.maximum_tensor_bytes}-byte limit"
            )
        tensor_headers[key] = dict(value)
    if not tensor_headers:
        raise ArtifactIntegrityError(f"Artifact {path} contains no tensors")
    if len(tensor_headers) > limits.maximum_tensor_count:
        raise ArtifactIntegrityError(
            f"Artifact {path} has {len(tensor_headers)} tensors; limit is {limits.maximum_tensor_count}"
        )

    data_bytes = file_size - 8 - header_bytes
    if data_bytes <= 0 or data_bytes > limits.maximum_total_bytes:
        raise ArtifactIntegrityError(
            f"Artifact {path} tensor payload size {data_bytes} is outside safe limits"
        )
    ordered = sorted(
        ((record["data_offsets"][0], record["data_offsets"][1], key) for key, record in tensor_headers.items()),
        key=lambda item: (item[0], item[1], item[2]),
    )
    expected_start = 0
    for start, end, key in ordered:
        if start != expected_start:
            raise ArtifactIntegrityError(
                f"Artifact tensor {key!r} is non-contiguous: expected offset {expected_start}, got {start}"
            )
        expected_start = end
    if expected_start != data_bytes:
        raise ArtifactIntegrityError(
            f"Artifact tensor ranges cover {expected_start} bytes but file contains {data_bytes}"
        )
    return dict(metadata), tensor_headers, int(header_bytes)


def _check_expectation(
    manifest: Mapping[str, Any],
    expectation: ArtifactExpectation,
    *,
    path: Path,
    byte_size: int,
    file_digest: str,
    embedded_manifest_digest: str,
) -> None:
    expected_fields = {
        "artifact_id": expectation.artifact_id,
        "artifact_version": expectation.artifact_version,
        "module": expectation.module,
        "role": expectation.role,
        "architecture_profile": expectation.architecture_profile,
    }
    for field, expected in expected_fields.items():
        actual = manifest[field]
        if actual != expected:
            raise ArtifactIntegrityError(
                f"Artifact {path} {field} mismatch: expected {expected!r}, got {actual!r}"
            )
    if byte_size != expectation.byte_size:
        raise ArtifactIntegrityError(
            f"Artifact {expectation.artifact_id!r} size mismatch: expected "
            f"{expectation.byte_size}, got {byte_size}"
        )
    if file_digest != expectation.sha256:
        raise ArtifactIntegrityError(
            f"Artifact {expectation.artifact_id!r} SHA-256 mismatch: expected "
            f"{expectation.sha256}, got {file_digest}"
        )
    if embedded_manifest_digest != expectation.manifest_sha256:
        raise ArtifactIntegrityError(
            f"Artifact {expectation.artifact_id!r} manifest SHA-256 mismatch: expected "
            f"{expectation.manifest_sha256}, got {embedded_manifest_digest}"
        )


def inspect_artifact(
    path: PathLike,
    *,
    expectation: ArtifactExpectation,
    limits: Optional[ArtifactLimits] = None,
    load_tensors: bool = False,
) -> VerifiedArtifact:
    """Verify an artifact on every call, optionally materializing CPU tensors."""
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise ArtifactIntegrityError(f"Portable artifact was not found: {target}")
    effective_limits = limits or ArtifactLimits()
    byte_size = target.stat().st_size
    if byte_size > effective_limits.maximum_total_bytes + effective_limits.maximum_header_bytes + 8:
        raise ArtifactIntegrityError(
            f"Artifact {target} exceeds the configured total-byte allocation limit"
        )
    if byte_size != expectation.byte_size:
        raise ArtifactIntegrityError(
            f"Artifact {expectation.artifact_id!r} size mismatch: expected "
            f"{expectation.byte_size}, got {byte_size}"
        )
    metadata, tensor_headers, _ = _read_and_validate_header(
        target,
        limits=effective_limits,
        file_size=byte_size,
    )
    try:
        manifest = parse_canonical_manifest(
            metadata[MANIFEST_METADATA_KEY],
            maximum_bytes=effective_limits.maximum_manifest_bytes,
        )
    except ManifestError as exc:
        raise ArtifactIntegrityError(f"Artifact {target} manifest is invalid: {exc}") from exc
    embedded_manifest_digest = manifest_sha256(manifest)
    recorded_manifest_digest = metadata[MANIFEST_DIGEST_METADATA_KEY]
    if recorded_manifest_digest != embedded_manifest_digest:
        raise ArtifactIntegrityError(
            f"Artifact {target} embedded manifest digest mismatch: recorded "
            f"{recorded_manifest_digest!r}, computed {embedded_manifest_digest}"
        )
    if manifest["state_entry_count"] != len(tensor_headers):
        raise ArtifactIntegrityError(
            f"Artifact {manifest['artifact_id']!r} manifest expects "
            f"{manifest['state_entry_count']} tensors but header has {len(tensor_headers)}"
        )
    file_digest = sha256_file(target)
    _check_expectation(
        manifest,
        expectation,
        path=target,
        byte_size=byte_size,
        file_digest=file_digest,
        embedded_manifest_digest=embedded_manifest_digest,
    )

    tensors: Optional[Dict[str, torch.Tensor]] = None
    if load_tensors:
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise ArtifactIntegrityError(
                "safetensors is required to load portable inference artifacts"
            ) from exc
        tensors = {}
        try:
            with safe_open(str(target), framework="pt", device="cpu") as handle:
                loaded_keys = list(handle.keys())
                if set(loaded_keys) != set(tensor_headers) or len(loaded_keys) != len(tensor_headers):
                    raise ArtifactIntegrityError(
                        f"Artifact {manifest['artifact_id']!r} tensor keys disagree with its safe header"
                    )
                for key in loaded_keys:
                    tensor = handle.get_tensor(key)
                    if (
                        not isinstance(tensor, torch.Tensor)
                        or tensor.device.type != "cpu"
                        or tensor.layout != torch.strided
                        or not tensor.is_contiguous()
                    ):
                        raise ArtifactIntegrityError(
                            f"Artifact tensor {key!r} is not a contiguous dense CPU tensor"
                        )
                    header = tensor_headers[key]
                    if list(tensor.shape) != header["shape"]:
                        raise ArtifactIntegrityError(
                            f"Artifact tensor {key!r} loaded shape {list(tensor.shape)} "
                            f"does not match header {header['shape']}"
                        )
                    if tensor.numel() * tensor.element_size() != (
                        header["data_offsets"][1] - header["data_offsets"][0]
                    ):
                        raise ArtifactIntegrityError(
                            f"Artifact tensor {key!r} loaded byte count disagrees with its header"
                        )
                    tensors[key] = tensor.detach().clone().contiguous()
        except ArtifactIntegrityError:
            raise
        except Exception as exc:
            raise ArtifactIntegrityError(
                f"Could not safely read artifact {manifest['artifact_id']!r}: {exc}"
            ) from exc
    return VerifiedArtifact(
        path=target,
        byte_size=byte_size,
        sha256=file_digest,
        manifest_sha256=embedded_manifest_digest,
        manifest=manifest,
        tensor_headers=tensor_headers,
        tensors=tensors,
    )
