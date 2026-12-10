"""Deterministic hashing and no-overwrite records for conversion runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Union


PathLike = Union[str, Path]


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def write_json_exclusive(path: PathLike, value: Mapping[str, Any]) -> Path:
    """Create a canonical JSON record, refusing any existing destination."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(value) + b"\n"
    descriptor = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            target.unlink()
        except FileNotFoundError:
            pass
        raise
    return target


def write_json_atomic_new(path: PathLike, value: Mapping[str, Any]) -> Path:
    """Write via an exclusive sibling then publish only to a new final name."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite run record: {target}")
    temporary = target.with_name(target.name + ".partial")
    write_json_exclusive(temporary, value)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite run record: {target}")
    os.replace(str(temporary), str(target))
    return target


def ensure_empty_directory(path: PathLike) -> Path:
    target = Path(path).resolve()
    if not target.is_dir():
        raise ValueError(f"Run output must be a pre-created directory: {target}")
    entries = list(target.iterdir())
    if entries:
        raise FileExistsError(
            f"Run output must be empty and is never resumed: {target}; "
            f"found {[entry.name for entry in entries]}"
        )
    return target


def require_file_identity(path: PathLike, *, byte_size: int, sha256: str, label: str) -> Path:
    target = Path(path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"{label} was not found: {target}")
    actual_size = target.stat().st_size
    if actual_size != byte_size:
        raise ValueError(
            f"{label} size mismatch at {target}: expected {byte_size}, got {actual_size}"
        )
    actual_digest = sha256_file(target)
    if actual_digest != sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch at {target}: expected {sha256}, got {actual_digest}"
        )
    return target


def hash_file_set(root: PathLike, relative_paths: Iterable[str]) -> str:
    """Hash an ordered file set including each normalized relative path."""
    base = Path(root).resolve()
    digest = hashlib.sha256()
    paths = sorted(set(relative_paths))
    for relative in paths:
        target = (base / relative).resolve()
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise ValueError(f"Hashed path escapes root: {relative}") from exc
        if not target.is_file():
            raise FileNotFoundError(f"Hashed converter file was not found: {target}")
        encoded = relative.replace(chr(92), "/").encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        size = target.stat().st_size
        digest.update(size.to_bytes(8, "big"))
        with target.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def is_within(path: PathLike, root: PathLike) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False
