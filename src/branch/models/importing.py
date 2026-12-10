"""Verified installation of registry artifacts from a Zenodo model snapshot.

A snapshot is the D46 folder ``zenodo_branch_models_<YYYYMMDD>/`` either as a
ZIP archive or as an already extracted directory.  Nothing is extracted to
disk: every ``model.safetensors`` is streamed into the same staging, hashing,
inspection, and atomic-rename path that ``fetch_artifact`` uses, and only bytes
that match the committed registry are ever installed.  The runtime always comes
from the repository's release record, never from the snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import BinaryIO, Iterable, Mapping, Optional, Sequence, Union
import zipfile

from .artifact import ArtifactLimits, inspect_artifact
from .cache import cache_directory, cached_artifact_path, model_root, require_usable_entry
from .errors import ArtifactIntegrityError, RegistryError, SnapshotImportError
from .fetch import _ArtifactLock, _quarantine_conflict, _remove_staging_directory
from .registry import RegistryEntry, load_registry

PathLike = Union[str, Path]

SNAPSHOT_TOP_PATTERN = re.compile(r"^zenodo_branch_models_[0-9]{8}$")
CHECKSUM_FILE = "SHA256SUMS.txt"
MODEL_FILE = "model.safetensors"
RELEASE_RECORD_FILE = "release_record.json"
MODEL_DIRECTORY_FILES = frozenset(
    {MODEL_FILE, RELEASE_RECORD_FILE, "runtime_specification.json", "README.md"}
)
TOP_LEVEL_FILES = frozenset({"README.md", "LICENSE", CHECKSUM_FILE})
MAXIMUM_TEXT_MEMBER_BYTES = 16 * 1024 * 1024
_CHECKSUM_LINE = re.compile(r"^([0-9a-f]{64})  (\S(?:.*\S)?)$")
_ALIAS = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")


@dataclass(frozen=True)
class ImportedArtifact:
    artifact_id: str
    alias: str
    path: Path
    status: str


def _safe_relative(name: str, label: str) -> PurePosixPath:
    if (
        not name
        or "\\" in name
        or "\x00" in name
        or ":" in name
        or name.startswith("/")
    ):
        raise SnapshotImportError(f"{label} {name!r} is not a safe relative path")
    path = PurePosixPath(name)
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise SnapshotImportError(f"{label} {name!r} is not a safe relative path")
    return path


class _ZipSnapshot:
    def __init__(self, path: Path):
        self.path = path
        try:
            self._archive = zipfile.ZipFile(path, "r")
        except (zipfile.BadZipFile, OSError) as exc:
            raise SnapshotImportError(f"Snapshot {path} is not a readable ZIP archive") from exc
        self._sizes: dict[str, int] = {}
        for info in self._archive.infolist():
            if info.is_dir():
                _safe_relative(info.filename.rstrip("/"), "Snapshot directory entry")
                continue
            if info.filename in self._sizes:
                raise SnapshotImportError(f"Snapshot repeats member {info.filename!r}")
            if info.flag_bits & 0x1:
                raise SnapshotImportError(f"Snapshot member {info.filename!r} is encrypted")
            _safe_relative(info.filename, "Snapshot member")
            self._sizes[info.filename] = info.file_size

    def close(self) -> None:
        self._archive.close()

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._sizes))

    def size(self, name: str) -> int:
        return self._sizes[name]

    def open(self, name: str) -> BinaryIO:
        return self._archive.open(name, "r")


class _FolderSnapshot:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self._sizes: dict[str, int] = {}
        for candidate in sorted(self.path.rglob("*")):
            if candidate.is_symlink():
                raise SnapshotImportError(f"Snapshot folder contains a link: {candidate}")
            if candidate.is_dir():
                continue
            if not candidate.is_file():
                raise SnapshotImportError(f"Snapshot folder contains a special file: {candidate}")
            relative = candidate.relative_to(self.path.parent).as_posix()
            _safe_relative(relative, "Snapshot member")
            self._sizes[relative] = candidate.stat().st_size

    def close(self) -> None:
        return None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._sizes))

    def size(self, name: str) -> int:
        return self._sizes[name]

    def open(self, name: str) -> BinaryIO:
        return (self.path.parent / PurePosixPath(name)).open("rb")


def _open_snapshot(snapshot: PathLike):
    path = Path(snapshot).expanduser().resolve()
    if path.is_file():
        return _ZipSnapshot(path)
    if path.is_dir():
        if not SNAPSHOT_TOP_PATTERN.fullmatch(path.name):
            raise SnapshotImportError(
                f"Snapshot folder must be named zenodo_branch_models_<YYYYMMDD>, got {path.name!r}"
            )
        return _FolderSnapshot(path)
    raise SnapshotImportError(f"Snapshot was not found: {path}")


def _read_text_member(source, name: str) -> bytes:
    if source.size(name) > MAXIMUM_TEXT_MEMBER_BYTES:
        raise SnapshotImportError(f"Snapshot member {name!r} exceeds the text-member limit")
    with source.open(name) as stream:
        payload = stream.read(MAXIMUM_TEXT_MEMBER_BYTES + 1)
    if len(payload) != source.size(name):
        raise SnapshotImportError(f"Snapshot member {name!r} size disagrees with its listing")
    return payload


def parse_checksums(payload: bytes) -> dict[str, str]:
    """Parse a strict ``sha256sum`` text listing of relative POSIX paths."""
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SnapshotImportError(f"{CHECKSUM_FILE} is not UTF-8") from exc
    if not text.endswith("\n") or "\r" in text:
        raise SnapshotImportError(f"{CHECKSUM_FILE} must use LF line endings and end with a newline")
    result: dict[str, str] = {}
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _CHECKSUM_LINE.fullmatch(line)
        if match is None:
            raise SnapshotImportError(f"{CHECKSUM_FILE} line {number} is malformed")
        digest, name = match.groups()
        _safe_relative(name, f"{CHECKSUM_FILE} line {number} path")
        if name in result:
            raise SnapshotImportError(f"{CHECKSUM_FILE} repeats {name!r}")
        result[name] = digest
    if not result:
        raise SnapshotImportError(f"{CHECKSUM_FILE} is empty")
    return result


@dataclass(frozen=True)
class _PlannedModel:
    entry: RegistryEntry
    alias: str
    member: str


def _plan(source, registry, aliases: Optional[Sequence[str]]) -> list[_PlannedModel]:
    names = source.names()
    tops = {name.split("/", 1)[0] for name in names}
    if len(tops) != 1:
        raise SnapshotImportError(
            f"Snapshot must contain exactly one top folder, found {sorted(tops)}"
        )
    top = tops.pop()
    if not SNAPSHOT_TOP_PATTERN.fullmatch(top):
        raise SnapshotImportError(f"Snapshot top folder {top!r} is not zenodo_branch_models_<YYYYMMDD>")
    relative = {}
    for name in names:
        if "/" not in name:
            raise SnapshotImportError(f"Snapshot member {name!r} lies outside the top folder")
        relative[name.split("/", 1)[1]] = name
    if CHECKSUM_FILE not in relative:
        raise SnapshotImportError(f"Snapshot has no {CHECKSUM_FILE}")
    checksums = parse_checksums(_read_text_member(source, relative[CHECKSUM_FILE]))
    listed = set(relative) - {CHECKSUM_FILE}
    if set(checksums) != listed:
        missing = sorted(listed - set(checksums))
        extra = sorted(set(checksums) - listed)
        raise SnapshotImportError(
            f"{CHECKSUM_FILE} disagrees with the snapshot contents; "
            f"unlisted files: {missing}, listed but absent: {extra}"
        )

    by_alias: dict[str, dict[str, str]] = {}
    for rel in sorted(listed):
        parts = rel.split("/")
        if len(parts) == 1:
            if rel not in TOP_LEVEL_FILES:
                raise SnapshotImportError(f"Unexpected top-level snapshot file {rel!r}")
            continue
        if len(parts) != 3 or parts[0] != "models" or parts[2] not in MODEL_DIRECTORY_FILES:
            raise SnapshotImportError(f"Unexpected snapshot file {rel!r}")
        if not _ALIAS.fullmatch(parts[1]):
            raise SnapshotImportError(f"Snapshot model folder {parts[1]!r} is not an alias")
        by_alias.setdefault(parts[1], {})[parts[2]] = rel

    for rel in sorted(listed):
        if rel.endswith("/" + MODEL_FILE):
            continue
        digest = hashlib.sha256(_read_text_member(source, relative[rel])).hexdigest()
        if digest != checksums[rel]:
            raise SnapshotImportError(f"Snapshot file {rel!r} fails its {CHECKSUM_FILE} entry")

    wanted = list(aliases) if aliases else sorted(by_alias)
    if not wanted:
        raise SnapshotImportError("Snapshot contains no models")
    planned = []
    for alias in wanted:
        if alias not in by_alias:
            raise SnapshotImportError(f"Snapshot does not contain model {alias!r}")
        files = by_alias[alias]
        if MODEL_FILE not in files or RELEASE_RECORD_FILE not in files:
            raise SnapshotImportError(
                f"Snapshot model {alias!r} lacks {MODEL_FILE} or {RELEASE_RECORD_FILE}"
            )
        entry = require_usable_entry(registry, alias)
        if entry.production_alias != alias:
            raise SnapshotImportError(
                f"Snapshot folder {alias!r} must be named by its production alias"
            )
        if checksums[files[RELEASE_RECORD_FILE]] != entry.release_record_sha256:
            raise SnapshotImportError(
                f"Snapshot release record of {alias!r} differs from the registry-pinned record"
            )
        if checksums[files[MODEL_FILE]] != entry.sha256:
            raise SnapshotImportError(
                f"Snapshot {CHECKSUM_FILE} entry of {alias!r} differs from the registry SHA-256"
            )
        member = relative[files[MODEL_FILE]]
        if source.size(member) != entry.byte_size:
            raise SnapshotImportError(
                f"Snapshot model of {alias!r} has {source.size(member)} bytes; "
                f"the registry expects {entry.byte_size}"
            )
        planned.append(_PlannedModel(entry=entry, alias=alias, member=member))
    return planned


def _require_clean_converter(verified, entry: RegistryEntry) -> None:
    if not verified.manifest["conversion"]["converter_clean"]:
        raise RegistryError(
            f"Artifact {entry.artifact_id!r} was produced from a dirty converter tree and cannot be "
            "installed into the registered cache"
        )


def _stream_member(source, item: _PlannedModel, destination: Path, chunk_bytes: int) -> None:
    entry = item.entry
    digest = hashlib.sha256()
    written = 0
    with source.open(item.member) as reader, destination.open("xb") as writer:
        while True:
            block = reader.read(chunk_bytes)
            if not block:
                break
            written += len(block)
            if written > entry.byte_size:
                raise ArtifactIntegrityError(
                    f"Snapshot model of {item.alias!r} exceeds the registered size {entry.byte_size}"
                )
            writer.write(block)
            digest.update(block)
        writer.flush()
        os.fsync(writer.fileno())
    if written != entry.byte_size:
        raise ArtifactIntegrityError(
            f"Snapshot model of {item.alias!r} ended at {written} bytes; expected {entry.byte_size}"
        )
    if digest.hexdigest() != entry.sha256:
        raise ArtifactIntegrityError(
            f"Snapshot model of {item.alias!r} SHA-256 mismatch: expected {entry.sha256}, "
            f"got {digest.hexdigest()}"
        )


def _install(
    source,
    item: _PlannedModel,
    root_path: Path,
    limits: Optional[ArtifactLimits],
    lock_timeout_seconds: float,
    chunk_bytes: int,
) -> ImportedArtifact:
    entry = item.entry
    effective_limits = limits or ArtifactLimits(maximum_total_bytes=entry.byte_size)
    final_directory = cache_directory(entry, root_path)
    final_path = cached_artifact_path(entry, root_path)
    lock_path = root_path / "registry" / ".locks" / f"{entry.artifact_id}.lock"
    with _ArtifactLock(lock_path, lock_timeout_seconds):
        if final_directory.exists():
            try:
                verified = inspect_artifact(
                    final_path,
                    expectation=entry.expectation,
                    limits=effective_limits,
                    load_tensors=False,
                )
            except (ArtifactIntegrityError, OSError) as exc:
                quarantined = _quarantine_conflict(final_directory)
                raise SnapshotImportError(
                    f"Conflicting cached artifact was quarantined at {quarantined}; "
                    "import was not continued automatically"
                ) from exc
            _require_clean_converter(verified, entry)
            return ImportedArtifact(entry.artifact_id, item.alias, final_path, "already_present")

        parent = final_directory.parent
        parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=f".staging-{entry.sha256[:12]}-", dir=str(parent))
        ).resolve()
        partial = staging / f"{MODEL_FILE}.partial"
        completed_file = staging / MODEL_FILE
        try:
            _stream_member(source, item, partial, chunk_bytes)
            os.replace(str(partial), str(completed_file))
            verified = inspect_artifact(
                completed_file,
                expectation=entry.expectation,
                limits=effective_limits,
                load_tensors=False,
            )
            _require_clean_converter(verified, entry)
            os.replace(str(staging), str(final_directory))
            return ImportedArtifact(entry.artifact_id, item.alias, final_path, "installed")
        except Exception:
            if staging.exists():
                _remove_staging_directory(staging, parent)
            raise


def import_snapshot(
    snapshot: PathLike,
    *,
    registry_path: Optional[PathLike] = None,
    root: Optional[PathLike] = None,
    aliases: Optional[Iterable[str]] = None,
    limits: Optional[ArtifactLimits] = None,
    lock_timeout_seconds: float = 60.0,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> tuple[ImportedArtifact, ...]:
    """Verify a Zenodo model snapshot and install its registry-pinned artifacts.

    Every file is checked against ``SHA256SUMS.txt``; every release record and
    model against the committed registry.  The whole snapshot is validated
    before the first model is installed.  Each install is atomic.
    """
    if lock_timeout_seconds <= 0 or chunk_bytes <= 0:
        raise ValueError("Import lock timeout and chunk size must be positive")
    registry = load_registry(registry_path)
    root_path = model_root(root)
    source = _open_snapshot(snapshot)
    try:
        planned = _plan(source, registry, list(aliases) if aliases is not None else None)
        return tuple(
            _install(source, item, root_path, limits, lock_timeout_seconds, chunk_bytes)
            for item in planned
        )
    finally:
        source.close()


def imported_payload(results: Sequence[ImportedArtifact]) -> list[Mapping[str, str]]:
    return [
        {
            "artifact_id": item.artifact_id,
            "alias": item.alias,
            "path": str(item.path),
            "status": item.status,
        }
        for item in results
    ]
