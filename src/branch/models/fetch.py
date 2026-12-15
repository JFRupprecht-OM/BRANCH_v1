"""Explicit bounded HTTPS fetch and atomic installation for private artifacts."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time
from typing import Mapping, Optional, Union
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import uuid

from .artifact import ArtifactLimits, inspect_artifact
from .cache import cache_directory, cached_artifact_path, model_root, require_usable_entry
from .errors import ArtifactIntegrityError, FetchError
from .registry import RegistryEntry, load_registry

PathLike = Union[str, Path]


class _ArtifactLock:
    def __init__(self, path: Path, timeout_seconds: float, poll_seconds: float = 0.1):
        self.path = path
        self.timeout_seconds = float(timeout_seconds)
        self.poll_seconds = float(poll_seconds)
        self._descriptor: Optional[int] = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                descriptor = os.open(
                    str(self.path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
                payload = json.dumps(
                    {
                        "pid": os.getpid(),
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                    },
                    sort_keys=True,
                ).encode("utf-8")
                os.write(descriptor, payload)
                os.fsync(descriptor)
                self._descriptor = descriptor
                return self
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise FetchError(
                        f"Timed out after {self.timeout_seconds:g}s waiting for artifact lock {self.path}"
                    )
                time.sleep(self.poll_seconds)

    def __exit__(self, exc_type, exc, traceback):
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


class _RestrictedRedirectHandler(HTTPRedirectHandler):
    def __init__(self, allowed_hosts: tuple[str, ...], maximum_redirects: int):
        super().__init__()
        self.allowed_hosts = frozenset(host.lower() for host in allowed_hosts)
        self.maximum_redirects = int(maximum_redirects)
        self.redirect_count = 0

    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        self.redirect_count += 1
        if self.redirect_count > self.maximum_redirects:
            raise FetchError(f"Artifact download exceeded {self.maximum_redirects} redirects")
        absolute = urljoin(request.full_url, new_url)
        parsed = urlsplit(absolute)
        if parsed.scheme != "https" or not parsed.hostname:
            raise FetchError("Artifact redirect must remain on HTTPS")
        if parsed.hostname.lower() not in self.allowed_hosts:
            raise FetchError(
                f"Artifact redirect host {parsed.hostname!r} is not registry-allowlisted"
            )
        return super().redirect_request(
            request,
            file_pointer,
            code,
            message,
            headers,
            absolute,
        )


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _remove_staging_directory(path: Path, parent: Path) -> None:
    resolved = path.resolve()
    if not _is_within(resolved, parent) or not resolved.name.startswith(".staging-"):
        raise FetchError(f"Refusing to remove unverified staging path {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _download_to_path(
    entry: RegistryEntry,
    destination: Path,
    *,
    connect_timeout_seconds: float,
    read_timeout_seconds: float,
    total_timeout_seconds: float,
    maximum_redirects: int,
    chunk_bytes: int,
    opener=None,
) -> str:
    if entry.url is None:
        raise FetchError(f"Artifact {entry.artifact_id!r} has no registered download URL")
    redirect_handler = _RestrictedRedirectHandler(
        entry.allowed_redirect_hosts,
        maximum_redirects,
    )
    effective_opener = opener or build_opener(redirect_handler)
    request = Request(
        entry.url,
        headers={"User-Agent": "branch-method-model-fetch/1"},
        method="GET",
    )
    started = time.monotonic()
    digest = hashlib.sha256()
    written = 0
    timeout = min(float(connect_timeout_seconds), float(read_timeout_seconds))
    try:
        response = effective_opener.open(request, timeout=timeout)
        with closing(response):
            status = getattr(response, "status", 200)
            if status != 200:
                raise FetchError(f"Artifact server returned HTTP status {status}")
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    advertised = int(content_length)
                except ValueError as exc:
                    raise FetchError("Artifact server returned malformed Content-Length") from exc
                if advertised != entry.byte_size:
                    raise FetchError(
                        f"Artifact body size mismatch before download: expected {entry.byte_size}, "
                        f"server advertised {advertised}"
                    )
            with destination.open("xb") as stream:
                while True:
                    if time.monotonic() - started > total_timeout_seconds:
                        raise FetchError(
                            f"Artifact download exceeded total timeout {total_timeout_seconds:g}s"
                        )
                    block = response.read(chunk_bytes)
                    if not block:
                        break
                    written += len(block)
                    if written > entry.byte_size:
                        raise FetchError(
                            f"Artifact body exceeded registered size {entry.byte_size}"
                        )
                    stream.write(block)
                    digest.update(block)
                stream.flush()
                os.fsync(stream.fileno())
    except FetchError:
        raise
    except (HTTPError, URLError, socket.timeout, TimeoutError, OSError) as exc:
        raise FetchError(
            f"Artifact download failed safely ({type(exc).__name__}); no credential data were logged"
        ) from exc
    if written != entry.byte_size:
        raise FetchError(
            f"Artifact body ended at {written} bytes; expected exactly {entry.byte_size}"
        )
    result = digest.hexdigest()
    if result != entry.sha256:
        raise FetchError(
            f"Artifact SHA-256 mismatch after download: expected {entry.sha256}, got {result}"
        )
    return result


def _quarantine_conflict(final_directory: Path) -> Path:
    parent = final_directory.parent
    quarantine_root = parent / "quarantine"
    quarantine_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = quarantine_root / f"{final_directory.name}-{timestamp}-{uuid.uuid4().hex}"
    try:
        os.replace(str(final_directory), str(destination))
    except OSError as exc:
        raise FetchError(
            f"Cached artifact is corrupt and quarantine failed; it was left untouched at {final_directory}"
        ) from exc
    return destination


def fetch_artifact(
    artifact_id: str,
    *,
    registry_path: Optional[PathLike] = None,
    root: Optional[PathLike] = None,
    limits: Optional[ArtifactLimits] = None,
    lock_timeout_seconds: float = 60.0,
    connect_timeout_seconds: float = 15.0,
    read_timeout_seconds: float = 30.0,
    total_timeout_seconds: float = 3600.0,
    maximum_redirects: int = 3,
    chunk_bytes: int = 1024 * 1024,
    _opener=None,
) -> Path:
    """Explicitly fetch one exact registered artifact; inference never calls this."""
    if any(value <= 0 for value in (
        lock_timeout_seconds,
        connect_timeout_seconds,
        read_timeout_seconds,
        total_timeout_seconds,
        chunk_bytes,
    )):
        raise ValueError("Fetch timeouts and chunk size must be positive")
    if type(maximum_redirects) is not int or maximum_redirects < 0:
        raise ValueError("maximum_redirects must be a nonnegative integer")
    registry = load_registry(registry_path)
    entry = require_usable_entry(registry, artifact_id)
    if entry.url is None:
        raise FetchError(
            f"Artifact {entry.artifact_id!r} has no approved remote publication endpoint; "
            "fetch is owner-blocked until a reviewed HTTPS URL and credential policy are registered; "
            "install the models from the Zenodo snapshot instead: "
            "python -m branch.models download-snapshot (or import-snapshot <zip> for a ZIP you already have)"
        )
    effective_limits = limits or ArtifactLimits(maximum_total_bytes=entry.byte_size)
    root_path = model_root(root)
    final_directory = cache_directory(entry, root_path)
    final_path = cached_artifact_path(entry, root_path)
    lock_path = root_path / "registry" / ".locks" / f"{entry.artifact_id}.lock"
    with _ArtifactLock(lock_path, lock_timeout_seconds):
        if final_directory.exists():
            try:
                inspect_artifact(
                    final_path,
                    expectation=entry.expectation,
                    limits=effective_limits,
                    load_tensors=False,
                )
            except (ArtifactIntegrityError, OSError) as exc:
                quarantined = _quarantine_conflict(final_directory)
                raise FetchError(
                    f"Conflicting cached artifact was quarantined at {quarantined}; "
                    "fetch was not continued automatically"
                ) from exc
            return final_path

        parent = final_directory.parent
        parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".staging-{entry.sha256[:12]}-",
                dir=str(parent),
            )
        ).resolve()
        partial = staging / "model.safetensors.partial"
        completed_file = staging / "model.safetensors"
        try:
            _download_to_path(
                entry,
                partial,
                connect_timeout_seconds=connect_timeout_seconds,
                read_timeout_seconds=read_timeout_seconds,
                total_timeout_seconds=total_timeout_seconds,
                maximum_redirects=maximum_redirects,
                chunk_bytes=chunk_bytes,
                opener=_opener,
            )
            os.replace(str(partial), str(completed_file))
            inspect_artifact(
                completed_file,
                expectation=entry.expectation,
                limits=effective_limits,
                load_tensors=False,
            )
            os.replace(str(staging), str(final_directory))
            return final_path
        except Exception:
            if staging.exists():
                _remove_staging_directory(staging, parent)
            raise
