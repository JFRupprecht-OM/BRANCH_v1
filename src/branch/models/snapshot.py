"""Download the published model snapshot and hand it to the verified importer.

The four promoted models are published as one ZIP archive on Zenodo. This
module downloads that archive to the user's model folder, verifies it against
the identity pinned below, and installs it with :func:`import_snapshot`, which
checks every model against the committed registry before it is installed.

Nothing here runs by itself: a download starts only when a person asks for it
(the ``download-snapshot`` command, or the dialog of the napari plugin).
Certificates are always verified; redirects may only stay on the listed hosts;
an interrupted transfer is kept and resumed; the archive is accepted only when
its size, MD5 and SHA-256 all match. ``branch.models fetch`` and the registry
addresses are separate and unchanged.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import socket
import time
from typing import Callable, Iterable, Optional, Union
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from branch.locations import MODEL_SNAPSHOT, SnapshotIdentity

from .cache import cached_artifact_path, model_root, require_usable_entry
from .errors import FetchError, ModelArtifactError
from .fetch import _RestrictedRedirectHandler
from .importing import ImportedArtifact, import_snapshot
from .registry import load_registry

PathLike = Union[str, Path]
Progress = Callable[[int, int], None]
Cancelled = Callable[[], bool]

_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


class SnapshotDownloadCancelled(ModelArtifactError):
    """The person stopped the download; the partial file is kept for a later resume."""


class _DownloadLock:
    """One download at a time per model folder, across windows and processes.

    An operating-system lock on an open file, so that it disappears with the
    process that holds it: a download that was killed never blocks the next one.
    """

    def __init__(self, path: Path):
        self.path = path
        self._stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            raise FetchError(
                "Another download of the models is already running for this folder; wait for it to end."
            ) from exc
        self._stream = stream
        return self

    def __exit__(self, exc_type, exc, traceback):
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()


#: Space kept free beyond what the files need, so a download never fills a disk.
FREE_SPACE_MARGIN_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class SnapshotPlan:
    """What getting the models would cost, worked out without touching the network."""

    identity: SnapshotIdentity
    root: Path
    archive: Path
    partial: Path
    archive_present: bool
    bytes_already_downloaded: int
    bytes_to_download: int
    missing_aliases: tuple
    bytes_to_install: int
    free_bytes: int

    @property
    def bytes_needed(self) -> int:
        return self.bytes_to_download + self.bytes_to_install

    @property
    def enough_space(self) -> bool:
        return self.free_bytes >= self.bytes_needed + FREE_SPACE_MARGIN_BYTES

    @property
    def complete(self) -> bool:
        return not self.missing_aliases


def download_folder(root: Optional[PathLike] = None) -> Path:
    """The folder of the model root that holds the downloaded archive."""
    return model_root(root) / "downloads"


def missing_aliases(
    root: Optional[PathLike] = None,
    registry_path: Optional[PathLike] = None,
    aliases: Optional[Iterable[str]] = None,
) -> tuple:
    """Return the promoted aliases whose model file is not in the cache, with their sizes.

    Presence of the file only: its bytes are verified whenever a model is loaded.
    """
    registry = load_registry(registry_path)
    wanted = list(aliases) if aliases is not None else [
        entry.production_alias for entry in registry.entries if entry.production_alias is not None
    ]
    missing = []
    for alias in wanted:
        entry = require_usable_entry(registry, alias)
        if not cached_artifact_path(entry, root).is_file():
            missing.append((alias, entry.byte_size))
    return tuple(missing)


def _free_bytes(folder: Path) -> int:
    probe = folder
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(str(probe)).free


def plan_snapshot(
    root: Optional[PathLike] = None,
    *,
    identity: SnapshotIdentity = MODEL_SNAPSHOT,
    registry_path: Optional[PathLike] = None,
) -> SnapshotPlan:
    """Work out what is already there and what a download and install would need."""
    root_path = model_root(root)
    folder = download_folder(root_path)
    archive = folder / identity.filename
    partial = folder / (identity.filename + ".partial")
    present = archive.is_file() and archive.stat().st_size == identity.byte_size
    downloaded = 0
    if not present and partial.is_file():
        downloaded = min(partial.stat().st_size, identity.byte_size)
    missing = missing_aliases(root_path, registry_path)
    return SnapshotPlan(
        identity=identity,
        root=root_path,
        archive=archive,
        partial=partial,
        archive_present=present,
        bytes_already_downloaded=downloaded,
        bytes_to_download=0 if present else identity.byte_size - downloaded,
        missing_aliases=tuple(alias for alias, _ in missing),
        bytes_to_install=sum(size for _, size in missing),
        free_bytes=_free_bytes(folder),
    )


def _hash_file(path: Path, chunk_bytes: int, cancelled: Optional[Cancelled] = None):
    md5, sha256, size = hashlib.md5(), hashlib.sha256(), 0
    with path.open("rb") as stream:
        while True:
            if cancelled is not None and cancelled():
                raise SnapshotDownloadCancelled("The download was stopped; what was received is kept.")
            block = stream.read(chunk_bytes)
            if not block:
                break
            md5.update(block)
            sha256.update(block)
            size += len(block)
    return md5, sha256, size


def verify_archive(path: PathLike, identity: SnapshotIdentity = MODEL_SNAPSHOT, chunk_bytes: int = 4 * 1024 * 1024) -> None:
    """Raise unless ``path`` has the pinned size, MD5 and SHA-256."""
    target = Path(path)
    if not target.is_file():
        raise FetchError(f"Model archive was not found: {target}")
    md5, sha256, size = _hash_file(target, chunk_bytes)
    if size != identity.byte_size:
        raise FetchError(f"Model archive has {size} bytes; the published file has {identity.byte_size}")
    if md5.hexdigest() != identity.md5 or sha256.hexdigest() != identity.sha256:
        raise FetchError("Model archive does not match the published checksums (MD5 and SHA-256)")


def _open_range(identity, opener, start, timeout, maximum_redirects):
    handler = _RestrictedRedirectHandler(identity.allowed_hosts, maximum_redirects)
    effective = opener or build_opener(handler)
    headers = {"User-Agent": "branch-method-model-snapshot/1"}
    if start:
        headers["Range"] = f"bytes={start}-"
    return effective.open(Request(identity.url, headers=headers, method="GET"), timeout=timeout)


def download_snapshot(
    root: Optional[PathLike] = None,
    *,
    identity: SnapshotIdentity = MODEL_SNAPSHOT,
    progress: Optional[Progress] = None,
    cancelled: Optional[Cancelled] = None,
    retries: int = 5,
    retry_wait_seconds: float = 2.0,
    timeout_seconds: float = 60.0,
    maximum_redirects: int = 3,
    chunk_bytes: int = 1024 * 1024,
    _opener=None,
    _sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download the archive into the model folder and return its verified path.

    A complete, matching archive that is already there is returned as it is. A
    partial file is resumed with a range request; if the server answers with the
    whole file, or the finished file fails its checksums, the transfer starts
    again from zero (once). ``progress(done, total)`` is called as bytes arrive;
    ``cancelled()`` is asked between blocks and stops the transfer, keeping the
    partial file.
    """
    if retries < 0 or chunk_bytes <= 0 or timeout_seconds <= 0:
        raise ValueError("retries must not be negative; chunk size and timeout must be positive")
    folder = download_folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / identity.filename
    partial = folder / (identity.filename + ".partial")
    with _DownloadLock(folder / ".download.lock"):
        if archive.is_file():
            try:
                verify_archive(archive, identity)
                if progress is not None:
                    progress(identity.byte_size, identity.byte_size)
                return archive
            except FetchError:
                # Never trust or silently delete a file we did not just write: set it aside.
                archive.replace(archive.with_name(archive.name + f".rejected-{int(time.time())}"))
        restarted_after_mismatch = False
        attempts_left = retries
        restarts_left = 2
        while True:
            try:
                _transfer(identity, partial, progress, cancelled, timeout_seconds, maximum_redirects,
                          chunk_bytes, _opener)
            except SnapshotDownloadCancelled:
                raise
            except _Restart as exc:
                partial.unlink(missing_ok=True)
                if restarts_left <= 0:
                    raise FetchError(
                        "The server keeps sending something other than the published archive. "
                        "Nothing was installed. See " + identity.record_url
                    ) from exc
                restarts_left -= 1
                continue
            except FetchError:
                raise
            except (HTTPError, URLError, socket.timeout, TimeoutError, OSError) as exc:
                if attempts_left <= 0:
                    raise FetchError(
                        f"The download stopped ({type(exc).__name__}) and {retries} retries did not complete it. "
                        "What was received is kept: starting the download again resumes it."
                    ) from exc
                attempts_left -= 1
                _sleep(retry_wait_seconds)
                continue
            md5, sha256, size = _hash_file(partial, 4 * 1024 * 1024, cancelled)
            if size == identity.byte_size and md5.hexdigest() == identity.md5 and sha256.hexdigest() == identity.sha256:
                os.replace(str(partial), str(archive))
                return archive
            partial.unlink(missing_ok=True)
            if restarted_after_mismatch:
                raise FetchError(
                    "The downloaded archive does not match the published checksums, twice in a row. "
                    "Nothing was installed. The record may have changed: see " + identity.record_url
                )
            restarted_after_mismatch = True


class _Restart(Exception):
    """The partial file cannot be continued; start again from zero."""


def _transfer(identity, partial, progress, cancelled, timeout, maximum_redirects, chunk_bytes, opener) -> None:
    start = partial.stat().st_size if partial.is_file() else 0
    if start > identity.byte_size:
        raise _Restart()
    if start == identity.byte_size:
        return
    needed = identity.byte_size - start
    if _free_bytes(partial.parent) < needed:
        raise FetchError(
            f"Not enough free space in {partial.parent}: {needed} bytes are still to download"
        )
    try:
        response = _open_range(identity, opener, start, timeout, maximum_redirects)
    except HTTPError as exc:
        if exc.code == 416 and start:
            raise _Restart() from exc
        if exc.code in (403, 404, 410):
            raise FetchError(
                f"The archive is not available at its published address (HTTP {exc.code}); see {identity.record_url}"
            ) from exc
        if exc.code == 429:
            raise FetchError("The server asked to slow down (HTTP 429); try again later. What was received is kept.") from exc
        raise
    with closing(response):
        status = getattr(response, "status", 200)
        if start and status == 200:
            raise _Restart()  # the server ignored the range and is sending the whole file
        if start:
            match = _CONTENT_RANGE.match(response.headers.get("Content-Range") or "")
            if status != 206 or match is None or int(match.group(1)) != start or int(match.group(3)) != identity.byte_size:
                raise _Restart()
        elif status != 200:
            raise FetchError(f"The server answered HTTP {status}")
        else:
            length = response.headers.get("Content-Length")
            if length is not None and length.isdigit() and int(length) != identity.byte_size:
                raise FetchError(
                    f"The server announces {length} bytes; the published archive has {identity.byte_size}. "
                    f"Nothing was downloaded. See {identity.record_url}"
                )
        written = start
        if progress is not None:
            progress(written, identity.byte_size)
        with partial.open("ab") as stream:
            while True:
                if cancelled is not None and cancelled():
                    stream.flush()
                    raise SnapshotDownloadCancelled("The download was stopped; what was received is kept.")
                block = response.read(chunk_bytes)
                if not block:
                    break
                written += len(block)
                if written > identity.byte_size:
                    raise _Restart()
                stream.write(block)
                if progress is not None:
                    progress(written, identity.byte_size)
            stream.flush()
            os.fsync(stream.fileno())
    if written != identity.byte_size:
        raise OSError(f"the connection closed after {written} of {identity.byte_size} bytes")


def install_snapshot(
    archive: PathLike,
    root: Optional[PathLike] = None,
    *,
    registry_path: Optional[PathLike] = None,
    aliases: Optional[Iterable[str]] = None,
) -> tuple:
    """Install the models of a downloaded or hand-supplied archive through the verified importer."""
    return import_snapshot(archive, registry_path=registry_path, root=model_root(root), aliases=aliases)


def get_models(
    root: Optional[PathLike] = None,
    *,
    identity: SnapshotIdentity = MODEL_SNAPSHOT,
    registry_path: Optional[PathLike] = None,
    progress: Optional[Progress] = None,
    cancelled: Optional[Cancelled] = None,
    keep_archive: bool = True,
    **download_options,
) -> tuple:
    """Download the archive if needed, install every model, and return the importer's results."""
    archive = download_snapshot(root, identity=identity, progress=progress, cancelled=cancelled, **download_options)
    results: tuple = install_snapshot(archive, root, registry_path=registry_path)
    if not keep_archive:
        archive.unlink(missing_ok=True)
    return results


__all__ = [
    "FREE_SPACE_MARGIN_BYTES",
    "ImportedArtifact",
    "MODEL_SNAPSHOT",
    "SnapshotDownloadCancelled",
    "SnapshotIdentity",
    "SnapshotPlan",
    "download_folder",
    "download_snapshot",
    "get_models",
    "install_snapshot",
    "missing_aliases",
    "plan_snapshot",
    "verify_archive",
]
