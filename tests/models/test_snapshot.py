"""Download of the published model archive: resume, refusal of wrong bytes, cancellation, locking.

No network: a fake server answers range requests from bytes held in memory.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.parse import urlsplit

import torch

from branch.models import snapshot
from branch.models.cache import cached_artifact_path
from branch.models.cli import main
from branch.models.errors import FetchError
from branch.models.registry import load_registry
from branch.models.snapshot import (
    MODEL_SNAPSHOT,
    SnapshotDownloadCancelled,
    SnapshotIdentity,
    download_folder,
    download_snapshot,
    get_models,
    plan_snapshot,
    verify_archive,
)
from models.fixtures import expectation, synthetic_manifest, write_artifact, write_registry
from models.test_importing import ALIAS, promoted_registry, snapshot_files, write_zip


def identity_for(body: bytes, filename: str = "zenodo_branch_models_20261029_test.zip") -> SnapshotIdentity:
    return SnapshotIdentity(
        filename=filename,
        url="https://zenodo.org/records/1/files/" + filename + "?download=1",
        byte_size=len(body),
        md5=hashlib.md5(body).hexdigest(),
        sha256=hashlib.sha256(body).hexdigest(),
        record_url="https://zenodo.org/records/1",
        doi="10.5281/zenodo.1",
        license_name="CC BY-NC 4.0",
        license_url="https://creativecommons.org/licenses/by-nc/4.0/",
        allowed_hosts=("zenodo.org",),
    )


class _Response(io.BytesIO):
    def __init__(self, body: bytes, status: int, headers: dict, break_after: int | None = None):
        super().__init__(body)
        self.status = status
        self.headers = headers
        self._break_after = break_after
        self._sent = 0

    def read(self, size=-1):
        if self._break_after is not None and self._sent >= self._break_after:
            raise OSError("synthetic connection loss")
        block = super().read(size)
        self._sent += len(block)
        return block


class _Server:
    """Serves ``body``; options make it misbehave the way real transfers do."""

    def __init__(self, body: bytes, *, break_after=(), ignore_range=False, announce=None, errors=()):
        self.body = body
        self.break_after = list(break_after)   # one entry per request: bytes before the connection drops
        self.ignore_range = ignore_range
        self.announce = announce
        self.errors = list(errors)             # HTTP status codes to answer first
        self.ranges = []

    def open(self, request, timeout):
        del timeout
        header = request.get_header("Range")
        self.ranges.append(header)
        if self.errors:
            raise HTTPError(request.full_url, self.errors.pop(0), "synthetic", {}, None)
        start = int(header[len("bytes="):-1]) if header and not self.ignore_range else 0
        if start > len(self.body):
            raise HTTPError(request.full_url, 416, "range not satisfiable", {}, None)
        payload = self.body[start:]
        if header and not self.ignore_range:
            headers = {"Content-Range": f"bytes {start}-{len(self.body) - 1}/{len(self.body)}"}
            status = 206
        else:
            headers = {"Content-Length": str(self.announce if self.announce is not None else len(self.body))}
            status = 200
        limit = self.break_after.pop(0) if self.break_after else None
        return _Response(payload, status, headers, limit)


class DownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "models root é"
        self.body = bytes(range(256)) * 1200  # 307,200 bytes
        self.identity = identity_for(self.body)
        self.archive = download_folder(self.root) / self.identity.filename
        self.partial = self.archive.with_name(self.archive.name + ".partial")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _download(self, server, **options):
        options.setdefault("chunk_bytes", 4096)
        options.setdefault("retry_wait_seconds", 0)
        return download_snapshot(self.root, identity=self.identity, _opener=server, _sleep=lambda _: None, **options)

    def test_a_complete_download_is_verified_and_kept(self) -> None:
        seen = []
        server = _Server(self.body)
        path = self._download(server, progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(path, self.archive)
        self.assertEqual(path.read_bytes(), self.body)
        self.assertFalse(self.partial.exists())
        self.assertEqual(server.ranges, [None])
        self.assertEqual(seen[-1], (len(self.body), len(self.body)))
        self.assertTrue(all(total == len(self.body) for _, total in seen))
        verify_archive(path, self.identity)

    def test_an_archive_already_there_is_not_downloaded_again(self) -> None:
        self._download(_Server(self.body))
        server = _Server(self.body)
        self.assertEqual(self._download(server), self.archive)
        self.assertEqual(server.ranges, [])

    def test_an_interrupted_transfer_resumes_where_it_stopped(self) -> None:
        server = _Server(self.body, break_after=[40960])
        path = self._download(server)
        self.assertEqual(path.read_bytes(), self.body)
        self.assertEqual(server.ranges[0], None)
        self.assertRegex(server.ranges[1], r"^bytes=\d+-$")
        self.assertGreater(int(server.ranges[1][len("bytes="):-1]), 0)

    def test_retries_are_bounded_and_the_partial_file_is_kept(self) -> None:
        server = _Server(self.body, break_after=[8192] * 10)
        with self.assertRaisesRegex(FetchError, "starting the download again resumes it"):
            self._download(server, retries=2)
        self.assertEqual(len(server.ranges), 3)
        self.assertTrue(self.partial.is_file())
        self.assertFalse(self.archive.exists())
        resumed = _Server(self.body)
        self.assertEqual(self._download(resumed).read_bytes(), self.body)
        self.assertIsNotNone(resumed.ranges[0])

    def test_a_server_that_ignores_the_range_makes_the_transfer_start_again(self) -> None:
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(self.body[:50000])
        server = _Server(self.body, ignore_range=True)
        path = self._download(server)
        self.assertEqual(path.read_bytes(), self.body)
        self.assertEqual(server.ranges, ["bytes=50000-", None])

    def test_a_stale_partial_file_of_other_bytes_is_never_accepted(self) -> None:
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(b"x" * 50000)
        path = self._download(_Server(self.body))
        self.assertEqual(path.read_bytes(), self.body)

    def test_a_partial_file_longer_than_the_archive_is_discarded(self) -> None:
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(self.body + b"extra")
        self.assertEqual(self._download(_Server(self.body)).read_bytes(), self.body)

    def test_an_unsatisfiable_range_makes_the_transfer_start_again(self) -> None:
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(self.body[:50000])
        server = _Server(self.body, errors=[416])
        self.assertEqual(self._download(server).read_bytes(), self.body)

    def test_other_bytes_of_the_right_length_are_refused_and_nothing_is_kept(self) -> None:
        wrong = bytes(reversed(self.body))
        with self.assertRaisesRegex(FetchError, "does not match the published checksums, twice"):
            self._download(_Server(wrong))
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.partial.exists())

    def test_an_announced_length_other_than_the_published_one_is_refused_at_once(self) -> None:
        with self.assertRaisesRegex(FetchError, "Nothing was downloaded"):
            self._download(_Server(self.body, announce=len(self.body) + 1))
        self.assertFalse(self.partial.exists())

    def test_a_missing_file_and_a_rate_limit_are_reported_in_words(self) -> None:
        with self.assertRaisesRegex(FetchError, "not available at its published address"):
            self._download(_Server(self.body, errors=[404]))
        with self.assertRaisesRegex(FetchError, "slow down"):
            self._download(_Server(self.body, errors=[429]))

    def test_cancelling_keeps_what_was_received_and_a_later_download_resumes(self) -> None:
        calls = []

        def cancelled() -> bool:
            calls.append(1)
            return len(calls) > 10

        with self.assertRaises(SnapshotDownloadCancelled):
            self._download(_Server(self.body), cancelled=cancelled)
        kept = self.partial.stat().st_size
        self.assertGreater(kept, 0)
        self.assertLess(kept, len(self.body))
        server = _Server(self.body)
        self.assertEqual(self._download(server).read_bytes(), self.body)
        self.assertEqual(server.ranges, [f"bytes={kept}-"])

    def test_a_wrong_archive_already_there_is_set_aside_not_trusted(self) -> None:
        self.archive.parent.mkdir(parents=True)
        self.archive.write_bytes(b"not the archive")
        path = self._download(_Server(self.body))
        self.assertEqual(path.read_bytes(), self.body)
        self.assertEqual(len(list(self.archive.parent.glob(self.archive.name + ".rejected-*"))), 1)

    def test_a_second_download_is_refused_while_one_is_running(self) -> None:
        folder = download_folder(self.root)
        with snapshot._DownloadLock(folder / ".download.lock"):
            with self.assertRaisesRegex(FetchError, "already running"):
                self._download(_Server(self.body))
        self.assertEqual(self._download(_Server(self.body)).read_bytes(), self.body)

    def test_not_enough_free_space_is_refused_before_any_byte(self) -> None:
        original = snapshot._free_bytes
        snapshot._free_bytes = lambda folder: 10
        try:
            with self.assertRaisesRegex(FetchError, "Not enough free space"):
                self._download(_Server(self.body))
        finally:
            snapshot._free_bytes = original
        self.assertFalse(self.partial.exists())


class PublishedIdentityTests(unittest.TestCase):
    def test_the_pinned_archive_is_the_published_one(self) -> None:
        self.assertEqual(MODEL_SNAPSHOT.filename, "zenodo_branch_models_20261029_838a9345.zip")
        self.assertEqual(MODEL_SNAPSHOT.byte_size, 2367193461)
        self.assertEqual(MODEL_SNAPSHOT.md5, "c15c0a65d14897455bd300acbb4dda6e")
        self.assertTrue(MODEL_SNAPSHOT.filename.endswith("_" + MODEL_SNAPSHOT.sha256[:8] + ".zip"))
        self.assertEqual(len(MODEL_SNAPSHOT.sha256), 64)

    def test_the_address_is_https_on_an_allowed_host_of_the_record(self) -> None:
        parts = urlsplit(MODEL_SNAPSHOT.url)
        self.assertEqual(parts.scheme, "https")
        self.assertIn(parts.hostname, MODEL_SNAPSHOT.allowed_hosts)
        self.assertTrue(MODEL_SNAPSHOT.url.startswith(MODEL_SNAPSHOT.record_url + "/files/" + MODEL_SNAPSHOT.filename))
        self.assertTrue(MODEL_SNAPSHOT.record_url.endswith(MODEL_SNAPSHOT.doi.rsplit(".", 1)[1]))


class PlanAndInstallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        tensors = {"weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
        manifest = synthetic_manifest(tensors)
        source = write_artifact(self.root / "source.safetensors", manifest, tensors)
        self.model_bytes = source.read_bytes()
        self.registry_path = write_registry(self.root / "registry.json", promoted_registry(expectation(source, manifest)))
        self.cache = self.root / "cache"
        archive = write_zip(self.root / "zenodo_branch_models_20261029_test.zip", snapshot_files(self.model_bytes))
        self.body = archive.read_bytes()
        self.identity = identity_for(self.body)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_the_plan_counts_what_is_missing_and_creates_nothing(self) -> None:
        plan = plan_snapshot(self.cache, identity=self.identity, registry_path=self.registry_path)
        self.assertEqual(plan.missing_aliases, (ALIAS,))
        self.assertEqual(plan.bytes_to_download, len(self.body))
        self.assertEqual(plan.bytes_to_install, len(self.model_bytes))
        self.assertEqual(plan.bytes_needed, len(self.body) + len(self.model_bytes))
        self.assertGreater(plan.free_bytes, 0)
        self.assertFalse(plan.complete)
        self.assertFalse(self.cache.exists())

    def test_get_models_downloads_installs_and_the_plan_is_then_complete(self) -> None:
        results = get_models(self.cache, identity=self.identity, registry_path=self.registry_path,
                             _opener=_Server(self.body), chunk_bytes=4096)
        self.assertEqual([(item.alias, item.status) for item in results], [(ALIAS, "installed")])
        entry = load_registry(self.registry_path).get(ALIAS)
        self.assertEqual(cached_artifact_path(entry, self.cache).read_bytes(), self.model_bytes)
        plan = plan_snapshot(self.cache, identity=self.identity, registry_path=self.registry_path)
        self.assertTrue(plan.complete)
        self.assertTrue(plan.archive_present)
        self.assertEqual(plan.bytes_needed, 0)

    def test_the_archive_can_be_removed_after_install_without_touching_the_models(self) -> None:
        get_models(self.cache, identity=self.identity, registry_path=self.registry_path,
                   _opener=_Server(self.body), chunk_bytes=4096, keep_archive=False)
        self.assertFalse((download_folder(self.cache) / self.identity.filename).exists())
        self.assertTrue(plan_snapshot(self.cache, identity=self.identity, registry_path=self.registry_path).complete)

    def test_the_real_registry_needs_the_four_promoted_models(self) -> None:
        plan = plan_snapshot(self.cache)
        self.assertEqual(sorted(plan.missing_aliases), ["age-default", "bud-default", "seg-default", "seg-soma-default"])
        self.assertGreater(plan.bytes_to_install, 2_000_000_000)

    def test_command_line_prints_the_plan_without_downloading(self) -> None:
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = main(["--registry", str(self.registry_path), "--model-root", str(self.cache),
                         "download-snapshot", "--plan"])
        self.assertEqual(code, 0)
        payload = json.loads(stream.getvalue())
        self.assertEqual(payload["missing_models"], [ALIAS])
        self.assertEqual(payload["archive"]["filename"], MODEL_SNAPSHOT.filename)
        self.assertEqual(payload["archive"]["license"], "CC BY-NC 4.0")
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
