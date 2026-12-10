from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from branch.models.cache import cached_artifact_path
from branch.models.artifact import ArtifactExpectation
from branch.models.errors import ArtifactIntegrityError, FetchError
from branch.models.fetch import _RestrictedRedirectHandler, fetch_artifact
from branch.models.registry import load_registry
from models.fixtures import (
    expectation,
    registry_payload,
    synthetic_manifest,
    write_artifact,
    write_registry,
)


class _Response(io.BytesIO):
    status = 200

    def __init__(self, body: bytes, *, content_length: bool = True, fail_after_first: bool = False):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))} if content_length else {}
        self.fail_after_first = fail_after_first
        self.read_count = 0

    def read(self, size=-1):
        self.read_count += 1
        if self.fail_after_first and self.read_count > 1:
            raise OSError("synthetic interrupted response")
        return super().read(size)


class _Opener:
    def __init__(self, body: bytes, **response_options):
        self.body = body
        self.response_options = response_options
        self.calls = 0
        self.lock = threading.Lock()

    def open(self, request, timeout):
        del request, timeout
        with self.lock:
            self.calls += 1
        return _Response(self.body, **self.response_options)


class _FailingOpener:
    def __init__(self, error):
        self.error = error

    def open(self, request, timeout):
        del request, timeout
        raise self.error


class FetchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        tensors = {"weight": torch.arange(4, dtype=torch.float32).reshape(2, 2)}
        manifest = synthetic_manifest(tensors)
        source = write_artifact(self.root / "source.safetensors", manifest, tensors)
        self.body = source.read_bytes()
        self.expected = expectation(source, manifest)
        self.registry_path = write_registry(
            self.root / "registry.json",
            registry_payload(self.expected),
        )
        self.cache_root = self.root / "cache"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_fetch_installs_exact_artifact_and_concurrent_call_reuses_it(self) -> None:
        opener = _Opener(self.body)

        def fetch():
            return fetch_artifact(
                self.expected.artifact_id,
                registry_path=self.registry_path,
                root=self.cache_root,
                _opener=opener,
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            paths = list(executor.map(lambda _: fetch(), range(2)))
        self.assertEqual(paths[0], paths[1])
        self.assertEqual(paths[0].read_bytes(), self.body)
        self.assertEqual(opener.calls, 1)
        self.assertFalse(list(self.cache_root.rglob("*.partial")))

    def test_undersized_oversized_and_interrupted_bodies_leave_no_stage(self) -> None:
        for label, opener in (
            ("undersized", _Opener(self.body[:-1], content_length=False)),
            ("oversized", _Opener(self.body + b"x", content_length=False)),
            ("interrupted", _Opener(self.body, content_length=False, fail_after_first=True)),
        ):
            with self.subTest(label=label):
                with self.assertRaises(FetchError):
                    fetch_artifact(
                        self.expected.artifact_id,
                        registry_path=self.registry_path,
                        root=self.cache_root / label,
                        chunk_bytes=max(1, len(self.body) // 2),
                        _opener=opener,
                    )
                self.assertFalse(list((self.cache_root / label).rglob(".staging-*")))

    def test_conflicting_final_is_quarantined_without_downloading(self) -> None:
        entry = load_registry(self.registry_path).get(self.expected.artifact_id)
        destination = cached_artifact_path(entry, self.cache_root)
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"corrupt")
        opener = _Opener(self.body)
        with self.assertRaisesRegex(FetchError, "quarantined"):
            fetch_artifact(
                entry.artifact_id,
                registry_path=self.registry_path,
                root=self.cache_root,
                _opener=opener,
            )
        self.assertEqual(opener.calls, 0)
        quarantined = list((destination.parent.parent / "quarantine").iterdir())
        self.assertEqual(len(quarantined), 1)
        self.assertTrue((quarantined[0] / "model.safetensors").is_file())

    def test_redirect_handler_denies_unlisted_host_and_excess_count(self) -> None:
        handler = _RestrictedRedirectHandler(("models.example.test",), 1)
        request = type("Request", (), {"full_url": "https://models.example.test/model"})()
        with self.assertRaisesRegex(FetchError, "not registry-allowlisted"):
            handler.redirect_request(
                request,
                None,
                302,
                "found",
                {},
                "https://evil.example/model",
            )
        handler = _RestrictedRedirectHandler(("models.example.test",), 0)
        with self.assertRaisesRegex(FetchError, "exceeded"):
            handler.redirect_request(
                request,
                None,
                302,
                "found",
                {},
                "https://models.example.test/next",
            )

    def test_transport_and_write_failures_are_redacted_and_cleaned(self) -> None:
        secret = "Bearer do-not-log-this-token"
        with self.assertRaises(FetchError) as timeout_error:
            fetch_artifact(
                self.expected.artifact_id,
                registry_path=self.registry_path,
                root=self.cache_root / "timeout",
                _opener=_FailingOpener(socket.timeout(secret)),
            )
        self.assertNotIn(secret, str(timeout_error.exception))
        self.assertFalse(list((self.cache_root / "timeout").rglob(".staging-*")))

        real_open = Path.open

        def fail_partial(path, mode="r", *args, **kwargs):
            if path.name == "model.safetensors.partial" and "x" in mode:
                raise OSError("disk full " + secret)
            return real_open(path, mode, *args, **kwargs)

        with patch("pathlib.Path.open", autospec=True, side_effect=fail_partial):
            with self.assertRaises(FetchError) as write_error:
                fetch_artifact(
                    self.expected.artifact_id,
                    registry_path=self.registry_path,
                    root=self.cache_root / "write-failure",
                    _opener=_Opener(self.body),
                )
        self.assertNotIn(secret, str(write_error.exception))
        self.assertFalse(list((self.cache_root / "write-failure").rglob(".staging-*")))

    def test_downloaded_corrupt_safetensors_is_never_installed(self) -> None:
        body = b"not-a-safetensors-file"
        corrupt = ArtifactExpectation(
            artifact_id=self.expected.artifact_id,
            artifact_version=self.expected.artifact_version,
            module=self.expected.module,
            role=self.expected.role,
            architecture_profile=self.expected.architecture_profile,
            byte_size=len(body),
            sha256=hashlib.sha256(body).hexdigest(),
            manifest_sha256="f" * 64,
        )
        registry_path = write_registry(
            self.root / "corrupt-registry.json",
            registry_payload(corrupt),
        )
        corrupt_root = self.cache_root / "corrupt"
        with self.assertRaises(ArtifactIntegrityError):
            fetch_artifact(
                corrupt.artifact_id,
                registry_path=registry_path,
                root=corrupt_root,
                _opener=_Opener(body),
            )
        self.assertFalse(cached_artifact_path(load_registry(registry_path).get(corrupt.artifact_id), corrupt_root).exists())
        self.assertFalse(list(corrupt_root.rglob(".staging-*")))

    def test_local_only_registration_reports_publication_blocker_without_network(self) -> None:
        payload = registry_payload(self.expected)
        payload["artifacts"][0]["url"] = None
        payload["artifacts"][0]["allowed_redirect_hosts"] = []
        registry_path = write_registry(self.root / "local-only.json", payload)
        opener = _Opener(self.body)
        with self.assertRaisesRegex(FetchError, "owner-blocked"):
            fetch_artifact(
                self.expected.artifact_id,
                registry_path=registry_path,
                root=self.cache_root / "local-only",
                _opener=opener,
            )
        self.assertEqual(opener.calls, 0)


if __name__ == "__main__":
    unittest.main()
