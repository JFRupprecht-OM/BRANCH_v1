from __future__ import annotations

import contextlib
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import torch

from branch.models.cache import cached_artifact_path
from branch.models.cli import main
from branch.models.errors import ArtifactIntegrityError, RegistryError, SnapshotImportError
from branch.models.importing import import_snapshot, parse_checksums
from branch.models.registry import load_registry
from models.fixtures import (
    expectation,
    registry_payload,
    synthetic_manifest,
    write_artifact,
    write_registry,
)

ALIAS = "synthetic-default"
TOP = "zenodo_branch_models_20261029"
RECORD = b'{"schema_version": "synthetic-record"}\n'


def promoted_registry(expected, record_bytes: bytes = RECORD) -> dict:
    payload = registry_payload(expected)
    row = payload["artifacts"][0]
    row["lifecycle"]["scientifically_promoted"] = True
    row["production_alias"] = ALIAS
    row["release_record"] = "model_releases/synthetic.json"
    row["release_record_sha256"] = hashlib.sha256(record_bytes).hexdigest()
    row["url"] = None
    row["allowed_redirect_hosts"] = []
    return payload


def snapshot_files(model_bytes: bytes, record_bytes: bytes = RECORD) -> dict[str, bytes]:
    base = f"models/{ALIAS}"
    return {
        "README.md": b"# synthetic snapshot\n",
        "LICENSE": b"synthetic licence\n",
        f"{base}/model.safetensors": model_bytes,
        f"{base}/release_record.json": record_bytes,
        f"{base}/runtime_specification.json": b"{}\n",
        f"{base}/README.md": b"# synthetic model\n",
    }


def checksums(files: dict[str, bytes]) -> bytes:
    return "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    ).encode("utf-8")


def write_zip(path: Path, files: dict[str, bytes], sums: bytes | None = None, extra: dict[str, bytes] | None = None) -> Path:
    members = dict(files)
    members["SHA256SUMS.txt"] = checksums(files) if sums is None else sums
    members.update(extra or {})
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(members):
            arcname = name if name.startswith(("../", "/")) else f"{TOP}/{name}"
            archive.writestr(arcname, members[name])
    return path


def write_folder(parent: Path, files: dict[str, bytes]) -> Path:
    top = parent / TOP
    members = dict(files)
    members["SHA256SUMS.txt"] = checksums(files)
    for name, payload in members.items():
        target = top / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return top


class ImportSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        tensors = {"weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
        manifest = synthetic_manifest(tensors)
        source = write_artifact(self.root / "source.safetensors", manifest, tensors)
        self.model_bytes = source.read_bytes()
        self.expected = expectation(source, manifest)
        self.registry_path = write_registry(self.root / "registry.json", promoted_registry(self.expected))
        self.cache = self.root / "cache"
        self.files = snapshot_files(self.model_bytes)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _import(self, snapshot, root=None):
        return import_snapshot(snapshot, registry_path=self.registry_path, root=root or self.cache)

    def test_zip_snapshot_installs_exact_bytes_and_is_idempotent(self) -> None:
        archive = write_zip(self.root / "snapshot.zip", self.files)
        first = self._import(archive)
        self.assertEqual([item.status for item in first], ["installed"])
        self.assertEqual(first[0].alias, ALIAS)
        entry = load_registry(self.registry_path).get(ALIAS)
        self.assertEqual(cached_artifact_path(entry, self.cache).read_bytes(), self.model_bytes)
        second = self._import(archive)
        self.assertEqual([item.status for item in second], ["already_present"])
        self.assertFalse(list(self.cache.rglob(".staging-*")))
        self.assertFalse(list(self.cache.rglob("*.lock")))

    def test_extracted_folder_snapshot_installs(self) -> None:
        folder = write_folder(self.root / "extracted", self.files)
        result = self._import(folder)
        self.assertEqual([item.status for item in result], ["installed"])

    def test_model_bytes_that_disagree_with_registry_are_never_installed(self) -> None:
        tampered = bytearray(self.model_bytes)
        tampered[-1] ^= 0x01
        files = snapshot_files(bytes(tampered))
        # The checksum file claims the registry digest, so only the streamed hash can catch it.
        sums = checksums(files).replace(
            hashlib.sha256(bytes(tampered)).hexdigest().encode(), self.expected.sha256.encode()
        )
        archive = write_zip(self.root / "tampered.zip", files, sums=sums)
        with self.assertRaises(ArtifactIntegrityError):
            self._import(archive)
        entry = load_registry(self.registry_path).get(ALIAS)
        self.assertFalse(cached_artifact_path(entry, self.cache).exists())
        self.assertFalse(list(self.cache.rglob(".staging-*")))

    def test_checksum_file_that_names_other_model_bytes_is_refused_before_install(self) -> None:
        tampered = bytearray(self.model_bytes)
        tampered[-1] ^= 0x01
        archive = write_zip(self.root / "tampered.zip", snapshot_files(bytes(tampered)))
        with self.assertRaisesRegex(SnapshotImportError, "differs from the registry SHA-256"):
            self._import(archive)
        self.assertFalse(self.cache.exists())

    def test_text_member_failing_its_checksum_is_refused(self) -> None:
        sums = checksums(self.files)
        files = dict(self.files)
        files["README.md"] = b"# changed after hashing\n"
        archive = write_zip(self.root / "readme.zip", files, sums=sums)
        with self.assertRaisesRegex(SnapshotImportError, "fails its SHA256SUMS.txt entry"):
            self._import(archive)

    def test_release_record_other_than_registry_pinned_is_refused(self) -> None:
        archive = write_zip(self.root / "record.zip", snapshot_files(self.model_bytes, b'{"other": 1}\n'))
        with self.assertRaisesRegex(SnapshotImportError, "release record"):
            self._import(archive)

    def test_unsafe_unexpected_and_unlisted_members_are_refused(self) -> None:
        cases = {
            "traversal": {"../evil.txt": b"x"},
            "unexpected": {"notes.txt": b"x"},
        }
        for label, extra in cases.items():
            with self.subTest(label=label):
                files = dict(self.files)
                files.update({key: value for key, value in extra.items() if not key.startswith("../")})
                archive = write_zip(
                    self.root / f"{label}.zip",
                    files,
                    extra={key: value for key, value in extra.items() if key.startswith("../")},
                )
                with self.assertRaises(SnapshotImportError):
                    self._import(archive)
        unlisted = write_zip(
            self.root / "unlisted.zip",
            self.files,
            sums=checksums({k: v for k, v in self.files.items() if k != "LICENSE"}),
        )
        with self.assertRaisesRegex(SnapshotImportError, "disagrees"):
            self._import(unlisted)

    def test_unknown_alias_folder_is_refused_by_registry(self) -> None:
        files = {
            name.replace(ALIAS, "unknown-default"): payload for name, payload in self.files.items()
        }
        archive = write_zip(self.root / "unknown.zip", files)
        with self.assertRaises(RegistryError):
            self._import(archive)

    def test_conflicting_cached_artifact_is_quarantined(self) -> None:
        entry = load_registry(self.registry_path).get(ALIAS)
        destination = cached_artifact_path(entry, self.cache)
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"corrupt")
        archive = write_zip(self.root / "snapshot.zip", self.files)
        with self.assertRaisesRegex(SnapshotImportError, "quarantined"):
            self._import(archive)
        quarantined = list((destination.parent.parent / "quarantine").iterdir())
        self.assertEqual(len(quarantined), 1)

    def test_dirty_converter_artifact_is_not_installed(self) -> None:
        tensors = {"weight": torch.ones((2, 2), dtype=torch.float32)}
        manifest = deepcopy(synthetic_manifest(tensors))
        manifest["conversion"]["converter_clean"] = False
        source = write_artifact(self.root / "dirty.safetensors", manifest, tensors)
        expected = expectation(source, manifest)
        registry_path = write_registry(self.root / "dirty-registry.json", promoted_registry(expected))
        archive = write_zip(self.root / "dirty.zip", snapshot_files(source.read_bytes()))
        with self.assertRaisesRegex(RegistryError, "dirty converter"):
            import_snapshot(archive, registry_path=registry_path, root=self.cache)
        entry = load_registry(registry_path).get(ALIAS)
        self.assertFalse(cached_artifact_path(entry, self.cache).exists())

    def test_missing_requested_alias_is_refused(self) -> None:
        archive = write_zip(self.root / "snapshot.zip", self.files)
        with self.assertRaisesRegex(SnapshotImportError, "does not contain"):
            import_snapshot(archive, registry_path=self.registry_path, root=self.cache, aliases=["age-default"])

    def test_checksum_parser_is_strict(self) -> None:
        digest = "0" * 64
        self.assertEqual(parse_checksums(f"{digest}  a/b.txt\n".encode()), {"a/b.txt": digest})
        for bad in (
            f"{digest}  a/b.txt".encode(),
            f"{digest}  a/b.txt\r\n".encode(),
            f"{digest} a/b.txt\n".encode(),
            f"{digest}  ../b.txt\n".encode(),
            f"{digest}  a\\b.txt\n".encode(),
            f"{digest}  a.txt\n{digest}  a.txt\n".encode(),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(SnapshotImportError):
                    parse_checksums(bad)

    def test_cli_import_snapshot_reports_installed_artifacts(self) -> None:
        archive = write_zip(self.root / "snapshot.zip", self.files)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(
                [
                    "--registry", str(self.registry_path),
                    "--model-root", str(self.cache),
                    "import-snapshot", str(archive),
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload[0]["status"], "installed")
        self.assertEqual(payload[0]["alias"], ALIAS)


if __name__ == "__main__":
    unittest.main()
