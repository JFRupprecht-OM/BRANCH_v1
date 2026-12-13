from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from branch.models.importing import import_snapshot, parse_checksums
from branch.models.promotion import PromotionRecord
from branch.models.registry import load_registry
from models.fixtures import expectation, synthetic_manifest, write_artifact, write_registry
from models.test_importing import ALIAS, promoted_registry
from tools.zenodo_models import build as build_module
from tools.zenodo_models.build import (
    LICENSE_TEXT_FILE,
    LICENSE_TEXT_SHA256,
    MANUSCRIPT_AUTHORS,
    SnapshotBuildError,
    build_snapshot,
)

RECORD = {
    "schema_version": "synthetic-record",
    "model_contract": {"input_channels": 1},
    "inference_contract": {"runtime_profile": "synthetic_runtime_v1", "tile_size_px": 256},
    "postprocessing_contract": {"threshold": 0.5},
    "provenance": {"source_checkpoint_path": "synthetic/model.pth"},
    "validation": {"case_count": 3},
    "remaining_risks": ["Synthetic risk statement."],
    "publication": {"remote_publication": "owner_blocked", "url": None},
}


class ZenodoSnapshotBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        tensors = {"weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
        manifest = synthetic_manifest(tensors)
        source = write_artifact(self.root / "source.safetensors", manifest, tensors)
        self.model_bytes = source.read_bytes()
        self.expected = expectation(source, manifest)
        self.record_bytes = (json.dumps(RECORD, indent=2, sort_keys=True) + "\n").encode("utf-8")
        config = self.root / "config"
        (config / "model_releases").mkdir(parents=True)
        (config / "model_releases" / "synthetic.json").write_bytes(self.record_bytes)
        self.registry_path = write_registry(
            config / "model_registry.json", promoted_registry(self.expected, self.record_bytes)
        )
        entry = load_registry(self.registry_path).get(ALIAS)
        self.cache = self.root / "cache"
        target = self.cache / "registry" / entry.artifact_id / entry.sha256 / "model.safetensors"
        target.parent.mkdir(parents=True)
        target.write_bytes(self.model_bytes)

        def fake_loader(alias, *, registry_path=None):
            registry = load_registry(registry_path)
            row = registry.get(alias)
            path = registry.path.parent / row.release_record
            return PromotionRecord(
                entry=row, path=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), record=RECORD
            )

        self.loader = patch.object(build_module, "load_promotion_record", side_effect=fake_loader)
        self.loader.start()

    def tearDown(self) -> None:
        self.loader.stop()
        self.temporary.cleanup()

    def _build(self, output: Path) -> dict:
        return build_snapshot(
            output,
            release_date="20261029",
            registry_path=self.registry_path,
            model_root=self.cache,
            aliases=(ALIAS,),
        )

    def test_snapshot_layout_checksums_and_byte_copies(self) -> None:
        payload = self._build(self.root / "out")
        archive_path = Path(payload["zip_path"])
        self.assertRegex(archive_path.name, r"^zenodo_branch_models_20261029_[0-9a-f]{8}\.zip$")
        self.assertEqual(payload["sha256"], hashlib.sha256(archive_path.read_bytes()).hexdigest())
        self.assertEqual(payload["md5"], hashlib.md5(archive_path.read_bytes()).hexdigest())
        top = "zenodo_branch_models_20261029"
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            self.assertEqual(
                sorted(names),
                sorted(
                    f"{top}/{name}"
                    for name in (
                        "LICENSE",
                        "README.md",
                        "SHA256SUMS.txt",
                        f"models/{ALIAS}/README.md",
                        f"models/{ALIAS}/model.safetensors",
                        f"models/{ALIAS}/release_record.json",
                        f"models/{ALIAS}/runtime_specification.json",
                    )
                ),
            )
            self.assertTrue(all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist()))
            self.assertEqual(archive.read(f"{top}/models/{ALIAS}/model.safetensors"), self.model_bytes)
            self.assertEqual(archive.read(f"{top}/models/{ALIAS}/release_record.json"), self.record_bytes)
            sums = parse_checksums(archive.read(f"{top}/SHA256SUMS.txt"))
            for name in names:
                relative = name.split("/", 1)[1]
                if relative != "SHA256SUMS.txt":
                    self.assertEqual(sums[relative], hashlib.sha256(archive.read(name)).hexdigest())
            runtime = json.loads(archive.read(f"{top}/models/{ALIAS}/runtime_specification.json"))
            self.assertEqual(
                set(runtime["blocks"]), {"model_contract", "inference_contract", "postprocessing_contract"}
            )
            self.assertEqual(runtime["release_record_sha256"], hashlib.sha256(self.record_bytes).hexdigest())
            card = archive.read(f"{top}/models/{ALIAS}/README.md").decode("utf-8")
            self.assertIn("Synthetic risk statement.", card)
            self.assertIn("owner_blocked", card)
            licence = archive.read(f"{top}/LICENSE").decode("utf-8")
            self.assertIn("Copyright (c) 2026 Marc-Eric Perrin", licence)
            self.assertIn("Attribution-NonCommercial 4.0 International", licence)
        sidecar = json.loads(Path(payload["sidecar_path"]).read_text(encoding="utf-8"))
        self.assertEqual(sidecar["sha256"], payload["sha256"])

    def test_rebuild_is_byte_identical_and_never_overwrites(self) -> None:
        first = self._build(self.root / "first")
        second = self._build(self.root / "second")
        self.assertEqual(first["sha256"], second["sha256"])
        with self.assertRaisesRegex(SnapshotBuildError, "already exists"):
            self._build(self.root / "first")
        self.assertFalse(list((self.root / "first").glob("*.partial")))

    def test_built_snapshot_round_trips_through_import(self) -> None:
        payload = self._build(self.root / "out")
        empty_cache = self.root / "empty-cache"
        result = import_snapshot(payload["zip_path"], registry_path=self.registry_path, root=empty_cache)
        self.assertEqual([item.status for item in result], ["installed"])
        self.assertEqual(result[0].path.read_bytes(), self.model_bytes)

    def test_changed_cache_bytes_stop_the_build(self) -> None:
        entry = load_registry(self.registry_path).get(ALIAS)
        target = self.cache / "registry" / entry.artifact_id / entry.sha256 / "model.safetensors"
        tampered = bytearray(self.model_bytes)
        tampered[-1] ^= 0x01
        target.write_bytes(bytes(tampered))
        with self.assertRaises(Exception):
            self._build(self.root / "out")
        self.assertFalse(list((self.root / "out").glob("*.zip")))

    def test_output_inside_the_model_cache_is_refused(self) -> None:
        with self.assertRaisesRegex(SnapshotBuildError, "inside the model cache"):
            self._build(self.cache / "snapshots")

    def test_invalid_release_date_is_refused(self) -> None:
        for value in ("2026-10-29", "20261329", "20260230"):
            with self.subTest(value=value):
                with self.assertRaises((SnapshotBuildError, ValueError)):
                    build_snapshot(self.root / "out", release_date=value, registry_path=self.registry_path)


class ZenodoSnapshotConstantsTests(unittest.TestCase):
    def test_vendored_licence_text_matches_the_pinned_digest(self) -> None:
        self.assertEqual(hashlib.sha256(LICENSE_TEXT_FILE.read_bytes()).hexdigest(), LICENSE_TEXT_SHA256)

    def test_licensor_list_matches_the_manuscript_authors(self) -> None:
        # The manuscript is not part of this repository. Point the variable at
        # the live draft's main .tex file to run this check; it is only read.
        location = os.environ.get("BRANCH_MANUSCRIPT_TEX", "").strip()
        if not location:
            self.skipTest("BRANCH_MANUSCRIPT_TEX is not set")
        manuscript = Path(location)
        if not manuscript.is_file():
            self.skipTest(f"BRANCH_MANUSCRIPT_TEX does not name a file: {location}")
        text = manuscript.read_text(encoding="utf-8")
        authors = tuple(name.rstrip("*").strip() for name in re.findall(r"\\author\{([^}]*)\}", text))
        self.assertEqual(authors, MANUSCRIPT_AUTHORS)


if __name__ == "__main__":
    unittest.main()
