from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch

from branch.models.cache import cached_artifact_path, resolve_cached_artifact
from branch.models.errors import RegistryError
from branch.models.registry import load_registry
from models.fixtures import (
    expectation,
    registry_payload,
    synthetic_manifest,
    write_artifact,
    write_registry,
)


class RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        tensors = {"weight": torch.ones((1, 1), dtype=torch.float32)}
        self.manifest = synthetic_manifest(tensors)
        self.source = write_artifact(self.root / "source.safetensors", self.manifest, tensors)
        self.expected = expectation(self.source, self.manifest)
        self.payload = registry_payload(self.expected)
        self.registry_path = write_registry(self.root / "registry.json", self.payload)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_valid_registry_and_exact_cache_resolution(self) -> None:
        registry = load_registry(self.registry_path)
        entry = registry.get(self.expected.artifact_id)
        cache_root = self.root / "models"
        destination = cached_artifact_path(entry, cache_root)
        destination.parent.mkdir(parents=True)
        destination.write_bytes(self.source.read_bytes())
        resolved, verified = resolve_cached_artifact(
            entry.artifact_id,
            registry_path=self.registry_path,
            root=cache_root,
        )
        self.assertEqual(resolved.path, destination.resolve())
        self.assertEqual(verified.sha256, entry.sha256)

    def test_registry_rejects_unknown_non_https_and_invalid_lifecycle(self) -> None:
        unknown = deepcopy(self.payload)
        unknown["artifacts"][0]["surprise"] = True
        path = write_registry(self.root / "unknown.json", unknown)
        with self.assertRaisesRegex(RegistryError, "unknown field"):
            load_registry(path)

        non_https = deepcopy(self.payload)
        non_https["artifacts"][0]["url"] = "http://models.example.test/model.safetensors"
        path = write_registry(self.root / "http.json", non_https)
        with self.assertRaisesRegex(RegistryError, "HTTPS"):
            load_registry(path)

        lifecycle = deepcopy(self.payload)
        lifecycle["artifacts"][0]["lifecycle"]["converted"] = False
        path = write_registry(self.root / "lifecycle.json", lifecycle)
        with self.assertRaisesRegex(RegistryError, "conversion-validated"):
            load_registry(path)

    def test_registry_rejects_alias_without_scientific_promotion(self) -> None:
        invalid = deepcopy(self.payload)
        invalid["artifacts"][0]["production_alias"] = "production-model"
        path = write_registry(self.root / "alias.json", invalid)
        with self.assertRaisesRegex(RegistryError, "production_alias"):
            load_registry(path)

    def test_promoted_local_only_entry_resolves_by_alias(self) -> None:
        promoted = deepcopy(self.payload)
        entry = promoted["artifacts"][0]
        entry["lifecycle"]["scientifically_promoted"] = True
        entry["production_alias"] = "seg-default"
        entry["release_record"] = "model_releases/synthetic.json"
        entry["release_record_sha256"] = "f" * 64
        entry["url"] = None
        entry["allowed_redirect_hosts"] = []
        path = write_registry(self.root / "promoted-local.json", promoted)
        registry = load_registry(path)
        self.assertEqual(registry.get("seg-default").artifact_id, self.expected.artifact_id)
        self.assertIsNone(registry.get("seg-default").url)

    def test_release_record_path_and_alias_collisions_are_rejected(self) -> None:
        promoted = deepcopy(self.payload)
        entry = promoted["artifacts"][0]
        entry["lifecycle"]["scientifically_promoted"] = True
        entry["production_alias"] = "seg-default"
        entry["release_record"] = "../escape.json"
        entry["release_record_sha256"] = "f" * 64
        path = write_registry(self.root / "escaping-record.json", promoted)
        with self.assertRaisesRegex(RegistryError, "safe relative"):
            load_registry(path)

        collision = deepcopy(promoted)
        collision["artifacts"][0]["release_record"] = "model_releases/synthetic.json"
        collision["artifacts"].append(deepcopy(collision["artifacts"][0]))
        collision["artifacts"][1]["artifact_id"] = "seg-default"
        collision["artifacts"][1]["production_alias"] = "other-default"
        path = write_registry(self.root / "alias-collision.json", collision)
        with self.assertRaisesRegex(RegistryError, "collide"):
            load_registry(path)

    def test_disabled_and_unregistered_entries_are_not_resolved(self) -> None:
        disabled = deepcopy(self.payload)
        disabled["artifacts"][0]["lifecycle"]["disabled"] = True
        path = write_registry(self.root / "disabled.json", disabled)
        with self.assertRaisesRegex(RegistryError, "disabled"):
            resolve_cached_artifact(
                self.expected.artifact_id,
                registry_path=path,
                root=self.root / "cache",
            )

        unregistered = registry_payload(self.expected, registered=False)
        path = write_registry(self.root / "unregistered.json", unregistered)
        with self.assertRaisesRegex(RegistryError, "not registered"):
            resolve_cached_artifact(
                self.expected.artifact_id,
                registry_path=path,
                root=self.root / "cache",
            )

    def test_registered_cache_rejects_dirty_converter_manifest(self) -> None:
        dirty = dict(self.manifest)
        dirty["conversion"] = dict(dirty["conversion"])
        dirty["conversion"]["converter_clean"] = False
        source = write_artifact(self.root / "dirty.safetensors", dirty, {"weight": torch.ones((1, 1))})
        expected = expectation(source, dirty)
        registry_path = write_registry(self.root / "dirty-registry.json", registry_payload(expected))
        entry = load_registry(registry_path).get(expected.artifact_id)
        destination = cached_artifact_path(entry, self.root / "dirty-cache")
        destination.parent.mkdir(parents=True)
        destination.write_bytes(source.read_bytes())
        with self.assertRaisesRegex(RegistryError, "dirty converter"):
            resolve_cached_artifact(
                expected.artifact_id,
                registry_path=registry_path,
                root=self.root / "dirty-cache",
            )

if __name__ == "__main__":
    unittest.main()
