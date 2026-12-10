from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from branch.models.artifact import ArtifactExpectation, ArtifactLimits, inspect_artifact
from branch.models.errors import ArtifactIntegrityError
from branch.models.manifest import canonical_manifest_json, manifest_sha256
from models.fixtures import expectation, synthetic_manifest, write_artifact


class ArtifactReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.tensors = {
            "bias": torch.tensor([1.5], dtype=torch.float32),
            "counter": torch.tensor(3, dtype=torch.int64),
        }
        self.manifest = synthetic_manifest(self.tensors)
        self.path = write_artifact(self.root / "model.safetensors", self.manifest, self.tensors)
        self.expected = expectation(self.path, self.manifest)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_verified_read_materializes_exact_cpu_tensors(self) -> None:
        artifact = inspect_artifact(
            self.path,
            expectation=self.expected,
            load_tensors=True,
        )
        self.assertEqual(artifact.manifest, self.manifest)
        self.assertEqual(set(artifact.tensors), set(self.tensors))
        for key in self.tensors:
            self.assertTrue(torch.equal(artifact.tensors[key], self.tensors[key]))
            self.assertEqual(artifact.tensors[key].device.type, "cpu")

    def test_file_and_manifest_digest_mismatch_are_rejected(self) -> None:
        wrong_file = ArtifactExpectation(**{**self.expected.__dict__, "sha256": "f" * 64})
        with self.assertRaisesRegex(ArtifactIntegrityError, "SHA-256 mismatch"):
            inspect_artifact(self.path, expectation=wrong_file)
        wrong_manifest = ArtifactExpectation(
            **{**self.expected.__dict__, "manifest_sha256": "f" * 64}
        )
        with self.assertRaisesRegex(ArtifactIntegrityError, "manifest SHA-256 mismatch"):
            inspect_artifact(self.path, expectation=wrong_manifest)

    def test_corrupt_header_and_limit_are_rejected_before_tensor_load(self) -> None:
        corrupt = self.root / "corrupt.safetensors"
        corrupt.write_bytes(self.path.read_bytes())
        with corrupt.open("r+b") as stream:
            stream.write((2**63).to_bytes(8, "little"))
        corrupt_expectation = ArtifactExpectation(
            **{
                **self.expected.__dict__,
                "sha256": hashlib.sha256(corrupt.read_bytes()).hexdigest(),
            }
        )
        with self.assertRaisesRegex(ArtifactIntegrityError, "header length"):
            inspect_artifact(corrupt, expectation=corrupt_expectation)
        with self.assertRaisesRegex(ArtifactIntegrityError, "header length"):
            inspect_artifact(
                self.path,
                expectation=self.expected,
                limits=ArtifactLimits(maximum_header_bytes=8),
            )

    def test_embedded_digest_and_state_count_are_enforced(self) -> None:
        canonical = canonical_manifest_json(self.manifest)
        bad_digest = self.root / "bad-digest.safetensors"
        save_file(
            self.tensors,
            str(bad_digest),
            metadata={
                "branch.manifest": canonical,
                "branch.manifest_sha256": "f" * 64,
            },
        )
        bad_expected = ArtifactExpectation(
            **{
                **self.expected.__dict__,
                "byte_size": bad_digest.stat().st_size,
                "sha256": hashlib.sha256(bad_digest.read_bytes()).hexdigest(),
            }
        )
        with self.assertRaisesRegex(ArtifactIntegrityError, "embedded manifest digest"):
            inspect_artifact(bad_digest, expectation=bad_expected)

        wrong_count = deepcopy(self.manifest)
        wrong_count["state_entry_count"] = 3
        count_path = write_artifact(self.root / "bad-count.safetensors", wrong_count, self.tensors)
        with self.assertRaisesRegex(ArtifactIntegrityError, "expects 3 tensors"):
            inspect_artifact(count_path, expectation=expectation(count_path, wrong_count))


if __name__ == "__main__":
    unittest.main()
