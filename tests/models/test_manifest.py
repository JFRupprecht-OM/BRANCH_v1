from __future__ import annotations

from copy import deepcopy
import json
import unittest

import torch

from branch.models.errors import ManifestError
from branch.models.manifest import (
    canonical_manifest_json,
    manifest_sha256,
    parse_canonical_manifest,
    validate_manifest,
)
from models.fixtures import synthetic_manifest


class ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = synthetic_manifest({"weight": torch.ones((1, 1), dtype=torch.float32)})

    def test_canonical_round_trip_and_digest(self) -> None:
        text = canonical_manifest_json(self.manifest)
        self.assertEqual(parse_canonical_manifest(text, maximum_bytes=100_000), self.manifest)
        self.assertEqual(len(manifest_sha256(self.manifest)), 64)
        self.assertNotIn(": ", text)
        self.assertNotIn(", ", text)

    def test_unknown_and_missing_fields_are_rejected(self) -> None:
        unknown = deepcopy(self.manifest)
        unknown["surprise"] = True
        with self.assertRaisesRegex(ManifestError, "unknown field"):
            validate_manifest(unknown)
        missing = deepcopy(self.manifest)
        del missing["source"]
        with self.assertRaisesRegex(ManifestError, "missing field"):
            validate_manifest(missing)

    def test_noncanonical_and_duplicate_json_are_rejected(self) -> None:
        pretty = json.dumps(self.manifest, sort_keys=True, indent=2)
        with self.assertRaisesRegex(ManifestError, "not canonical"):
            parse_canonical_manifest(pretty, maximum_bytes=100_000)
        with self.assertRaisesRegex(ManifestError, "duplicate key"):
            parse_canonical_manifest(
                '{"schema_version":"branch.inference-artifact/v1","schema_version":"duplicate"}',
                maximum_bytes=100_000,
            )

    def test_nonfinite_and_oversized_metadata_are_rejected(self) -> None:
        nonfinite = deepcopy(self.manifest)
        nonfinite["scientific_contract"]["fixture_kind"]["value"] = float("nan")
        with self.assertRaisesRegex(ManifestError, "NaN"):
            validate_manifest(nonfinite)
        text = canonical_manifest_json(self.manifest)
        with self.assertRaisesRegex(ManifestError, "exceeds"):
            parse_canonical_manifest(text, maximum_bytes=10)

    def test_provenance_classification_is_closed(self) -> None:
        invalid = deepcopy(self.manifest)
        invalid["scientific_contract"]["fixture_kind"]["classification"] = "assumed"
        with self.assertRaisesRegex(ManifestError, "classification"):
            validate_manifest(invalid)

    def test_dirty_development_manifest_is_valid_but_not_a_release_claim(self) -> None:
        development = deepcopy(self.manifest)
        development["conversion"]["converter_clean"] = False
        self.assertFalse(validate_manifest(development)["conversion"]["converter_clean"])


if __name__ == "__main__":
    unittest.main()
