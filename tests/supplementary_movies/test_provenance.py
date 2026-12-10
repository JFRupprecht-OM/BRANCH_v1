import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.supplementary_movies.catalog import (
    candidate_gate,
    expand_candidates,
    load_catalog,
    sha256_file,
)
from tools.supplementary_movies.provenance import (
    MANIFEST_FIELDS,
    prepare_provenance_bundle,
    record_generated_output,
)


def _audit(catalog):
    candidates = []
    for candidate in expand_candidates(catalog):
        gate = candidate_gate(catalog, candidate)
        candidates.append({
            **candidate,
            **gate,
            "sources_valid": True,
            "models_valid": True,
            "eligible": gate["ready"],
        })
    eligible = sum(row["eligible"] for row in candidates)
    return {
        "schema_version": "branch.supplementary-movies.audit/v1",
        "catalog_schema_version": catalog["schema_version"],
        "sources": {},
        "models": {},
        "candidates": candidates,
        "summary": {
            "source_count": 6,
            "valid_source_count": 6,
            "model_count": 4,
            "valid_model_count": 4,
            "candidate_count": 30,
            "eligible_candidate_count": eligible,
            "blocked_candidate_count": 30 - eligible,
        },
    }


class SupplementaryMovieProvenanceTests(unittest.TestCase):
    def test_bundle_has_thirty_rows_snapshots_and_actual_contrast(self):
        catalog = load_catalog()
        audit = _audit(catalog)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "movie"
            with (
                patch(
                    "tools.supplementary_movies.provenance.output_directory",
                    return_value=directory,
                ),
                patch(
                    "tools.supplementary_movies.provenance._commit",
                    return_value="a" * 40,
                ),
                patch(
                    "tools.supplementary_movies.provenance._dirty_status",
                    return_value="clean-test-fixture",
                ),
            ):
                prepared = prepare_provenance_bundle(catalog, audit)
            self.assertEqual(prepared, directory)
            provenance = (directory / "PROVENANCE.md").read_text(encoding="utf-8")
            self.assertIn("Owner-approved assumptions", provenance)
            self.assertIn("CI24", provenance)
            self.assertIn("exclusion is not verified", provenance)

            expected = {
                "PROVENANCE.md",
                "audit_report.json",
                "catalog_snapshot.json",
                "checksums.sha256",
                "movie_manifest.tsv",
                "movie_models.tsv",
                "movie_sources.tsv",
                "rendering_config.json",
                "generator_sources.json",
            }
            self.assertEqual({path.name for path in directory.iterdir()}, expected)
            self.assertEqual(
                json.loads((directory / "catalog_snapshot.json").read_text()),
                catalog,
            )
            with (directory / "movie_manifest.tsv").open(
                "r", encoding="utf-8", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(rows), 30)
            self.assertEqual(tuple(rows[0]), MANIFEST_FIELDS)
            record_generated_output(
                directory,
                "S1_v1",
                {
                    "sha256": "b" * 64,
                    "scientific_axes": "TYX",
                    "dtype": "uint8",
                    "shape": [400, 786, 412],
                    "contrast": {
                        "low": 1.0,
                        "high": 200.0,
                        "low_percentile": 1.0,
                        "high_percentile": 99.8,
                    },
                },
                command="test command",
            )
            with (directory / "movie_manifest.tsv").open(
                "r", encoding="utf-8", newline=""
            ) as stream:
                updated = list(csv.DictReader(stream, delimiter="\t"))
            row = next(
                item for item in updated
                if item["movie_id"] == "S1" and item["version"] == "v1"
            )
            self.assertEqual(row["candidate_status"], "generated_unreviewed")
            self.assertEqual(json.loads(row["contrast_limits_json"])["high"], 200.0)
            revision = directory / (
                f"generator_sources_{row['generator_sources_sha256']}.json"
            )
            self.assertTrue(revision.is_file())
            self.assertEqual(sha256_file(revision), row["generator_sources_sha256"])


class AgeRenderingProvenanceTests(unittest.TestCase):
    """The bundle records the shared viridis composite and the S7/S8 membrane mask (D63, D67, D72)."""

    def test_rendering_config_and_provenance_record_the_shared_age_composite(self):
        catalog = load_catalog()
        audit = _audit(catalog)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "movie"
            with (
                patch(
                    "tools.supplementary_movies.provenance.output_directory",
                    return_value=directory,
                ),
                patch(
                    "tools.supplementary_movies.provenance._commit",
                    return_value="a" * 40,
                ),
                patch(
                    "tools.supplementary_movies.provenance._dirty_status",
                    return_value="clean-test-fixture",
                ),
            ):
                prepare_provenance_bundle(catalog, audit)
            rendering = json.loads((directory / "rendering_config.json").read_text(encoding="utf-8"))
            self.assertEqual(rendering["age_colormap"], "viridis_256_rint_u8_nearest_v1")
            self.assertEqual(
                rendering["age_colormap_table_sha256"],
                "18545f7c72a02f02a54f2e3f6ff9dcf357e0190ab9117a1f8fae44c6eaf179e0",
            )
            self.assertEqual(rendering["age_composite"], "branch.age.visualization.compose_age_membrane_rgb")
            self.assertEqual(rendering["age_composite_profile"], "branch.age.membrane-composite/v1")
            self.assertEqual(rendering["s7_s8_age_support"], "promoted_seg_membrane_mask")
            self.assertEqual(rendering["s10_age_support"], "promoted_seg_membrane_mask")
            self.assertEqual(
                rendering["membrane_mask_rule"],
                "seg-default probability > release-record threshold, not skeletonized",
            )
            self.assertEqual(rendering["s9_age_colormap"], "canonical_branch_age_rgb_ramp")
            self.assertEqual(rendering["s9_age_support"], "age_validity_only")
            self.assertEqual(rendering["age_overlay_max_alpha"], 0.32)
            sources = json.loads((directory / "generator_sources.json").read_text(encoding="utf-8"))
            self.assertIn("src/branch/age/visualization.py", [item["path"] for item in sources["files"]])
            # The S10 compositor and the stack writer moved into src/ on
            # 2026-10-30; their bytes are what renders, so they are hashed too.
            for moved in ("src/branch/presentation/overall_dynamics.py", "src/branch/shared/tiff.py"):
                self.assertIn(moved, [item["path"] for item in sources["files"]])
            provenance = (directory / "PROVENANCE.md").read_text(encoding="utf-8")
            for phrase in ("S7_v2", "S7_v3", "(D72)", "viridis over the seg-default membrane mask"):
                self.assertIn(phrase, provenance)
            self.assertNotIn("membership remains unresolved for CI23", provenance)
            with (directory / "movie_manifest.tsv").open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            status = {f"{row['movie_id']}_{row['version']}": row["training_exclusion_status"] for row in rows}
            for candidate_id in ("S3_v3", "S7_v2", "S7_v3", "S9_v3"):
                self.assertEqual(status[candidate_id], "passed_with_owner_assumption", candidate_id)


if __name__ == "__main__":
    unittest.main()
