from copy import deepcopy
import unittest

from tools.supplementary_movies.catalog import (
    CatalogError,
    TrainingExclusionError,
    candidate_gate,
    expand_candidates,
    load_catalog,
    require_candidate_ready,
    resolve_repository_path,
    select_candidate,
)


class SupplementaryMovieCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.candidates = expand_candidates(cls.catalog)

    def test_catalog_expands_to_thirty_unique_deterministic_candidates(self):
        self.assertEqual(len(self.candidates), 30)
        self.assertEqual(len({row["candidate_id"] for row in self.candidates}), 30)
        self.assertEqual(len({row["output_filename"] for row in self.candidates}), 30)
        self.assertEqual(self.candidates[0]["candidate_id"], "S1_v1")
        self.assertEqual(self.candidates[-1]["candidate_id"], "S10_v3")
        self.assertEqual(
            select_candidate(self.catalog, "s9", "V2")["sources"],
            ["CI24", "CIV06"],
        )

    def test_versions_are_distinct_biological_acquisitions(self):
        for movie in (f"S{index}" for index in range(1, 11)):
            rows = [row for row in self.candidates if row["movie"] == movie]
            self.assertEqual(len(rows), 3)
            if movie == "S9":
                self.assertEqual(len({row["sources"][0] for row in rows}), 3)
                self.assertEqual(len({row["sources"][1] for row in rows}), 3)
            else:
                self.assertEqual(len({row["sources"][0] for row in rows}), 3)

    def test_every_candidate_passes_the_training_gate_under_the_recorded_owner_assumptions(self):
        ready = {
            row["candidate_id"]
            for row in self.candidates
            if candidate_gate(self.catalog, row)["ready"]
        }
        self.assertEqual(ready, {row["candidate_id"] for row in self.candidates})
        assumed = {f"{movie}_{version}" for movie in ("S3", "S7", "S9") for version in ("v2", "v3")}
        for candidate_id in ready:
            movie, version = candidate_id.split("_", 1)
            gate = candidate_gate(
                self.catalog, select_candidate(self.catalog, movie, version)
            )
            if candidate_id in assumed:
                expected = "passed_with_owner_assumption"
            else:
                expected = "not_applicable" if movie in ("S1", "S2") else "passed"
            self.assertEqual(gate["training_exclusion_status"], expected)

    def test_age_exclusion_passes_by_synthetic_training_construction(self):
        for source in self.catalog["sources"].values():
            exclusion = source["model_exclusions"]["age-default"]
            self.assertEqual(
                exclusion["status"],
                "pass_by_construction",
            )
            self.assertEqual(
                exclusion["evidence"],
                "Pass — experimental source excluded by construction because the promoted AGE model was trained on synthetic stacks.",
            )

    def test_unresolved_training_exclusion_is_a_hard_gate(self):
        catalog = deepcopy(self.catalog)
        catalog["sources"]["CI23"]["model_exclusions"]["seg-default"]["status"] = "unresolved"
        for movie in ("S3", "S7", "S9"):
            candidate = select_candidate(catalog, movie, "v3")
            with self.assertRaisesRegex(
                TrainingExclusionError, "TRAINING EXCLUSION NOT YET VERIFIED"
            ):
                require_candidate_ready(catalog, candidate)

    def test_owner_assumption_passes_but_preserves_doubt(self):
        candidate = select_candidate(self.catalog, "S3", "v2")
        gate = candidate_gate(self.catalog, candidate)
        self.assertTrue(gate["ready"])
        self.assertEqual(gate["training_exclusion_status"], "passed_with_owner_assumption")
        self.assertEqual(gate["assumed"], ["CI24:seg-default"])
        self.assertIn("Membership remains unverified", gate["evidence"][0]["evidence"])
        require_candidate_ready(self.catalog, candidate)

    def test_s7_and_s8_use_the_seg_default_mask_and_ci23_is_owner_assumed_by_d72(self):
        models = {spec["movie"]: spec["models"] for spec in self.catalog["movie_specs"]}
        self.assertEqual(models["S7"], ["seg-default", "age-default"])
        self.assertEqual(models["S8"], ["seg-default", "age-default"])
        exclusion = self.catalog["sources"]["CI23"]["model_exclusions"]["seg-default"]
        self.assertEqual(exclusion["status"], "owner_assumed_excluded")
        self.assertIn("(D72)", exclusion["evidence"])
        self.assertIn("Membership remains unverified", exclusion["evidence"])
        gate = candidate_gate(self.catalog, select_candidate(self.catalog, "S7", "v3"))
        self.assertTrue(gate["ready"])
        self.assertEqual(gate["training_exclusion_status"], "passed_with_owner_assumption")
        self.assertEqual(gate["assumed"], ["CI23:seg-default"])
        gate = candidate_gate(self.catalog, select_candidate(self.catalog, "S7", "v2"))
        self.assertEqual(gate["assumed"], ["CI24:seg-default"])
        self.assertEqual(
            candidate_gate(self.catalog, select_candidate(self.catalog, "S7", "v1"))[
                "training_exclusion_status"
            ],
            "passed",
        )
        for version in ("v1", "v2", "v3"):
            gate = candidate_gate(self.catalog, select_candidate(self.catalog, "S8", version))
            self.assertEqual(gate["training_exclusion_status"], "passed")

    def test_verified_inclusion_rejects_candidate(self):
        catalog = deepcopy(self.catalog)
        catalog["sources"]["CI25"]["model_exclusions"]["bud-default"]["status"] = (
            "verified_included"
        )
        candidate = select_candidate(catalog, "S5", "v1")
        gate = candidate_gate(catalog, candidate)
        self.assertFalse(gate["ready"])
        self.assertEqual(gate["included"], ["CI25:bud-default"])
        with self.assertRaisesRegex(TrainingExclusionError, "VERIFIED INCLUDED"):
            require_candidate_ready(catalog, candidate)

    def test_optional_display_keys_are_validated(self):
        import json
        import tempfile
        from pathlib import Path

        def load_with(**display):
            payload = deepcopy(self.catalog)
            payload["display"].update(display)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "catalog.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                return load_catalog(path)

        loaded = load_with(membrane_opacity=0.5, track_style="branch_colors")
        self.assertEqual(loaded["display"]["membrane_opacity"], 0.5)
        self.assertEqual(loaded["display"]["track_style"], "branch_colors")
        for bad in ({"membrane_opacity": 0}, {"membrane_opacity": 1.5},
                    {"membrane_opacity": True}, {"track_style": "rainbow"},
                    {"s3_track_style": "branch_colors"},
                    {"unknown_display_key": 1}):
            with self.subTest(bad=bad), self.assertRaises(CatalogError):
                load_with(**bad)

    def test_repository_path_rejects_escape(self):
        with self.assertRaisesRegex(CatalogError, "repository-relative"):
            resolve_repository_path("../outside.tif")


if __name__ == "__main__":
    unittest.main()
