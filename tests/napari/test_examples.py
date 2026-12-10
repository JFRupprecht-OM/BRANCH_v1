"""Example resolution and split-relation labelling. Pure logic plus data-gated checks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from branch_napari._core import sha256_file
from branch_napari._examples import (
    AGE_CAMPAIGN_SPLITS_RELATIVE,
    AGE_EXAMPLE_DATASET_KEY,
    AGE_EXAMPLE_MOVIE_DIRECTORY,
    AGE_EXAMPLE_MOVIE_FILENAME,
    DEFAULT_AGE_CAMPAIGN_RELATIVE,
    DEFAULT_AGE_CAMPAIGN_SHA256,
    DEFAULT_BUD_CAMPAIGN_RELATIVE,
    DEFAULT_BUD_CAMPAIGN_SHA256,
    DEFAULT_BUD_OPERATING_THRESHOLD,
    EXAMPLE_DATASET_KEY,
    EXAMPLE_MOVIE_DIRECTORY,
    INDEPENDENCE_CLAIM,
    SEG_TRAINING_DATASET_KEY,
    SplitRelation,
    SplitsRecord,
    acquisition_group_for,
    describe_independence,
    list_age_example_clips,
    list_example_clips,
    read_age_campaign_splits,
    read_checkpoint_splits,
    resolve_age_example,
    resolve_default_checkpoint,
    resolve_example,
    seg_training_warning_for,
)

EXAMPLE_GROUP = "MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1"


def _write_splits(directory: Path, train=(), validation=(), test=()) -> Path:
    target = directory / "splits.json"
    payload = {"train": list(train), "validation": list(validation), "test": list(test)}
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


class AcquisitionGroupTests(unittest.TestCase):
    def test_group_strips_the_trailing_frame_number(self) -> None:
        self.assertEqual(acquisition_group_for(EXAMPLE_MOVIE_DIRECTORY), EXAMPLE_GROUP)

    def test_group_is_none_when_the_rule_does_not_apply(self) -> None:
        self.assertIsNone(acquisition_group_for("no_trailing_number"))


class SplitsRecordTests(unittest.TestCase):
    def test_missing_reference_is_unavailable_not_an_error(self) -> None:
        record = read_checkpoint_splits({})
        self.assertFalse(record.available)
        self.assertIn("no training splits", record.reason)

    def test_absent_file_is_unavailable(self) -> None:
        record = read_checkpoint_splits({
            "training_provenance": {"splits": {"path": "Z:/absent/splits.json", "sha256": "0" * 64}}
        })
        self.assertFalse(record.available)
        self.assertFalse(record.hash_verified)

    def test_hash_mismatch_refuses_to_use_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = _write_splits(Path(directory), train=["a"])
            record = read_checkpoint_splits({
                "training_provenance": {"splits": {"path": str(target), "sha256": "a" * 64}}
            })
        self.assertFalse(record.available)
        self.assertFalse(record.hash_verified)
        self.assertIn("does not match", record.reason)

    def test_matching_hash_yields_usable_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = _write_splits(Path(directory), train=["g1"], validation=["g2"])
            record = read_checkpoint_splits({
                "training_provenance": {"splits": {"path": str(target), "sha256": sha256_file(target)}}
            })
        self.assertTrue(record.available)
        self.assertTrue(record.hash_verified)
        self.assertEqual(record.train, ("g1",))

    def test_relations_cover_train_selection_and_absent(self) -> None:
        record = SplitsRecord(True, train=("t1",), validation=("v1",), test=("x1",))
        self.assertIs(record.relation_for("t1"), SplitRelation.TRAIN)
        self.assertIs(record.relation_for("v1"), SplitRelation.SELECTION)
        self.assertIs(record.relation_for("x1"), SplitRelation.SELECTION)
        self.assertIs(record.relation_for("other"), SplitRelation.ABSENT)
        self.assertIs(record.relation_for(None), SplitRelation.UNKNOWN)

    def test_unavailable_splits_never_claim_a_relation(self) -> None:
        self.assertIs(SplitsRecord(False).relation_for("anything"), SplitRelation.UNKNOWN)


class IndependenceClaimTests(unittest.TestCase):
    def test_claim_never_asserts_specimen_independence(self) -> None:
        payload = describe_independence(SplitsRecord(True, train=("other",)), EXAMPLE_MOVIE_DIRECTORY)
        self.assertEqual(payload["relation"], SplitRelation.ABSENT.value)
        self.assertFalse(payload["specimen_independence_established"])
        self.assertEqual(payload["claim"], INDEPENDENCE_CLAIM)
        self.assertIn("not established", INDEPENDENCE_CLAIM)

    def test_selection_membership_is_reported_rather_than_hidden(self) -> None:
        payload = describe_independence(
            SplitsRecord(True, validation=(EXAMPLE_GROUP,)), EXAMPLE_MOVIE_DIRECTORY
        )
        self.assertEqual(payload["relation"], SplitRelation.SELECTION.value)

    def test_caveat_names_the_clip_as_a_diagnostic_case(self) -> None:
        payload = describe_independence(None, EXAMPLE_MOVIE_DIRECTORY)
        self.assertIn("never as an unbiased accuracy example", payload["caveat"])


class SegTrainingWarningTests(unittest.TestCase):
    def test_only_a_path_inside_the_catalogued_training_root_warns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "training"
            inside = root / "case" / "movie.tif"
            outside = Path(directory) / "validation" / "movie.tif"
            with patch("branch.shared.paths.resolve_dataset", return_value=root):
                warning = seg_training_warning_for(inside)
                silent = seg_training_warning_for(outside)
        self.assertIsNotNone(warning)
        self.assertTrue(warning.warning)
        self.assertIn("INSIDE the training data", warning.headline)
        self.assertIn(SEG_TRAINING_DATASET_KEY, warning.evidence)
        self.assertIsNone(silent)

    def test_unprovisioned_training_catalog_is_silent(self) -> None:
        from branch.shared.paths import DataPathError

        with patch(
            "branch.shared.paths.resolve_dataset",
            side_effect=DataPathError("not provisioned"),
        ):
            self.assertIsNone(seg_training_warning_for("any/movie.tif"))


class DefaultCheckpointTests(unittest.TestCase):
    def test_configured_model_wins_over_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ",
            {"VALIDATION_MODEL_ROOT": "", "VALIDATION_OUTPUT_ROOT": ""},
        ):
            data_root = Path(directory)
            configured = data_root / "models" / "new_branch_detection" / "model.pth"
            configured.parent.mkdir(parents=True)
            configured.write_bytes(b"configured")
            result = resolve_default_checkpoint("bud", data_root=data_root)
        self.assertTrue(result.available)
        self.assertEqual(result.path, configured.resolve())
        self.assertIn("configured model key", result.source)
        self.assertIsNone(result.expected_sha256)

    def test_seg_cannot_return_through_the_legacy_checkpoint_helper(self) -> None:
        with self.assertRaisesRegex(ValueError, "shared branch.models registry"):
            resolve_default_checkpoint("seg")

    def test_bud_fallback_pins_the_reviewed_hash_and_operating_point(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"VALIDATION_MODEL_ROOT": "", "VALIDATION_OUTPUT_ROOT": ""}
        ):
            data_root = Path(directory) / "data"
            output_root = Path(directory) / "outputs"
            candidate = output_root / DEFAULT_BUD_CAMPAIGN_RELATIVE
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b"campaign")
            result = resolve_default_checkpoint(
                "bud", data_root=data_root, output_root=output_root
            )
        self.assertTrue(result.available)
        self.assertEqual(result.path, candidate.resolve())
        self.assertEqual(result.expected_sha256, DEFAULT_BUD_CAMPAIGN_SHA256)
        self.assertEqual(result.probability_threshold, DEFAULT_BUD_OPERATING_THRESHOLD)

    def test_unknown_module_is_rejected(self) -> None:
        # "age" used to be the example of an unknown module; it is a real module
        # now, so this asserts the guard with one that is still only planned.
        with self.assertRaises(ValueError):
            resolve_default_checkpoint("track")

    def test_age_falls_back_to_the_pinned_campaign_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory) / "data"
            output_root = Path(directory) / "outputs"
            (data_root / "models").mkdir(parents=True)
            candidate = output_root / DEFAULT_AGE_CAMPAIGN_RELATIVE
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b"age-campaign")
            result = resolve_default_checkpoint(
                "age", data_root=data_root, output_root=output_root
            )
        self.assertTrue(result.available)
        self.assertEqual(result.path, candidate.resolve())
        self.assertEqual(result.expected_sha256, DEFAULT_AGE_CAMPAIGN_SHA256)
        self.assertIn("provisional", result.source)
        # AGE has no operating threshold to carry; BUD's fields stay unset.
        self.assertIsNone(result.probability_threshold)
        self.assertIsNone(result.min_area_px)

    def test_age_reports_why_no_checkpoint_was_found(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory) / "data"
            (data_root / "models").mkdir(parents=True)
            result = resolve_default_checkpoint(
                "age", data_root=data_root, output_root=Path(directory) / "outputs"
            )
        self.assertFalse(result.available)
        self.assertIn("AGE campaign checkpoint is absent", result.reason)


class AgeCampaignSplitsTests(unittest.TestCase):
    """AGE checkpoints carry only a hash, so the manifest is found by layout."""

    def _campaign(self, directory: Path):
        checkpoint = directory / "runs" / "legacy_scalar_unet_seed_2" / "best" / "model.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"weights")
        manifest = directory / AGE_CAMPAIGN_SPLITS_RELATIVE
        manifest.parent.mkdir(parents=True)
        manifest.write_text(
            json.dumps({"train": ["0_synthetic"], "validation": ["1_synthetic"], "test": ["2_synthetic"]}),
            encoding="utf-8",
        )
        return checkpoint, manifest

    def test_manifest_is_located_relative_to_the_run_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, manifest = self._campaign(Path(directory))
            record = read_age_campaign_splits(checkpoint, sha256_file(manifest))
        self.assertTrue(record.available)
        self.assertTrue(record.hash_verified)
        self.assertEqual(record.train, ("0_synthetic",))
        self.assertEqual(record.test, ("2_synthetic",))

    def test_a_hash_mismatch_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, _ = self._campaign(Path(directory))
            record = read_age_campaign_splits(checkpoint, "00" * 32)
        self.assertFalse(record.available)
        self.assertFalse(record.hash_verified)
        self.assertIn("does not match", record.reason)

    def test_groups_are_read_without_a_hash_but_stay_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, _ = self._campaign(Path(directory))
            record = read_age_campaign_splits(checkpoint)
        self.assertTrue(record.available)
        self.assertIsNone(record.hash_verified)

    def test_a_missing_campaign_is_reported_not_raised(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            orphan = Path(directory) / "a" / "b" / "c" / "model.pth"
            orphan.parent.mkdir(parents=True)
            orphan.write_bytes(b"weights")
            record = read_age_campaign_splits(orphan, "00" * 32)
        self.assertFalse(record.available)
        self.assertIn("absent", record.reason)


class ProvisionedDataTests(unittest.TestCase):
    """Data-backed checks; skip rather than fail without a provisioned dataset."""

    def setUp(self) -> None:
        from branch.shared.paths import DataPathError, resolve_dataset

        try:
            self.root = resolve_dataset(EXAMPLE_DATASET_KEY)
        except DataPathError as exc:
            self.skipTest(str(exc))

    def test_default_example_resolves_through_the_catalog(self) -> None:
        example = resolve_example()
        if not example.available:
            self.skipTest(example.reason)
        self.assertTrue(example.path.is_file())
        self.assertEqual(example.path.parent.name, EXAMPLE_MOVIE_DIRECTORY)
        self.assertTrue(str(example.path).startswith(str(self.root)))

    def test_every_clip_is_labelled_not_only_the_default(self) -> None:
        """Browsing away from the default must not silently reach selection data."""
        clips = list_example_clips(SplitsRecord(True, validation=("23.12.07 221NG overnight 30s-cut_1",)))
        if not clips:
            self.skipTest("no clips found under the example dataset key")
        self.assertTrue(all(clip.relation is not None for clip in clips))
        labelled = {clip.directory: clip.relation for clip in clips}
        self.assertTrue(any(relation is SplitRelation.SELECTION for relation in labelled.values()),
                        "the packaged set includes clips from campaign selection groups")
        for clip in clips:
            if clip.relation is SplitRelation.SELECTION:
                self.assertIn("select", clip.note)

    def test_unknown_relation_is_stated_when_no_splits_are_available(self) -> None:
        clips = list_example_clips(None)
        if not clips:
            self.skipTest("no clips found under the example dataset key")
        self.assertTrue(all(clip.relation is SplitRelation.UNKNOWN for clip in clips))
        self.assertTrue(all("unknown" in clip.note for clip in clips))


class ProvisionedAgeDataTests(unittest.TestCase):
    """AGE uses a different dataset key, so it gates on that key specifically."""

    def setUp(self) -> None:
        from branch.shared.paths import DataPathError, resolve_dataset

        try:
            self.root = resolve_dataset(AGE_EXAMPLE_DATASET_KEY)
        except DataPathError as exc:
            self.skipTest(str(exc))

    def test_the_age_example_is_long_enough_for_one_window(self) -> None:
        example = resolve_age_example()
        if not example.available:
            self.skipTest(example.reason)
        self.assertTrue(example.path.is_file())
        self.assertEqual(example.path.name, AGE_EXAMPLE_MOVIE_FILENAME)
        self.assertEqual(example.dataset_key, AGE_EXAMPLE_DATASET_KEY)
        self.assertEqual(example.directory, AGE_EXAMPLE_MOVIE_DIRECTORY)
        self.assertIn("evaluation set of record", example.caveat)

        import tifffile

        with tifffile.TiffFile(str(example.path)) as handle:
            frames = handle.series[0].shape[0]
        self.assertGreaterEqual(frames, 64)

    def test_the_tot_example_is_the_civ06_source_of_s10_v2(self) -> None:
        """The owner prefers S10 v2 (CIV06) as BRANCH.TOT's reference (2026-10-30)."""
        from branch_napari._examples import (
            TOT_EXAMPLE_MOVIE_DIRECTORY,
            list_age_example_clips,
            resolve_tot_example,
        )

        example = resolve_tot_example()
        if not example.available:
            self.skipTest(example.reason)
        self.assertEqual(example.directory, TOT_EXAMPLE_MOVIE_DIRECTORY)
        self.assertEqual(example.path.parent.name, "MAX_24-03-06--ppkIII_ddaC_e1_A4_1m_10h_t1.tif")
        self.assertEqual(example.path.name, AGE_EXAMPLE_MOVIE_FILENAME)
        directories = [clip.directory for clip in list_age_example_clips(None)]
        self.assertIn(TOT_EXAMPLE_MOVIE_DIRECTORY.split("/")[-1], directories,
                      "the picker's default must be one of its entries")

        import tifffile

        with tifffile.TiffFile(str(example.path)) as handle:
            shape = tuple(handle.series[0].shape)
        self.assertEqual(shape, (360, 1456, 863), "the S10 v2 source acquisition")

    def test_the_seg_bud_example_and_the_age_example_are_different_files(self) -> None:
        """The 11-frame shared clip cannot serve AGE; this pins the substitution."""
        shared, age = resolve_example(), resolve_age_example()
        if not (shared.available and age.available):
            self.skipTest("both example datasets must be provisioned")
        self.assertNotEqual(shared.path, age.path)
        # Same acquisition though: that is what makes the substitution minimal.
        self.assertIn(AGE_EXAMPLE_MOVIE_DIRECTORY.split("/")[-1], shared.directory)

    def test_every_real_movie_is_offered_and_labelled(self) -> None:
        clips = list_age_example_clips()
        if not clips:
            self.skipTest("no movies found under the AGE dataset key")
        self.assertGreaterEqual(len(clips), 10)
        for clip in clips:
            with self.subTest(clip=clip.directory):
                self.assertIs(clip.relation, SplitRelation.ABSENT)
                self.assertIn("evaluation set of record", clip.note)

    def test_no_real_movie_matches_a_recorded_synthetic_group(self) -> None:
        """The disjointness the caveat rests on, checked rather than asserted."""
        splits = SplitsRecord(
            True,
            train=("0_2024_06_12_12_48_09_base_state_new_branches_age",),
            validation=("11_2024_06_12_13_11_56_base_state_new_branches_age",),
            hash_verified=True,
        )
        clips = list_age_example_clips(splits)
        if not clips:
            self.skipTest("no movies found under the AGE dataset key")
        self.assertTrue(all(clip.relation is SplitRelation.ABSENT for clip in clips))
        self.assertTrue(all("confirmed" in clip.note for clip in clips))

    def test_an_unavailable_manifest_downgrades_the_note_honestly(self) -> None:
        clips = list_age_example_clips(None)
        if not clips:
            self.skipTest("no movies found under the AGE dataset key")
        self.assertTrue(all("asserted, not checked" in clip.note for clip in clips))


class AgeMetricTests(unittest.TestCase):
    """Which recorded ``age_category_mae`` the widget shows, and which it must not.

    Three exist in this repository and they are not interchangeable. The one that
    must never appear against this checkpoint is 8.206: it is the *packaged legacy
    artifact's* score on the real ten-movie corpus, and it is measured on exactly
    the movies the picker offers, which makes it the easy misattribution.
    """

    def _campaign(self, directory, *, locked=None, metric=None):
        """A campaign laid out the way the real one is, around a checkpoint."""
        from branch_napari._examples import AGE_CAMPAIGN_LOCKED_TEST_RELATIVE

        root = Path(directory) / "campaign"
        checkpoint = root / "runs" / "a_run" / "best" / "model.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"x")
        if locked is not None:
            target = root / AGE_CAMPAIGN_LOCKED_TEST_RELATIVE
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({"age_category_mae": locked}), encoding="utf-8")
        payload = {} if metric is None else {"metrics": {"age_category_mae": metric}}
        return checkpoint, payload

    def test_the_locked_test_is_preferred_over_the_selection_metric(self) -> None:
        """Validation chose the checkpoint, so it is not a performance estimate."""
        from branch_napari._examples import read_age_metric

        with tempfile.TemporaryDirectory() as directory:
            checkpoint, payload = self._campaign(
                directory, locked=12.02820932497465, metric=10.252395341850656
            )
            metric = read_age_metric(checkpoint, payload)
        self.assertTrue(metric.available)
        self.assertAlmostEqual(metric.value, 12.02820932497465)
        self.assertEqual(metric.scope, "locked synthetic test")
        self.assertIn("age_category_mae 12.028 frames", metric.render())

    def test_it_falls_back_to_validation_and_labels_it_as_such(self) -> None:
        from branch_napari._examples import read_age_metric

        with tempfile.TemporaryDirectory() as directory:
            checkpoint, payload = self._campaign(directory, metric=10.252395341850656)
            metric = read_age_metric(checkpoint, payload)
        self.assertTrue(metric.available)
        self.assertAlmostEqual(metric.value, 10.252395341850656)
        self.assertIn("used for selection", metric.scope)
        self.assertIn("10.252", metric.render())

    def test_no_recorded_metric_is_reported_as_unavailable(self) -> None:
        from branch_napari._examples import read_age_metric

        with tempfile.TemporaryDirectory() as directory:
            checkpoint, payload = self._campaign(directory)
            metric = read_age_metric(checkpoint, payload)
        self.assertFalse(metric.available)
        self.assertEqual(metric.render(), "")

    def test_a_corrupt_locked_test_falls_back_rather_than_raising(self) -> None:
        from branch_napari._examples import (
            AGE_CAMPAIGN_LOCKED_TEST_RELATIVE,
            read_age_metric,
        )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint, payload = self._campaign(
                directory, locked=12.0, metric=10.252395341850656
            )
            corrupt = checkpoint.parents[3] / AGE_CAMPAIGN_LOCKED_TEST_RELATIVE
            corrupt.write_text("{not json", encoding="utf-8")
            metric = read_age_metric(checkpoint, payload)
        self.assertTrue(metric.available)
        self.assertAlmostEqual(metric.value, 10.252395341850656)

    def test_a_shallow_checkpoint_path_does_not_raise(self) -> None:
        from branch_napari._examples import read_age_metric

        self.assertFalse(read_age_metric("model.pth").available)

    def test_the_real_checkpoint_reports_the_recorded_locked_test(self) -> None:
        """Against the provisioned artifact, not a fixture."""
        from branch_napari._examples import read_age_metric, resolve_default_checkpoint

        default = resolve_default_checkpoint("age")
        if not default.available or default.path is None:
            self.skipTest(default.reason or "AGE checkpoint is not provisioned")
        metric = read_age_metric(default.path)
        if not metric.available:
            self.skipTest("campaign selection directory is not present")
        self.assertEqual(metric.scope, "locked synthetic test")
        self.assertAlmostEqual(metric.value, 12.02820932497465, places=6)
        # 8.206 belongs to the packaged legacy artifact, not to this checkpoint.
        self.assertNotAlmostEqual(metric.value, 8.205824313079335, places=2)


class SegClipListTests(unittest.TestCase):
    """SEG's picker offers its own default plus the same corpus AGE offers."""

    def test_the_packaged_default_is_first_then_the_real_corpus(self) -> None:
        from branch_napari._examples import (
            EXAMPLE_MOVIE_DIRECTORY,
            list_seg_example_clips,
            resolve_example,
        )

        clips = list_seg_example_clips()
        if not clips:
            self.skipTest("no example datasets are provisioned on this machine")
        default = resolve_example()
        if default.available:
            self.assertEqual(clips[0].directory, EXAMPLE_MOVIE_DIRECTORY)
            self.assertEqual(clips[0].path, default.path)
            self.assertIn("default for SEG and BUD", clips[0].note)
        age = list_age_example_clips()
        if age:
            self.assertEqual(
                [clip.directory for clip in clips[len(clips) - len(age):]],
                [clip.directory for clip in age],
                "SEG must offer exactly the movies AGE offers, in the same order",
            )

    def test_bud_offers_the_same_movies_as_seg(self) -> None:
        """One list, so a movie segmented in SEG can be bud-detected in BUD."""
        from branch_napari._examples import list_bud_example_clips, list_seg_example_clips

        seg = list_seg_example_clips()
        bud = list_bud_example_clips()
        if not seg:
            self.skipTest("no example datasets are provisioned on this machine")
        self.assertEqual([clip.directory for clip in seg],
                         [clip.directory for clip in bud])
        self.assertEqual([clip.path for clip in seg], [clip.path for clip in bud])

    def test_age_omits_only_the_clip_it_cannot_use(self) -> None:
        """The single justified difference: 11 frames is below AGE's 64-frame window."""
        from branch_napari._examples import (
            EXAMPLE_MOVIE_DIRECTORY,
            list_plugin_clips,
        )

        seg = list_plugin_clips("seg")
        age = list_plugin_clips("age")
        if not seg or not age:
            self.skipTest("no example datasets are provisioned on this machine")
        self.assertEqual(len(seg), len(age) + 1)
        self.assertEqual(
            [clip.directory for clip in seg if clip.directory != EXAMPLE_MOVIE_DIRECTORY],
            [clip.directory for clip in age],
        )

    def test_an_unknown_module_is_refused(self) -> None:
        from branch_napari._examples import list_plugin_clips

        with self.assertRaises(ValueError):
            list_plugin_clips("track")

    def test_every_offered_movie_is_one_its_module_can_actually_load(self) -> None:
        """The gap that let a real bug through: offering unloadable movies.

        SEG's picker gained the ten real acquisitions before anything checked that
        SEG's own input gate accepts them. It did not -- they declare ``ZYX``, which
        SEG and BUD refused outright -- so ten of eleven entries failed to load with
        a validation error. This asserts the picker and the gate agree.
        """
        import tifffile

        from branch_napari._core import (
            validate_age_input,
            validate_bud_input,
            validate_seg_input,
        )
        from branch_napari._examples import list_plugin_clips

        validators = {
            "seg": validate_seg_input,
            "bud": validate_bud_input,
            "age": validate_age_input,
        }
        for module, validate in validators.items():
            clips = list_plugin_clips(module)
            if not clips:
                self.skipTest("no example datasets are provisioned on this machine")
            for clip in clips:
                with tifffile.TiffFile(str(clip.path)) as handle:
                    series = handle.series[0]
                    shape, axes = series.shape, str(series.axes).upper()
                with self.subTest(module=module, clip=clip.directory):
                    verdict = validate(shape, axes)
                    self.assertTrue(
                        verdict.accepted,
                        f"{module.upper()} offers {clip.directory} but refuses it: "
                        f"{verdict.reason}",
                    )

    def test_every_entry_is_labelled_unknown_rather_than_reassuring(self) -> None:
        """The release has no complete training-membership manifest."""
        from branch_napari._examples import list_seg_example_clips

        clips = list_seg_example_clips()
        if not clips:
            self.skipTest("no example datasets are provisioned on this machine")
        for clip in clips:
            with self.subTest(clip=clip.directory):
                self.assertIs(clip.relation, SplitRelation.UNKNOWN)
                self.assertIn("unknown", clip.note)

    def test_an_unprovisioned_catalog_yields_no_entries_and_no_exception(self) -> None:
        from branch.shared.paths import DataPathError
        from branch_napari import _examples

        with patch.object(
            _examples, "_dataset_movies", return_value=[]
        ), patch.object(
            _examples, "_resolve_movie",
            return_value=_examples.ExampleMovie(False, reason="not provisioned"),
        ):
            self.assertEqual(_examples.list_seg_example_clips(), [])
        with patch(
            "branch.shared.paths.resolve_dataset", side_effect=DataPathError("absent")
        ):
            self.assertEqual(_examples._dataset_movies("k", "movie.tif", None), [])


if __name__ == "__main__":
    unittest.main()
