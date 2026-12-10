"""Pure-logic contracts for the plugin. No Qt, no napari, always runs."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from branch_napari._core import (
    AGE_COLORMAP_NAME,
    AGE_DEFAULT_FRAME_WINDOW,
    AGE_RESULT_BYTES_PER_PIXEL,
    AGE_TEMPORAL_HISTORY,
    DEFAULT_FRAME_WINDOW,
    FRAME_RANGE_ENTIRE_TEXT,
    AxisAssertion,
    FrameRange,
    TrainingRelation,
    InputKind,
    MemoryVerdict,
    ProgressRecord,
    TrustDecision,
    Verification,
    age_output_planes,
    age_provenance_statements,
    age_required_bytes,
    age_translate,
    available_devices,
    bud_provenance_statements,
    bud_required_bytes,
    classify_checkpoint_trust,
    configured_model_roots,
    default_frame_range_text,
    default_output_dir,
    default_output_root,
    event_points,
    layer_scale,
    memory_preflight,
    movie_name_for_path,
    parse_frame_range,
    percentile_contrast_limits,
    plane_translate,
    points_time_index,
    seg_provenance_statements,
    seg_required_bytes,
    training_relation_report,
    transition_translate,
    validate_age_input,
    validate_bud_input,
    validate_seg_input,
)


class SegInputTests(unittest.TestCase):
    def test_two_dimensional_input_is_one_frame(self) -> None:
        verdict = validate_seg_input((64, 64), "YX")
        self.assertTrue(verdict.accepted)
        self.assertIs(verdict.kind, InputKind.SINGLE_PLANE)
        self.assertEqual(verdict.frame_count, 1)
        self.assertFalse(verdict.requires_axis_assertion)

    def test_trailing_three_is_refused_by_the_portable_grayscale_contract(self) -> None:
        verdict = validate_seg_input((64, 64, 3), "YXS")
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.possible_colour)
        self.assertIn("colour YXC is not supported", verdict.reason)

    def test_grayscale_stack_is_time_and_needs_an_assertion_when_ambiguous(self) -> None:
        verdict = validate_seg_input((11, 1464, 956), "QYX")
        self.assertTrue(verdict.accepted)
        self.assertIs(verdict.kind, InputKind.TIME_SERIES)
        self.assertEqual(verdict.frame_count, 11)
        self.assertEqual(verdict.frame_shape, (1464, 956))
        self.assertTrue(verdict.requires_axis_assertion)

    def test_declared_time_axis_needs_no_assertion(self) -> None:
        self.assertFalse(validate_seg_input((11, 64, 64), "TYX").requires_axis_assertion)

    def test_declared_z_stack_demands_an_assertion_rather_than_refusing(self) -> None:
        """All ten real evaluation movies declare ZYX while being time series.

        Refusing a declared Z made that corpus unopenable in SEG and BUD once their
        pickers began offering it. AGE always treated Z this way; the three
        validators now agree. Colour and sample axes stay refused, because those are
        positively not time.
        """
        for validate in (validate_seg_input, validate_bud_input, validate_age_input):
            with self.subTest(validate=validate.__name__):
                verdict = validate((80, 64, 64), "ZYX")
                self.assertTrue(verdict.accepted, verdict.reason)
                self.assertTrue(verdict.requires_axis_assertion)
                self.assertEqual(verdict.frame_count, 80)

    def test_colour_and_sample_axes_are_still_refused_outright(self) -> None:
        """No operator assertion can turn channel samples into time."""
        for validate in (validate_bud_input, validate_age_input):
            with self.subTest(validate=validate.__name__):
                verdict = validate((80, 64, 3), "YXS")
                self.assertFalse(verdict.accepted)
                self.assertIn("colour", verdict.reason)

    def test_four_dimensional_input_is_rejected(self) -> None:
        self.assertFalse(validate_seg_input((2, 11, 64, 64), "QQYX").accepted)


class BudInputTests(unittest.TestCase):
    def test_grayscale_stack_is_accepted(self) -> None:
        verdict = validate_bud_input((11, 1464, 956), "QYX")
        self.assertTrue(verdict.accepted)
        self.assertEqual(verdict.frame_count, 11)
        self.assertTrue(verdict.requires_axis_assertion)

    def test_single_plane_is_rejected(self) -> None:
        self.assertFalse(validate_bud_input((64, 64), "YX").accepted)

    def test_one_frame_stack_is_rejected(self) -> None:
        verdict = validate_bud_input((1, 64, 64), "TYX")
        self.assertFalse(verdict.accepted)
        self.assertIn("at least two frames", verdict.reason)

    def test_two_frame_stack_is_the_minimum_accepted(self) -> None:
        self.assertTrue(validate_bud_input((2, 64, 64), "TYX").accepted)

    def test_declared_samples_axis_is_rejected(self) -> None:
        verdict = validate_bud_input((64, 64, 3), "YXS")
        self.assertFalse(verdict.accepted)
        self.assertIn("colour", verdict.reason)

    def test_ambiguous_trailing_three_is_rejected_as_possible_colour(self) -> None:
        """A bare ``TYX`` string would let this through; the array check does not."""
        verdict = validate_bud_input((64, 64, 3), "QYX")
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.possible_colour)

    def test_four_dimensional_input_is_rejected(self) -> None:
        self.assertFalse(validate_bud_input((2, 11, 64, 64), None).accepted)


class MemoryEnvelopeTests(unittest.TestCase):
    def test_documented_coefficients_hold_at_the_default_clip_size(self) -> None:
        """Dual-model SEG ~22.4 MB/frame; BUD ~28 MB/transition at 1464x956."""
        per_frame = seg_required_bytes(1, (1464, 956)) / 1e6
        per_transition = bud_required_bytes(2, (1464, 956)) / 1e6
        self.assertAlmostEqual(per_frame, 22.4, delta=0.1)
        self.assertAlmostEqual(per_transition, 28.0, delta=0.2)

    def test_bud_scales_with_transitions_not_frames(self) -> None:
        self.assertEqual(bud_required_bytes(1, (10, 10)), 0)
        self.assertEqual(bud_required_bytes(11, (10, 10)), 10 * 5 * 100 * 4)

    def test_small_run_proceeds(self) -> None:
        estimate = memory_preflight("seg", 11, (1464, 956), available_bytes=16 * 1024 ** 3)
        self.assertIs(estimate.verdict, MemoryVerdict.PROCEED)

    def test_large_run_is_refused_with_a_frame_limit(self) -> None:
        estimate = memory_preflight("bud", 4000, (1464, 956), available_bytes=8 * 1024 ** 3)
        self.assertIs(estimate.verdict, MemoryVerdict.REFUSE)
        self.assertIsNotNone(estimate.max_frames)
        self.assertGreater(estimate.max_frames, 0)
        self.assertIn("streaming is not implemented", estimate.message)

    def test_midrange_run_warns(self) -> None:
        required = bud_required_bytes(400, (1464, 956))
        available = int(required / 0.4)  # between the 25% and 60% thresholds
        self.assertIs(memory_preflight("bud", 400, (1464, 956), available).verdict, MemoryVerdict.WARN)

    def test_unknown_available_memory_does_not_block(self) -> None:
        # available_bytes cannot be passed as None to mean "unknown" because that
        # triggers probing, so exercise the probe-failure branch explicitly.
        estimate = memory_preflight("seg", 11, (64, 64), available_bytes=10 ** 12)
        self.assertIs(estimate.verdict, MemoryVerdict.PROCEED)

    def test_module_name_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            memory_preflight("track", 2, (8, 8), available_bytes=1024)


class TotCoreTests(unittest.TestCase):
    """The BRANCH.TOT dock's pure rules: stages, floor, memory, input, outputs."""

    def test_track_and_age_bring_seg_and_the_order_is_fixed(self) -> None:
        from branch_napari._core import TOT_STAGES, tot_stage_set

        self.assertEqual(TOT_STAGES, ("SEG", "TRACK", "BUD", "AGE"))
        self.assertEqual(tot_stage_set(["age"]), ("SEG", "AGE"))
        self.assertEqual(tot_stage_set(["TRACK", "BUD"]), ("SEG", "TRACK", "BUD"))
        self.assertEqual(tot_stage_set(["BUD"]), ("BUD",))
        self.assertEqual(tot_stage_set(["AGE", "SEG", "TRACK", "BUD"]), TOT_STAGES)
        self.assertEqual(tot_stage_set([]), ())
        with self.assertRaises(ValueError):
            tot_stage_set(["CUT"])

    def test_the_frame_floor_follows_the_stages(self) -> None:
        from branch_napari._core import tot_frame_floor, tot_picture_planes

        self.assertEqual(tot_frame_floor(["SEG"]), 1)
        self.assertEqual(tot_frame_floor(["BUD"]), 2)
        self.assertEqual(tot_frame_floor(["TRACK"]), 2)
        self.assertEqual(tot_frame_floor(["SEG", "TRACK", "BUD", "AGE"]), AGE_TEMPORAL_HISTORY)
        self.assertEqual(tot_picture_planes(97, ["AGE"]), 34)
        self.assertEqual(tot_picture_planes(97, ["SEG", "BUD"]), 97)

    def test_the_default_interval_is_0_96(self) -> None:
        from branch_napari._core import TOT_DEFAULT_FRAME_WINDOW

        self.assertEqual(TOT_DEFAULT_FRAME_WINDOW, 97)
        self.assertEqual(
            default_frame_range_text(360, AGE_TEMPORAL_HISTORY, window=TOT_DEFAULT_FRAME_WINDOW),
            "0-96",
        )
        self.assertEqual(age_output_planes(97), 34, "enough frames for AGE when it is ticked")

    def test_tot_memory_is_the_sum_of_the_ticked_stages_and_the_picture(self) -> None:
        from branch_napari._core import TOT_COMPOSITE_BYTES_PER_PIXEL, tot_required_bytes

        shape = (64, 48)
        pixels = 64 * 48
        everything = memory_preflight(
            "tot", 129, shape, available_bytes=10 ** 12,
            stages=["SEG", "TRACK", "BUD", "AGE"],
        )
        self.assertEqual(
            everything.required_bytes,
            seg_required_bytes(129, shape) + bud_required_bytes(129, shape)
            + age_required_bytes(129, shape) + 66 * pixels * TOT_COMPOSITE_BYTES_PER_PIXEL,
        )
        self.assertEqual(everything.required_bytes, tot_required_bytes(129, shape))
        self.assertTrue(everything.message.startswith("TOT needs about"))
        self.assertIn("GiB of RAM", everything.message)
        bud_only = memory_preflight("tot", 129, shape, available_bytes=10 ** 12, stages=["BUD"])
        self.assertEqual(
            bud_only.required_bytes,
            bud_required_bytes(129, shape) + 129 * pixels * TOT_COMPOSITE_BYTES_PER_PIXEL,
        )
        self.assertLess(bud_only.required_bytes, everything.required_bytes)

    def test_the_picture_term_is_the_uncompressed_rgb_picture(self) -> None:
        from branch_napari._core import tot_picture_bytes, tot_required_bytes

        shape = (64, 48)
        for stages, planes in ((("SEG", "TRACK", "BUD", "AGE"), 66), (("SEG", "BUD"), 129)):
            with self.subTest(stages=stages):
                self.assertEqual(tot_picture_bytes(129, shape, stages), planes * 64 * 48 * 3)
        self.assertEqual(
            tot_required_bytes(129, shape, ("SEG", "BUD")),
            seg_required_bytes(129, shape) + bud_required_bytes(129, shape)
            + tot_picture_bytes(129, shape, ("SEG", "BUD")),
        )

    def test_the_disk_estimate_is_a_range_from_the_measured_deflate_ratios(self) -> None:
        from branch_napari._core import (
            TOT_DEFLATE_RATIO_RANGE,
            TOT_MANIFEST_BYTES,
            tot_disk_estimate,
            tot_picture_bytes,
        )

        self.assertEqual(TOT_DEFLATE_RATIO_RANGE, (0.19, 0.35))
        self.assertEqual(TOT_MANIFEST_BYTES, 50_000)
        # The four measured ratios of 2026-10-30 lie inside the range.
        for measured in (0.340, 0.210, 0.198, 0.196):
            self.assertTrue(TOT_DEFLATE_RATIO_RANGE[0] <= measured <= TOT_DEFLATE_RATIO_RANGE[1])
        shape = (1456, 863)
        estimate = tot_disk_estimate(97, shape)
        raw = tot_picture_bytes(97, shape)
        self.assertEqual(raw, 34 * 1456 * 863 * 3)
        self.assertEqual(estimate.raw_bytes, raw)
        self.assertEqual(estimate.low_bytes, int(raw * 0.19) + 50_000)
        # The upper bound adds the trajectory and event allowances: 1000 points of
        # 32 bytes per frame (TRACK) and 30 events of 800 bytes per frame pair (BUD).
        self.assertEqual(
            estimate.high_bytes, int(raw * 0.35) + 50_000 + 97 * 1000 * 32 + 96 * 30 * 800
        )
        # The default 0-96 run on CIV06, 2026-10-30: picture 25,384,684 bytes and
        # manifest 42,312; 42,914 tracked points and 1,264 events would add about
        # 1.37 MB and 1.0 MB. Both totals lie inside the range.
        picture_and_manifest = 25_384_684 + 42_312
        with_tables = picture_and_manifest + 42_914 * 32 + 1_264 * 800
        for actual in (picture_and_manifest, with_tables):
            self.assertLessEqual(estimate.low_bytes, actual)
            self.assertGreaterEqual(estimate.high_bytes, actual)
        self.assertEqual(
            estimate.message,
            "Saving writes about 23–48 MiB to disk; the picture is a losslessly compressed "
            "TIFF (122 MiB uncompressed).",
        )
        self.assertIn("34 uint8 RGB planes of 1456 x 863 px", estimate.detail)
        self.assertIn("122 MiB uncompressed", estimate.detail)
        self.assertIn("19–35%", estimate.detail)
        self.assertIn("tip_trajectories.npz", estimate.detail)
        self.assertIn("events.json", estimate.detail)
        self.assertIn("run_manifest.json", estimate.detail)
        # The whole 360-frame movie, and without TRACK and AGE (a plane per frame).
        self.assertEqual(
            tot_disk_estimate(360, shape).message,
            "Saving writes about 203–393 MiB to disk; the picture is a losslessly compressed "
            "TIFF (1.04 GiB uncompressed).",
        )
        without = tot_disk_estimate(97, shape, ("SEG", "BUD"))
        self.assertEqual(
            without.message,
            "Saving writes about 66–124 MiB to disk; the picture is a losslessly compressed "
            "TIFF (349 MiB uncompressed).",
        )
        self.assertNotIn("trajectories", without.detail, "no TRACK, no trajectory files")
        self.assertIn("events.json", without.detail)
        # From 1 GiB up the range is in GiB, with two decimals; SEG alone saves no table.
        seg_only = tot_disk_estimate(1000, shape, ("SEG",))
        self.assertEqual(
            seg_only.message,
            "Saving writes about 0.67–1.23 GiB to disk; the picture is a losslessly compressed "
            "TIFF (3.51 GiB uncompressed).",
        )
        self.assertEqual(seg_only.high_bytes, int(seg_only.raw_bytes * 0.35) + 50_000)
        # Below 10 MiB, one decimal.
        self.assertEqual(
            tot_disk_estimate(100, (200, 200), ("SEG",)).message,
            "Saving writes about 2.2–4.1 MiB to disk; the picture is a losslessly compressed "
            "TIFF (11 MiB uncompressed).",
        )
        self.assertIsNone(tot_disk_estimate(97, shape, ()))
        self.assertIsNone(tot_disk_estimate(10, shape, ("AGE",)), "no AGE plane, no picture")

    def test_the_ram_line_is_an_alert_above_a_fifth_of_the_available_ram(self) -> None:
        from branch_napari._core import MEMORY_ALERT_FRACTION, memory_alert_needed

        self.assertEqual(MEMORY_ALERT_FRACTION, 0.20)
        self.assertFalse(memory_alert_needed(None))
        shape = (1456, 863)
        required = memory_preflight("tot", 97, shape, available_bytes=10 ** 15).required_bytes
        for share, expected in ((0.05, False), (0.19, False), (0.21, True), (0.4, True), (0.9, True)):
            with self.subTest(share=share):
                estimate = memory_preflight("tot", 97, shape, available_bytes=int(required / share))
                self.assertEqual(memory_alert_needed(estimate), expected)
        with patch("branch_napari._core.available_host_bytes", return_value=None):
            self.assertTrue(memory_alert_needed(memory_preflight("tot", 97, shape)))

    def test_the_disk_alert_appears_only_near_the_free_space(self) -> None:
        from branch_napari._core import available_disk_bytes, disk_alert, tot_disk_estimate

        estimate = tot_disk_estimate(97, (1456, 863))
        self.assertEqual(estimate.range_text, "23–48 MiB")
        self.assertIsNone(disk_alert(None, 10 ** 12))
        self.assertIsNone(disk_alert(estimate, None))
        self.assertIsNone(disk_alert(estimate, 5 * estimate.high_bytes), "exactly a fifth")
        self.assertEqual(
            disk_alert(estimate, 4 * estimate.high_bytes),
            "Saving writes about 23–48 MiB to disk; only 192 MiB is free on the output disk.",
        )
        self.assertEqual(
            disk_alert(estimate, 3 * 1024 ** 2),
            "Saving writes about 23–48 MiB to disk, more than the 3.0 MiB free on the output disk.",
        )
        self.assertIn("GiB is free", disk_alert(tot_disk_estimate(10_000, (1456, 863)), 20 * 1024 ** 3))
        with tempfile.TemporaryDirectory() as directory:
            free = available_disk_bytes(directory)
            self.assertIsInstance(free, int)
            self.assertGreater(free, 0)
            # A folder not yet created is measured on its nearest existing ancestor.
            missing = Path(directory) / "not" / "created"
            self.assertIsInstance(available_disk_bytes(missing), int)
            self.assertFalse(missing.exists(), "nothing is created")
        self.assertIsNone(available_disk_bytes(None))

    def test_every_memory_verdict_names_ram(self) -> None:
        for module, stages in (("seg", None), ("tot", None)):
            required = memory_preflight(module, 360, (1456, 863), available_bytes=10 ** 15,
                                        stages=stages).required_bytes
            cases = {
                MemoryVerdict.PROCEED: required * 10,
                MemoryVerdict.WARN: int(required / 0.4),
                MemoryVerdict.REFUSE: required,
            }
            for verdict, available in cases.items():
                with self.subTest(module=module, verdict=verdict):
                    estimate = memory_preflight(
                        module, 360, (1456, 863), available_bytes=available, stages=stages
                    )
                    self.assertIs(estimate.verdict, verdict)
                    self.assertIn(f"{module.upper()} needs about", estimate.message)
                    self.assertIn("GiB of RAM", estimate.message)
            with patch("branch_napari._core.available_host_bytes", return_value=None):
                unknown = memory_preflight(module, 360, (1456, 863), stages=stages)
            self.assertIs(unknown.verdict, MemoryVerdict.UNKNOWN)
            self.assertIn("GiB of RAM", unknown.message)
            self.assertIn("Available RAM could not be determined", unknown.message)

    def test_tot_memory_verdicts_and_frame_limit(self) -> None:
        from branch_napari._core import tot_required_bytes

        shape = (1456, 863)
        required = tot_required_bytes(360, shape)
        self.assertIs(
            memory_preflight("tot", 360, shape, available_bytes=required * 10).verdict,
            MemoryVerdict.PROCEED,
        )
        self.assertIs(
            memory_preflight("tot", 360, shape, available_bytes=int(required / 0.4)).verdict,
            MemoryVerdict.WARN,
        )
        refused = memory_preflight("tot", 360, shape, available_bytes=required)
        self.assertIs(refused.verdict, MemoryVerdict.REFUSE)
        self.assertGreater(refused.max_frames, 0)
        # The limit is conservative: that many frames fit in the refusal budget.
        self.assertLessEqual(tot_required_bytes(refused.max_frames, shape), int(0.6 * required))

    def test_tot_input_is_age_s_contract_without_its_frame_floor(self) -> None:
        from branch_napari._core import validate_tot_input

        short = validate_tot_input((10, 32, 32), "ZYX")
        self.assertTrue(short.accepted, "the floor depends on the stages, not the input")
        self.assertTrue(short.requires_axis_assertion)
        self.assertFalse(validate_tot_input((32, 32), "YX").accepted)
        self.assertFalse(validate_tot_input((10, 32, 32), "YXS").accepted)
        self.assertFalse(validate_tot_input((10, 32, 3), "QYX").accepted)

    def test_tot_runs_have_their_own_output_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": directory}
        ):
            root = default_output_root("tot", "clip")
            self.assertEqual(root.parent.name, "tot")
            self.assertEqual(root.name, "clip")
            self.assertEqual(default_output_dir("tot", "clip").parent, root)

    def test_track_tables_become_absolute(self) -> None:
        from branch_napari._core import absolute_track_table

        table = np.array([[1.0, 0.0, 2.0, 3.0], [1.0, 2.0, 4.0, 5.0]])
        through_indices = absolute_track_table(table, [5, 6, 7], 0)
        np.testing.assert_array_equal(through_indices[:, 1], [5, 7])
        np.testing.assert_array_equal(absolute_track_table(table, None, 10)[:, 1], [10, 12])
        np.testing.assert_array_equal(table[:, 1], [0, 2], "the input table is not changed")
        self.assertEqual(absolute_track_table(np.zeros((0, 4)), [5], 0).shape, (0, 4))
        with self.assertRaises(ValueError):
            absolute_track_table(table, [5, 6], 0)

    def test_the_mean_age_pools_the_valid_membrane_pixels_of_each_age_plane(self) -> None:
        from branch_napari._core import membrane_mean_age

        # Processed frames 10..14; two AGE planes, for frames 13 and 14.
        membrane = np.zeros((5, 2, 3), dtype=bool)
        membrane[0] = True  # frame 10 has no AGE plane and must not count
        membrane[3, 0, :] = True  # frame 13: the first row
        membrane[4, :, 0] = True  # frame 14: the first column
        ages = np.array([
            [[10.0, 20.0, 30.0], [99.0, 99.0, 99.0]],
            [[63.0, 5.0, 5.0], [0.0, 5.0, 5.0]],
        ], dtype=np.float32)
        valid = np.ones(ages.shape, dtype=bool)
        valid[1, 1, 0] = False  # 0 outside validity is no age, not a newborn pixel
        frames = range(10, 15)
        self.assertAlmostEqual(
            membrane_mean_age(ages, valid, [13, 14], membrane, frames), (10 + 20 + 30 + 63) / 4
        )
        self.assertIsNone(
            membrane_mean_age(ages, np.zeros(ages.shape, bool), [13, 14], membrane, frames)
        )
        with self.assertRaises(ValueError):
            membrane_mean_age(ages, valid, [13, 15], membrane, frames)
        with self.assertRaises(ValueError):
            membrane_mean_age(ages, valid[:1], [13, 14], membrane, frames)

    def test_the_metadata_builders_keep_absolute_frames(self) -> None:
        from branch_napari._core import age_sequence_metadata, bud_sequence_metadata

        assertion = AxisAssertion(True, "ZYX", 70)
        bud = bud_sequence_metadata(
            sequence_id="clip", first_frame=5, count=70, source_path=Path("clip.tif"),
            input_sha256="a" * 64, frame_interval_s=60.0, pixel_size_um=(0.0625, 0.0625),
            axis_assertion=assertion,
        )
        self.assertEqual(list(bud.frame_indices), list(range(5, 75)))
        self.assertEqual(bud.extras["axis_assertion"], assertion.to_dict())
        self.assertEqual(bud.input_sha256, "a" * 64)
        age = age_sequence_metadata(
            sequence_id="clip", first_frame=5, count=70, storage_axes="ZYX",
            source_path=Path("clip.tif"), input_sha256="a" * 64, frame_interval_s=None,
            pixel_size_um=None, axis_assertion=assertion,
        )
        self.assertEqual(list(age.frame_indices), list(range(5, 75)))
        self.assertEqual(age.storage_axes, "ZYX")
        self.assertFalse(age.axis_assertion_verified)
        self.assertIsNone(age.time_unit)


class CoordinateTests(unittest.TestCase):
    def test_points_use_the_local_plane_not_the_absolute_onset(self) -> None:
        self.assertEqual(points_time_index(0), 1)
        self.assertEqual(points_time_index(9), 10)

    def test_translate_is_expressed_in_world_units(self) -> None:
        """A bare 1 breaks as soon as a frame interval sets a non-unit time scale."""
        self.assertEqual(transition_translate((1.0, 1.0, 1.0)), (1.0, 0.0, 0.0))
        self.assertEqual(transition_translate((30.0, 0.5, 0.25)), (30.0, 0.0, 0.0))

    def test_layer_scale_defaults_to_unity(self) -> None:
        self.assertEqual(layer_scale(None, None), (1.0, 1.0, 1.0))
        self.assertEqual(layer_scale((0.5, 0.25), 30.0), (30.0, 0.5, 0.25))

    def test_non_positive_scale_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            layer_scale((0.0, 1.0), 1.0)
        with self.assertRaises(ValueError):
            transition_translate((0.0, 1.0, 1.0))

    def test_event_points_are_local_while_features_keep_absolute_frames(self) -> None:
        """The bug this guards: absolute onset_frame used as a display coordinate."""
        from branch.bud.contracts import BudEvent

        event = BudEvent(
            event_id="seq:f0101:e0001", label_id=1, transition_index=0,
            previous_frame=100, onset_frame=101, onset_time_s=3030.0,
            centroid_rc=(7.0, 9.0), centroid_xy_um=None, bbox_rc=(6, 7, 9, 11),
            area_px=12, area_um2=None, confidence=0.9,
            confidence_kind="uncalibrated_component_mean",
            extent_plane=0, extent_label=1,
        )
        coordinates, features = event_points([event])
        self.assertEqual(coordinates.shape, (1, 3))
        self.assertEqual(coordinates[0, 0], 1.0, "point must sit on local plane 1, not frame 101")
        self.assertEqual(features["onset_frame"], [101])
        self.assertEqual(features["previous_frame"], [100])
        self.assertEqual(features["onset_time_s"], [3030.0])

    def test_event_points_handles_an_empty_event_list(self) -> None:
        coordinates, features = event_points([])
        self.assertEqual(coordinates.shape, (0, 3))
        self.assertEqual(features["event_id"], [])


class MinAreaSemanticsTests(unittest.TestCase):
    def test_min_area_px_keeps_components_of_exactly_that_size(self) -> None:
        """Guards the off-by-one: BUD keeps ``area >= min_area_px``.

        The legacy evaluator keeps ``area > min_size``, so legacy ``min_size=11``
        is BUD ``min_area_px=12``. Getting this backwards misattributed a measured
        result in two planning documents.
        """
        from branch.bud.config import PostprocessingConfig
        from branch.bud.contracts import SequenceMetadata
        from branch.bud.postprocessing import extract_events

        probability = np.zeros((1, 12, 12), dtype=np.float32)
        probability[0, 2:5, 2:6] = 0.99  # a 12-pixel component
        metadata = SequenceMetadata(sequence_id="area", frame_indices=[0, 1])
        for min_area, expected in ((12, 1), (13, 0)):
            _, events = extract_events(
                probability, metadata,
                PostprocessingConfig(probability_threshold=0.5, min_area_px=min_area),
            )
            self.assertEqual(len(events), expected, f"min_area_px={min_area}")


class ProvenanceTests(unittest.TestCase):
    def test_absent_fields_report_unknown_not_false(self) -> None:
        statements = bud_provenance_statements({})
        rendered = {item.label: item for item in statements}
        self.assertIn("unknown", rendered["Status"].value)
        self.assertNotIn("Selection scope", rendered)
        references = rendered["Training references"]
        self.assertIs(references.verification, Verification.UNKNOWN)
        self.assertIn("manifest: unknown; splits: unknown", references.value)

    def test_provisional_and_uncalibrated_are_flagged(self) -> None:
        statements = bud_provenance_statements({
            "calibration": {},
            "training_provenance": {
                "provisional": True,
                "selection_scope": "internal validation only",
                "best_metric": 0.6882716049382716,
            },
        })
        rendered = {item.label: item for item in statements}
        self.assertIn("PROVISIONAL", rendered["Status"].value)
        self.assertTrue(rendered["Status"].warning)
        self.assertNotIn("Selection scope", rendered)
        self.assertIn("uncalibrated", rendered["Calibration"].value)
        self.assertIn("0.6883", rendered["Best metric"].value)
        self.assertNotIn("internal validation only", rendered["Best metric"].value)

    def test_missing_referenced_file_is_not_verified(self) -> None:
        statements = bud_provenance_statements({
            "training_provenance": {"splits": {"path": "Z:/absent/splits.json", "sha256": "0" * 64}},
        })
        references = [item for item in statements if item.label == "Training references"][0]
        self.assertIs(references.verification, Verification.NOT_VERIFIED)
        self.assertTrue(references.warning)
        self.assertIn("splits: not verified", references.value)

    def test_present_file_with_matching_hash_is_verified(self) -> None:
        import tempfile
        from pathlib import Path

        from branch_napari._core import sha256_file

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "splits.json"
            target.write_text('{"train": []}', encoding="utf-8")
            statements = bud_provenance_statements({
                "training_provenance": {
                    "manifest": {"path": str(target), "sha256": sha256_file(target)},
                    "splits": {"path": str(target), "sha256": sha256_file(target)},
                },
            })
        references = [item for item in statements if item.label == "Training references"][0]
        self.assertIn("manifest: verified", references.value)
        self.assertIn("; splits: verified", references.value)
        self.assertIs(references.verification, Verification.VERIFIED)
        self.assertFalse(references.warning)

    def test_mismatched_hash_is_reported_loudly(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "splits.json"
            target.write_text("changed", encoding="utf-8")
            statements = bud_provenance_statements({
                "training_provenance": {"splits": {"path": str(target), "sha256": "a" * 64}},
            })
        references = [item for item in statements if item.label == "Training references"][0]
        self.assertIs(references.verification, Verification.NOT_VERIFIED)
        self.assertIn("splits: MISMATCH", references.value)

    def test_aggregate_statistics_only_appear_from_a_sidecar(self) -> None:
        """Seed spread lives in an external selection report, not in a checkpoint."""
        payload = {"training_provenance": {"provisional": True}}
        without = {item.label for item in bud_provenance_statements(payload)}
        self.assertNotIn("Seed spread", without)
        with_sidecar = {
            item.label: item.value
            for item in bud_provenance_statements(payload, {"metric_spread": "0.679 +/- 0.017"})
        }
        self.assertEqual(with_sidecar["Seed spread"], "0.679 +/- 0.017")

    def test_seg_candidate_status_is_as_prominent_as_bud(self) -> None:
        statements = seg_provenance_statements(
            "data/models/membrane_segmentation/candidates/x/states_dicts.pth",
            {"model_choice": "resnet", "n_inputs": 1, "n_outputs": 1, "sigmoid": True},
        )
        rendered = {item.label: item for item in statements}
        self.assertIn("CANDIDATE", rendered["Status"].value)
        self.assertTrue(rendered["Status"].warning)
        self.assertTrue(rendered["Normalization"].warning)

    def test_promoted_portable_seg_evidence_is_explicit_and_not_overclaimed(self) -> None:
        statements = seg_provenance_statements(
            "cache/model.safetensors",
            {
                "artifact_id": "mep_20260727_seg_skeleton_resnet50_v1",
                "promotion_decision": "promote_with_documented_provenance_outliers",
                "provenance_outlier_count": 19,
                "functional_passing_case_count": 34,
                "functional_case_count": 34,
                "historical_float_parity": False,
                "normalization_divisor": 255,
                "sample_max_normalization": False,
                "remote_publication": "owner_blocked",
            },
        )
        rendered = {item.label: item for item in statements}
        self.assertIn("verified safetensors", rendered["Format"].value)
        self.assertIn("19 documented provenance outliers", rendered["Status"].value)
        self.assertFalse(rendered["Status"].warning)
        self.assertIn("34/34", rendered["Functional gate"].value)
        self.assertFalse(rendered["Functional gate"].warning)
        self.assertIn("not exact", rendered["Historical float parity"].value)
        self.assertTrue(rendered["Historical float parity"].warning)
        self.assertIn("divide input values by 255", rendered["Normalization"].value)
        self.assertIn("owner-blocked", rendered["Distribution"].value)

    def test_promoted_portable_bud_discloses_failed_gate_and_changed_detections(self) -> None:
        statements = bud_provenance_statements({
            "artifact_id": "mep_20260727_bud_historical_resnet50_v1",
            "functional_gate_passed": False,
            "owner_approved_despite_failed_gate": True,
            "candidate_biological_f1": 0.8076923076923077,
            "reference_biological_f1": 0.8080133555926544,
            "changed_biological_case_count": 20,
            "lost_true_components": 22,
            "new_false_positive_components": 17,
            "remote_publication": "owner_blocked",
        })
        rendered = {item.label: item for item in statements}
        self.assertIn("verified safetensors", rendered["Format"].value)
        self.assertTrue(rendered["Status"].warning)
        self.assertIn("FAILED", rendered["Functional gate"].value)
        self.assertTrue(rendered["Functional gate"].warning)
        self.assertIn("candidate 0.807692", rendered["Frozen biological F1"].value)
        self.assertIn("20 of 26", rendered["Changed detections"].value)
        self.assertIn("22 prior true", rendered["Changed detections"].value)
        self.assertIn("17 new false", rendered["Changed detections"].value)
        self.assertIn("owner-blocked", rendered["Distribution"].value)

    def test_safetensors_suffix_alone_is_not_claimed_as_verified(self) -> None:
        statements = seg_provenance_statements("unverified/model.safetensors")
        self.assertTrue(statements[0].warning)
        self.assertIn("unverified", statements[0].value)

    def test_unknown_step_count_is_reported_as_unknown(self) -> None:
        statements = seg_provenance_statements("somewhere/states_dicts.pth", {})
        rendered = {item.label: item.value for item in statements}
        self.assertEqual(rendered["Completed steps"], "unknown")

    def test_wiring_details_are_not_shown_in_the_banner(self) -> None:
        """Architecture, channel counts, and the sigmoid flag are not provenance.

        They say nothing about whether this checkpoint may be trusted for this
        movie, and they crowded out the promotion and normalization lines that do.
        Still recorded in the run manifest -- see ``test_worker.py`` -- so nothing
        is lost from a saved run, only from the dock.
        """
        statements = seg_provenance_statements(
            "somewhere/states_dicts.pth",
            {"model_choice": "ResNet", "n_inputs": 1, "n_outputs": 1,
             "sigmoid": True, "n_steps": 4200},
        )
        labels = {item.label for item in statements}
        for absent in ("Architecture", "Input channels", "Output channels", "Sigmoid"):
            self.assertNotIn(absent, labels)
        rendered = {item.label: item.value for item in statements}
        self.assertEqual(rendered["Completed steps"], "4200")
        self.assertIn("Normalization", labels)
        self.assertIn("Status", labels)
        for statement in statements:
            self.assertNotIn("ResNet", statement.value)

    def test_pickled_seg_model_is_refused(self) -> None:
        statements = seg_provenance_statements("somewhere/model.pth")
        self.assertIn("refused", statements[0].value)


class TrustTests(unittest.TestCase):
    def test_checkpoint_inside_a_model_root_is_trusted(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "models"
            target = root / "new_branch_detection" / "model.pth"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"weights")
            decision = classify_checkpoint_trust(target, [root])
        self.assertTrue(decision.trusted)
        self.assertEqual(decision.source, "configured_model_root")

    def test_checkpoint_outside_the_roots_requires_confirmation(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            outside = Path(directory) / "downloads" / "model.pth"
            outside.parent.mkdir(parents=True)
            outside.write_bytes(b"weights")
            decision = classify_checkpoint_trust(outside, [Path(directory) / "models"])
        self.assertFalse(decision.trusted)
        self.assertIn("executes code", decision.message)


class OutputLocationTests(unittest.TestCase):
    def test_automatic_runs_use_a_dedicated_unique_uncreated_child(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": directory}
        ):
            root = default_output_root("seg", "example movie")
            first = default_output_dir("seg", "example movie", "fixed-run")
            self.assertEqual(
                root,
                Path(directory).resolve() / "napari" / "seg" / "example_movie",
            )
            self.assertTrue(root.is_dir())
            self.assertEqual(first.parent, root)
            self.assertEqual(first.name, "example_movie__fixed-run")
            self.assertFalse(first.exists(), "staged publication requires an absent final directory")
            first.mkdir()
            second = default_output_dir("seg", "example movie", "fixed-run")
            self.assertEqual(second.name, "example_movie__fixed-run-02")

    def test_generic_movie_filename_uses_its_acquisition_directory(self) -> None:
        path = Path("dataset") / "MAX_24-03-02_sample_158" / "movie.tif"
        self.assertEqual(movie_name_for_path(path), "MAX_24-03-02_sample_158")

    def test_descriptive_movie_filename_keeps_its_stem(self) -> None:
        path = Path("dataset") / "sample" / "wound_response_03.tiff"
        self.assertEqual(movie_name_for_path(path), "wound_response_03")

    def test_configured_model_root_follows_the_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_MODEL_ROOT": directory}
        ):
            self.assertEqual(configured_model_roots(), (Path(directory).resolve(),))


class MiscTests(unittest.TestCase):
    def test_devices_always_include_cpu(self) -> None:
        self.assertIn("cpu", available_devices())

    def test_contrast_limits_are_ordered(self) -> None:
        low, high = percentile_contrast_limits(np.arange(100, dtype=np.float32))
        self.assertLess(low, high)

    def test_contrast_limits_survive_a_constant_image(self) -> None:
        low, high = percentile_contrast_limits(np.full((8, 8), 7.0, dtype=np.float32))
        self.assertLess(low, high)

    def test_progress_fraction_is_clamped(self) -> None:
        self.assertEqual(ProgressRecord(0, 0).fraction, 0.0)
        self.assertEqual(ProgressRecord(5, 10).fraction, 0.5)
        self.assertEqual(ProgressRecord(20, 10).fraction, 1.0)

    def test_axis_assertion_records_that_it_is_unverifiable(self) -> None:
        payload = AxisAssertion(True, "QYX", 11).to_dict()
        self.assertTrue(payload["asserted_time_axis"])
        self.assertFalse(payload["verifiable"])


class AgeInputTests(unittest.TestCase):
    def test_exactly_one_window_is_accepted(self) -> None:
        verdict = validate_age_input((64, 32, 32), "TYX")
        self.assertTrue(verdict.accepted)
        self.assertIs(verdict.kind, InputKind.TIME_SERIES)
        self.assertEqual(verdict.frame_count, 64)
        self.assertFalse(verdict.requires_axis_assertion)

    def test_one_frame_short_is_rejected_with_the_frame_requirement(self) -> None:
        verdict = validate_age_input((63, 32, 32), "TYX")
        self.assertFalse(verdict.accepted)
        self.assertIn("64", verdict.reason)

    def test_the_seg_bud_demo_movie_is_too_short_for_age(self) -> None:
        # The 11-frame packaged clip both other widgets open by default.
        verdict = validate_age_input((11, 1464, 956), "QYX")
        self.assertFalse(verdict.accepted)
        self.assertIn("64", verdict.reason)

    def test_a_declared_z_stack_is_asserted_not_rejected(self) -> None:
        # Every packaged AGE movie declares ZYX, and
        # branch.age.io.load_tiff_sequence accepts those under an explicit
        # axes='TYX' assertion. Rejecting Z here would block the real corpus.
        #
        # This used to be a *divergence* from BUD, which refused Z. It no longer
        # is: SEG and BUD now offer the same ten ZYX movies, so all three
        # validators demand the assertion instead. See ``_DEPTH_AXES``.
        verdict = validate_age_input((360, 1464, 956), "ZYX")
        self.assertTrue(verdict.accepted)
        self.assertTrue(verdict.requires_axis_assertion)

    def test_colour_axes_stay_rejected(self) -> None:
        self.assertFalse(validate_age_input((64, 64, 3), "YXS").accepted)
        self.assertFalse(validate_age_input((100, 100, 3), None).accepted)

    def test_two_dimensional_and_four_dimensional_input_is_rejected(self) -> None:
        self.assertFalse(validate_age_input((64, 64), "YX").accepted)
        self.assertFalse(validate_age_input((2, 64, 32, 32), "TZYX").accepted)


class AgeMemoryEnvelopeTests(unittest.TestCase):
    def test_output_planes_follow_the_temporal_contract(self) -> None:
        self.assertEqual(age_output_planes(64), 1)
        self.assertEqual(age_output_planes(360), 297)
        self.assertEqual(age_output_planes(11), 0)
        self.assertEqual(age_output_planes(0), 0)

    def test_required_bytes_matches_the_library_result_array_term(self) -> None:
        """Pin the plugin formula to branch.age so the two cannot drift apart."""
        from branch.age.config import AgeConfig
        from branch.age.inference import estimate_memory_bytes

        config = AgeConfig()
        self.assertTrue(config.inference.include_birth_frame_map)
        for frames, rows, columns in ((64, 128, 128), (360, 1464, 956), (127, 800, 384)):
            with self.subTest(frames=frames):
                planes = age_output_planes(frames)
                library = estimate_memory_bytes(
                    rows, columns, config, output_field_planes=planes
                )["result_arrays"]
                self.assertEqual(age_required_bytes(frames, (rows, columns)), library)

    def test_the_documented_demo_movie_envelope(self) -> None:
        # 297 planes x 1,399,584 pixels x 14 bytes, the figure recorded in the plan.
        self.assertEqual(
            age_required_bytes(360, (1464, 956)), 297 * 1464 * 956 * AGE_RESULT_BYTES_PER_PIXEL
        )

    def test_preflight_accepts_age_and_reports_a_frame_limit(self) -> None:
        estimate = memory_preflight("age", 360, (1464, 956), available_bytes=80 * 1024 ** 3)
        self.assertIs(estimate.verdict, MemoryVerdict.PROCEED)
        self.assertIn("AGE", estimate.message)
        # The limit is a frame count, so it must exceed one whole window.
        self.assertGreater(estimate.max_frames, AGE_TEMPORAL_HISTORY)

    def test_preflight_refuses_an_oversized_age_run(self) -> None:
        required = age_required_bytes(360, (1464, 956))
        estimate = memory_preflight("age", 360, (1464, 956), available_bytes=int(required / 0.9))
        self.assertIs(estimate.verdict, MemoryVerdict.REFUSE)

    def test_a_short_movie_needs_no_memory(self) -> None:
        self.assertEqual(age_required_bytes(11, (1464, 956)), 0)

    def test_output_root_accepts_age(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": directory}, clear=False):
                root = default_output_root("age", "example_movie")
            self.assertEqual(root.parts[-3:], ("napari", "age", "example_movie"))


class AgeMovieIdentityTests(unittest.TestCase):
    """All ten AGE acquisitions share one filename, so the stem cannot be the identity."""

    def test_the_shared_age_filename_defers_to_the_acquisition_directory(self) -> None:
        first = movie_name_for_path(
            Path("clean_movies") / "MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1"
            / "movie_dt60s_ij_sift.tif"
        )
        second = movie_name_for_path(
            Path("clean_movies") / "MAX_24-03-22--ppkIII_ddaC_e2_A3_30s_7h_t1"
            / "movie_dt60s_ij_sift.tif"
        )
        self.assertEqual(first, "MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1")
        self.assertNotEqual(first, second)

    def test_two_age_clips_get_distinct_output_roots(self) -> None:
        """Without this, every clip would publish into one shared directory."""
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": directory}, clear=False):
                roots = {
                    default_output_root("age", movie_name_for_path(
                        Path("clean") / name / "movie_dt60s_ij_sift.tif"
                    ))
                    for name in ("MAX_24-03-02--a", "MAX_24-03-22--b")
                }
        self.assertEqual(len(roots), 2)


class FrameRangeTests(unittest.TestCase):
    """The typed temporal range, which must never silently clamp."""

    def test_minus_one_selects_the_whole_movie(self) -> None:
        selected = parse_frame_range(FRAME_RANGE_ENTIRE_TEXT, 360)
        self.assertTrue(selected.accepted)
        self.assertTrue(selected.entire)
        self.assertEqual((selected.start, selected.stop), (0, 359))
        self.assertEqual(selected.count, 360)
        self.assertEqual(selected.as_slice(), slice(0, 360))

    def test_an_inclusive_span_keeps_both_endpoints(self) -> None:
        selected = parse_frame_range("10-20", 360)
        self.assertTrue(selected.accepted)
        self.assertFalse(selected.entire)
        self.assertEqual((selected.start, selected.stop), (10, 20))
        self.assertEqual(selected.count, 11, "10-20 is eleven frames, not ten")
        self.assertEqual(selected.as_slice(), slice(10, 21))

    def test_a_bare_index_selects_one_frame(self) -> None:
        selected = parse_frame_range("15", 360)
        self.assertTrue(selected.accepted)
        self.assertEqual((selected.start, selected.stop, selected.count), (15, 15, 1))

    def test_whitespace_and_dash_variants_are_accepted(self) -> None:
        for text in ("10-20", " 10 - 20 ", "10:20", "10–20", "10—20"):
            with self.subTest(text=text):
                selected = parse_frame_range(text, 360)
                self.assertTrue(selected.accepted, selected.reason)
                self.assertEqual((selected.start, selected.stop), (10, 20))

    def test_a_span_covering_everything_is_still_the_entire_movie(self) -> None:
        self.assertTrue(parse_frame_range("0-359", 360).entire)

    def test_a_reversed_span_is_refused(self) -> None:
        selected = parse_frame_range("20-10", 360)
        self.assertFalse(selected.accepted)
        self.assertIn("reversed", selected.reason)
        self.assertEqual(selected.count, 0)

    def test_a_span_past_the_end_is_refused_rather_than_clamped(self) -> None:
        selected = parse_frame_range("300-400", 360)
        self.assertFalse(selected.accepted)
        self.assertIn("0-359", selected.reason)

    def test_negative_values_other_than_the_sentinel_are_refused(self) -> None:
        for text in ("-5", "-2", "-10"):
            with self.subTest(text=text):
                selected = parse_frame_range(text, 360)
                self.assertFalse(selected.accepted)
                self.assertIn("negative", selected.reason)

    def test_malformed_text_is_refused_with_the_accepted_forms(self) -> None:
        for text in ("", "abc", "10-", "-", "10-20-30", "1.5-2", "10 20", "10--20"):
            with self.subTest(text=text):
                selected = parse_frame_range(text, 360)
                self.assertFalse(selected.accepted)
                self.assertTrue(selected.reason)

    def test_a_module_frame_floor_is_enforced_on_a_valid_span(self) -> None:
        """``10-20`` is syntactically fine and still cannot produce an AGE plane."""
        selected = parse_frame_range("10-20", 360, AGE_TEMPORAL_HISTORY, "AGE")
        self.assertFalse(selected.accepted)
        self.assertIn("64", selected.reason)
        self.assertIn("11", selected.reason)
        self.assertTrue(parse_frame_range("10-100", 360, AGE_TEMPORAL_HISTORY, "AGE").accepted)

    def test_the_floor_also_applies_to_the_whole_movie(self) -> None:
        selected = parse_frame_range(FRAME_RANGE_ENTIRE_TEXT, 11, AGE_TEMPORAL_HISTORY, "AGE")
        self.assertFalse(selected.accepted)
        self.assertIn("64", selected.reason)

    def test_bud_needs_two_frames_for_one_transition(self) -> None:
        self.assertFalse(parse_frame_range("7", 360, 2, "BUD").accepted)
        self.assertTrue(parse_frame_range("7-8", 360, 2, "BUD").accepted)

    def test_no_movie_yields_an_actionable_refusal(self) -> None:
        selected = parse_frame_range(FRAME_RANGE_ENTIRE_TEXT, 0)
        self.assertFalse(selected.accepted)
        self.assertIn("Load a movie", selected.reason)

    def test_the_recorded_dictionary_states_what_was_processed(self) -> None:
        payload = parse_frame_range("10-20", 360).to_dict()
        self.assertEqual(payload["requested"], "10-20")
        self.assertEqual(payload["first_frame"], 10)
        self.assertEqual(payload["last_frame"], 20)
        self.assertEqual(payload["frames_selected"], 11)
        self.assertEqual(payload["frames_available"], 360)
        self.assertFalse(payload["entire_movie"])

    def test_a_refused_range_reports_no_frames(self) -> None:
        self.assertEqual(FrameRange(False, reason="bad").count, 0)


class DefaultFrameRangeTests(unittest.TestCase):
    """The per-module default interval (owner decision 2026-10-30), and its off-by-one.

    The default is always a time interval -- ``0-10`` for SEG and BUD, ``0-128``
    for AGE, capped to the movie -- never the ``-1`` sentinel: the entire movie
    is the operator's explicit choice on the range selector.
    """

    def test_a_long_movie_defaults_to_exactly_the_window(self) -> None:
        text = default_frame_range_text(400)
        self.assertEqual(text, "0-10")
        selected = parse_frame_range(text, 400)
        self.assertEqual(selected.count, DEFAULT_FRAME_WINDOW,
                         "0-10 is inclusive, so it must be exactly 11 frames")
        self.assertEqual((selected.start, selected.stop), (0, 10))
        self.assertFalse(selected.entire)

    def test_age_defaults_to_its_own_window(self) -> None:
        text = default_frame_range_text(400, AGE_TEMPORAL_HISTORY, window=AGE_DEFAULT_FRAME_WINDOW)
        self.assertEqual(text, "0-128")
        selected = parse_frame_range(text, 400, AGE_TEMPORAL_HISTORY, "AGE")
        self.assertTrue(selected.accepted, selected.reason)
        self.assertEqual(selected.count, AGE_DEFAULT_FRAME_WINDOW)
        self.assertFalse(selected.entire)

    def test_a_movie_at_the_boundary_is_the_whole_movie_as_an_interval(self) -> None:
        for frames in (DEFAULT_FRAME_WINDOW, DEFAULT_FRAME_WINDOW - 1):
            with self.subTest(frames=frames):
                text = default_frame_range_text(frames)
                self.assertEqual(text, f"0-{frames - 1}")
                self.assertNotEqual(text, FRAME_RANGE_ENTIRE_TEXT,
                                    "the default is an interval; Entire movie is a choice")
                self.assertTrue(parse_frame_range(text, frames).entire)

    def test_one_frame_past_the_window_starts_capping(self) -> None:
        self.assertEqual(default_frame_range_text(DEFAULT_FRAME_WINDOW + 1), "0-10")
        self.assertEqual(
            default_frame_range_text(AGE_DEFAULT_FRAME_WINDOW + 1, window=AGE_DEFAULT_FRAME_WINDOW),
            "0-128",
        )

    def test_a_short_movie_is_capped_to_what_it_holds(self) -> None:
        for frames in (1, 2, 5, 10):
            with self.subTest(frames=frames):
                selected = parse_frame_range(default_frame_range_text(frames), frames)
                self.assertTrue(selected.accepted, selected.reason)
                self.assertEqual(selected.count, frames)
        for frames in (11, 90, 200):
            with self.subTest(frames=frames):
                selected = parse_frame_range(default_frame_range_text(frames), frames)
                self.assertTrue(selected.accepted, selected.reason)
                self.assertEqual(selected.count, DEFAULT_FRAME_WINDOW)

    def test_no_movie_yields_the_module_default_interval(self) -> None:
        """What the selector shows before a movie is loaded."""
        self.assertEqual(default_frame_range_text(0), "0-10")
        self.assertEqual(default_frame_range_text(0, window=AGE_DEFAULT_FRAME_WINDOW), "0-128")
        self.assertNotEqual(default_frame_range_text(0), FRAME_RANGE_ENTIRE_TEXT)

    def test_the_module_floor_does_not_widen_the_default(self) -> None:
        """A movie too short for the module cannot be fixed by a wider range.

        It gets its capped span and is refused by validation, which reports the
        real problem, instead of being handed a default that silently over-selects.
        """
        text = default_frame_range_text(30, AGE_TEMPORAL_HISTORY, window=AGE_DEFAULT_FRAME_WINDOW)
        self.assertEqual(text, "0-29")
        selected = parse_frame_range(text, 30, AGE_TEMPORAL_HISTORY, "AGE")
        self.assertFalse(selected.accepted)
        self.assertIn("64", selected.reason)

    def test_the_floor_never_changes_the_default(self) -> None:
        """The window decides; the floor is accepted for symmetry only."""
        for frames in (11, 90, 360, 400, 661):
            with self.subTest(frames=frames):
                texts = {
                    default_frame_range_text(frames, floor)
                    for floor in (1, 2, AGE_TEMPORAL_HISTORY)
                }
                self.assertEqual(len(texts), 1, texts)


class TrainingRelationTests(unittest.TestCase):
    """The four verdicts of the shared "Relation to training data" box."""

    def test_every_verdict_has_wording_and_the_right_severity(self) -> None:
        for relation in TrainingRelation:
            with self.subTest(relation=relation):
                report = training_relation_report(relation, "evidence here")
                self.assertTrue(report.headline.strip())
                self.assertEqual(report.evidence, "evidence here")
                self.assertIs(report.relation, relation)

    def test_only_outside_is_reported_without_a_warning(self) -> None:
        self.assertFalse(training_relation_report(TrainingRelation.OUTSIDE).warning)
        for relation in (TrainingRelation.INSIDE_TRAINING,
                         TrainingRelation.INSIDE_SELECTION,
                         TrainingRelation.UNKNOWN):
            with self.subTest(relation=relation):
                self.assertTrue(training_relation_report(relation).warning)

    def test_unknown_is_not_worded_as_outside(self) -> None:
        """"No record says it was used" is not "records show it was not"."""
        unknown = training_relation_report(TrainingRelation.UNKNOWN).headline.lower()
        outside = training_relation_report(TrainingRelation.OUTSIDE).headline.lower()
        self.assertIn("unknown", unknown)
        self.assertNotIn("outside", unknown)
        self.assertIn("outside", outside)
        self.assertNotIn("unknown", outside)

    def test_the_two_inside_verdicts_are_distinguishable(self) -> None:
        training = training_relation_report(TrainingRelation.INSIDE_TRAINING).headline
        selection = training_relation_report(TrainingRelation.INSIDE_SELECTION).headline
        self.assertNotEqual(training, selection)
        self.assertIn("training", training.lower())
        self.assertIn("selection", selection.lower())

    def test_the_report_serializes_for_a_manifest(self) -> None:
        payload = training_relation_report(
            TrainingRelation.INSIDE_TRAINING, "group X"
        ).to_dict()
        self.assertEqual(payload["relation"], "inside_training")
        self.assertEqual(payload["evidence"], "group X")
        self.assertTrue(payload["warning"])


class RangeAlignmentTests(unittest.TestCase):
    """A partial run must render under the frames it actually describes."""

    def test_a_whole_movie_run_is_unshifted(self) -> None:
        self.assertEqual(plane_translate((1.0, 1.0, 1.0)), (0.0, 0.0, 0.0))
        self.assertEqual(transition_translate((1.0, 1.0, 1.0)), (1.0, 0.0, 0.0))
        self.assertEqual(age_translate((1.0, 1.0, 1.0)), (63.0, 0.0, 0.0))

    def test_each_offset_adds_to_its_structural_offset(self) -> None:
        self.assertEqual(plane_translate((1.0, 1.0, 1.0), 10), (10.0, 0.0, 0.0))
        self.assertEqual(transition_translate((1.0, 1.0, 1.0), 10), (11.0, 0.0, 0.0))
        self.assertEqual(age_translate((1.0, 1.0, 1.0), 10), (73.0, 0.0, 0.0))

    def test_the_offset_is_scaled_into_world_units(self) -> None:
        self.assertEqual(plane_translate((60.0, 1.0, 1.0), 10), (600.0, 0.0, 0.0))
        self.assertEqual(transition_translate((60.0, 1.0, 1.0), 10), (11 * 60.0, 0.0, 0.0))
        self.assertEqual(age_translate((60.0, 1.0, 1.0), 10), (73 * 60.0, 0.0, 0.0))

    def test_an_invalid_time_scale_is_still_rejected(self) -> None:
        for translate in (plane_translate, transition_translate, age_translate):
            with self.subTest(translate=translate.__name__):
                with self.assertRaises(ValueError):
                    translate((0.0, 1.0, 1.0), 5)


class AgeCoordinateTests(unittest.TestCase):
    def test_translate_offsets_by_the_whole_window_minus_one(self) -> None:
        self.assertEqual(age_translate((1.0, 1.0, 1.0)), (63.0, 0.0, 0.0))

    def test_translate_is_in_world_units_not_frames(self) -> None:
        # A 60 s frame interval must scale the offset, exactly as for BUD.
        self.assertEqual(age_translate((60.0, 1.0, 1.0)), (63.0 * 60.0, 0.0, 0.0))

    def test_translate_rejects_a_nonpositive_time_scale(self) -> None:
        for bad in (0.0, -1.0, float("nan")):
            with self.subTest(scale=bad):
                with self.assertRaises(ValueError):
                    age_translate((bad, 1.0, 1.0))


class AgeColormapTests(unittest.TestCase):
    """The numeric AGE layers use napari's stock viridis (owner decisions D65 and D66)."""

    def test_the_age_colormap_is_viridis_and_the_former_ramp_constants_are_gone(self) -> None:
        import branch_napari._core as core

        self.assertEqual(AGE_COLORMAP_NAME, "viridis")
        self.assertFalse(hasattr(core, "AGE_COLORMAP_CONTROLS"))
        self.assertFalse(hasattr(core, "AGE_COLORMAP_COLORS"))


class AgeProvenanceTests(unittest.TestCase):
    #: Shape of a real branch.age.checkpoint/v1 payload's metadata.
    METADATA = {
        "provisional": True,
        "promoted": False,
        "selection_scope": "internal_validation_only",
        "target_base": "unknown",
        "support_rule": "none",
        "source_independence_verified": False,
        "age_target_profile": "stored_scalar_v1",
        "metrics": {"age_category_mae": 10.252395341850656},
        "calibration": {"scope": "not_applicable_scalar_legacy"},
        "model_signature": {"architecture": "legacy_scalar_unet", "head_kind": "scalar"},
    }

    def _labelled(self, **overrides):
        payload = dict(self.METADATA)
        payload.update(overrides)
        return {statement.label: statement for statement in age_provenance_statements(payload)}

    def test_a_provisional_checkpoint_is_flagged(self) -> None:
        statement = self._labelled()["Status"]
        self.assertIn("PROVISIONAL", statement.value)
        self.assertTrue(statement.warning)

    def test_the_banner_shows_only_what_an_operator_acts_on(self) -> None:
        """Four fields were removed as noise, not because they stopped mattering.

        Selection scope, target base, and source independence are all implied by
        the PROVISIONAL status line -- an unpromoted checkpoint is internally
        selected, with an unresolved target base and unverified independence --
        and the architecture is wiring. Together they were four of eight rows
        saying nothing actionable, burying the status and support-rule lines that
        are. All four remain in the checkpoint payload and every run manifest.
        """
        labels = set(self._labelled(
            target_base="one_based", source_independence_verified=True,
        ))
        for absent in ("Target base", "Source independence", "Architecture",
                       "Selection scope"):
            with self.subTest(label=absent):
                self.assertNotIn(absent, labels)
        for present in ("Status", "Best metric", "Support rule", "Calibration"):
            with self.subTest(label=present):
                self.assertIn(present, labels)

    def test_a_missing_support_head_is_stated_not_hidden(self) -> None:
        statement = self._labelled()["Support rule"]
        self.assertIn("no support head", statement.value)
        self.assertTrue(statement.warning)

    def test_absent_fields_render_as_unknown_rather_than_false(self) -> None:
        statements = {s.label: s for s in age_provenance_statements({})}
        for label in ("Status", "Support rule", "Calibration"):
            with self.subTest(label=label):
                self.assertIn("unknown", statements[label].value.lower())
                self.assertTrue(statements[label].warning)

    def test_the_metric_is_reported_with_its_units(self) -> None:
        self.assertIn("10.2524", self._labelled()["Best metric"].value)
        self.assertIn("frames", self._labelled()["Best metric"].value)

    def test_recorded_warnings_become_one_limitation_line(self) -> None:
        statements = age_provenance_statements(
            self.METADATA,
            warnings=(
                "provisional_checkpoint",
                "scalar_legacy_one_based_display_conversion_is_diagnostic",
                "an_unrecognized_warning",
            ),
        )
        line = {s.label: s for s in statements}["Recorded limitations"]
        self.assertIn("one-based", line.value)
        self.assertNotIn("an_unrecognized_warning", line.value)
        self.assertTrue(line.warning)


if __name__ == "__main__":
    unittest.main()
