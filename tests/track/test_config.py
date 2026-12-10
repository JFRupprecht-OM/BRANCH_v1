"""The default TrackConfig is the reference's parameter table, verbatim.

The asserted table is what stops a threshold drifting silently. Every value was
read off the reference function signatures during milestone M1.
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from branch.track.config import (
    PROVENANCE_UNKNOWN,
    ProvenanceUnknown,
    TrackConfig,
    TrackConfigError,
)
from branch.track.contracts import LabelProfile

#: branchtrack-copy defaults, measured:
#:   junction_tracking.reconstruct_tracks   -> (30, 2π/3, 0.3, 0.3, False)
#:   sbpt.reconstruct_tracks                -> (0.7, 0.7, π/2, 48, False)
#:   track_branch.get_branches              -> (0.7, 5, False)
REFERENCE_DEFAULTS = {
    "basis_min_edge_pixels": 4,
    "junction_distance_thresh": 30.0,
    "junction_max_angle": 2.0 * math.pi / 3.0,
    "junction_angle_weight": 10.0,
    "junction_birth_cost": 0.3,
    "junction_death_cost": 0.3,
    "tip_max_dist": 48.0,
    "tip_max_angle": math.pi / 2.0,
    "tip_birth_cost": 0.7,
    "tip_death_cost": 0.7,
    "pixel_dist_accepted": 5.0,
    "min_jaccard": 0.7,
    "pixel_tolerance": 5.0,
    "cost_int_factor": 1000,
    "draw_length": 10,
    "min_branch_frames": 3,
    "crop_margin": 20,
    "angle_measurement_pixels": 8,
    "dist_scan_surrounding": 30.0,
    "min_track_length": 20,
}


class DefaultTableTests(unittest.TestCase):
    def test_defaults_match_the_reference_table(self) -> None:
        config = TrackConfig()
        for name, expected in REFERENCE_DEFAULTS.items():
            with self.subTest(parameter=name):
                self.assertEqual(getattr(config, name), expected)

    def test_tip_gate_is_the_code_value_not_the_manuscript_one(self) -> None:
        """48 px, not the manuscript's 40. Owner decision: the code wins."""
        self.assertEqual(TrackConfig().tip_max_dist, 48.0)

    def test_the_validated_builder_is_the_default(self) -> None:
        """legacy_to_graph_v0 produced the packaged artifacts.

        mask2nx is newer, but shipping it as the default would leave the default
        configuration validated by nothing.
        """
        self.assertEqual(TrackConfig().graph_builder, "legacy_to_graph_v0")

    def test_the_reference_detection_order_is_the_default(self) -> None:
        self.assertEqual(TrackConfig().detection_order, "reference_insertion_v0")

    def test_cycle_removal_is_off_by_default(self) -> None:
        """BRANCH_REFACTOR_PLAN.md:216 keeps cycles closed before PRUNE."""
        self.assertFalse(TrackConfig().mask2nx_cycle_removal)

    def test_default_profile_is_the_one_that_made_the_artifacts(self) -> None:
        self.assertIs(TrackConfig().label_profile, LabelProfile.SOMA_MARKED)


class ProvenanceUnknownTests(unittest.TestCase):
    def test_the_three_unrecorded_parameters_are_not_defaulted(self) -> None:
        config = TrackConfig()
        for name in ("min_time_points", "frame_interval_s", "pixels_per_um"):
            with self.subTest(parameter=name):
                self.assertIsInstance(getattr(config, name), ProvenanceUnknown)

    def test_reading_an_unknown_parameter_raises_an_actionable_error(self) -> None:
        config = TrackConfig()
        with self.assertRaises(TrackConfigError) as caught:
            config.require_frame_interval_s()
        message = str(caught.exception)
        self.assertIn("frame_interval_s", message)
        self.assertIn("--frame-interval-s", message)

    def test_the_frame_interval_error_names_the_corpus_values(self) -> None:
        """The packaged 1 s is wrong; the message must say what to pass instead."""
        with self.assertRaises(TrackConfigError) as caught:
            TrackConfig().require_frame_interval_s()
        self.assertIn("30", str(caught.exception))

    def test_supplied_values_are_returned(self) -> None:
        config = TrackConfig(min_time_points=3, frame_interval_s=30.0, pixels_per_um=16.0)
        self.assertEqual(config.require_min_time_points(), 3)
        self.assertEqual(config.require_frame_interval_s(), 30.0)
        self.assertEqual(config.require_pixels_per_um(), 16.0)

    def test_legacy_replay_reproduces_the_packaged_one_second_axis(self) -> None:
        config = TrackConfig(legacy_replay=True)
        self.assertEqual(config.require_frame_interval_s(), 1.0)
        self.assertEqual(config.dt_source, "legacy_replay")

    def test_legacy_replay_and_an_explicit_interval_are_mutually_exclusive(self) -> None:
        with self.assertRaisesRegex(TrackConfigError, "do not supply both"):
            TrackConfig(legacy_replay=True, frame_interval_s=30.0)

    def test_dt_source_distinguishes_corrected_from_reproduced(self) -> None:
        self.assertEqual(TrackConfig().dt_source, "unset")
        self.assertEqual(TrackConfig(frame_interval_s=60.0).dt_source, "explicit")


class ValidationTests(unittest.TestCase):
    def test_unknown_graph_builder_is_rejected(self) -> None:
        with self.assertRaisesRegex(TrackConfigError, "graph_builder"):
            TrackConfig(graph_builder="skan_v2")

    def test_unknown_detection_order_is_rejected(self) -> None:
        with self.assertRaisesRegex(TrackConfigError, "detection_order"):
            TrackConfig(detection_order="column_major")

    def test_unknown_sort_kind_is_rejected(self) -> None:
        with self.assertRaisesRegex(TrackConfigError, "branch_sort_kind"):
            TrackConfig(branch_sort_kind="heapsort")

    def test_cycle_removal_requires_the_builder_that_has_it(self) -> None:
        with self.assertRaisesRegex(TrackConfigError, "mask2nx"):
            TrackConfig(mask2nx_cycle_removal=True)
        TrackConfig(graph_builder="dendrotree_mask2nx_v1", mask2nx_cycle_removal=True)

    def test_non_positive_thresholds_are_rejected(self) -> None:
        for name in ("junction_distance_thresh", "tip_max_dist", "pixel_tolerance"):
            with self.subTest(parameter=name), self.assertRaises(TrackConfigError):
                TrackConfig(**{name: 0.0})

    def test_jaccard_must_lie_in_the_unit_interval(self) -> None:
        with self.assertRaisesRegex(TrackConfigError, "min_jaccard"):
            TrackConfig(min_jaccard=1.5)

    def test_a_string_profile_is_coerced(self) -> None:
        self.assertIs(TrackConfig(label_profile="binary_v1").label_profile,
                      LabelProfile.BINARY)


class SerializationTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        original = TrackConfig(label_profile=LabelProfile.BINARY, tip_max_dist=40.0,
                               frame_interval_s=30.0, pixels_per_um=16.0)
        restored = TrackConfig.from_dict(original.to_dict())
        self.assertEqual(restored.to_dict(), original.to_dict())

    def test_unknown_parameters_survive_the_round_trip_as_unknown(self) -> None:
        """None on the wire means unknown, and must not become a real value."""
        restored = TrackConfig.from_dict(TrackConfig().to_dict())
        self.assertIsInstance(restored.frame_interval_s, ProvenanceUnknown)
        self.assertIs(restored.frame_interval_s, PROVENANCE_UNKNOWN)

    def test_the_snapshot_records_what_label_two_meant(self) -> None:
        payload = TrackConfig(label_profile=LabelProfile.SOMA_MARKED).to_dict()
        self.assertEqual(payload["contact_semantics"], "soma")

    def test_unknown_keys_are_rejected_rather_than_ignored(self) -> None:
        payload = TrackConfig().to_dict()
        payload["tip_max_distance"] = 48.0  # plausible typo
        with self.assertRaisesRegex(TrackConfigError, "tip_max_distance"):
            TrackConfig.from_dict(payload)

    def test_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"tip_max_dist": 42.0}), encoding="utf-8")
            self.assertEqual(TrackConfig.from_json(path).tip_max_dist, 42.0)

    def test_a_missing_config_file_names_the_path(self) -> None:
        with self.assertRaisesRegex(TrackConfigError, "was not found"):
            TrackConfig.from_json("no/such/config.json")


if __name__ == "__main__":
    unittest.main()
