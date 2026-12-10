import gc
from pathlib import Path
import tempfile
import unittest

import numpy as np

from branch.age.config import AgeConfig
from branch.age.inference import (
    AgeInferenceCancelled,
    estimate_age_movie,
    estimate_age_window,
    estimate_memory_bytes,
)
from branch.age.io import DiskArrayStore
from tests.age.fixtures import (
    constant_predictor,
    constant_scalar_predictor,
    metadata,
    tiny_config,
)


class ScalarHeadInferenceTests(unittest.TestCase):
    """The scalar head is the shipped default; its conversion is one-based."""

    def test_stored_index_converts_to_zero_based_age_and_birth_frame(self):
        config = tiny_config(architecture="legacy_scalar_unet")
        result = estimate_age_window(
            np.zeros((64, 8, 8), dtype=np.uint8),
            predictor=constant_scalar_predictor(config, stored_index=4.0),
            metadata=metadata(),
        )
        self.assertEqual(result.age_frames.shape, (1, 8, 8))
        self.assertEqual(result.source_frame_indices.tolist(), [63])
        self.assertTrue(result.validity_mask.all())
        np.testing.assert_allclose(result.age_frames, 3.0, atol=1e-5)
        np.testing.assert_allclose(result.birth_frame_map, 60.0, atol=1e-5)
        self.assertFalse(result.capped_mask.any())

    def test_conversion_is_reported_as_a_diagnostic_not_a_resolved_base(self):
        result = estimate_age_window(
            np.zeros((64, 8, 8), dtype=np.uint8),
            predictor=constant_scalar_predictor(stored_index=4.0),
            metadata=metadata(),
        )
        self.assertIn("scalar_legacy_one_based_display_conversion_is_diagnostic", result.warnings)
        self.assertIn("provisional_checkpoint", result.warnings)

    def test_promoted_stabilized_runtime_records_qualified_release_limits(self):
        predictor = constant_scalar_predictor(stored_index=4.0)
        predictor.checkpoint_metadata.update(
            {
                "artifact_id": "mep_20260727_age_weighted_resnet50_v1",
                "artifact_version": "1.0.0",
                "manifest_sha256": "4d02d71e9dbfe3dba2981b1a3dfc7b915a42b6124efb895e313e768987b980f7",
                "production_alias": "age-default",
                "release_record_sha256": "0d0c5972695d5272de3d6984a913ff879d29e2cbdcae81791fdac7c272a2b874",
                "provisional": False,
                "promoted": True,
                "runtime_contract_kind": "new_stabilized_runtime_not_historical_reproduction",
                "historical_numerical_equivalence": False,
                "historical_reference_expected_case_count": 33,
                "historical_reference_valid_case_count": 31,
            }
        )
        result = estimate_age_window(
            np.zeros((64, 8, 8), dtype=np.uint8),
            predictor=predictor,
            metadata=metadata(),
        )
        self.assertNotIn("provisional_checkpoint", result.warnings)
        self.assertIn("stabilized_runtime_not_historical_reproduction", result.warnings)
        self.assertIn("incomplete_historical_reference_set", result.warnings)
        checkpoint = result.run_manifest["checkpoint"]
        self.assertEqual(checkpoint["production_alias"], "age-default")
        self.assertFalse(checkpoint["historical_numerical_equivalence"])
        self.assertEqual(checkpoint["historical_reference_valid_case_count"], 31)

    def test_stored_zero_is_invalid_and_the_terminal_bin_is_capped(self):
        blank = estimate_age_window(
            np.zeros((64, 8, 8), dtype=np.uint8),
            predictor=constant_scalar_predictor(stored_index=0.0),
            metadata=metadata(),
        )
        self.assertFalse(blank.validity_mask.any())
        np.testing.assert_array_equal(blank.age_frames, 0.0)
        self.assertTrue(np.isnan(blank.birth_frame_map).all())

        terminal = estimate_age_window(
            np.zeros((64, 8, 8), dtype=np.uint8),
            predictor=constant_scalar_predictor(stored_index=64.0),
            metadata=metadata(),
        )
        self.assertTrue(terminal.capped_mask.all())
        np.testing.assert_allclose(terminal.age_frames, 63.0, atol=1e-5)
        self.assertTrue(np.isnan(terminal.birth_frame_map).all())

    def test_scalar_inference_is_tiling_profile_invariant(self):
        first = tiny_config(architecture="legacy_scalar_unet").to_dict()
        first["tiling"].update({"tile_size": 16, "overlap": 4, "batch_size": 1})
        second = tiny_config(architecture="legacy_scalar_unet").to_dict()
        second["tiling"].update({"tile_size": 32, "overlap": 8, "batch_size": 3})
        movie = np.arange(64 * 23 * 29, dtype=np.float32).reshape(64, 23, 29) % 255
        results = [
            estimate_age_movie(
                movie,
                predictor=constant_scalar_predictor(AgeConfig.from_dict(payload), stored_index=9.0),
                metadata=metadata(),
            )
            for payload in (first, second)
        ]
        np.testing.assert_allclose(results[0].age_frames, results[1].age_frames, atol=1e-6)
        np.testing.assert_array_equal(results[0].validity_mask, results[1].validity_mask)

    def test_memory_preflight_drops_the_support_and_class_channels(self):
        scalar = estimate_memory_bytes(512, 512, tiny_config(architecture="legacy_scalar_unet"))
        two_head = estimate_memory_bytes(512, 512, tiny_config())
        self.assertEqual(scalar["support_logit_accumulator"], 0)
        self.assertEqual(scalar["probability_row_block"], 0)
        self.assertGreater(two_head["support_logit_accumulator"], 0)
        self.assertLess(scalar["estimated_total"], two_head["estimated_total"])


class InferenceTests(unittest.TestCase):
    def test_single_window_contract_and_birth_map(self):
        config = tiny_config()
        result = estimate_age_window(
            np.zeros((64, 9, 11), dtype=np.uint8),
            predictor=constant_predictor(config, age_class=3),
            metadata=metadata(),
        )
        self.assertEqual(result.age_frames.shape, (1, 9, 11))
        self.assertEqual(result.source_frame_indices.tolist(), [63])
        self.assertTrue(result.validity_mask.all())
        np.testing.assert_allclose(result.age_frames, 3.0, atol=1e-5)
        np.testing.assert_allclose(result.birth_frame_map, 60.0, atol=1e-5)
        self.assertIn("provisional_checkpoint", result.warnings)

    def test_full_movie_alignment_progress_and_external_mask(self):
        config = tiny_config()
        movie = np.zeros((66, 16, 16), dtype=np.uint8)
        mask = np.ones(movie.shape, dtype=bool)
        mask[64, :, :8] = False
        events = []
        result = estimate_age_movie(
            movie,
            predictor=constant_predictor(config),
            metadata=metadata(66),
            external_mask=mask,
            progress=events.append,
        )
        self.assertEqual(result.source_frame_indices.tolist(), [63, 64, 65])
        self.assertEqual([event.completed for event in events], [1, 2, 3])
        self.assertTrue(all(event.total == 3 for event in events))
        self.assertFalse(result.validity_mask[1, :, :8].any())
        self.assertTrue(result.validity_mask[1, :, 8:].all())

    def test_cancellation_stops_before_a_partial_result(self):
        calls = 0

        def cancelled():
            nonlocal calls
            calls += 1
            return calls >= 2

        with self.assertRaises(AgeInferenceCancelled):
            estimate_age_movie(
                np.zeros((65, 16, 16), dtype=np.uint8),
                predictor=constant_predictor(),
                metadata=metadata(65),
                should_cancel=cancelled,
            )

    def test_constant_predictor_is_tiling_profile_invariant(self):
        first = tiny_config().to_dict()
        first["tiling"].update({"tile_size": 16, "overlap": 4, "batch_size": 1})
        second = tiny_config().to_dict()
        second["tiling"].update({"tile_size": 32, "overlap": 8, "batch_size": 3})
        config_a = AgeConfig.from_dict(first)
        config_b = AgeConfig.from_dict(second)
        movie = np.arange(64 * 23 * 29, dtype=np.float32).reshape(64, 23, 29) % 255
        result_a = estimate_age_movie(
            movie,
            predictor=constant_predictor(config_a, age_class=7),
            metadata=metadata(),
        )
        result_b = estimate_age_movie(
            movie,
            predictor=constant_predictor(config_b, age_class=7),
            metadata=metadata(),
        )
        np.testing.assert_allclose(result_a.age_frames, result_b.age_frames, atol=1e-6)
        np.testing.assert_array_equal(result_a.validity_mask, result_b.validity_mask)

    def test_reverse_and_stability_domains(self):
        payload = tiny_config().to_dict()
        payload["inference"]["include_reverse"] = True
        payload["inference"]["include_stability"] = True
        config = AgeConfig.from_dict(payload)
        events = []
        result = estimate_age_movie(
            np.zeros((127, 8, 8), dtype=np.uint8),
            predictor=constant_predictor(config, age_class=5),
            metadata=metadata(127),
            progress=events.append,
        )
        self.assertEqual(result.forward.values.shape[0], 64)
        self.assertEqual(result.reverse_survival.values.shape[0], 64)
        self.assertEqual(result.reverse_survival.source_frame_indices.tolist(), list(range(64)))
        self.assertEqual(result.stability.values.shape, (1, 8, 8))
        self.assertEqual(result.stability.source_frame_indices.tolist(), [63])
        np.testing.assert_allclose(result.stability.values, 5.0, atol=1e-5)
        self.assertEqual(events[-1].completed, events[-1].total)
        self.assertEqual({event.phase for event in events}, {"forward_inference", "reverse_inference"})

    def test_disk_backing_covers_forward_reverse_and_stability_results(self):
        payload = tiny_config().to_dict()
        payload["inference"]["include_reverse"] = True
        payload["inference"]["include_stability"] = True
        config = AgeConfig.from_dict(payload)
        def is_disk_backed(array):
            current = array
            seen = set()
            while current is not None and id(current) not in seen:
                if isinstance(current, np.memmap):
                    return True
                seen.add(id(current))
                current = getattr(current, "base", None)
            return False

        with tempfile.TemporaryDirectory() as directory:
            store = DiskArrayStore(Path(directory) / "buffers")
            result = None
            try:
                result = estimate_age_movie(
                    np.zeros((127, 8, 8), dtype=np.uint8),
                    predictor=constant_predictor(config, age_class=5),
                    metadata=metadata(127),
                    _array_allocator=store,
                    _result_storage="disk_memmap",
                )
                self.assertGreater(store.allocated_bytes, 0)
                self.assertEqual(
                    result.run_manifest["runtime"]["result_array_storage"],
                    "disk_memmap",
                )
                self.assertTrue(is_disk_backed(result.forward.values))
                self.assertTrue(is_disk_backed(result.reverse_survival.values))
                self.assertTrue(is_disk_backed(result.stability.values))
            finally:
                del result
                gc.collect()
                store.close()

    def test_external_mask_and_nonfinite_validation(self):
        movie = np.zeros((64, 8, 8), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "External AGE mask"):
            estimate_age_movie(
                movie,
                predictor=constant_predictor(),
                metadata=metadata(),
                external_mask=np.ones((64, 7, 8), dtype=bool),
            )
        movie[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            estimate_age_movie(
                movie,
                predictor=constant_predictor(),
                metadata=metadata(),
            )

    def test_memory_preflight_accounts_for_row_block_and_results(self):
        config = tiny_config()
        estimate = estimate_memory_bytes(1464, 956, config, output_field_planes=10)
        self.assertEqual(estimate["input_window"], 64 * 1464 * 956 * 4)
        self.assertGreater(estimate["age_logit_accumulator"], 0)
        self.assertGreater(estimate["probability_row_block"], 0)
        self.assertEqual(estimate["probability_volume"], 0)
        self.assertEqual(estimate["estimated_total"], sum(
            value for key, value in estimate.items() if key != "estimated_total"
        ))


if __name__ == "__main__":
    unittest.main()
