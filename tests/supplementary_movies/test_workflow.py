from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from branch.age.visualization import compose_age_membrane_rgb
from tools.supplementary_movies.catalog import (
    TrainingExclusionError,
    load_catalog,
    select_candidate,
)
from tools.supplementary_movies.render import contrast_transform
from tools.supplementary_movies.workflow import _cached_inference, generate_candidate


def _ci23_unresolved_catalog():
    """The catalog with CI23's seg-default membership set back to 'unresolved', its state before D72."""
    catalog = deepcopy(load_catalog())
    catalog["sources"]["CI23"]["model_exclusions"]["seg-default"]["status"] = "unresolved"
    return catalog


def _stub_age(frame_count=66, shape=(8, 8)):
    planes = frame_count - 63
    values = np.zeros((planes,) + shape, dtype=np.float32)
    values[:, 2:6, 2:6] = 20.0
    valid = np.zeros(values.shape, dtype=bool)
    valid[:, 2:6, 2:6] = True
    return SimpleNamespace(
        age_frames=values,
        validity_mask=valid,
        confidence_map=valid.astype(np.float32),
        source_frame_indices=np.arange(63, frame_count, dtype=np.int64),
        metadata=SimpleNamespace(
            frame_count=frame_count, frame_indices=np.arange(frame_count, dtype=np.int64)
        ),
    )


class SupplementaryMovieWorkflowTests(unittest.TestCase):
    def test_inference_cache_reuses_one_exact_result_per_source_and_kind(self):
        calls = []
        result = object()

        def produce():
            calls.append("called")
            return result

        cache = {}
        first = _cached_inference(cache, "CIV22", "age", produce)
        second = _cached_inference(cache, "CIV22", "age", produce)
        self.assertIs(first, result)
        self.assertIs(second, result)
        self.assertEqual(calls, ["called"])

    def test_training_gate_runs_before_inference_or_output(self):
        catalog = _ci23_unresolved_catalog()
        candidate = select_candidate(catalog, "S3", "v3")
        audit = {
            "candidates": [{
                "candidate_id": candidate["candidate_id"],
                "sources_valid": True,
                "models_valid": True,
            }],
        }
        with (
            patch(
                "tools.supplementary_movies.workflow.audit_catalog",
                return_value=audit,
            ),
            patch("tools.supplementary_movies.workflow.run_seg_track") as run_seg_track,
            patch(
                "tools.supplementary_movies.workflow.write_tiff_stack"
            ) as write_tiff,
            patch(
                "tools.supplementary_movies.workflow.prepare_provenance_bundle"
            ) as prepare_provenance,
        ):
            with self.assertRaisesRegex(
                TrainingExclusionError,
                "TRAINING EXCLUSION NOT YET VERIFIED.*no inference or TIFF",
            ):
                generate_candidate(catalog, "S3", "v3")
        run_seg_track.assert_not_called()
        write_tiff.assert_not_called()
        prepare_provenance.assert_not_called()

    def test_unresolved_s9_is_blocked_before_cohort_or_calibration_checks(self):
        catalog = _ci23_unresolved_catalog()
        candidate = select_candidate(catalog, "S9", "v3")
        with self.assertRaises(TrainingExclusionError):
            from tools.supplementary_movies.catalog import require_candidate_ready

            require_candidate_ready(catalog, candidate)


class SupplementaryMovieMembraneMaskTests(unittest.TestCase):
    """S7 and S8 are masked by the seg-default membrane mask like S10 (owner decision D63)."""

    @staticmethod
    def _audit(candidate):
        return {"candidates": [{
            "candidate_id": candidate["candidate_id"],
            "sources_valid": True,
            "models_valid": True,
        }]}

    def _generate(self, catalog, movie, version, cache, patches):
        candidate = select_candidate(catalog, movie, version)
        written = {}

        def _write(target, rendered, **kwargs):
            written["frames"] = [np.asarray(frame) for frame in rendered]
            written["shape"] = kwargs["shape"]
            return {"sha256": "0" * 64, "scientific_axes": kwargs["axes"], "dtype": "uint8",
                    "shape": list(kwargs["shape"])}

        with tempfile.TemporaryDirectory() as directory:
            active = [
                patch("tools.supplementary_movies.workflow._ensure_provenance", return_value=Path(directory)),
                patch("tools.supplementary_movies.workflow.write_tiff_stack", side_effect=_write),
                patch("tools.supplementary_movies.workflow.record_generated_output"),
            ] + [patch(f"tools.supplementary_movies.workflow.{name}", value) for name, value in patches.items()]
            for item in active:
                item.start()
            try:
                generate_candidate(
                    catalog, movie, version, _verified_audit=self._audit(candidate), _inference_cache=cache
                )
            finally:
                for item in reversed(active):
                    item.stop()
        return written

    def test_s7_and_s8_mask_age_with_seg_default_once_per_source(self):
        catalog = load_catalog()
        membrane = (np.arange(66 * 8 * 8) % 251).astype(np.uint8).reshape(66, 8, 8)
        age = _stub_age()
        masks = np.zeros((3, 8, 8), dtype=bool)
        masks[:, 3:5, 3:5] = True
        calls = []

        def _run_membrane_mask(frames, positions, *, device="cpu"):
            calls.append((np.asarray(frames).shape, [int(value) for value in positions], device))
            return SimpleNamespace(masks=masks)

        patches = {
            "load_membrane": MagicMock(return_value=membrane),
            "run_age": MagicMock(return_value=age),
            "run_membrane_mask": _run_membrane_mask,
        }
        cache = {}
        first = self._generate(catalog, "S8", "v2", cache, patches)
        self._generate(catalog, "S8", "v2", cache, patches)
        self._generate(catalog, "S7", "v1", cache, patches)
        self.assertEqual(calls, [((66, 8, 8), [63, 64, 65], "cpu")] * 2)
        self.assertIn(("CIV06", "membrane_mask"), cache)
        self.assertIn(("CI25", "membrane_mask"), cache)
        transform = contrast_transform(membrane, catalog["display"]["contrast_percentiles"])
        self.assertEqual(first["shape"], (3, 8, 8, 3))
        self.assertEqual(len(first["frames"]), 3)
        for index, frame in enumerate(first["frames"]):
            expected = compose_age_membrane_rgb(
                membrane[63 + index], (transform.low, transform.high), age.age_frames[index],
                age.validity_mask[index], age.confidence_map[index], masks[index], max_alpha=0.32,
                # The tracked catalog dims the membrane since 2026-11-01 (owner decision).
                membrane_opacity=float(catalog["display"].get("membrane_opacity", 1.0)),
            )
            np.testing.assert_array_equal(frame, expected)
            grey = np.repeat(frame[..., :1], 3, axis=-1)
            self.assertTrue(np.array_equal(frame[~masks[index]], grey[~masks[index]]))
            self.assertFalse(np.array_equal(frame[masks[index]], grey[masks[index]]))

    def test_s10_keeps_its_seg_track_mask_and_never_runs_the_s7_s8_mask(self):
        catalog = load_catalog()
        membrane = np.zeros((66, 8, 8), dtype=np.uint8)
        run_membrane_mask = MagicMock()
        render = MagicMock(return_value=iter([]))
        patches = {
            "load_membrane": MagicMock(return_value=membrane),
            "run_seg_track": MagicMock(return_value=SimpleNamespace(
                membrane_mask=np.zeros(membrane.shape, dtype=bool), track_result=object())),
            "run_bud": MagicMock(return_value=object()),
            "run_age": MagicMock(return_value=_stub_age()),
            "run_membrane_mask": run_membrane_mask,
            "render_s10_frames": render,
        }
        self._generate(catalog, "S10", "v1", {}, patches)
        run_membrane_mask.assert_not_called()
        self.assertEqual(render.call_count, 1)

    def test_s7_is_held_by_the_seg_default_gate_when_membership_is_unresolved(self):
        catalog = _ci23_unresolved_catalog()
        candidate = select_candidate(catalog, "S7", "v3")
        with (
            patch(
                "tools.supplementary_movies.workflow.audit_catalog",
                return_value=self._audit(candidate),
            ),
            patch("tools.supplementary_movies.workflow.run_age") as run_age,
            patch("tools.supplementary_movies.workflow.run_membrane_mask") as run_mask,
            patch("tools.supplementary_movies.workflow.write_tiff_stack") as write_tiff,
            patch(
                "tools.supplementary_movies.workflow.prepare_provenance_bundle"
            ) as prepare_provenance,
        ):
            with self.assertRaisesRegex(
                TrainingExclusionError,
                "TRAINING EXCLUSION NOT YET VERIFIED.*no inference or TIFF",
            ):
                generate_candidate(catalog, "S7", "v3")
        run_age.assert_not_called()
        run_mask.assert_not_called()
        write_tiff.assert_not_called()
        prepare_provenance.assert_not_called()

    def test_run_membrane_mask_equals_the_s10_mask_of_run_seg_track(self):
        from tools.supplementary_movies.inference import run_membrane_mask, run_seg_track

        frames = (np.arange(5 * 9 * 7) * 37 % 256).astype(np.uint8).reshape(5, 9, 7)
        promotion = SimpleNamespace(
            sha256="r" * 64,
            entry=SimpleNamespace(sha256="a" * 64, artifact_id="stub", manifest_sha256="m" * 64),
            record={
                "inference_contract": {"threshold": 0.3},
                "canonical": {"decision": "stub"},
                "publication": {"remote_publication": False},
            },
        )
        predictor = SimpleNamespace(artifact_sha256="a" * 64)

        def _probability(frame, *, predictor):
            return (np.asarray(frame, dtype=np.float32) / 255.0)[None, None]

        def _soma(frame, *, predictor):
            return np.zeros((1, 1) + np.shape(frame), dtype=np.float32)

        stubs = [
            patch("branch.seg.load_seg_artifact", lambda alias, device="cpu": predictor),
            patch("branch.seg.predict_historical_seg_probabilities", _probability),
            patch("branch.seg.predict_historical_soma_probabilities", _soma),
            patch("branch.seg.postprocess_historical_soma_mask",
                  lambda probability, previous_mask=None: np.zeros(np.shape(probability), dtype=bool)),
            patch("branch.models.load_promotion_record", lambda alias, **kwargs: promotion),
            patch("branch.track.semantic_skeleton", lambda skeletons, soma=None: np.zeros(np.shape(skeletons), dtype=np.uint8)),
            patch("branch.track.track_sequence", lambda semantic, metadata=None: SimpleNamespace(run={})),
            patch("tools.supplementary_movies.inference._track_metadata", lambda source_id, source: None),
        ]
        for item in stubs:
            item.start()
        try:
            bundle = run_membrane_mask(frames, [0, 1, 2, 3, 4])
            seg_track = run_seg_track(frames, "CIV06", {"pixel_size_um": None, "frame_interval_s": None})
        finally:
            for item in reversed(stubs):
                item.stop()
        self.assertEqual(bundle.threshold, 0.3)
        self.assertEqual([int(value) for value in bundle.positions], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(bundle.masks, seg_track.membrane_mask)
        np.testing.assert_array_equal(bundle.masks, frames.astype(np.float32) / 255.0 > 0.3)
        self.assertEqual(bundle.model_record["registry_alias"], "seg-default")


if __name__ == "__main__":
    unittest.main()
