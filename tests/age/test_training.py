import tempfile
import unittest
from pathlib import Path
from unittest import mock

from branch.age.checkpoints import read_age_checkpoint
from branch.age.data import preflight_age_dataset
from branch.age.training import train_age_model
from tests.age.fixtures import tiny_config, write_tiny_dataset


class TrainingTests(unittest.TestCase):
    def _inputs(self, directory):
        root = write_tiny_dataset(Path(directory) / "dataset")
        records, splits, summary = preflight_age_dataset(root)
        return root, records, splits, summary

    def test_two_head_cpu_smoke_exports_strict_provisional_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root, records, splits, dataset_summary = self._inputs(directory)
            output = Path(directory) / "run"
            summary = train_age_model(
                dataset_root=root,
                records=records,
                splits=splits,
                config=tiny_config(max_steps=2),
                output_directory=output,
                device="cpu",
                dataset_summary=dataset_summary,
                dataset_manifest_sha256="a" * 64,
                split_manifest_sha256="b" * 64,
            )
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["step"], 2)
            self.assertTrue(summary["provisional"])
            self.assertFalse(summary["promoted"])
            self.assertIsNotNone(
                summary["best_validation"]["training_marginal_baseline"]
            )
            _, payload, _ = read_age_checkpoint(summary["best_checkpoint"])
            self.assertEqual(payload["dataset_manifest_sha256"], "a" * 64)
            self.assertEqual(payload["split_manifest_sha256"], "b" * 64)
            self.assertEqual(
                payload["supervision_statistics"]["record_count"],
                dataset_summary["split_statistics"]["train"]["record_count"],
            )
            self.assertTrue(payload["provisional"])
            self.assertFalse(payload["promoted"])

    def test_exact_scalar_cpu_smoke_uses_recorded_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root, records, splits, dataset_summary = self._inputs(directory)
            summary = train_age_model(
                dataset_root=root,
                records=records,
                splits=splits,
                config=tiny_config(architecture="legacy_scalar_unet", max_steps=1),
                output_directory=Path(directory) / "scalar",
                device="cpu",
                dataset_summary=dataset_summary,
            )
            self.assertEqual(summary["profile"], "exact_legacy_scalar")
            self.assertEqual(summary["step"], 1)
            self.assertEqual(
                summary["calibration"]["scope"], "not_applicable_scalar_legacy"
            )

    def test_wall_clock_limit_stops_optimization_and_preserves_finalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root, records, splits, dataset_summary = self._inputs(directory)
            config = tiny_config(max_steps=3)
            readings = iter((0.0, 0.0, 0.1, 0.7, 0.7, 0.8, 0.9, 0.9))
            last = 0.9

            def monotonic():
                nonlocal last
                try:
                    last = next(readings)
                except StopIteration:
                    pass
                return last

            with mock.patch("branch.age.training.time.monotonic", side_effect=monotonic):
                summary = train_age_model(
                    dataset_root=root,
                    records=records,
                    splits=splits,
                    config=config,
                    output_directory=Path(directory) / "budget",
                    device="cpu",
                    dataset_summary=dataset_summary,
                    max_seconds=1.0,
                )
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["stop_reason"], "max_seconds")
            self.assertEqual(summary["step"], 1)
            self.assertLessEqual(summary["elapsed_seconds"], 1.0)
            self.assertGreater(summary["finalization_elapsed_seconds"], 0)

    def test_existing_output_requires_explicit_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root, records, splits, dataset_summary = self._inputs(directory)
            output = Path(directory) / "occupied"
            output.mkdir()
            (output / "do_not_overwrite.txt").write_text("user data", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "resume explicitly"):
                train_age_model(
                    dataset_root=root,
                    records=records,
                    splits=splits,
                    config=tiny_config(max_steps=1),
                    output_directory=output,
                    device="cpu",
                    dataset_summary=dataset_summary,
                )
            self.assertEqual(
                (output / "do_not_overwrite.txt").read_text(encoding="utf-8"), "user data"
            )


if __name__ == "__main__":
    unittest.main()
