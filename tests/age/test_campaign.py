import tempfile
import unittest
from pathlib import Path
from unittest import mock

from branch.age.campaign import capture_environment, run_seven_hour_campaign
from branch.age.checkpoints import save_age_checkpoint
from branch.age.config import AgeConfig, save_config
from branch.age.models import build_model
from tests.age.fixtures import tiny_config, write_tiny_dataset


class CampaignTests(unittest.TestCase):
    def test_six_run_campaign_selects_only_a_provisional_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = write_tiny_dataset(root / "dataset")
            payload = tiny_config().to_dict()
            payload["model"]["depth"] = 3
            payload["training"]["max_steps"] = 1
            payload["evaluation"]["bootstrap_repetitions"] = 100
            config_path = save_config(root / "config.json", AgeConfig.from_dict(payload))
            validation_calls = []

            def fake_train(**kwargs):
                config = kwargs["config"]
                output = Path(kwargs["output_directory"])
                checkpoint = save_age_checkpoint(
                    build_model(config.model),
                    output / "best" / "model.pth",
                    config,
                    calibration={
                        "support_temperature": 1.0,
                        "age_temperature": 1.0,
                        "support_threshold": 0.5,
                    },
                    dataset_manifest_sha256=kwargs["dataset_manifest_sha256"],
                    split_manifest_sha256=kwargs["split_manifest_sha256"],
                )
                family_offset = 10.0 if config.model.architecture == "legacy_scalar_unet" else 5.0
                metric = family_offset + config.training.seed
                return {
                    "status": "complete",
                    "model_family": config.model.architecture,
                    "seed": config.training.seed,
                    "elapsed_seconds": 0.1,
                    "best_age_category_mae": metric,
                    "best_checkpoint": str(checkpoint),
                    "best_validation": {
                        "age_category_mae": metric,
                        "per_group_age_category_mae": {
                            "g0": metric,
                            "g1": metric + 0.5,
                        },
                    },
                }

            def fake_validate(model, dataset, config, device, training_counts=None):
                validation_calls.append(
                    {
                        "training_counts": training_counts,
                        "exhaustive_validation": dataset.exhaustive_validation,
                        "tiles": len(dataset),
                    }
                )
                return {
                    "age_category_mae": 4.0,
                    "scorable_pixels": 1,
                    "per_group_age_category_mae": {"locked": 4.0},
                    "support": None,
                    "training_marginal_baseline": {"training_only": True},
                }

            with mock.patch("branch.age.campaign.train_age_model", side_effect=fake_train), mock.patch(
                "branch.age.campaign.validate_age_model", side_effect=fake_validate
            ):
                report = run_seven_hour_campaign(
                    dataset_root=dataset,
                    output_directory=root / "campaign",
                    config_path=config_path,
                    device="cpu",
                    hash_files=False,
                    total_seconds=12.0,
                    reserve_seconds=6.0,
                    per_run_seconds=1.0,
                    timestamp="fixture",
                )
            self.assertEqual(report["status"], "complete")
            self.assertTrue(report["six_mandatory_runs_complete"])
            self.assertEqual(len(report["runs"]), 6)
            self.assertEqual(
                report["selected_provisional_checkpoint"]["model_family"],
                "age_two_head_unet",
            )
            self.assertTrue(report["selected_provisional_checkpoint"]["provisional"])
            self.assertFalse(report["selected_provisional_checkpoint"]["promoted"])
            self.assertFalse(report["promotion"]["eligible"])
            self.assertTrue(report["family_diagnostic"]["paired_source_group_bootstrap"])
            self.assertEqual(len(validation_calls), 1)
            self.assertEqual(len(validation_calls[0]["training_counts"]), 64)
            self.assertTrue(validation_calls[0]["exhaustive_validation"])
            self.assertEqual(validation_calls[0]["tiles"], 2)
            self.assertTrue(report["locked_synthetic_test"]["training_marginal_baseline"])
            self.assertTrue((root / "campaign" / "experiment_summary.json").is_file())

    def test_invalid_budget_cannot_fit_six_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = write_tiny_dataset(Path(directory) / "dataset")
            with self.assertRaisesRegex(ValueError, "do not fit"):
                run_seven_hour_campaign(
                    dataset_root=dataset,
                    output_directory=Path(directory) / "campaign",
                    device="cpu",
                    total_seconds=10,
                    reserve_seconds=5,
                    per_run_seconds=1,
                )

    def test_environment_capture_records_ram_repository_and_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            report = capture_environment(
                "cpu", dataset_root=directory, output_directory=directory
            )
            self.assertIn("ram_total_bytes", report)
            self.assertIn("repository", report)
            self.assertEqual(set(report["storage"]), {"dataset", "output"})
            self.assertGreater(report["storage"]["output"]["total_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
