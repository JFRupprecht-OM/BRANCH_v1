import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import branch.age.training as training
from branch.age.checkpoints import read_age_checkpoint
from branch.age.data import preflight_age_dataset
from tests.age.fixtures import tiny_config, write_tiny_dataset


class InjectedInterruption(RuntimeError):
    pass


class ReproducibilityTests(unittest.TestCase):
    def test_exact_resume_matches_uninterrupted_cpu_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            records, splits, dataset_summary = preflight_age_dataset(root)
            config = tiny_config(seed=23, max_steps=2)
            common = {
                "dataset_root": root,
                "records": records,
                "splits": splits,
                "config": config,
                "device": "cpu",
                "dataset_summary": dataset_summary,
                "dataset_manifest_sha256": "c" * 64,
                "split_manifest_sha256": "d" * 64,
            }
            uninterrupted = training.train_age_model(
                **common, output_directory=Path(directory) / "uninterrupted"
            )

            original_save = training._save_training_state
            interrupted = False

            def save_then_interrupt(*args, **kwargs):
                nonlocal interrupted
                result = original_save(*args, **kwargs)
                if kwargs["step"] == 1 and not interrupted:
                    interrupted = True
                    raise InjectedInterruption("simulated process interruption")
                return result

            resumed_directory = Path(directory) / "resumed"
            with mock.patch(
                "branch.age.training._save_training_state", side_effect=save_then_interrupt
            ):
                with self.assertRaises(InjectedInterruption):
                    training.train_age_model(**common, output_directory=resumed_directory)
            self.assertTrue((resumed_directory / "training_state.pth").is_file())
            resumed = training.train_age_model(
                **common, output_directory=resumed_directory, resume=True
            )

            _, uninterrupted_payload, _ = read_age_checkpoint(
                uninterrupted["last_checkpoint"]
            )
            _, resumed_payload, _ = read_age_checkpoint(resumed["last_checkpoint"])
            self.assertEqual(uninterrupted["step"], resumed["step"])
            self.assertEqual(
                uninterrupted["final_validation"], resumed["final_validation"]
            )
            self.assertEqual(
                set(uninterrupted_payload["model_state_dict"]),
                set(resumed_payload["model_state_dict"]),
            )
            for name, expected in uninterrupted_payload["model_state_dict"].items():
                self.assertTrue(
                    torch.equal(expected, resumed_payload["model_state_dict"][name]), name
                )
            state_path = resumed_directory / "training_state.pth"
            state = torch.load(str(state_path), map_location="cpu", weights_only=False)
            state["implementation_sha256"] = "0" * 64
            torch.save(state, str(state_path))
            with self.assertRaisesRegex(ValueError, "implementation_sha256"):
                training.train_age_model(
                    **common, output_directory=resumed_directory, resume=True
                )

    def test_implementation_fingerprint_covers_source_and_config(self):
        first = training.implementation_fingerprint()
        second = training.implementation_fingerprint()
        self.assertEqual(first, second)
        self.assertEqual(len(first["sha256"]), 64)
        self.assertIn("src/branch/age/training.py", first["files"])
        self.assertIn("config/age/training_v1.json", first["files"])

    def test_repeated_cpu_run_reproduces_validation_curve(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            records, splits, dataset_summary = preflight_age_dataset(root)
            config = tiny_config(seed=5, max_steps=2)
            reports = []
            for name in ("first", "second"):
                reports.append(
                    training.train_age_model(
                        dataset_root=root,
                        records=records,
                        splits=splits,
                        config=config,
                        output_directory=Path(directory) / name,
                        device="cpu",
                        dataset_summary=dataset_summary,
                    )
                )
            histories = []
            for report in reports:
                histories.append(
                    [
                        {key: value for key, value in item.items() if key != "elapsed_seconds"}
                        for item in report["validation_history"]
                    ]
                )
            self.assertEqual(histories[0], histories[1])
            self.assertEqual(
                reports[0]["best_age_category_mae"],
                reports[1]["best_age_category_mae"],
            )


if __name__ == "__main__":
    unittest.main()
