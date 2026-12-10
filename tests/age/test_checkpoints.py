import tempfile
import unittest
from pathlib import Path

import torch

from branch.age.checkpoints import (
    load_age_checkpoint,
    read_age_checkpoint,
    save_age_checkpoint,
)
from branch.age.models import build_model
from branch.shared.paths import DataPathError
from tests.age.fixtures import tiny_config, write_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_provisional_checkpoint_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_checkpoint(Path(directory) / "model.pth")
            with self.assertRaisesRegex(DataPathError, "allow_provisional"):
                load_age_checkpoint(path)
            predictor = load_age_checkpoint(path, allow_provisional=True)
            self.assertTrue(predictor.provisional)
            self.assertFalse(predictor.promoted)
            self.assertEqual(predictor.device, "cpu")
            self.assertEqual(predictor.checkpoint_sha256.__len__(), 64)

    def test_directory_resolution_and_locked_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_checkpoint(root / "model.pth")
            path, payload, config = read_age_checkpoint(root)
            self.assertEqual(path.name, "model.pth")
            self.assertEqual(payload["temporal_history"], 64)
            self.assertEqual(payload["max_age_frames"], 63)
            self.assertEqual(payload["preprocessing_profile"], config.preprocessing.profile)
            self.assertIn("supervision_statistics", payload)

    def test_metadata_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_checkpoint(Path(directory) / "model.pth")
            payload = torch.load(str(path), map_location="cpu", weights_only=True)
            payload["target_base"] = "one_based"
            torch.save(payload, str(path))
            with self.assertRaisesRegex(DataPathError, "locked configuration"):
                read_age_checkpoint(path)

    def test_manifest_hash_and_metadata_types_are_validated_at_save(self):
        with tempfile.TemporaryDirectory() as directory:
            config = tiny_config()
            model = build_model(config.model)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                save_age_checkpoint(
                    model,
                    Path(directory) / "bad_hash.pth",
                    config,
                    dataset_manifest_sha256="not-a-hash",
                )
            with self.assertRaisesRegex(ValueError, "unsupported metadata type"):
                save_age_checkpoint(
                    model,
                    Path(directory) / "bad_metadata.pth",
                    config,
                    training_provenance={"path": Path(directory)},
                )
            with self.assertRaisesRegex(ValueError, "must be finite"):
                save_age_checkpoint(
                    model,
                    Path(directory) / "nonfinite.pth",
                    config,
                    metrics={"score": float("nan")},
                )
            with self.assertRaisesRegex(ValueError, "wall_time_seconds"):
                save_age_checkpoint(
                    model,
                    Path(directory) / "nonfinite_wall.pth",
                    config,
                    wall_time_seconds=float("nan"),
                )
            with self.assertRaisesRegex(ValueError, "peak_memory_bytes"):
                save_age_checkpoint(
                    model,
                    Path(directory) / "negative_memory.pth",
                    config,
                    peak_memory_bytes=-1,
                )

    def test_embedded_tensor_metadata_and_wrong_ring_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_checkpoint(Path(directory) / "model.pth")
            payload = torch.load(str(path), map_location="cpu", weights_only=True)
            payload["metrics"] = {"score": torch.tensor(1.0)}
            torch.save(payload, str(path))
            with self.assertRaisesRegex(DataPathError, "unsupported metadata type"):
                read_age_checkpoint(path)
            path = write_checkpoint(Path(directory) / "ring.pth")
            payload = torch.load(str(path), map_location="cpu", weights_only=True)
            payload["support_ring_footprint"] = None
            torch.save(payload, str(path))
            with self.assertRaisesRegex(DataPathError, "support_ring_footprint"):
                read_age_checkpoint(path)

    def test_serialized_module_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            torch.save(build_model(tiny_config().model), str(path))
            with self.assertRaises(DataPathError):
                read_age_checkpoint(path)

    def test_incompatible_state_dictionary_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_checkpoint(Path(directory) / "model.pth")
            payload = torch.load(str(path), map_location="cpu", weights_only=True)
            payload["model_state_dict"].pop(next(iter(payload["model_state_dict"])))
            torch.save(payload, str(path))
            with self.assertRaisesRegex(DataPathError, "weights are incompatible"):
                load_age_checkpoint(path, allow_provisional=True)


if __name__ == "__main__":
    unittest.main()
