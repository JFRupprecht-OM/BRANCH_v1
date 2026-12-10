import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

from branch.bud.annotations import annotation_set_from_binary_mask, write_annotations
from branch.bud.training import (
    is_better_checkpoint,
    train,
    train_one_step,
    validate_model,
)
from branch.bud.checkpoints import read_bud_checkpoint
from branch.bud.data import BudDataset, BudSequenceRecord
from branch.bud.losses import bud_loss
from branch.bud.models import build_model
import torch
from bud.fixtures import metadata, synthetic_frames, tiny_config


class TrainingTests(unittest.TestCase):

    def _record(self, root, name, group):
        image = root / f"{name}.tif"
        frames = synthetic_frames()
        tifffile.imwrite(str(image), frames, metadata={"axes": "TYX"})
        annotation_root = root / f"{name}-annotations"
        write_annotations(annotation_root, annotation_set_from_binary_mask(frames[1] > 0, metadata(name)))
        return BudSequenceRecord(
            sequence_id=name, image_path=image.name, annotation_path=annotation_root.name,
            specimen_id=f"specimen-{group}", acquisition_id=f"acquisition-{group}",
            split_group=group, frame_indices=(0, 1),
        )

    def test_loss_handles_empty_targets_and_ignore_masks(self):
        logits = torch.zeros((1, 1, 4, 4), requires_grad=True)
        target = torch.zeros_like(logits)
        valid = torch.ones_like(logits)
        losses = bud_loss(logits, target, valid)
        self.assertTrue(torch.isfinite(losses["total"]))
        losses["total"].backward()
        with self.assertRaises(ValueError):
            bud_loss(logits.detach(), target, torch.zeros_like(valid))

    def test_one_optimizer_step_changes_weights(self):
        config = tiny_config()
        model = build_model(config.model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = [value.detach().clone() for value in model.parameters()]
        result = train_one_step(
            model, torch.rand(1, 2, 16, 16), torch.zeros(1, 1, 16, 16),
            torch.ones(1, 1, 16, 16), optimizer, config, 1.0,
        )
        self.assertTrue(any(not torch.equal(left, right) for left, right in zip(before, model.parameters())))
        self.assertGreater(result["total"], 0)

    def test_tiny_one_epoch_training_writes_best_and_last_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = tiny_config(epochs=1)
            train_record = self._record(root, "train", "train-group")
            validation_record = self._record(root, "validation", "validation-group")
            train_dataset = BudDataset(root, [train_record], config, training=True)
            validation_dataset = BudDataset(root, [validation_record], config, training=False)
            output = root / "run"
            summary = train(
                build_model(config.model), train_dataset, validation_dataset, output, config, device="cpu"
            )
            self.assertTrue((output / "best" / "model.pth").is_file())
            self.assertTrue((output / "last" / "model.pth").is_file())
            self.assertTrue((output / "metrics.jsonl").is_file())
            self.assertEqual(summary["completed_epochs"], 1)


    def test_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_record = self._record(root, "train", "train-group")
            validation_record = self._record(root, "validation", "validation-group")
            full_config = tiny_config(epochs=2)
            train(
                build_model(full_config.model),
                BudDataset(root, [train_record], full_config, training=True),
                BudDataset(root, [validation_record], full_config, training=False),
                root / "full", full_config, device="cpu",
            )
            first_config = tiny_config(epochs=1)
            train(
                build_model(first_config.model),
                BudDataset(root, [train_record], first_config, training=True),
                BudDataset(root, [validation_record], first_config, training=False),
                root / "resumed", first_config, device="cpu",
            )
            train(
                build_model(full_config.model),
                BudDataset(root, [train_record], full_config, training=True),
                BudDataset(root, [validation_record], full_config, training=False),
                root / "resumed", full_config, device="cpu",
                resume=root / "resumed" / "last" / "model.pth",
            )
            _, full_payload, _ = read_bud_checkpoint(root / "full" / "last" / "model.pth")
            _, resumed_payload, _ = read_bud_checkpoint(root / "resumed" / "last" / "model.pth")
            for name in full_payload["model_state_dict"]:
                torch.testing.assert_close(
                    full_payload["model_state_dict"][name], resumed_payload["model_state_dict"][name],
                    rtol=0, atol=0,
                )
            lines = (root / "resumed" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_full_transition_validation_handles_variable_shapes_and_distant_false_positive(self):
        class ValidationDataset:
            training = False

            def __init__(self):
                first = torch.zeros((2, 32, 40), dtype=torch.float32)
                first[0, 31, 39] = 1.0
                second = torch.zeros((2, 21, 29), dtype=torch.float32)
                self.samples = [first, second]

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, index):
                inputs = self.samples[index]
                shape = inputs.shape[-2:]
                return inputs, torch.zeros((1,) + shape), torch.ones((1,) + shape)

            def sample_identity(self, index):
                return {
                    "sequence_id": f"variable-{index}", "transition_index": 0,
                    "split_group": "validation", "category": "negative",
                }

        class PointModel(torch.nn.Module):
            def forward(self, inputs):
                return (inputs[:, :1] - 0.5) * 20.0

        result = validate_model(PointModel(), ValidationDataset(), tiny_config(), "cpu", 1.0)
        self.assertEqual(result["event_fp"], 1)
        self.assertEqual(len(result["per_sequence"]), 2)
        self.assertEqual(result["per_sequence"][0]["image_shape"], [32, 40])
        self.assertEqual(result["per_sequence"][1]["image_shape"], [21, 29])

    def test_cumulative_time_limit_stops_at_epoch_boundary_and_refreshes_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = tiny_config(epochs=5)
            train_record = self._record(root, "train", "train-group")
            validation_record = self._record(root, "validation", "validation-group")
            times = iter((0.0, 1.0, 1.0, 2.0))
            output = root / "timed"
            summary = train(
                build_model(config.model),
                BudDataset(root, [train_record], config, training=True),
                BudDataset(root, [validation_record], config, training=False),
                output, config, device="cpu", max_training_hours=3.0 / 3600.0,
                _clock=lambda: next(times),
            )
            self.assertEqual(summary["completed_epochs"], 1)
            self.assertEqual(summary["stop_reason"], "max_training_hours")
            self.assertEqual(summary["cumulative_trainer_seconds"], 2.0)
            line = (output / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(line), 1)
            self.assertTrue((output / "loss.csv").is_file())
            self.assertTrue((output / "training_summary.json").is_file())
            self.assertTrue((output / "last" / "model.pth").is_file())
            self.assertTrue((output / "best" / "model.pth").is_file())

    def test_resume_recovers_checkpoint_history_after_artifact_interruption_without_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_config = tiny_config(epochs=1)
            full_config = tiny_config(epochs=2)
            train_record = self._record(root, "train", "train-group")
            validation_record = self._record(root, "validation", "validation-group")
            output = root / "interrupted"
            with mock.patch(
                "branch.bud.training._write_run_artifacts",
                side_effect=(None, RuntimeError("simulated interruption")),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    train(
                        build_model(first_config.model),
                        BudDataset(root, [train_record], first_config, training=True),
                        BudDataset(root, [validation_record], first_config, training=False),
                        output, first_config, device="cpu",
                    )
            self.assertTrue((output / "last" / "model.pth").is_file())
            summary = train(
                build_model(full_config.model),
                BudDataset(root, [train_record], full_config, training=True),
                BudDataset(root, [validation_record], full_config, training=False),
                output, full_config, device="cpu", resume=output / "last" / "model.pth",
            )
            self.assertEqual(summary["completed_epochs"], 2)
            lines = (output / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_checkpoint_tie_breaking_is_deterministic(self):
        base = {"epoch": 4, "event_f1": 0.7, "event_recall": 0.6, "event_fp": 3, "loss": 0.4}
        self.assertTrue(is_better_checkpoint({**base, "event_recall": 0.61}, base))
        self.assertTrue(is_better_checkpoint({**base, "event_fp": 2}, base))
        self.assertTrue(is_better_checkpoint({**base, "loss": 0.39}, base))
        self.assertTrue(is_better_checkpoint({**base, "epoch": 3}, base))
        self.assertFalse(is_better_checkpoint(dict(base), base))


if __name__ == "__main__":
    unittest.main()
