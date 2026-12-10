from pathlib import Path

import numpy as np

from branch.bud.annotations import annotation_set_from_binary_mask
from branch.bud.config import (
    BudConfig,
    ModelConfig,
    PostprocessingConfig,
    TilingConfig,
    TrainingConfig,
)
from branch.bud.contracts import SequenceMetadata


def tiny_config(threshold=0.5, epochs=1):
    config = BudConfig(
        model=ModelConfig(base_channels=4, depth=2, group_norm_groups=2),
        tiling=TilingConfig(tile_size=16, overlap=4, batch_size=2),
        postprocessing=PostprocessingConfig(probability_threshold=threshold, min_area_px=1),
        training=TrainingConfig(
            crop_size=16,
            batch_size=1,
            epochs=epochs,
            num_workers=0,
            positive_fraction=0.5,
            random_negative_fraction=0.25,
            hard_negative_fraction=0.25,
        ),
    )
    config.augmentation.enabled = False
    return config


def metadata(sequence_id="tiny", frame_count=2):
    return SequenceMetadata(
        sequence_id=sequence_id,
        frame_indices=list(range(frame_count)),
        frame_interval_s=30.0,
        pixel_size_um=(0.5, 0.25),
        specimen_id="specimen-1",
        acquisition_id="acquisition-1",
        split_group="group-1",
    )


def synthetic_frames(frame_count=2, shape=(16, 16)):
    frames = np.zeros((frame_count,) + shape, dtype=np.uint8)
    frames[1, 6:9, 7:11] = 255
    if frame_count > 2:
        frames[2:, 6:9, 7:11] = 255
    return frames


def annotations(sequence_id="tiny", frame_count=2):
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[6:9, 7:11] = 1
    return annotation_set_from_binary_mask(mask, metadata(sequence_id, frame_count), transition_index=0)


def predictor(config=None):
    import torch
    from branch.bud.checkpoints import BudPredictor

    class DifferenceModel(torch.nn.Module):
        def forward(self, inputs):
            return (inputs[:, 1:2] - inputs[:, 0:1]) * 20.0 - 5.0

    settings = config or tiny_config()
    return BudPredictor(DifferenceModel(), "cpu", settings, checkpoint_metadata={"schema_version": "test"})
