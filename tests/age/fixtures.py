"""Small deterministic fixtures shared by standalone-discoverable AGE tests."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import tifffile
import torch

from branch.age.checkpoints import AgePredictor, save_age_checkpoint
from branch.age.config import AgeConfig
from branch.age.contracts import AgeSequenceMetadata
from branch.age.models import build_model


TRAINING_PROFILES = {
    "legacy_scalar_unet": {
        "profile": "exact_legacy_scalar",
        "age_target_profile": "stored_scalar_v1",
        "support_rule": "none",
    },
    "historical_resnet50_scalar": {
        "profile": "historical_weighted_scalar",
        "age_target_profile": "stored_scalar_v1",
        "support_rule": "none",
    },
    "age_two_head_unet": {
        "profile": "ambiguity_ring_r2_provisional",
        "age_target_profile": "legacy_index_v1",
        "support_rule": "ambiguity_ring_r2_provisional",
    },
}


def tiny_config(*, architecture: str = "age_two_head_unet", seed: int = 0, max_steps: int = 2) -> AgeConfig:
    """Build a small config for ``architecture``.

    The default stays ``age_two_head_unet`` so the support-aware path keeps its
    coverage even though ``legacy_scalar_unet`` is now the shipped default; the
    training profile is always set to match the requested architecture.
    """

    payload = AgeConfig().to_dict()
    payload["model"].update(
        {
            "architecture": architecture,
            "base_channels": 4,
            "depth": 3 if architecture != "age_two_head_unet" else 2,
        }
    )
    payload["tiling"].update(
        {"profile": "minimal_cover_v1", "tile_size": 16, "overlap": 4, "batch_size": 2}
    )
    payload["training"].update(
        {
            "crop_size": 16,
            "batch_size": 1,
            "max_steps": max_steps,
            "max_seconds": 60.0,
            "validation_interval_steps": 1,
            "validation_coverage_profile": "nonoverlapping_full_raster_v1",
            "num_workers": 0,
            "seed": seed,
            "early_stopping_patience": 4,
        }
    )
    payload["training"].update(TRAINING_PROFILES[architecture])
    return AgeConfig.from_dict(payload)


def metadata(frame_count: int = 64, *, storage_axes: str = "TYX") -> AgeSequenceMetadata:
    return AgeSequenceMetadata(
        sequence_id="fixture",
        frame_indices=np.arange(frame_count),
        storage_axes=storage_axes,
        axis_assertion_verified=storage_axes == "TYX",
        sampling_verified=False,
        registration_state="registered",
    )


class ConstantTwoHead(torch.nn.Module):
    def __init__(self, age_class: int = 3, support_logit: float = 10.0):
        super().__init__()
        self.age_class = int(age_class)
        self.support_logit = float(support_logit)

    def forward(self, inputs):
        batch, _, rows, columns = inputs.shape
        support = torch.full(
            (batch, 1, rows, columns), self.support_logit, device=inputs.device, dtype=inputs.dtype
        )
        age = torch.full(
            (batch, 64, rows, columns), -10.0, device=inputs.device, dtype=inputs.dtype
        )
        age[:, self.age_class] = 10.0
        return {"support_logits": support, "age_logits": age}


class ConstantScalar(torch.nn.Module):
    """Emit a fixed stored-scalar value, matching the legacy ``[B,1,Y,X]`` head."""

    def __init__(self, stored_index: float = 4.0):
        super().__init__()
        self.stored_value = float(stored_index) / 64.0

    def forward(self, inputs):
        batch, _, rows, columns = inputs.shape
        return torch.full(
            (batch, 1, rows, columns), self.stored_value, device=inputs.device, dtype=inputs.dtype
        )


def _predictor(model, settings: AgeConfig, metadata_overrides: dict) -> AgePredictor:
    checkpoint_metadata = {
        "schema_version": "branch.age.checkpoint/v1",
        "calibration": {
            "support_temperature": 1.0,
            "age_temperature": 1.0,
            "support_threshold": 0.5,
        },
        "target_base": "unknown",
        "provisional": True,
        "promoted": False,
        "selection_scope": "internal_validation_only",
        "source_independence_verified": False,
    }
    checkpoint_metadata.update(metadata_overrides)
    return AgePredictor(
        model=model, device="cpu", config=settings, checkpoint_metadata=checkpoint_metadata
    )


def constant_predictor(config: AgeConfig | None = None, age_class: int = 3) -> AgePredictor:
    settings = tiny_config() if config is None else config
    return _predictor(
        ConstantTwoHead(age_class),
        settings,
        {
            "age_target_profile": "legacy_index_v1",
            "support_rule": "ambiguity_ring_r2_provisional",
        },
    )


def constant_scalar_predictor(
    config: AgeConfig | None = None, stored_index: float = 4.0
) -> AgePredictor:
    """Predictor for the shipped-default scalar head; ``stored_index`` is one-based."""

    settings = tiny_config(architecture="legacy_scalar_unet") if config is None else config
    return _predictor(
        ConstantScalar(stored_index),
        settings,
        {"age_target_profile": "stored_scalar_v1", "support_rule": "none"},
    )


def write_tiny_dataset(root: Path, train_groups: int = 5, test_groups: int = 2) -> Path:
    root = Path(root)
    rng = np.random.RandomState(7)
    for split, count, offset in (("train", train_groups, 0), ("test", test_groups, 100)):
        (root / split / "image").mkdir(parents=True, exist_ok=True)
        (root / split / "mask").mkdir(parents=True, exist_ok=True)
        for index in range(count):
            group = offset + index
            name = f"{group}_2026_01_01_00_00_00_base_state_new_branches_age_branch_id_0_64.tif"
            image = rng.randint(0, 256, size=(64, 16, 16), dtype=np.uint8)
            target = np.zeros((1, 16, 16), dtype=np.float32)
            target[0, 4:8, 4:8] = np.float32((index % 4 + 1) / 64.0)
            target[0, 8:10, 8:10] = 1.0
            tifffile.imwrite(str(root / split / "image" / name), image, metadata={"axes": "QYX"})
            tifffile.imwrite(str(root / split / "mask" / name), target, metadata={"axes": "QYX"})
    return root


def write_checkpoint(path: Path, config: AgeConfig | None = None) -> Path:
    settings = tiny_config() if config is None else config
    return save_age_checkpoint(
        build_model(settings.model),
        path,
        settings,
        calibration={
            "support_temperature": 1.0,
            "age_temperature": 1.0,
            "support_threshold": 0.5,
        },
    )
