"""Strict JSON configuration for the independent Branch.Bud module."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Type, TypeVar, Union

PathLike = Union[str, Path]
T = TypeVar("T")


def _strict_dataclass(cls: Type[T], payload: Mapping[str, Any]) -> T:
    allowed = {item.name for item in fields(cls)}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {', '.join(sorted(unknown))}")
    return cls(**dict(payload))


@dataclass
class PreprocessingConfig:
    normalization: str = "pooled_percentile"
    percentile_low: float = 1.0
    percentile_high: float = 99.8
    epsilon: float = 1e-6
    registration: str = "none"
    registration_max_shift_px: float = 10.0

    def __post_init__(self) -> None:
        if self.normalization not in ("pooled_percentile", "uint8_legacy", "none"):
            raise ValueError("normalization must be pooled_percentile, uint8_legacy, or none")
        if not 0 <= self.percentile_low < self.percentile_high <= 100:
            raise ValueError("normalization percentiles must satisfy 0 <= low < high <= 100")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if self.registration not in ("none", "translation"):
            raise ValueError("registration must be none or translation")
        if self.registration_max_shift_px <= 0:
            raise ValueError("registration_max_shift_px must be positive")


@dataclass
class AugmentationConfig:
    enabled: bool = True
    flip_probability: float = 0.5
    rotate90_probability: float = 0.5
    common_gain_fraction: float = 0.10
    independent_gain_fraction: float = 0.05
    gaussian_noise_std: float = 0.02
    hot_pixel_probability: float = 0.0001
    blur_sigma_max: float = 0.5
    motion_hard_negative_probability: float = 0.25
    motion_max_shift_px: int = 2

    def __post_init__(self) -> None:
        for name in ("flip_probability", "rotate90_probability", "hot_pixel_probability", "motion_hard_negative_probability"):
            value = float(getattr(self, name))
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("common_gain_fraction", "independent_gain_fraction", "gaussian_noise_std", "blur_sigma_max"):
            if float(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.motion_max_shift_px < 0:
            raise ValueError("motion_max_shift_px must be nonnegative")


@dataclass
class ModelConfig:
    architecture: str = "bud_unet"
    input_channels: int = 2
    output_channels: int = 1
    base_channels: int = 32
    depth: int = 4
    group_norm_groups: int = 8
    activation: str = "relu"

    def __post_init__(self) -> None:
        if self.architecture != "bud_unet":
            raise ValueError("Only architecture='bud_unet' is supported")
        if self.input_channels != 2 or self.output_channels != 1:
            raise ValueError("Branch.Bud v1 requires two input channels and one output channel")
        if self.base_channels < 4 or self.depth < 2:
            raise ValueError("base_channels must be >= 4 and depth must be >= 2")
        if self.group_norm_groups < 1:
            raise ValueError("group_norm_groups must be positive")
        if self.activation not in ("relu", "silu"):
            raise ValueError("activation must be relu or silu")


@dataclass
class TilingConfig:
    tile_size: int = 256
    overlap: int = 64
    batch_size: int = 4

    def __post_init__(self) -> None:
        if self.tile_size < 16:
            raise ValueError("tile_size must be at least 16")
        if self.overlap < 0 or self.overlap >= self.tile_size:
            raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")


@dataclass
class PostprocessingConfig:
    probability_threshold: Optional[float] = None
    min_area_px: int = 1
    max_area_px: Optional[int] = None
    connectivity: int = 2
    temporal_deduplication: bool = False
    temporal_dedup_overlap: float = 0.5
    parent_attachment_radius_px: float = 5.0
    confidence_kind: str = "uncalibrated_component_mean"

    def __post_init__(self) -> None:
        if self.probability_threshold is not None and not 0 <= self.probability_threshold <= 1:
            raise ValueError("probability_threshold must be in [0, 1]")
        if self.min_area_px < 1:
            raise ValueError("min_area_px must be positive")
        if self.max_area_px is not None and self.max_area_px < self.min_area_px:
            raise ValueError("max_area_px must be >= min_area_px")
        if self.connectivity not in (1, 2):
            raise ValueError("connectivity must be 1 or 2")
        if not 0 <= self.temporal_dedup_overlap <= 1:
            raise ValueError("temporal_dedup_overlap must be in [0, 1]")
        if self.parent_attachment_radius_px < 0:
            raise ValueError("parent_attachment_radius_px must be nonnegative")
        if not self.confidence_kind:
            raise ValueError("confidence_kind must be non-empty")


@dataclass
class EvaluationConfig:
    profile: str = "canonical_v1"
    temporal_tolerance_frames: int = 1
    spatial_tolerance_px: float = 5.0
    uncertainty_overlap_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.profile not in ("canonical_v1", "exact", "legacy_2025"):
            raise ValueError("profile must be canonical_v1, exact, or legacy_2025")
        if self.temporal_tolerance_frames < 0 or self.spatial_tolerance_px < 0:
            raise ValueError("evaluation tolerances must be nonnegative")
        if not 0 <= self.uncertainty_overlap_fraction <= 1:
            raise ValueError("uncertainty_overlap_fraction must be in [0, 1]")


@dataclass
class TrainingConfig:
    crop_size: int = 256
    batch_size: int = 4
    epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 20260723
    num_workers: int = 0
    positive_fraction: float = 0.5
    random_negative_fraction: float = 0.25
    hard_negative_fraction: float = 0.25
    pos_weight_cap: float = 20.0
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    gradient_clip_norm: float = 1.0
    checkpoint_metric: str = "event_f1"

    def __post_init__(self) -> None:
        if self.crop_size < 16 or self.batch_size < 1 or self.epochs < 1:
            raise ValueError("crop_size, batch_size, and epochs must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay nonnegative")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
        fractions = (self.positive_fraction, self.random_negative_fraction, self.hard_negative_fraction)
        if any(value < 0 for value in fractions) or abs(sum(fractions) - 1.0) > 1e-6:
            raise ValueError("sampling fractions must be nonnegative and sum to 1")
        if self.pos_weight_cap < 1:
            raise ValueError("pos_weight_cap must be >= 1")
        if self.bce_weight < 0 or self.dice_weight < 0 or self.bce_weight + self.dice_weight <= 0:
            raise ValueError("at least one loss weight must be positive")
        if self.gradient_clip_norm < 0:
            raise ValueError("gradient_clip_norm must be nonnegative")


@dataclass
class BudConfig:
    schema_version: str = "branch.bud.config/v1"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tiling: TilingConfig = field(default_factory=TilingConfig)
    postprocessing: PostprocessingConfig = field(default_factory=PostprocessingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        if self.schema_version != "branch.bud.config/v1":
            raise ValueError(f"Unsupported Bud configuration schema {self.schema_version!r}")
        for name, cls in (
            ("preprocessing", PreprocessingConfig), ("augmentation", AugmentationConfig), ("model", ModelConfig),
            ("tiling", TilingConfig), ("postprocessing", PostprocessingConfig),
            ("evaluation", EvaluationConfig), ("training", TrainingConfig),
        ):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                setattr(self, name, _strict_dataclass(cls, value))
            elif not isinstance(value, cls):
                raise ValueError(f"{name} must be {cls.__name__}")
        stride = 2 ** self.model.depth
        if self.tiling.tile_size % stride:
            raise ValueError(f"tile_size must be divisible by model stride {stride}")
        if self.training.crop_size % stride:
            raise ValueError(f"crop_size must be divisible by model stride {stride}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BudConfig":
        allowed = {"schema_version", "preprocessing", "augmentation", "model", "tiling", "postprocessing", "evaluation", "training"}
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown BudConfig fields: {', '.join(sorted(unknown))}")
        return cls(**dict(payload))

    @property
    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()


def load_config(path: Optional[PathLike]) -> BudConfig:
    if path is None:
        return BudConfig()
    target = Path(path).expanduser().resolve()
    try:
        with target.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as exc:
        raise ValueError(f"Bud configuration was not found: {target}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid Bud configuration JSON {target}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Bud configuration must contain a JSON object")
    return BudConfig.from_dict(payload)


def save_config(path: PathLike, config: BudConfig) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        json.dump(config.to_dict(), stream, sort_keys=True, indent=2)
        stream.write("\n")
    return target
