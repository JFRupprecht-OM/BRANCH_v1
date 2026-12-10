"""Strict versioned configuration for the independent Branch.Age module."""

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
    profile: str = "legacy_window_max_v1"
    epsilon: float = 1e-10

    def __post_init__(self) -> None:
        if self.profile != "legacy_window_max_v1":
            raise ValueError("Branch.Age v1 supports only preprocessing profile legacy_window_max_v1")
        self.epsilon = float(self.epsilon)
        if self.epsilon != 1e-10:
            raise ValueError("legacy_window_max_v1 locks epsilon to 1e-10 after division by 255")


@dataclass
class ModelConfig:
    architecture: str = "legacy_scalar_unet"
    input_channels: int = 64
    age_classes: int = 64
    base_channels: int = 64
    depth: int = 3
    activation: str = "relu"
    align_corners: bool = True
    pretrained: bool = False

    def __post_init__(self) -> None:
        allowed = ("legacy_scalar_unet", "age_two_head_unet", "historical_resnet50_scalar")
        if self.architecture not in allowed:
            raise ValueError(f"architecture must be one of {allowed}")
        if self.input_channels != 64 or self.age_classes != 64:
            raise ValueError("Branch.Age v1 requires 64 input frames and 64 capped age classes")
        if self.base_channels < 4 or self.depth < 2:
            raise ValueError("base_channels must be >=4 and depth must be >=2")
        if self.architecture in ("legacy_scalar_unet", "historical_resnet50_scalar") and self.depth != 3:
            raise ValueError("Legacy scalar model profiles require depth=3")
        if self.activation != "relu":
            raise ValueError("Branch.Age v1 locks the matched plain-U-Net activation to relu")
        if not self.align_corners:
            raise ValueError("The matched plain U-Net requires align_corners=true")
        if self.pretrained:
            raise ValueError("Branch.Age never downloads pretrained model weights")

    @property
    def head_kind(self) -> str:
        return "two_head" if self.architecture == "age_two_head_unet" else "scalar"


@dataclass
class TilingConfig:
    profile: str = "minimal_cover_v1"
    tile_size: int = 256
    overlap: int = 100
    blend_coefficient: float = 5.0
    batch_size: int = 1

    def __post_init__(self) -> None:
        if self.profile not in ("minimal_cover_v1", "legacy_ceil_v1"):
            raise ValueError("tiling profile must be minimal_cover_v1 or legacy_ceil_v1")
        if self.tile_size < 16:
            raise ValueError("tile_size must be at least 16")
        if self.overlap < 1 or self.overlap >= self.tile_size:
            raise ValueError("overlap must satisfy 1 <= overlap < tile_size")
        if self.blend_coefficient <= 0:
            raise ValueError("blend_coefficient must be positive")
        if self.batch_size < 1:
            raise ValueError("tile batch_size must be positive")


@dataclass
class InferenceConfig:
    support_threshold: float = 0.5
    support_temperature: float = 1.0
    age_temperature: float = 1.0
    include_birth_frame_map: bool = True
    include_reverse: bool = False
    include_stability: bool = False
    accumulator_device: str = "cpu"
    probability_block_rows: int = 128

    def __post_init__(self) -> None:
        if not 0 <= self.support_threshold <= 1:
            raise ValueError("support_threshold must be in [0,1]")
        if self.support_temperature <= 0 or self.age_temperature <= 0:
            raise ValueError("calibration temperatures must be positive")
        if self.include_stability and not self.include_reverse:
            raise ValueError("include_stability requires include_reverse")
        if self.accumulator_device != "cpu":
            raise ValueError("Branch.Age v1 keeps full-frame blend accumulators on CPU")
        if self.probability_block_rows < 1:
            raise ValueError("probability_block_rows must be positive")


@dataclass
class TrainingConfig:
    profile: str = "exact_legacy_scalar"
    target_base: str = "unknown"
    age_target_profile: str = "stored_scalar_v1"
    support_rule: str = "none"
    provisional: bool = True
    promoted: bool = False
    selection_scope: str = "internal_validation_only"
    source_independence_verified: bool = False
    crop_size: int = 256
    batch_size: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    max_steps: int = 25000
    max_seconds: float = 3600.0
    validation_interval_steps: int = 100
    validation_coverage_profile: str = "nonoverlapping_full_raster_v1"
    num_workers: int = 0
    seed: int = 0
    gradient_clip_norm: float = 1.0
    early_stopping_patience: int = 10
    support_bce_weight: float = 1.0
    support_dice_weight: float = 1.0
    age_cross_entropy_weight: float = 1.0
    expected_age_weight: float = 0.25

    def __post_init__(self) -> None:
        if self.provisional and self.promoted:
            raise ValueError("An AGE training profile cannot be both provisional and promoted")
        if self.profile not in (
            "exact_legacy_scalar",
            "ambiguity_ring_r2_provisional",
            "historical_weighted_scalar",
            "canonical_v1",
        ):
            raise ValueError("Unknown AGE training profile")
        if self.target_base not in ("unknown", "one_based", "zero_based"):
            raise ValueError("target_base must be unknown, one_based, or zero_based")
        if self.age_target_profile not in ("legacy_index_v1", "canonical_v1", "stored_scalar_v1"):
            raise ValueError("Unknown age_target_profile")
        if self.support_rule not in (
            "none",
            "ambiguity_ring_r2_provisional",
            "independent_support_v1",
            "source_zero_background_v1",
        ):
            raise ValueError("Unknown support_rule")
        if self.profile == "ambiguity_ring_r2_provisional":
            required = (
                self.target_base == "unknown",
                self.age_target_profile == "legacy_index_v1",
                self.support_rule == "ambiguity_ring_r2_provisional",
                self.provisional,
                not self.promoted,
                self.selection_scope == "internal_validation_only",
                not self.source_independence_verified,
            )
            if not all(required):
                raise ValueError("The ambiguity-ring profile must retain all provisional status fields")
        if self.profile == "exact_legacy_scalar":
            if self.age_target_profile != "stored_scalar_v1" or self.support_rule != "none":
                raise ValueError(
                    "exact_legacy_scalar requires stored_scalar_v1 and support_rule=none"
                )
        if self.profile == "historical_weighted_scalar":
            required = (
                self.target_base == "unknown",
                self.age_target_profile == "stored_scalar_v1",
                self.support_rule == "none",
                self.provisional,
                not self.promoted,
                self.selection_scope == "internal_validation_only",
                not self.source_independence_verified,
            )
            if not all(required):
                raise ValueError(
                    "historical_weighted_scalar must retain its provisional stored-target contract"
                )
        if self.profile == "canonical_v1":
            if self.target_base == "unknown" or self.provisional:
                raise ValueError(
                    "Canonical training requires a resolved base and non-provisional data"
                )
            if self.age_target_profile != "canonical_v1":
                raise ValueError("Canonical training requires age_target_profile=canonical_v1")
            expected_support = (
                "source_zero_background_v1"
                if self.target_base == "one_based"
                else "independent_support_v1"
            )
            if self.support_rule != expected_support:
                raise ValueError(
                    f"Canonical {self.target_base} training requires support_rule={expected_support}"
                )
        if self.crop_size < 16 or self.batch_size < 1 or self.max_steps < 1:
            raise ValueError("crop_size, batch_size, and max_steps must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.max_seconds <= 0:
            raise ValueError("learning_rate/max_seconds must be positive and weight_decay nonnegative")
        if self.validation_interval_steps < 1:
            raise ValueError("validation cadence must be positive")
        if self.validation_coverage_profile != "nonoverlapping_full_raster_v1":
            raise ValueError("Unknown AGE validation coverage profile")
        if self.num_workers < 0 or self.early_stopping_patience < 1:
            raise ValueError("num_workers must be nonnegative and patience positive")
        if self.gradient_clip_norm < 0:
            raise ValueError("gradient_clip_norm must be nonnegative")
        weights = (
            self.support_bce_weight,
            self.support_dice_weight,
            self.age_cross_entropy_weight,
            self.expected_age_weight,
        )
        if any(value < 0 for value in weights) or sum(weights) <= 0:
            raise ValueError("loss weights must be nonnegative with a positive sum")


@dataclass
class EvaluationConfig:
    bootstrap_repetitions: int = 2000
    bootstrap_seed: int = 0
    calibration_bins: int = 10
    minimum_stratum_pixels: int = 100

    def __post_init__(self) -> None:
        if self.bootstrap_repetitions < 100:
            raise ValueError("bootstrap_repetitions must be at least 100")
        if self.calibration_bins < 2 or self.minimum_stratum_pixels < 1:
            raise ValueError("calibration_bins and minimum_stratum_pixels must be positive")


@dataclass
class AgeConfig:
    schema_version: str = "branch.age.config/v1"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tiling: TilingConfig = field(default_factory=TilingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        if self.schema_version != "branch.age.config/v1":
            raise ValueError(f"Unsupported AGE configuration schema {self.schema_version!r}")
        for name, cls in (
            ("preprocessing", PreprocessingConfig),
            ("model", ModelConfig),
            ("tiling", TilingConfig),
            ("inference", InferenceConfig),
            ("training", TrainingConfig),
            ("evaluation", EvaluationConfig),
        ):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                setattr(self, name, _strict_dataclass(cls, value))
            elif not isinstance(value, cls):
                raise ValueError(f"{name} must be {cls.__name__}")
        stride = 2 ** self.model.depth
        if self.tiling.tile_size % stride or self.training.crop_size % stride:
            raise ValueError(f"tile_size and crop_size must be divisible by model stride {stride}")
        expected_profiles = {
            "legacy_scalar_unet": {"exact_legacy_scalar"},
            "historical_resnet50_scalar": {"historical_weighted_scalar"},
            "age_two_head_unet": {"ambiguity_ring_r2_provisional", "canonical_v1"},
        }
        if self.training.profile not in expected_profiles[self.model.architecture]:
            allowed_profiles = ", ".join(sorted(expected_profiles[self.model.architecture]))
            raise ValueError(
                f"Model {self.model.architecture} requires training profile "
                f"{allowed_profiles}; got {self.training.profile}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AgeConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown AgeConfig fields: {', '.join(sorted(unknown))}")
        return cls(**dict(payload))

    @property
    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()


SAFE_EVAL_RUNTIME_PROFILE = "safe_eval_minimal_cover_v1"
HISTORICAL_RUNTIME_PROFILE = "historical_train_bn_b1_v1"
AGE_RUNTIME_PROFILES = (SAFE_EVAL_RUNTIME_PROFILE, HISTORICAL_RUNTIME_PROFILE)


@dataclass(frozen=True)
class HistoricalRuntimeConfig:
    """Locked historical runtime of the delivered weighted scalar model.

    Promoted default runtime of age-default (release record V2, 2026-10-28): the documented 2025-01 movie command
    (``-t_t1 64 -cd -ma 100 -bs 1``) with per-forward BatchNorm statistics, one
    256-pixel tile per forward, legacy ceil tiling with margin 100, zero padding at
    the bottom and right, the float64 ``data_treatment`` normalization and
    unnormalized sigmoid stitching with coefficient 5. Every value is locked; it is
    not a field of ``AgeConfig`` and changes no existing contract.
    """

    profile: str = HISTORICAL_RUNTIME_PROFILE
    tile_size: int = 256
    margin: int = 100
    blend_coefficient: int = 5
    tile_batch_size: int = 1
    batchnorm: str = "batch_statistics_per_forward_no_running_update"
    padding: str = "zero_bottom_right"
    normalization: str = "legacy_data_treatment_float64"
    stitching: str = "unnormalized_sigmoid_sum"
    dummy_forward: bool = False

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not type(item.default) or value != item.default:
                raise ValueError(
                    f"HistoricalRuntimeConfig.{item.name} is locked to {item.default!r}, got {value!r}"
                )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()


def load_config(path: Optional[PathLike]) -> AgeConfig:
    if path is None:
        return AgeConfig()
    target = Path(path).expanduser().resolve()
    try:
        with target.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as exc:
        raise ValueError(f"AGE configuration was not found: {target}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid AGE configuration JSON {target}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("AGE configuration must contain a JSON object")
    return AgeConfig.from_dict(payload)


def save_config(path: PathLike, config: AgeConfig) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(config.to_dict(), stream, sort_keys=True, indent=2)
            stream.write("\n")
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target
