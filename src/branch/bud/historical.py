"""Inference-only compatibility profile for the delivered historical BUD model."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import numpy as np
import torch
from torch import nn

from branch.models.artifact import (
    ArtifactExpectation,
    ArtifactLimits,
    VerifiedArtifact,
    inspect_artifact,
)
from branch.models.cache import resolve_cached_artifact
from branch.models.errors import ArtifactIntegrityError

PathLike = Union[str, Path]
BUD_HISTORICAL_ARTIFACT_ID = "mep_20260727_bud_historical_resnet50_v1"


class _HistoricalConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class _HistoricalBridge(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            _HistoricalConvBlock(in_channels, out_channels),
            _HistoricalConvBlock(out_channels, out_channels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class _HistoricalUpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        up_in: Optional[int] = None,
        up_out: Optional[int] = None,
    ):
        super().__init__()
        up_in = in_channels if up_in is None else up_in
        up_out = out_channels if up_out is None else up_out
        self.upsample = nn.ConvTranspose2d(up_in, up_out, 2, stride=2)
        self.conv1 = _HistoricalConvBlock(in_channels, out_channels)
        self.conv2 = _HistoricalConvBlock(out_channels, out_channels)

    def forward(self, up_inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        value = torch.cat((self.upsample(up_inputs), skip), dim=1)
        return self.conv2(self.conv1(value))


class HistoricalResNet50Bud(nn.Module):
    """Two-input, in-model-sigmoid legacy BUD architecture; never trainable by BudConfig."""

    DEPTH = 6

    def __init__(self):
        super().__init__()
        try:
            from torchvision.models import resnet50
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "The historical BUD model requires torchvision compatible with installed PyTorch"
            ) from exc
        try:
            encoder = resnet50(weights=None)
        except TypeError:
            encoder = resnet50(pretrained=False)
        self.n_inputs = 2
        self.n_outputs = 1
        self.sigmoid = True
        children = list(encoder.children())
        self.input_block = nn.Sequential(
            nn.Conv2d(2, 64, 7, stride=2, padding=3, bias=False),
            *children[1:3],
        )
        self.input_pool = children[3]
        self.down_blocks = nn.ModuleList(
            block for block in children if isinstance(block, nn.Sequential)
        )
        self.bridge = _HistoricalBridge(2048, 2048)
        self.up_blocks = nn.ModuleList(
            (
                _HistoricalUpBlock(2048, 1024),
                _HistoricalUpBlock(1024, 512),
                _HistoricalUpBlock(512, 256),
                _HistoricalUpBlock(192, 128, 256, 128),
                _HistoricalUpBlock(66, 64, 128, 64),
            )
        )
        self.out = nn.Conv2d(64, 1, 1)
        self.sigmoid_layer = nn.Sigmoid()

    def forward(self, inputs: torch.Tensor):
        if inputs.ndim != 4 or inputs.shape[1] != 2:
            raise ValueError(
                f"Historical BUD input must have shape [B,2,H,W], got {tuple(inputs.shape)}"
            )
        skips = {"layer_0": inputs}
        value = self.input_block(inputs)
        skips["layer_1"] = value
        value = self.input_pool(value)
        for index, block in enumerate(self.down_blocks, 2):
            value = block(value)
            if index != self.DEPTH - 1:
                skips[f"layer_{index}"] = value
        value = self.bridge(value)
        for index, block in enumerate(self.up_blocks, 1):
            value = block(value, skips[f"layer_{self.DEPTH - 1 - index}"])
        return [self.sigmoid_layer(self.out(value))]


@dataclass
class HistoricalBudPredictor:
    model: HistoricalResNet50Bud
    device: str
    artifact_path: Path
    artifact_sha256: str
    manifest_sha256: str
    manifest: Mapping[str, Any]
    status: str = "legacy_compatibility_only"

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Historical BUD predictor device must be cpu or cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        if self.status not in ("legacy_compatibility_only", "promoted_safe_eval_runtime"):
            raise ValueError("Historical BUD status is unsupported")
        self.model.to(self.device)
        self.model.eval()


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ArtifactIntegrityError(
            f"Historical BUD artifact {BUD_HISTORICAL_ARTIFACT_ID!r} {label} mismatch: "
            f"expected {expected!r}, got {actual!r}"
        )


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    fixed = {
        "artifact_id": BUD_HISTORICAL_ARTIFACT_ID,
        "module": "branch.bud",
        "role": "historical_bud_detection",
        "architecture_profile": "bud_historical_resnet50_v1",
        "tensor_keyspace": "branch.bud.HistoricalResNet50Bud/v1",
        "state_entry_count": 414,
        "provisional": True,
        "allowed_use": "legacy_compatibility_only",
        "selection_scope": "historical_26_movie_characterization_only",
    }
    for field, expected in fixed.items():
        _require_equal(manifest[field], expected, field)
    _require_equal(
        manifest["model_contract"],
        {
            "input_channels": 2,
            "output_channels": 1,
            "output_activation_location": "in_model_sigmoid",
            "output_structure": "single_element_list",
            "float_dtype": "float32",
            "spatial_divisibility": 32,
            "temporal_history": 2,
        },
        "model_contract",
    )
    _require_equal(
        manifest["inference_contract"],
        {
            "preprocessing_profile": "legacy_pair_max_v1",
            "tiling_profile": "legacy_sigmoid_stitch_v1",
            "alignment_profile": "same_size_zero_pad_v1",
            "postprocessing_profile": "probability_output_v1",
            "metric_profile": "bud_legacy_2025_v1",
        },
        "inference_contract",
    )


def _strict_load(model: HistoricalResNet50Bud, artifact: VerifiedArtifact) -> None:
    if artifact.tensors is None:
        raise ArtifactIntegrityError("Historical BUD loading requires verified tensors")
    expected = model.state_dict()
    actual = artifact.tensors
    missing = set(expected) - set(actual)
    unexpected = set(actual) - set(expected)
    if missing or unexpected:
        raise ArtifactIntegrityError(
            f"Historical BUD state keys mismatch; missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    for key, target in expected.items():
        source = actual[key]
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ArtifactIntegrityError(
                f"Historical BUD tensor {key!r} mismatch: expected "
                f"{tuple(target.shape)}/{target.dtype}, got {tuple(source.shape)}/{source.dtype}"
            )
    try:
        model.load_state_dict(actual, strict=True)
    except RuntimeError as exc:
        raise ArtifactIntegrityError(f"Historical BUD strict state loading failed: {exc}") from exc


def load_historical_bud_artifact(
    artifact: PathLike,
    device: str = "cpu",
    *,
    expectation: Optional[ArtifactExpectation] = None,
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
    limits: Optional[ArtifactLimits] = None,
) -> HistoricalBudPredictor:
    status = "legacy_compatibility_only"
    if expectation is None:
        resolved, verified = resolve_cached_artifact(
            str(artifact),
            registry_path=registry_path,
            root=model_root,
            limits=limits,
            load_tensors=True,
        )
        if resolved.entry.scientifically_promoted:
            status = "promoted_safe_eval_runtime"
    else:
        verified = inspect_artifact(
            artifact,
            expectation=expectation,
            limits=limits,
            load_tensors=True,
        )
    _validate_manifest(verified.manifest)
    model = HistoricalResNet50Bud()
    _strict_load(model, verified)
    return HistoricalBudPredictor(
        model=model,
        device=device,
        artifact_path=verified.path,
        artifact_sha256=verified.sha256,
        manifest_sha256=verified.manifest_sha256,
        manifest=verified.manifest,
        status=status,
    )


def preprocess_historical_pairs(frames: np.ndarray) -> np.ndarray:
    """Reproduce the legacy per-pair divide-by-255 then shared-maximum normalization."""
    values = np.asarray(frames)
    if values.ndim != 3 or values.shape[0] < 2:
        raise ValueError(f"Historical BUD input must have shape [T,Y,X] with T>=2, got {values.shape}")
    if not np.issubdtype(values.dtype, np.number) or not np.all(np.isfinite(values)):
        raise ValueError("Historical BUD input must contain finite numeric intensities")
    pairs = []
    for index in range(values.shape[0] - 1):
        pair = np.stack((values[index], values[index + 1]), axis=0)
        pair = pair / 255.0
        pair = pair / (np.max(pair) + 1e-10)
        pairs.append(pair.astype(np.float32))
    return np.stack(pairs, axis=0)


def legacy_sigmoid_weights(
    size: tuple[int, int],
    margin: tuple[int, int],
    coefficient: tuple[float, float],
    *,
    left: bool = False,
    up: bool = False,
    down: bool = False,
    right: bool = False,
) -> torch.Tensor:
    result = torch.zeros((1, 1, size[0], size[1]), dtype=torch.float32)
    count = torch.zeros_like(result)
    x = torch.arange(-1, 1 + 2 / (margin[0] - 1), 2 / (margin[0] - 1))
    if x.shape[0] > 1 and x[-2] == 1:
        x = x[:-1]
    weight_x = torch.sigmoid(x * coefficient[0])
    y = torch.arange(-1, 1 + 2 / (margin[1] - 1), 2 / (margin[1] - 1))
    if y.shape[0] > 1 and y[-2] == 1:
        y = y[:-1]
    weight_y = torch.sigmoid(y * coefficient[0])
    if not left:
        result[:, :, :, : margin[1]] += weight_y.reshape(1, 1, 1, margin[1])
        count[:, :, :, : margin[1]] += 1
    if not right:
        result[:, :, :, -margin[1] :] += torch.flip(weight_y, (0,)).reshape(
            1, 1, 1, margin[1]
        )
        count[:, :, :, -margin[1] :] += 1
    if not up:
        result[:, :, : margin[0], :] += weight_x.reshape(1, 1, margin[0], 1)
        count[:, :, : margin[0], :] += 1
    if not down:
        result[:, :, -margin[0] :, :] += torch.flip(weight_x, (0,)).reshape(
            1, 1, margin[0], 1
        )
        count[:, :, -margin[0] :, :] += 1
    result[count < 1] = 1
    count[count <= 1] = 1
    count[count > 1] = 4
    return result / count


def _model_probability(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    output = model(batch)
    if not isinstance(output, (list, tuple)) or len(output) != 1:
        raise RuntimeError("Historical BUD model must return a one-element probability list")
    probability = output[0]
    if not isinstance(probability, torch.Tensor) or probability.ndim != 4 or probability.shape[1] != 1:
        raise RuntimeError("Historical BUD model probability must have shape [B,1,H,W]")
    return probability


def _predict_one_pair(
    model: nn.Module,
    pair: np.ndarray,
    *,
    crop_size: int,
    margin: int,
    coefficient: float,
    batch_size: int,
    device: str,
) -> np.ndarray:
    rows, columns = pair.shape[-2:]
    step = crop_size - margin
    count_rows = int(np.ceil(rows / step))
    count_columns = int(np.ceil(columns / step))
    padded_rows = count_rows * step + margin
    padded_columns = count_columns * step + margin
    processing = torch.zeros((1, 2, padded_rows, padded_columns), dtype=torch.float32)
    processing[:, :, :rows, :columns] = torch.from_numpy(pair[None])
    with torch.inference_mode():
        sample = _model_probability(
            model,
            torch.zeros((1, 2, crop_size, crop_size), dtype=torch.float32, device=device),
        )
        if tuple(sample.shape[-2:]) != (crop_size, crop_size):
            raise RuntimeError("Historical BUD model changed tile spatial dimensions")
        stitched = torch.zeros((1, 1, padded_rows, padded_columns), dtype=torch.float32)
        weights = {
            flags: legacy_sigmoid_weights(
                (crop_size, crop_size),
                (margin, margin),
                (coefficient, coefficient),
                left=flags[2],
                up=flags[0],
                down=flags[1],
                right=flags[3],
            )
            for flags in itertools.product((False, True), repeat=4)
        }
        patches = [
            processing[
                :,
                :,
                row * step : row * step + crop_size,
                column * step : column * step + crop_size,
            ]
            for row in range(count_rows)
            for column in range(count_columns)
        ]
        outputs = []
        for first in range(0, len(patches), batch_size):
            numpy_batch = np.concatenate(
                [patch.numpy() for patch in patches[first : first + batch_size]],
                axis=0,
            )
            tensor = torch.tensor(numpy_batch).float().to(device)
            probability = _model_probability(model, tensor).detach().cpu().numpy()
            outputs.extend(probability[index : index + 1] for index in range(probability.shape[0]))
        for row in range(count_rows):
            for column in range(count_columns):
                flags = (
                    row == 0,
                    row == count_rows - 1,
                    column == 0,
                    column == count_columns - 1,
                )
                patch_index = row * count_columns + column
                stitched[
                    :,
                    :,
                    row * step : row * step + crop_size,
                    column * step : column * step + crop_size,
                ] += weights[flags] * torch.from_numpy(outputs[patch_index])
    return stitched[0, 0, :rows, :columns].numpy()


def predict_historical_bud_probabilities(
    frames: np.ndarray,
    *,
    predictor: HistoricalBudPredictor,
    crop_size: int = 256,
    margin: int = 128,
    coefficient: float = 5.0,
    batch_size: int = 5,
    progress: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """Return legacy probabilities for every consecutive pair without a second sigmoid."""
    if crop_size != 256:
        raise ValueError("Historical BUD profile locks crop_size to 256")
    if margin not in (100, 128):
        raise ValueError("Historical BUD margin must be 100 (GUI) or 128 (26-movie release gate)")
    if coefficient != 5.0:
        raise ValueError("Historical BUD profile locks blend coefficient to 5")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Historical BUD batch_size must be positive")
    pairs = preprocess_historical_pairs(frames)
    predictor.model.to(predictor.device)
    predictor.model.eval()
    outputs = []
    total = int(pairs.shape[0])
    for index, pair in enumerate(pairs):
        if should_cancel is not None and should_cancel():
            from .inference import BudInferenceCancelled

            raise BudInferenceCancelled("Historical BUD inference was cancelled")
        outputs.append(
            _predict_one_pair(
                predictor.model,
                pair,
                crop_size=crop_size,
                margin=margin,
                coefficient=coefficient,
                batch_size=batch_size,
                device=predictor.device,
            )
        )
        if progress is not None:
            progress(index + 1, total)
    return np.stack(outputs, axis=0).astype(np.float32, copy=False)
