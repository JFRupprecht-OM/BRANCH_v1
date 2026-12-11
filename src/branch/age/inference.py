"""Bounded, checkpoint-gated window and movie inference for Branch.Age."""

from __future__ import annotations

import gc
import math
import platform
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .checkpoints import AgePredictor
from .config import (
    AGE_RUNTIME_PROFILES,
    HISTORICAL_RUNTIME_PROFILE,
    SAFE_EVAL_RUNTIME_PROFILE,
    AgeConfig,
    HistoricalRuntimeConfig,
    ModelConfig,
    TilingConfig,
)
from .contracts import (
    AgeField,
    AgeProgress,
    AgeResult,
    MAX_AGE_FRAMES,
    RUN_SCHEMA,
    TEMPORAL_HISTORY,
    AgeSequenceMetadata,
)
from .models import model_signature, validate_model_output
from .preprocessing import legacy_data_treatment, legacy_window_max, pad_spatial, validate_window


class AgeInferenceCancelled(RuntimeError):
    """Raised when cancellation is requested before a complete result exists."""


def _starts_minimal(length: int, tile: int, overlap: int) -> List[int]:
    if length <= tile:
        return [0]
    step = tile - overlap
    values = list(range(0, length - tile + 1, step))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def _starts_legacy(length: int, tile: int, overlap: int) -> Tuple[List[int], int]:
    step = tile - overlap
    count = int(math.ceil(length / step))
    padded = count * step + overlap
    return [index * step for index in range(count)], padded


def _tile_geometry(rows: int, columns: int, tiling: TilingConfig) -> Tuple[List[int], List[int], int, int]:
    tile = tiling.tile_size
    if tiling.profile == "legacy_ceil_v1":
        row_starts, padded_rows = _starts_legacy(rows, tile, tiling.overlap)
        column_starts, padded_columns = _starts_legacy(columns, tile, tiling.overlap)
        return row_starts, column_starts, padded_rows, padded_columns
    padded_rows, padded_columns = max(tile, rows), max(tile, columns)
    return (
        _starts_minimal(padded_rows, tile, tiling.overlap),
        _starts_minimal(padded_columns, tile, tiling.overlap),
        padded_rows,
        padded_columns,
    )


def _edge_weight(
    tile: int,
    overlap: int,
    coefficient: float,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
) -> np.ndarray:
    result = np.zeros((tile, tile), dtype=np.float32)
    count = np.zeros((tile, tile), dtype=np.float32)
    line = np.linspace(-1.0, 1.0, overlap, dtype=np.float32)
    sigmoid = 1.0 / (1.0 + np.exp(-line * np.float32(coefficient)))
    if not left:
        result[:, :overlap] += sigmoid[None, :]
        count[:, :overlap] += 1
    if not right:
        result[:, -overlap:] += sigmoid[::-1][None, :]
        count[:, -overlap:] += 1
    if not top:
        result[:overlap, :] += sigmoid[:, None]
        count[:overlap, :] += 1
    if not bottom:
        result[-overlap:, :] += sigmoid[::-1][:, None]
        count[-overlap:, :] += 1
    result[count < 1] = 1
    count[count <= 1] = 1
    count[count > 1] = 4
    return result / count


def tile_unit_count(window_count: int, rows: int, columns: int, tiling: TilingConfig) -> int:
    row_starts, column_starts, _, _ = _tile_geometry(rows, columns, tiling)
    batches = math.ceil((len(row_starts) * len(column_starts)) / tiling.batch_size)
    return int(window_count) * int(batches)


def estimate_memory_bytes(
    rows: int,
    columns: int,
    config: AgeConfig,
    *,
    include_probability_volume: bool = False,
    output_field_planes: int = 1,
) -> Dict[str, int]:
    if rows < 1 or columns < 1 or output_field_planes < 1:
        raise ValueError("AGE memory geometry and output_field_planes must be positive")
    _, _, padded_rows, padded_columns = _tile_geometry(rows, columns, config.tiling)
    accumulator_pixels = int(padded_rows) * int(padded_columns)
    pixels = int(rows) * int(columns)
    age_channels = 64 if config.model.head_kind == "two_head" else 1
    support_channels = 1 if config.model.head_kind == "two_head" else 0
    tile_pixels = config.tiling.tile_size**2
    float_result_planes = 2 + int(config.inference.include_birth_frame_map)
    values = {
        "input_window": TEMPORAL_HISTORY * pixels * 4,
        "tile_batch_inputs": config.tiling.batch_size * TEMPORAL_HISTORY * tile_pixels * 4,
        "tile_batch_outputs": config.tiling.batch_size * (age_channels + support_channels) * tile_pixels * 4,
        "age_logit_accumulator": age_channels * accumulator_pixels * 4,
        "support_logit_accumulator": support_channels * accumulator_pixels * 4,
        "blend_weight_accumulator": accumulator_pixels * 4,
        "probability_row_block": support_channels * min(rows, config.inference.probability_block_rows) * columns * 64 * 4,
        "result_arrays": output_field_planes * pixels * (float_result_planes * 4 + 2),
        "writer_buffers": output_field_planes * pixels * 4,
        "probability_volume": 64 * pixels * 4 if include_probability_volume else 0,
    }
    values["estimated_total"] = int(sum(values.values()))
    return values


def _notify(callback: Optional[Callable[[AgeProgress], None]], event: AgeProgress) -> None:
    if callback is not None:
        callback(event)


def _cancelled(predicate: Optional[Callable[[], bool]]) -> bool:
    return bool(predicate is not None and predicate())


def _allocate_array(
    allocator: Optional[Callable[[str, Tuple[int, ...], np.dtype], np.ndarray]],
    name: str,
    shape: Tuple[int, ...],
    dtype: object,
) -> np.ndarray:
    expected_dtype = np.dtype(dtype)
    result = (
        np.empty(shape, dtype=expected_dtype)
        if allocator is None
        else allocator(name, shape, expected_dtype)
    )
    array = np.asarray(result)
    if array.shape != shape or array.dtype != expected_dtype or not array.flags.writeable:
        raise ValueError(
            f"AGE array allocator returned an invalid {name!r} buffer: "
            f"shape={array.shape}, dtype={array.dtype}, writable={array.flags.writeable}"
        )
    return result


def _predict_window_logits(
    model: torch.nn.Module,
    normalized_window: np.ndarray,
    config: AgeConfig,
    device: str,
    *,
    progress: Optional[Callable[[AgeProgress], None]],
    should_cancel: Optional[Callable[[], bool]],
    completed_offset: int,
    total_units: int,
    source_frame: int,
    phase: str,
) -> Tuple[Dict[str, np.ndarray], int]:
    values = validate_window(normalized_window)
    rows, columns = values.shape[-2:]
    row_starts, column_starts, padded_rows, padded_columns = _tile_geometry(
        rows, columns, config.tiling
    )
    padded, _ = pad_spatial(values, (padded_rows, padded_columns), mode="reflect")
    positions = [(row, column) for row in row_starts for column in column_starts]
    output_channels = {"scalar": 1} if config.model.head_kind == "scalar" else {
        "support_logits": 1,
        "age_logits": 64,
    }
    accumulators = {
        name: np.zeros((channels, padded_rows, padded_columns), dtype=np.float32)
        for name, channels in output_channels.items()
    }
    weights = np.zeros((padded_rows, padded_columns), dtype=np.float32)
    completed = completed_offset
    model.to(device)
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(positions), config.tiling.batch_size):
            if _cancelled(should_cancel):
                raise AgeInferenceCancelled(
                    f"Branch.Age inference cancelled after {completed} of {total_units} tile batches"
                )
            batch_positions = positions[first : first + config.tiling.batch_size]
            batch = np.stack(
                [
                    padded[:, row : row + config.tiling.tile_size, column : column + config.tiling.tile_size]
                    for row, column in batch_positions
                ]
            )
            tensor = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
            output = validate_model_output(
                model(tensor),
                config.model,
                len(batch_positions),
                config.tiling.tile_size,
                config.tiling.tile_size,
            )
            host = {name: tensor_value.detach().cpu().numpy() for name, tensor_value in output.items()}
            for batch_index, (row, column) in enumerate(batch_positions):
                weight = _edge_weight(
                    config.tiling.tile_size,
                    config.tiling.overlap,
                    config.tiling.blend_coefficient,
                    top=row == row_starts[0],
                    bottom=row == row_starts[-1],
                    left=column == column_starts[0],
                    right=column == column_starts[-1],
                )
                for name in accumulators:
                    accumulators[name][
                        :, row : row + config.tiling.tile_size, column : column + config.tiling.tile_size
                    ] += host[name][batch_index] * weight[None, :, :]
                weights[
                    row : row + config.tiling.tile_size,
                    column : column + config.tiling.tile_size,
                ] += weight
            completed += 1
            _notify(progress, AgeProgress(completed, total_units, phase, source_frame))
    if np.any(weights <= 0):
        raise RuntimeError("AGE tiled inference left uncovered pixels")
    return {
        name: (array / weights[None, :, :])[:, :rows, :columns]
        for name, array in accumulators.items()
    }, completed


def _historical_ramp(margin: int) -> torch.Tensor:
    """Return the historical stitching ramp: ``arange`` from -1 to 1, trimmed to ``margin`` values."""
    ramp = torch.arange(-1, 1 + 2 / (margin - 1), 2 / (margin - 1))
    if ramp[-2] == 1:
        ramp = ramp[:-1]
    return ramp


def _historical_sigmoid_weight(
    tile_size: int,
    margin: int,
    coefficient: int,
    *,
    up: bool,
    down: bool,
    left: bool,
    right: bool,
) -> torch.Tensor:
    """Return the historical float32 ``[1,1,T,T]`` tile weight (sigmoid ramps on non-border sides).

    Overlap counts above one become 4 and uncovered pixels get weight 1, as the
    historical stitching did. The weights are not normalized by their sum.
    """
    result = torch.zeros((1, 1, tile_size, tile_size))
    count = torch.zeros((1, 1, tile_size, tile_size))
    weight_x = torch.sigmoid(_historical_ramp(margin) * coefficient)
    weight_y = torch.sigmoid(_historical_ramp(margin) * coefficient)
    if not left:
        result[:, :, :, :margin] += torch.reshape(weight_y, (1, 1, 1, margin))
        count[:, :, :, :margin] += 1
    if not right:
        result[:, :, :, -margin:] += torch.reshape(torch.flip(weight_y, dims=(0,)), (1, 1, 1, margin))
        count[:, :, :, -margin:] += 1
    if not up:
        result[:, :, :margin, :] += torch.reshape(weight_x, (1, 1, margin, 1))
        count[:, :, :margin, :] += 1
    if not down:
        result[:, :, -margin:, :] += torch.reshape(torch.flip(weight_x, dims=(0,)), (1, 1, margin, 1))
        count[:, :, -margin:, :] += 1
    result[count < 1] = 1
    count[count <= 1] = 1
    count[count > 1] = 4
    return torch.div(result, count)


def _batch_statistics_forward(model: torch.nn.Module, tensor: torch.Tensor) -> object:
    """Run ``model`` with every BatchNorm normalized by the statistics of this batch only.

    The running statistics are passed as ``None`` through ``torch.func.functional_call``
    while the model stays in eval mode, so each BatchNorm uses the batch statistics of
    the current forward and updates no buffer. The model's state and mode flags are
    unchanged afterwards. One model must not run two such forwards concurrently.
    """
    if any(module.training for module in model.modules()):
        raise RuntimeError("The historical AGE runtime requires the model in eval mode")
    overrides: Dict[str, None] = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            prefix = f"{name}." if name else ""
            overrides[prefix + "running_mean"] = None
            overrides[prefix + "running_var"] = None
    return torch.func.functional_call(model, overrides, (tensor,), strict=False)


def historical_tile_unit_count(
    window_count: int,
    rows: int,
    columns: int,
    runtime: HistoricalRuntimeConfig = HistoricalRuntimeConfig(),
) -> int:
    """Return the progress units (tile groups) of the historical runtime."""
    row_starts, _ = _starts_legacy(rows, runtime.tile_size, runtime.margin)
    column_starts, _ = _starts_legacy(columns, runtime.tile_size, runtime.margin)
    groups = math.ceil((len(row_starts) * len(column_starts)) / runtime.tile_batch_size)
    return int(window_count) * int(groups)


def _historical_predict_window_scalar(
    model: torch.nn.Module,
    normalized_window: np.ndarray,
    device: str,
    *,
    tile_size: int,
    margin: int,
    coefficient: int,
    tile_batch_size: int,
    progress: Optional[Callable[[AgeProgress], None]],
    should_cancel: Optional[Callable[[], bool]],
    completed_offset: int,
    total_units: int,
    source_frame: int,
    phase: str,
) -> Tuple[Dict[str, np.ndarray], int]:
    """Predict one normalized window the historical way and return ``{'scalar': [1,Y,X]}``.

    The window is copied into a float32 zero buffer of legacy ceil geometry (zero padding
    at the bottom and right); tiles are taken in row-major order and sent in consecutive
    groups of ``tile_batch_size``; every BatchNorm uses the statistics of its own forward;
    tile outputs are weighted by the historical sigmoid weights and summed in float32 on
    the CPU in row-major order without normalization, then cropped. No dummy forward is
    run and no global torch flag is set.
    """
    values = validate_window(normalized_window)
    rows, columns = values.shape[-2:]
    row_starts, padded_rows = _starts_legacy(rows, tile_size, margin)
    column_starts, padded_columns = _starts_legacy(columns, tile_size, margin)
    positions = [(i, j) for i in range(len(row_starts)) for j in range(len(column_starts))]
    output_config = ModelConfig(architecture="historical_resnet50_scalar")
    weights: Dict[Tuple[bool, bool, bool, bool], torch.Tensor] = {}
    completed = completed_offset
    model.to(device)
    model.eval()
    with torch.no_grad():
        buffer = torch.zeros((1, values.shape[0], padded_rows, padded_columns))
        buffer[:, :, :rows, :columns] = torch.from_numpy(values)
        accumulator = torch.zeros((1, 1, padded_rows, padded_columns))
        for first in range(0, len(positions), tile_batch_size):
            if _cancelled(should_cancel):
                raise AgeInferenceCancelled(
                    f"Branch.Age inference cancelled after {completed} of {total_units} tile batches"
                )
            group = positions[first : first + tile_batch_size]
            tiles = [
                buffer[
                    :,
                    :,
                    row_starts[i] : row_starts[i] + tile_size,
                    column_starts[j] : column_starts[j] + tile_size,
                ]
                for i, j in group
            ]
            batch = torch.cat(tiles, dim=0).float().to(device)
            output = validate_model_output(
                _batch_statistics_forward(model, batch),
                output_config,
                len(group),
                tile_size,
                tile_size,
            )["scalar"]
            host = output.detach().cpu()
            for index, (i, j) in enumerate(group):
                key = (i == 0, i == len(row_starts) - 1, j == 0, j == len(column_starts) - 1)
                if key not in weights:
                    weights[key] = _historical_sigmoid_weight(
                        tile_size,
                        margin,
                        coefficient,
                        up=key[0],
                        down=key[1],
                        left=key[2],
                        right=key[3],
                    )
                row, column = row_starts[i], column_starts[j]
                accumulator[:, :, row : row + tile_size, column : column + tile_size] += (
                    weights[key] * host[index : index + 1]
                )
            completed += 1
            _notify(progress, AgeProgress(completed, total_units, phase, source_frame))
    scalar = np.ascontiguousarray(accumulator[0, :, :rows, :columns].numpy(), dtype=np.float32)
    return {"scalar": scalar}, completed


def _require_historical_runtime_predictor(predictor: AgePredictor, settings: AgeConfig) -> None:
    from .portable import AGE_HISTORICAL_ARTIFACT_ID

    if (
        settings.model.head_kind != "scalar"
        or predictor.config.model.architecture != "historical_resnet50_scalar"
    ):
        raise ValueError(
            "The historical AGE runtime requires the scalar historical_resnet50_scalar predictor"
        )
    if predictor.checkpoint_metadata.get("artifact_id") != AGE_HISTORICAL_ARTIFACT_ID:
        raise ValueError(
            f"The historical AGE runtime requires the {AGE_HISTORICAL_ARTIFACT_ID} artifact"
        )
    if not (predictor.promoted or predictor.provisional):
        raise ValueError(
            "The historical AGE runtime requires a provisional or promoted lifecycle record"
        )


def _calibration(predictor: AgePredictor, config: AgeConfig) -> Dict[str, float]:
    supplied = predictor.checkpoint_metadata.get("calibration", {}) or {}
    result = {
        "support_temperature": float(supplied.get("support_temperature", config.inference.support_temperature)),
        "age_temperature": float(supplied.get("age_temperature", config.inference.age_temperature)),
        "support_threshold": float(supplied.get("support_threshold", config.inference.support_threshold)),
    }
    if result["support_temperature"] <= 0 or result["age_temperature"] <= 0:
        raise ValueError("AGE calibration temperatures must be positive")
    if not 0 <= result["support_threshold"] <= 1:
        raise ValueError("AGE support threshold must be in [0,1]")
    return result


def _field_from_logits(
    logits: Mapping[str, np.ndarray],
    predictor: AgePredictor,
    config: AgeConfig,
    source_frame: int,
    external_mask: Optional[np.ndarray],
) -> Tuple[AgeField, List[str]]:
    calibration = _calibration(predictor, config)
    warnings: List[str] = []
    if config.model.head_kind == "scalar":
        scalar = np.asarray(logits["scalar"][0], dtype=np.float32)
        stored_index = np.clip(scalar * 64.0, 0.0, 64.0)
        validity = stored_index > 0
        if external_mask is not None:
            validity &= np.asarray(external_mask, dtype=bool)
        age = np.clip(stored_index - 1.0, 0.0, MAX_AGE_FRAMES).astype(np.float32)
        confidence = validity.astype(np.float32)
        capped = validity & (stored_index >= 63.5)
        warnings.append("scalar_legacy_one_based_display_conversion_is_diagnostic")
    else:
        support_tensor = torch.from_numpy(
            np.asarray(logits["support_logits"][0] / calibration["support_temperature"], dtype=np.float32)
        )
        support_probability = torch.sigmoid(support_tensor).numpy()
        age_logits = np.asarray(logits["age_logits"], dtype=np.float32)
        rows, columns = age_logits.shape[1:]
        age = np.zeros((rows, columns), dtype=np.float32)
        entropy = np.zeros((rows, columns), dtype=np.float32)
        capped = np.zeros((rows, columns), dtype=bool)
        classes = torch.arange(64, dtype=torch.float32)[:, None, None]
        for first in range(0, rows, config.inference.probability_block_rows):
            stop = min(rows, first + config.inference.probability_block_rows)
            block = torch.from_numpy(np.asarray(
                age_logits[:, first:stop] / calibration["age_temperature"],
                dtype=np.float32,
            ))
            probability = torch.softmax(block, dim=0)
            safe = torch.clamp(probability, min=torch.finfo(probability.dtype).tiny)
            age[first:stop] = (
                (probability * classes).sum(dim=0).numpy().astype(np.float32, copy=False)
            )
            entropy[first:stop] = (
                -(probability * torch.log(safe)).sum(dim=0).numpy().astype(np.float32, copy=False)
            )
            capped[first:stop] = (
                probability.argmax(dim=0).numpy() == MAX_AGE_FRAMES
            )
        validity = support_probability >= calibration["support_threshold"]
        if external_mask is not None:
            validity &= np.asarray(external_mask, dtype=bool)
        confidence = support_probability * (1.0 - entropy / np.float32(np.log(64.0)))
        confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)
    age = np.asarray(age, dtype=np.float32)
    age[~validity] = 0
    confidence[~validity] = 0
    capped &= validity
    birth = None
    if config.inference.include_birth_frame_map:
        birth = np.full(age.shape, np.nan, dtype=np.float32)
        exact = validity & ~capped
        birth[exact] = np.float32(source_frame) - age[exact]
    field = AgeField(
        values=age[None, ...],
        validity_mask=validity[None, ...],
        confidence_map=confidence[None, ...],
        capped_mask=capped[None, ...],
        birth_frame_map=None if birth is None else birth[None, ...],
        source_frame_indices=[source_frame],
        kind="forward_age",
    )
    return field, warnings


def _stack_fields(fields: Sequence[AgeField], kind: str = "forward_age") -> AgeField:
    if not fields:
        raise ValueError("Cannot stack an empty AGE field sequence")
    birth = None
    if all(field.birth_frame_map is not None for field in fields):
        birth = np.concatenate([field.birth_frame_map for field in fields], axis=0)
    return AgeField(
        values=np.concatenate([field.values for field in fields], axis=0),
        validity_mask=np.concatenate([field.validity_mask for field in fields], axis=0),
        confidence_map=np.concatenate([field.confidence_map for field in fields], axis=0),
        capped_mask=np.concatenate([field.capped_mask for field in fields], axis=0),
        birth_frame_map=birth,
        source_frame_indices=np.concatenate([field.source_frame_indices for field in fields]),
        kind=kind,
    )


def _forward_field(
    frames: np.ndarray,
    predictor: AgePredictor,
    metadata: AgeSequenceMetadata,
    config: AgeConfig,
    external_mask: Optional[np.ndarray],
    progress: Optional[Callable[[AgeProgress], None]],
    should_cancel: Optional[Callable[[], bool]],
    *,
    completed_offset: int = 0,
    total_units: Optional[int] = None,
    phase: str = "forward_inference",
    array_allocator: Optional[
        Callable[[str, Tuple[int, ...], np.dtype], np.ndarray]
    ] = None,
    allocation_prefix: str = "forward",
    runtime: str = SAFE_EVAL_RUNTIME_PROFILE,
) -> Tuple[AgeField, List[str]]:
    if runtime not in AGE_RUNTIME_PROFILES:
        raise ValueError(f"Unknown AGE runtime {runtime!r}; choose one of {AGE_RUNTIME_PROFILES}")
    historical = HistoricalRuntimeConfig() if runtime == HISTORICAL_RUNTIME_PROFILE else None
    values = np.asarray(frames)
    if values.ndim != 3 or values.shape[0] != metadata.frame_count:
        raise ValueError("AGE movie shape must be [T,Y,X] and match sequence metadata")
    if values.dtype.kind not in "uif" or not np.all(np.isfinite(values)):
        raise ValueError("AGE movie must contain finite real numeric values")
    if external_mask is not None:
        mask = np.asarray(external_mask)
        if mask.shape != values.shape:
            raise ValueError("External AGE mask must have shape [T,Y,X]")
        external_mask = mask.astype(bool, copy=False)
    window_count = values.shape[0] - TEMPORAL_HISTORY + 1
    if historical is None:
        own_units = tile_unit_count(window_count, values.shape[1], values.shape[2], config.tiling)
    else:
        own_units = historical_tile_unit_count(
            window_count, values.shape[1], values.shape[2], historical
        )
    if total_units is None:
        total_units = completed_offset + own_units
    field_shape = (window_count, values.shape[1], values.shape[2])
    age = _allocate_array(
        array_allocator, f"{allocation_prefix}.values", field_shape, np.float32
    )
    validity = _allocate_array(
        array_allocator, f"{allocation_prefix}.validity", field_shape, bool
    )
    confidence = _allocate_array(
        array_allocator, f"{allocation_prefix}.confidence", field_shape, np.float32
    )
    capped = _allocate_array(
        array_allocator, f"{allocation_prefix}.capped", field_shape, bool
    )
    birth = (
        _allocate_array(
            array_allocator, f"{allocation_prefix}.birth", field_shape, np.float32
        )
        if config.inference.include_birth_frame_map
        else None
    )
    source_indices = metadata.frame_indices[TEMPORAL_HISTORY - 1 :].copy()
    warnings: List[str] = []
    completed = completed_offset
    for output_index, endpoint in enumerate(range(TEMPORAL_HISTORY - 1, values.shape[0])):
        if _cancelled(should_cancel):
            raise AgeInferenceCancelled(
                f"Branch.Age inference cancelled before source frame {metadata.frame_indices[endpoint]}"
            )
        if historical is None:
            window = legacy_window_max(
                values[endpoint - TEMPORAL_HISTORY + 1 : endpoint + 1],
                config.preprocessing,
            )
            logits, completed = _predict_window_logits(
                predictor.model,
                window,
                config,
                predictor.device,
                progress=progress,
                should_cancel=should_cancel,
                completed_offset=completed,
                total_units=total_units,
                source_frame=int(metadata.frame_indices[endpoint]),
                phase=phase,
            )
        else:
            window = legacy_data_treatment(
                values[endpoint - TEMPORAL_HISTORY + 1 : endpoint + 1]
            )
            logits, completed = _historical_predict_window_scalar(
                predictor.model,
                window,
                predictor.device,
                tile_size=historical.tile_size,
                margin=historical.margin,
                coefficient=historical.blend_coefficient,
                tile_batch_size=historical.tile_batch_size,
                progress=progress,
                should_cancel=should_cancel,
                completed_offset=completed,
                total_units=total_units,
                source_frame=int(metadata.frame_indices[endpoint]),
                phase=phase,
            )
        field, field_warnings = _field_from_logits(
            logits,
            predictor,
            config,
            int(metadata.frame_indices[endpoint]),
            None if external_mask is None else external_mask[endpoint],
        )
        age[output_index] = field.values[0]
        validity[output_index] = field.validity_mask[0]
        confidence[output_index] = field.confidence_map[0]
        capped[output_index] = field.capped_mask[0]
        if birth is not None:
            birth[output_index] = field.birth_frame_map[0]
        warnings.extend(field_warnings)
    return AgeField(
        values=age,
        validity_mask=validity,
        confidence_map=confidence,
        capped_mask=capped,
        birth_frame_map=birth,
        source_frame_indices=source_indices,
        kind="forward_age",
    ), warnings


DEFAULT_RUNTIME_STABILITY_REFUSAL = (
    "age-default runs its promoted runtime historical_train_bn_b1_v1 by default, which "
    "computes forward age and reverse survival but not the stability field; request "
    "runtime='safe_eval_minimal_cover_v1' (CLI --runtime safe_eval_minimal_cover_v1) for "
    "stability"
)
HISTORICAL_RUNTIME_STABILITY_REFUSAL = "the historical runtime does not compute the stability field"


def default_age_runtime(predictor: AgePredictor) -> str:
    """Return the runtime profile a predictor runs when no runtime is requested.

    A registry-promoted predictor runs the runtime its release record promotes
    (``checkpoint_metadata['default_runtime_profile']``; age-default runs
    ``historical_train_bn_b1_v1`` since release record V2 of 2026-10-28). A promoted
    predictor that records no default, and every provisional or explicitly loaded
    predictor, runs ``safe_eval_minimal_cover_v1``.
    """
    if not predictor.promoted:
        return SAFE_EVAL_RUNTIME_PROFILE
    profile = predictor.checkpoint_metadata.get("default_runtime_profile", SAFE_EVAL_RUNTIME_PROFILE)
    if profile not in AGE_RUNTIME_PROFILES:
        raise ValueError(
            f"Unknown default AGE runtime {profile!r}; choose one of {AGE_RUNTIME_PROFILES}"
        )
    return profile


def resolve_age_runtime(predictor: AgePredictor, runtime: Optional[str] = None) -> str:
    """Return ``runtime`` when one is given (a known profile), else the predictor's default runtime."""
    if runtime is None:
        return default_age_runtime(predictor)
    if runtime not in AGE_RUNTIME_PROFILES:
        raise ValueError(f"Unknown AGE runtime {runtime!r}; choose one of {AGE_RUNTIME_PROFILES}")
    return runtime


def runtime_is_promoted(predictor: AgePredictor, runtime: str) -> bool:
    """Return whether ``runtime`` is the promoted (default) runtime of a registry-promoted predictor."""
    return bool(predictor.promoted) and runtime == default_age_runtime(predictor)


def estimate_age_window(
    window: np.ndarray,
    *,
    predictor: AgePredictor,
    metadata: AgeSequenceMetadata,
    config: Optional[AgeConfig] = None,
    external_mask: Optional[np.ndarray] = None,
    progress: Optional[Callable[[AgeProgress], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    runtime: Optional[str] = None,
) -> AgeResult:
    if metadata.frame_count != TEMPORAL_HISTORY:
        raise ValueError("estimate_age_window requires metadata for exactly 64 frames")
    return estimate_age_movie(
        window,
        predictor=predictor,
        metadata=metadata,
        config=config,
        external_mask=external_mask,
        progress=progress,
        should_cancel=should_cancel,
        include_reverse=False,
        runtime=runtime,
    )


def _reverse_field(forward_on_reversed: AgeField, metadata: AgeSequenceMetadata) -> AgeField:
    birth = None
    # Reverse survival is not birth time, so no birth map is carried across.
    return AgeField(
        values=forward_on_reversed.values[::-1],
        validity_mask=forward_on_reversed.validity_mask[::-1],
        confidence_map=forward_on_reversed.confidence_map[::-1],
        capped_mask=forward_on_reversed.capped_mask[::-1],
        birth_frame_map=birth,
        source_frame_indices=metadata.frame_indices[: forward_on_reversed.values.shape[0]],
        kind="reverse_survival",
    )


def _stability(
    forward: AgeField,
    reverse: AgeField,
    array_allocator: Optional[
        Callable[[str, Tuple[int, ...], np.dtype], np.ndarray]
    ] = None,
) -> Optional[AgeField]:
    common = np.intersect1d(forward.source_frame_indices, reverse.source_frame_indices)
    if common.size == 0:
        return None
    forward_pos = {int(value): index for index, value in enumerate(forward.source_frame_indices)}
    reverse_pos = {int(value): index for index, value in enumerate(reverse.source_frame_indices)}
    shape = (int(common.size), *forward.values.shape[1:])
    values = _allocate_array(array_allocator, "stability.values", shape, np.float32)
    valid = _allocate_array(array_allocator, "stability.validity", shape, bool)
    confidence = _allocate_array(
        array_allocator, "stability.confidence", shape, np.float32
    )
    capped = _allocate_array(array_allocator, "stability.capped", shape, bool)
    for output_index, source_frame in enumerate(common):
        forward_index = forward_pos[int(source_frame)]
        reverse_index = reverse_pos[int(source_frame)]
        np.logical_and(
            forward.validity_mask[forward_index],
            reverse.validity_mask[reverse_index],
            out=valid[output_index],
        )
        np.add(
            forward.values[forward_index],
            reverse.values[reverse_index],
            out=values[output_index],
        )
        values[output_index] *= np.float32(0.5)
        values[output_index][~valid[output_index]] = 0
        np.minimum(
            forward.confidence_map[forward_index],
            reverse.confidence_map[reverse_index],
            out=confidence[output_index],
        )
        confidence[output_index][~valid[output_index]] = 0
        np.logical_or(
            forward.capped_mask[forward_index],
            reverse.capped_mask[reverse_index],
            out=capped[output_index],
        )
        capped[output_index] &= valid[output_index]
    return AgeField(
        values=values,
        validity_mask=valid,
        confidence_map=confidence,
        capped_mask=capped,
        birth_frame_map=None,
        source_frame_indices=common,
        kind="stability",
    )

def estimate_age_movie(
    frames: np.ndarray,
    *,
    predictor: AgePredictor,
    metadata: AgeSequenceMetadata,
    config: Optional[AgeConfig] = None,
    external_mask: Optional[np.ndarray] = None,
    progress: Optional[Callable[[AgeProgress], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    include_reverse: Optional[bool] = None,
    runtime: Optional[str] = None,
    _array_allocator: Optional[
        Callable[[str, Tuple[int, ...], np.dtype], np.ndarray]
    ] = None,
    _result_storage: str = "memory",
) -> AgeResult:
    explicit = runtime is not None
    runtime = resolve_age_runtime(predictor, runtime)
    historical = runtime == HISTORICAL_RUNTIME_PROFILE
    promoted_runtime = runtime_is_promoted(predictor, runtime)
    # The checkpoint labels follow the runtime: a run with the superseded runtime that a
    # release record keeps selectable explicitly carries that runtime's own labels.
    label_keys = ("selection_scope", "runtime_contract_kind", "historical_numerical_equivalence")
    checkpoint_labels = {key: predictor.checkpoint_metadata.get(key) for key in label_keys}
    if (
        predictor.promoted
        and not promoted_runtime
        and predictor.checkpoint_metadata.get("superseded_runtime_profile") == runtime
    ):
        checkpoint_labels = {
            key: predictor.checkpoint_metadata.get(f"superseded_{key}") for key in label_keys
        }
    settings = predictor.config if config is None else config
    if model_signature(settings.model) != model_signature(predictor.config.model):
        raise ValueError("AGE inference model signature does not match the checkpoint")
    if settings.preprocessing != predictor.config.preprocessing:
        raise ValueError("AGE checkpoint preprocessing is locked and cannot be overridden")
    reverse_requested = settings.inference.include_reverse if include_reverse is None else bool(include_reverse)
    stability_requested = settings.inference.include_stability and reverse_requested
    if historical:
        _require_historical_runtime_predictor(predictor, settings)
        # Reverse survival is the same forward inference on the time-reversed movie
        # (enabled 2026-12-10; the validation of this runtime covered forward age only,
        # which a result warning records). The stability field, a mean of the two
        # directions, stays with the safe runtime.
        if settings.inference.include_stability:
            if explicit:
                raise ValueError(HISTORICAL_RUNTIME_STABILITY_REFUSAL)
            raise ValueError(DEFAULT_RUNTIME_STABILITY_REFUSAL)
    values = np.asarray(frames)
    if values.ndim != 3 or values.shape[0] != metadata.frame_count:
        raise ValueError("AGE movie shape must be [T,Y,X] and match sequence metadata")

    warnings: List[str] = []
    if predictor.provisional:
        warnings.extend(
            (
                "provisional_checkpoint",
                "internal_validation_only",
                "artificial_target_base_unknown",
                "newborn_support_not_verified",
            )
        )
    elif predictor.promoted:
        if predictor.checkpoint_metadata.get("target_base") == "unknown":
            warnings.append("artificial_target_base_unknown")
        if predictor.checkpoint_metadata.get("support_rule") == "none":
            warnings.append("newborn_support_not_verified")
        if (
            not historical
            and checkpoint_labels["historical_numerical_equivalence"] is False
        ):
            warnings.append("stabilized_runtime_not_historical_reproduction")
        expected = predictor.checkpoint_metadata.get(
            "historical_reference_expected_case_count"
        )
        valid = predictor.checkpoint_metadata.get("historical_reference_valid_case_count")
        if isinstance(expected, int) and isinstance(valid, int) and valid < expected:
            warnings.append("incomplete_historical_reference_set")
    if historical:
        if not promoted_runtime:
            warnings.append("historical_runtime_not_promoted")
        warnings.append("historical_runtime_batch_composition_dependent")
        if reverse_requested:
            warnings.append("historical_runtime_reverse_not_covered_by_validation")
    elif predictor.promoted and not promoted_runtime:
        warnings.append("safe_runtime_superseded_by_release_default")
    if metadata.registration_state != "registered":
        warnings.append(f"registration_state_{metadata.registration_state}")
    if not metadata.axis_assertion_verified:
        warnings.append("axis_assertion_not_independently_verified")
    if not metadata.sampling_verified:
        warnings.append("sampling_contiguity_asserted_not_verified")
    window_count = values.shape[0] - TEMPORAL_HISTORY + 1
    if historical:
        direction_units = historical_tile_unit_count(
            window_count, values.shape[1], values.shape[2], HistoricalRuntimeConfig()
        )
    else:
        direction_units = tile_unit_count(
            window_count, values.shape[1], values.shape[2], settings.tiling
        )
    overall_units = direction_units * (2 if reverse_requested else 1)
    stability_planes = max(0, values.shape[0] - 126) if stability_requested else 0
    output_field_planes = window_count * (2 if reverse_requested else 1) + stability_planes
    try:
        forward, forward_warnings = _forward_field(
            values,
            predictor,
            metadata,
            settings,
            external_mask,
            progress,
            should_cancel,
            completed_offset=0,
            total_units=overall_units,
            phase="forward_inference",
            array_allocator=_array_allocator,
            allocation_prefix="forward",
            runtime=runtime,
        )
        warnings.extend(forward_warnings)
        reverse = None
        stability = None
        if reverse_requested:
            reversed_metadata = AgeSequenceMetadata(
                sequence_id=metadata.sequence_id + ":reversed",
                frame_indices=np.arange(metadata.frame_count, dtype=np.int64),
                storage_axes=metadata.storage_axes,
                axis_assertion_verified=metadata.axis_assertion_verified,
                sampling_verified=metadata.sampling_verified,
                registration_state=metadata.registration_state,
                source_uri=metadata.source_uri,
                provenance={**metadata.provenance, "temporal_direction": "reversed_for_survival"},
            )
            reverse_forward, reverse_warnings = _forward_field(
                values[::-1],
                predictor,
                reversed_metadata,
                settings,
                None if external_mask is None else np.asarray(external_mask)[::-1],
                progress,
                should_cancel,
                completed_offset=direction_units,
                total_units=overall_units,
                phase="reverse_inference",
                array_allocator=_array_allocator,
                allocation_prefix="reverse_work",
                runtime=runtime,
            )
            warnings.extend(reverse_warnings)
            reverse = _reverse_field(reverse_forward, metadata)
            if stability_requested:
                stability = _stability(forward, reverse, _array_allocator)
        manifest = {
            "schema_version": RUN_SCHEMA,
            "config": settings.to_dict(),
            "config_sha256": settings.sha256,
            "checkpoint": {
                "path": None if predictor.checkpoint_path is None else str(predictor.checkpoint_path),
                "sha256": predictor.checkpoint_sha256,
                "schema_version": predictor.checkpoint_metadata.get("schema_version"),
                "artifact_id": predictor.checkpoint_metadata.get("artifact_id"),
                "artifact_version": predictor.checkpoint_metadata.get("artifact_version"),
                "manifest_sha256": predictor.checkpoint_metadata.get("manifest_sha256"),
                "production_alias": predictor.checkpoint_metadata.get("production_alias"),
                "release_record_sha256": predictor.checkpoint_metadata.get(
                    "release_record_sha256"
                ),
                "model_signature": model_signature(settings.model),
                "target_base": predictor.checkpoint_metadata.get("target_base"),
                "age_target_profile": predictor.checkpoint_metadata.get("age_target_profile"),
                "support_rule": predictor.checkpoint_metadata.get("support_rule"),
                "provisional": predictor.provisional,
                "promoted": predictor.promoted,
                "selection_scope": checkpoint_labels["selection_scope"],
                "source_independence_verified": predictor.checkpoint_metadata.get(
                    "source_independence_verified"
                ),
                "runtime_contract_kind": checkpoint_labels["runtime_contract_kind"],
                "historical_numerical_equivalence": checkpoint_labels[
                    "historical_numerical_equivalence"
                ],
                "historical_reference_expected_case_count": predictor.checkpoint_metadata.get(
                    "historical_reference_expected_case_count"
                ),
                "historical_reference_valid_case_count": predictor.checkpoint_metadata.get(
                    "historical_reference_valid_case_count"
                ),
                "calibration": _calibration(predictor, settings),
            },
            "runtime": {
                "device": predictor.device,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "result_array_storage": _result_storage,
                "memory_estimate_bytes": estimate_memory_bytes(
                    values.shape[-2], values.shape[-1], settings,
                    output_field_planes=output_field_planes,
                ),
            },
            "stability_confidence_rule": "minimum_forward_reverse_confidence",
            "stability_censoring_rule": "forward_or_reverse_capped",
        }
        manifest["runtime_profile"] = runtime
        manifest["runtime_promoted"] = promoted_runtime
        if historical:
            historical_settings = HistoricalRuntimeConfig()
            manifest["historical_runtime_sha256"] = historical_settings.sha256
            manifest["historical_runtime"] = {
                **historical_settings.to_dict(),
                "promoted": promoted_runtime,
                "safe_contract_fields_not_applied": [
                    "config.tiling",
                    "config.preprocessing",
                    "runtime.memory_estimate_bytes",
                ],
                "note": (
                    "config.tiling, config.preprocessing and runtime.memory_estimate_bytes "
                    "describe the safe_eval_minimal_cover_v1 contract and were not applied "
                    "by this runtime"
                ),
            }
        return AgeResult(forward, metadata, reverse, stability, manifest, warnings)
    finally:
        gc.collect()
        if predictor.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
