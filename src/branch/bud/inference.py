"""Checkpoint-gated full-frame and tiled Branch.Bud inference."""

from __future__ import annotations

import math
import platform
from typing import Callable, List, Optional

import numpy as np

from .config import BudConfig, TilingConfig
from .contracts import AuxiliaryMasks, BudResult, RUN_SCHEMA, SequenceMetadata
from .postprocessing import extract_events
from .preprocessing import inverse_map_probability, preprocess_sequence

import torch

from .checkpoints import BudPredictor
from .models import model_signature


class BudInferenceCancelled(RuntimeError):
    """Raised when a caller-supplied predicate cancels tiled inference.

    Cancellation always raises and never returns, because the accumulation
    buffers are filled in place: a partially filled probability stack is
    numerically meaningless while remaining structurally valid, so returning
    one would defeat every downstream shape and dtype check.
    """


def _starts(length: int, tile: int, overlap: int) -> List[int]:
    if length <= tile:
        return [0]
    step = tile - overlap
    values = list(range(0, length - tile + 1, step))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def _weight_window(size: int) -> np.ndarray:
    if size <= 2:
        return np.ones((size, size), dtype=np.float32)
    one = np.hanning(size).astype(np.float32)
    one = np.maximum(one, np.float32(0.05))
    return np.outer(one, one).astype(np.float32)


def _model_logits(model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    output = model(inputs)
    if isinstance(output, (list, tuple)):
        output = output[0]
    if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[1] != 1:
        raise RuntimeError("Branch.Bud predictor must return logits shaped [B,1,H,W]")
    return output


def tile_unit_count(pair_count: int, rows: int, columns: int, tiling: TilingConfig) -> int:
    """Return how many model forward passes a tiled run over ``pair_count`` pairs performs.

    One forward pass handles one tile *batch*, not one tile, so the count is
    ``pair_count * ceil(positions / batch_size)``. Callers use this to size a
    progress bar before any work starts.
    """
    tile = tiling.tile_size
    positions = (
        len(_starts(max(tile, int(rows)), tile, tiling.overlap))
        * len(_starts(max(tile, int(columns)), tile, tiling.overlap))
    )
    return int(pair_count) * int(math.ceil(positions / tiling.batch_size))


def predict_logits_tiled(
    model: torch.nn.Module,
    pairs: np.ndarray,
    tiling: TilingConfig,
    device: str = "cpu",
    progress: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """Tile, run, and blend logits for every consecutive pair.

    ``progress`` and ``should_cancel`` are optional and default to ``None``. When
    both are ``None`` the numerical path is byte-identical to a call without
    them; they exist so an interactive caller can report progress and abort
    between tile batches without reimplementing the tiling.
    """
    values = np.asarray(pairs, dtype=np.float32)
    if values.ndim != 4 or values.shape[1] != 2:
        raise ValueError(f"Temporal input must have shape [N,2,Y,X], got {values.shape}")
    tile = tiling.tile_size
    window = _weight_window(tile)
    completed_units = 0
    total_units = tile_unit_count(values.shape[0], values.shape[2], values.shape[3], tiling)
    result = np.zeros((values.shape[0], values.shape[2], values.shape[3]), dtype=np.float32)
    model.to(device)
    model.eval()
    with torch.no_grad():
        for pair_index, pair in enumerate(values):
            rows, columns = pair.shape[-2:]
            padded_rows = max(tile, rows)
            padded_columns = max(tile, columns)
            pad_rows = padded_rows - rows
            pad_columns = padded_columns - columns
            mode = "reflect" if rows > 1 and columns > 1 and pad_rows < rows and pad_columns < columns else "edge"
            padded = np.pad(pair, ((0, 0), (0, pad_rows), (0, pad_columns)), mode=mode)
            row_starts = _starts(padded_rows, tile, tiling.overlap)
            column_starts = _starts(padded_columns, tile, tiling.overlap)
            positions = [(row, column) for row in row_starts for column in column_starts]
            accumulation = np.zeros((padded_rows, padded_columns), dtype=np.float32)
            weights = np.zeros_like(accumulation)
            for first in range(0, len(positions), tiling.batch_size):
                if should_cancel is not None and should_cancel():
                    raise BudInferenceCancelled(
                        f"Branch.Bud tiled inference cancelled after {completed_units} of {total_units} tile batches"
                    )
                batch_positions = positions[first:first + tiling.batch_size]
                batch = np.stack([
                    padded[:, row:row + tile, column:column + tile]
                    for row, column in batch_positions
                ])
                tensor = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
                logits = _model_logits(model, tensor).detach().cpu().numpy()[:, 0]
                if logits.shape[-2:] != (tile, tile):
                    raise RuntimeError("Branch.Bud model changed the tile spatial dimensions")
                for plane, (row, column) in zip(logits, batch_positions):
                    accumulation[row:row + tile, column:column + tile] += plane * window
                    weights[row:row + tile, column:column + tile] += window
                completed_units += 1
                if progress is not None:
                    progress(completed_units, total_units)
            if np.any(weights <= 0):
                raise RuntimeError("Tiled inference left uncovered pixels")
            result[pair_index] = (accumulation / weights)[:rows, :columns]
    return result


def detect_buds(
    frames: np.ndarray,
    *,
    predictor: BudPredictor,
    metadata: SequenceMetadata,
    config: Optional[BudConfig] = None,
    auxiliary_masks: Optional[AuxiliaryMasks] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> BudResult:
    """Detect candidate bud events directly from raw consecutive frames.

    ``progress`` and ``should_cancel`` are forwarded to the tiled predictor. Both
    default to ``None``, leaving the numerical path untouched. A cancelled run
    raises :class:`BudInferenceCancelled` and returns nothing, so no partial
    result can escape.
    """
    settings = predictor.config if config is None else config
    if model_signature(settings.model) != model_signature(predictor.config.model):
        raise ValueError("Inference configuration model signature does not match the checkpoint")
    if settings.preprocessing != predictor.config.preprocessing:
        raise ValueError("Checkpoint preprocessing settings are locked and cannot be overridden")
    if settings.postprocessing.probability_threshold is None:
        raise ValueError(
            "Inference requires a checkpoint-calibrated or explicitly configured probability_threshold"
        )
    prepared = preprocess_sequence(frames, settings.preprocessing, expected_count=metadata.frame_count)
    if auxiliary_masks is not None:
        auxiliary_masks.validate(np.asarray(frames).shape)
    logits = predict_logits_tiled(
        predictor.model,
        prepared.pairs,
        settings.tiling,
        predictor.device,
        progress=progress,
        should_cancel=should_cancel,
    )
    calibration = dict(predictor.checkpoint_metadata.get("calibration", {}))
    temperature = float(calibration.get("temperature", 1.0))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Checkpoint calibration temperature must be finite and positive")
    probability = torch.sigmoid(torch.from_numpy(logits / temperature)).numpy().astype(np.float32)
    for index, shift_rc in enumerate(prepared.shifts_rc):
        probability[index] = inverse_map_probability(probability[index], shift_rc)
    probability = np.clip(probability, 0.0, 1.0).astype(np.float32)
    event_labels, events = extract_events(probability, metadata, settings.postprocessing, auxiliary_masks)
    warnings = list(prepared.warnings)
    if metadata.timestamps_s is None and metadata.frame_interval_s is None:
        warnings.append("missing_timing_metadata")
    if metadata.pixel_size_um is None:
        warnings.append("missing_spatial_calibration")
    manifest = {
        "schema_version": RUN_SCHEMA,
        "sequence": metadata.to_dict(),
        "config": settings.to_dict(),
        "config_sha256": settings.sha256,
        "checkpoint": {
            "path": None if predictor.checkpoint_path is None else str(predictor.checkpoint_path),
            "sha256": predictor.checkpoint_sha256,
            "schema_version": predictor.checkpoint_metadata.get("schema_version"),
            "model_signature": model_signature(settings.model),
            "calibration": calibration,
        },
        "plane_transitions": [
            {
                "plane": index,
                "previous_frame": metadata.frame_indices[index],
                "onset_frame": metadata.frame_indices[index + 1],
            }
            for index in range(metadata.frame_count - 1)
        ],
        "normalization": prepared.normalization_records,
        "auxiliary_mask_provenance": {} if auxiliary_masks is None else dict(auxiliary_masks.provenance),
        "runtime": {
            "device": predictor.device,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "warnings": sorted(set(warnings)),
    }
    return BudResult(probability, event_labels, events, metadata, manifest, warnings)
