"""Module-owned loading for fixed SEG portable inference artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
from skimage import measure, morphology, transform
import torch

from branch.models.artifact import (
    ArtifactExpectation,
    ArtifactLimits,
    VerifiedArtifact,
    inspect_artifact,
)
from branch.models.cache import resolve_cached_artifact
from branch.models.errors import ArtifactIntegrityError
from .models import UNetWithResnet50Encoder

PathLike = Union[str, Path]

SKELETON_ARTIFACT_ID = "mep_20260727_seg_skeleton_resnet50_v1"
SOMA_ARTIFACT_ID = "mep_20260727_seg_soma_2025_resnet50_v1"
SKELETON_PREPROCESSING_PROFILE = "legacy_divide_255_v1"
SOMA_PREPROCESSING_PROFILE = "legacy_per_frame_sample_max_v1"
SOMA_THRESHOLD = 0.25


class HistoricalSomaFirstFrameEmptyError(ValueError):
    """The delivered prior-mask fallback has no state for movie frame zero."""


_PROFILES = {
    SKELETON_ARTIFACT_ID: {
        "role": "skeleton_segmentation",
        "metric_profile": "seg_historical_tolerant_jaccard_v1",
        "provisional": False,
        "allowed_use": "private compatibility inference and benchmark validation",
        "selection_scope": "private_compatibility_only",
        # The immutable converted v1 artifact retains the superseded sample-max
        # declaration. New recipe metadata uses the evidence-backed /255 profile;
        # both labels execute only the corrected runtime contract below.
        "manifest_preprocessing_profiles": (
            "legacy_sample_max_v1",
            SKELETON_PREPROCESSING_PROFILE,
        ),
    },
    SOMA_ARTIFACT_ID: {
        "role": "soma_segmentation",
        "metric_profile": "synthetic_parity_only_v1",
        "provisional": True,
        "allowed_use": "conversion parity only",
        "selection_scope": "conversion_parity_only",
        "manifest_preprocessing_profiles": ("legacy_sample_max_v1",),
    },
}


@dataclass
class SegPortablePredictor:
    model: torch.nn.Module
    device: str
    artifact_path: Path
    artifact_sha256: str
    manifest_sha256: str
    manifest: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda"):
            raise ValueError("SEG portable predictor device must be cpu or cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        self.model.to(self.device)
        self.model.eval()


def _require_equal(actual: Any, expected: Any, label: str, artifact_id: str) -> None:
    if actual != expected:
        raise ArtifactIntegrityError(
            f"SEG artifact {artifact_id!r} {label} mismatch: expected {expected!r}, got {actual!r}"
        )


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    artifact_id = manifest["artifact_id"]
    profile = _PROFILES.get(artifact_id)
    if profile is None:
        raise ArtifactIntegrityError(f"Unknown SEG portable artifact ID {artifact_id!r}")
    fixed = {
        "module": "branch.seg",
        "role": profile["role"],
        "architecture_profile": "seg_historical_resnet50_v1",
        "tensor_keyspace": "branch.seg.UNetWithResnet50Encoder/v1",
        "state_entry_count": 414,
        "allowed_use": profile["allowed_use"],
        "selection_scope": profile["selection_scope"],
    }
    for field, expected in fixed.items():
        _require_equal(manifest[field], expected, field, artifact_id)
    expected_model = {
        "input_channels": 1,
        "output_channels": 1,
        "output_activation_location": "in_model_sigmoid",
        "output_structure": "single_element_list",
        "float_dtype": "float32",
        "spatial_divisibility": 32,
        "temporal_history": None,
    }
    _require_equal(manifest["model_contract"], expected_model, "model_contract", artifact_id)
    actual_inference = manifest["inference_contract"]
    actual_preprocessing = actual_inference.get("preprocessing_profile")
    if actual_preprocessing not in profile["manifest_preprocessing_profiles"]:
        raise ArtifactIntegrityError(
            f"SEG artifact {artifact_id!r} preprocessing_profile mismatch: expected one of "
            f"{profile['manifest_preprocessing_profiles']!r}, got {actual_preprocessing!r}"
        )
    expected_inference = {
        "preprocessing_profile": actual_preprocessing,
        "tiling_profile": "legacy_sigmoid_stitch_v1",
        "alignment_profile": "same_size_zero_pad_v1",
        "postprocessing_profile": "probability_output_v1",
        "metric_profile": profile["metric_profile"],
    }
    _require_equal(
        actual_inference,
        expected_inference,
        "inference_contract",
        artifact_id,
    )
    _require_equal(manifest["provisional"], profile["provisional"], "provisional", artifact_id)


def _strict_load(model: torch.nn.Module, artifact: VerifiedArtifact) -> None:
    if artifact.tensors is None:
        raise ArtifactIntegrityError("SEG portable loading requires verified tensors")
    expected = model.state_dict()
    actual = artifact.tensors
    missing = set(expected) - set(actual)
    unexpected = set(actual) - set(expected)
    if missing or unexpected:
        raise ArtifactIntegrityError(
            f"SEG artifact {artifact.manifest['artifact_id']!r} state keys mismatch; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    for key, target in expected.items():
        source = actual[key]
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ArtifactIntegrityError(
                f"SEG artifact {artifact.manifest['artifact_id']!r} tensor {key!r} mismatch: "
                f"expected shape/dtype {tuple(target.shape)}/{target.dtype}, got "
                f"{tuple(source.shape)}/{source.dtype}"
            )
    try:
        model.load_state_dict(actual, strict=True)
    except RuntimeError as exc:
        raise ArtifactIntegrityError(
            f"SEG artifact {artifact.manifest['artifact_id']!r} failed strict state loading: {exc}"
        ) from exc


def load_seg_artifact(
    artifact: PathLike,
    device: str = "cpu",
    *,
    expectation: Optional[ArtifactExpectation] = None,
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
    limits: Optional[ArtifactLimits] = None,
) -> SegPortablePredictor:
    """Load an exact SEG artifact by registry ID or explicit path plus pinned identity."""
    if expectation is None:
        _, verified = resolve_cached_artifact(
            str(artifact),
            registry_path=registry_path,
            root=model_root,
            limits=limits,
            load_tensors=True,
        )
    else:
        verified = inspect_artifact(
            artifact,
            expectation=expectation,
            limits=limits,
            load_tensors=True,
        )
    _validate_manifest(verified.manifest)
    model = UNetWithResnet50Encoder(n_inputs=1, n_outputs=1, sigmoid=True)
    _strict_load(model, verified)
    return SegPortablePredictor(
        model=model,
        device=device,
        artifact_path=verified.path,
        artifact_sha256=verified.sha256,
        manifest_sha256=verified.manifest_sha256,
        manifest=verified.manifest,
    )


def historical_sigmoid_weights(
    size: tuple[int, int],
    margin: tuple[int, int],
    coefficient: tuple[float, float],
    *,
    left: bool = False,
    up: bool = False,
    down: bool = False,
    right: bool = False,
) -> torch.Tensor:
    """Reproduce the delivered arange-based SEG stitch weights exactly."""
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


def _historical_probability(model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
    output = model(batch)
    if not isinstance(output, (list, tuple)) or len(output) != 1:
        raise RuntimeError("Historical SEG model must return a one-element probability list")
    probability = output[0]
    if (
        not isinstance(probability, torch.Tensor)
        or probability.ndim != 4
        or probability.shape[1] != 1
    ):
        raise RuntimeError("Historical SEG probability must have shape [B,1,H,W]")
    return probability


def historical_divide_255_tensor(image: np.ndarray) -> torch.Tensor:
    """Reproduce the delivered SEG 2-D/movie normalization without sample-max scaling.

    The delivered ``script_predict.py`` divides each uint8 input by ``255.0`` and
    performs no subsequent maximum normalization. NumPy performs that division
    before the legacy stitcher assigns into its float32 processing tensor; this
    helper preserves the same order and treats a three-dimensional input as a
    grayscale time stack, matching the delivered script.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        frames = array[None, ...]
    elif array.ndim == 3:
        frames = array
    else:
        raise ValueError(
            f"Historical SEG input must be H,W or T,H,W, got {array.shape}"
        )
    if array.dtype.kind not in "uifb":
        raise ValueError(f"Historical SEG input must be a real numeric array, got {array.dtype}")
    normalized = frames / 255.0
    if not np.all(np.isfinite(normalized)):
        raise ValueError("Historical SEG input must contain only finite values")
    return torch.from_numpy(np.asarray(normalized)[:, None, ...])


def historical_sample_max_tensor(image: np.ndarray) -> torch.Tensor:
    """Reproduce the 2025 SOMA INFERENCE per-frame sample-max normalization.

    ``script_predict_movie.py`` converts each movie frame to NumPy ``float`` and
    divides it by that frame's maximum before the 0.33 spatial rescale.  The
    training reference path first divides by 255, then by its sample maximum;
    for its nonnegative intensity inputs the second division cancels the first.
    A zero-maximum frame made the historical division undefined, so the portable
    API raises instead of manufacturing a replacement normalization.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        frames = array[None, ...]
    elif array.ndim == 3:
        frames = array
    else:
        raise ValueError(
            f"Historical soma input must be H,W or T,H,W, got {array.shape}"
        )
    if array.dtype.kind not in "uifb":
        raise ValueError(f"Historical soma input must be a real numeric array, got {array.dtype}")
    if any(int(size) <= 0 for size in frames.shape):
        raise ValueError("Historical soma input dimensions must be non-empty")
    values = frames.astype(float, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("Historical soma input must contain only finite values")
    maxima = np.max(values, axis=(-2, -1), keepdims=True)
    if np.any(maxima <= 0):
        bad = np.flatnonzero(maxima.reshape(-1) <= 0).tolist()
        raise ValueError(
            "Historical soma sample-max normalization is undefined for "
            f"non-positive frame maximum at frame(s) {bad}"
        )
    normalized = values / maxima
    return torch.from_numpy(np.asarray(normalized)[:, None, ...])


def _predict_historical_stitched(
    tensor: torch.Tensor,
    *,
    predictor: SegPortablePredictor,
    crop_size: int,
    margin: int,
    coefficient: float,
    batch_size: int,
) -> np.ndarray:
    """Apply the shared delivered zero-pad and sigmoid-stitch implementation."""
    if tensor.ndim != 4 or tensor.shape[1] != 1:
        raise ValueError(f"Historical SEG input must normalize to [T,1,H,W], got {tuple(tensor.shape)}")
    if crop_size <= 0 or margin <= 1 or margin >= crop_size or batch_size <= 0:
        raise ValueError("Historical SEG tiling parameters are invalid")
    time, channels, rows, columns = tensor.shape
    step = crop_size - margin
    count_rows = int(np.ceil(rows / step))
    count_columns = int(np.ceil(columns / step))
    padded_rows = count_rows * step + margin
    padded_columns = count_columns * step + margin
    processing = torch.zeros((time, channels, padded_rows, padded_columns), dtype=torch.float32)
    processing[:, :, :rows, :columns] = tensor.to(dtype=torch.float32, device="cpu")
    model = predictor.model
    model.to(predictor.device)
    model.eval()
    weights = {
        flags: historical_sigmoid_weights(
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
    stitched = torch.zeros((time, 1, padded_rows, padded_columns), dtype=torch.float32)
    with torch.inference_mode():
        sample = _historical_probability(
            model,
            torch.zeros((1, 1, crop_size, crop_size), dtype=torch.float32, device=predictor.device),
        )
        if tuple(sample.shape[-2:]) != (crop_size, crop_size):
            raise RuntimeError("Historical SEG model changed tile spatial dimensions")
        for frame in range(time):
            patches = [
                processing[
                    frame : frame + 1,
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
                batch = torch.tensor(numpy_batch).float().to(predictor.device)
                probability = _historical_probability(model, batch).detach().cpu().numpy()
                outputs.extend(
                    probability[index : index + 1]
                    for index in range(probability.shape[0])
                )
            for row in range(count_rows):
                for column in range(count_columns):
                    flags = (
                        row == 0,
                        row == count_rows - 1,
                        column == 0,
                        column == count_columns - 1,
                    )
                    index = row * count_columns + column
                    stitched[
                        frame : frame + 1,
                        :,
                        row * step : row * step + crop_size,
                        column * step : column * step + crop_size,
                    ] += weights[flags] * torch.from_numpy(outputs[index])
    return stitched[:, :, :rows, :columns].numpy().astype(np.float32, copy=False)


def predict_historical_seg_probabilities(
    image: np.ndarray,
    *,
    predictor: SegPortablePredictor,
    crop_size: int = 256,
    margin: int = 40,
    coefficient: float = 5.0,
    batch_size: int = 5,
) -> np.ndarray:
    """Run the locked divide-by-255, zero-pad, arange-stitch SEG artifact profile."""
    if predictor.manifest.get("artifact_id") != SKELETON_ARTIFACT_ID:
        raise ArtifactIntegrityError("Historical SEG release inference accepts only the skeleton artifact")
    if crop_size != 256 or margin != 40 or coefficient != 5.0 or batch_size != 5:
        raise ValueError(
            "Historical SEG profile locks crop_size=256, margin=40, coefficient=5, batch_size=5"
        )
    tensor = historical_divide_255_tensor(np.asarray(image))
    return _predict_historical_stitched(
        tensor,
        predictor=predictor,
        crop_size=crop_size,
        margin=margin,
        coefficient=coefficient,
        batch_size=batch_size,
    )


def predict_historical_soma_probabilities(
    image: np.ndarray,
    *,
    predictor: SegPortablePredictor,
    rescale_factor: float = 0.33,
    crop_size: int = 256,
    margin: int = 128,
    coefficient: float = 5.0,
    batch_size: int = 5,
) -> np.ndarray:
    """Run the recovered 2025 one-output SOMA INFERENCE movie profile.

    The returned raw probability is always ``T,1,Y,X`` at the input spatial
    size.  Post-processing is intentionally separate so callers can retain the
    scientific raw output and the historical component-filtered mask together.
    """
    if predictor.manifest.get("artifact_id") != SOMA_ARTIFACT_ID:
        raise ArtifactIntegrityError(
            "Historical soma inference accepts only the promoted 2025 soma artifact"
        )
    if (
        rescale_factor != 0.33
        or crop_size != 256
        or margin != 128
        or coefficient != 5.0
        or batch_size != 5
    ):
        raise ValueError(
            "Historical soma profile locks rescale=0.33, crop_size=256, margin=128, "
            "coefficient=5, batch_size=5"
        )
    normalized = historical_sample_max_tensor(np.asarray(image))
    rows, columns = (int(value) for value in normalized.shape[-2:])
    restored = []
    for frame in range(int(normalized.shape[0])):
        reduced = transform.rescale(
            normalized[frame, 0].numpy(),
            rescale_factor,
            order=1,
        )
        reduced_tensor = torch.from_numpy(np.asarray(reduced)[None, None, ...])
        probability = _predict_historical_stitched(
            reduced_tensor,
            predictor=predictor,
            crop_size=crop_size,
            margin=margin,
            coefficient=coefficient,
            batch_size=batch_size,
        )
        restored.append(
            transform.resize(
                probability[0, 0],
                (rows, columns),
                order=1,
            ).astype(np.float32, copy=False)
        )
    return np.asarray(restored, dtype=np.float32)[:, None, ...]


def postprocess_historical_soma_mask(
    probability: np.ndarray,
    threshold: float = SOMA_THRESHOLD,
    *,
    previous_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply the recovered downstream soma threshold/component rule exactly.

    ``Analysis/skeleton/get_skeleton_data.py`` uses ``probability >= 0.25``,
    8-connected 2-D components, and ``remove_small_objects`` with
    ``min_size=largest_area-1``.  That rule keeps ties and components only one
    pixel smaller than the largest; it is not silently tightened to a strict
    largest-component heuristic.  An empty later frame reuses the prior mask.
    The source's first-frame fallback indexes an empty history, so this API
    raises an actionable error for that historically undefined case. A caller
    processing a true movie subrange may supply the preceding full-movie mask;
    this preserves the source's prior-mask state without changing probability
    or inventing a spatial rule.
    """
    if threshold != SOMA_THRESHOLD:
        raise ValueError(f"Historical soma postprocessing locks threshold={SOMA_THRESHOLD}")
    values = np.asarray(probability)
    input_was_2d = values.ndim == 2
    if input_was_2d:
        frames = values[None, ...]
    elif values.ndim == 3:
        frames = values
    else:
        raise ValueError(
            f"Historical soma probability must be H,W or T,H,W, got {values.shape}"
        )
    if values.dtype.kind not in "uifb" or not np.all(np.isfinite(frames)):
        raise ValueError("Historical soma probability must contain finite real values")
    result = np.zeros(frames.shape, dtype=bool)
    previous: Optional[np.ndarray] = None
    if previous_mask is not None:
        supplied = np.asarray(previous_mask)
        if supplied.shape != frames.shape[-2:]:
            raise ValueError(
                "Historical soma previous_mask must match the probability "
                f"spatial shape {frames.shape[-2:]}, got {supplied.shape}"
            )
        if supplied.dtype != np.bool_:
            raise ValueError("Historical soma previous_mask must be boolean")
        previous = supplied.copy()
    for frame_index, frame in enumerate(frames):
        candidate = frame >= threshold
        labelled = measure.label(candidate, connectivity=2)
        regions = measure.regionprops(labelled)
        if not regions:
            if previous is None:
                raise HistoricalSomaFirstFrameEmptyError(
                    "Historical soma postprocessing is undefined when the first frame "
                    "has no component at threshold 0.25"
                )
            cleaned = previous.copy()
        else:
            largest_area = int(max(region.area for region in regions))
            cleaned = morphology.remove_small_objects(
                candidate,
                min_size=largest_area - 1,
                connectivity=2,
            )
        result[frame_index] = cleaned
        previous = result[frame_index]
    return result[0] if input_was_2d else result
