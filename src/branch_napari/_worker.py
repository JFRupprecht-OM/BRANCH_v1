"""Blocking execution for the BRANCH Napari widgets.

The run logic lives in plain generator functions so it is importable and
testable without napari or Qt. ``as_thread_worker`` applies napari's
``thread_worker`` only when a widget actually needs it, which keeps the
cancellation tests -- the ones that matter -- runnable in the base environment.

Everything slow belongs here: TIFF reads, hashing, checkpoint verification and
loading, preprocessing, inference, post-processing, and serialization. Leaving
any of it on the GUI thread freezes napari before inference even starts; a
1.774 GB SEG checkpoint load is not a background detail.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
import platform
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ._core import (
    AGE_TEMPORAL_HISTORY,
    TOT_STAGES,
    AxisAssertion,
    MemoryEstimate,
    ProgressRecord,
    TrustDecision,
    absolute_track_table,
    age_sequence_metadata,
    bud_sequence_metadata,
    read_model_card,
    seg_manifest_payload,
    sha256_file,
    tot_frame_floor,
    tot_stage_set,
)

PathLike = Union[str, Path]


# --------------------------------------------------------------------------
# Cancellation
# --------------------------------------------------------------------------


class CancellationToken:
    """A thread-safe cancel flag shared between the GUI and a worker.

    ``threading.Event`` semantics, exposed as a callable so it can be passed
    straight into the library ``should_cancel`` parameters.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def __call__(self) -> bool:
        return self._event.is_set()


# --------------------------------------------------------------------------
# Failure-safe publication (plan §3.10)
# --------------------------------------------------------------------------


class StagedOutput:
    """Write a run into a staging directory and publish it only on success.

    ``branch.bud.io.write_result`` makes each of its four files atomic but writes
    them sequentially with no transaction, and ``branch.shared.tiff.write_tiff``
    writes straight to its final path. A failure part-way therefore leaves a
    directory that looks like a finished run, and BUD's own overwrite guard then
    blocks recovery because some outputs already exist.

    Staging removes that failure mode without reimplementing either writer: they
    write into the staging path exactly as before.
    """

    def __init__(self, target: PathLike, overwrite: bool = False) -> None:
        self.target = Path(target).expanduser().resolve()
        self.overwrite = bool(overwrite)
        self.staging = self.target.with_name(f"{self.target.name}.staging-{uuid.uuid4().hex[:8]}")
        self._published = False

    def __enter__(self) -> Path:
        if self.target.exists() and not self.overwrite:
            raise ValueError(
                f"Output directory already exists and overwrite was not requested: {self.target}"
            )
        self.staging.mkdir(parents=True, exist_ok=False)
        return self.staging

    def publish(self) -> Path:
        """Move the staging directory into place, replacing an existing run only if asked."""
        replaced: Optional[Path] = None
        if self.target.exists():
            replaced = self.target.with_name(f"{self.target.name}.replaced-{uuid.uuid4().hex[:8]}")
            self.target.rename(replaced)
        try:
            self.staging.rename(self.target)
        except OSError:
            if replaced is not None:
                replaced.rename(self.target)
            raise
        self._published = True
        if replaced is not None:
            shutil.rmtree(replaced, ignore_errors=True)
        return self.target

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if not self._published:
            shutil.rmtree(self.staging, ignore_errors=True)
        return False


# --------------------------------------------------------------------------
# SEG output contract (plan §3.6)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SegOutputContract:
    """Whether a SEG checkpoint can drive a single probability layer."""

    accepted: bool
    reason: str = ""
    output_count: int = 0
    output_channels: int = 0


def validate_seg_output_contract(
    model: Any,
    input_channels: int,
    patch_size: Tuple[int, int] = (256, 256),
    device: str = "cpu",
) -> SegOutputContract:
    """Probe a SEG model with one dummy forward before enabling Run.

    The CLI silently takes model output zero and only squeezes a singleton
    channel axis, so a multi-output or multi-channel checkpoint would otherwise
    produce something mislabelled as a probability, or an invalid layer
    dimensionality.
    """
    import torch

    from branch.seg.inference import _outputs

    was_training = model.training
    try:
        model.eval()
        model.to(device)
        with torch.no_grad():
            probe = torch.zeros((1, int(input_channels), patch_size[0], patch_size[1]), device=device)
            try:
                outputs = _outputs(model, probe)
            except (RuntimeError, ValueError) as exc:
                return SegOutputContract(False, f"Model rejected {input_channels}-channel input: {exc}")
    finally:
        if was_training:
            model.train()
    if len(outputs) != 1:
        return SegOutputContract(
            False,
            f"Model returns {len(outputs)} outputs; the plugin shows one probability layer and will not "
            "silently take the first. Named output selection is a separate design.",
            output_count=len(outputs),
        )
    channels = int(outputs[0].shape[1])
    if channels != 1:
        return SegOutputContract(
            False,
            f"Model returns {channels} output channels; a single probability layer requires one.",
            output_count=1, output_channels=channels,
        )
    return SegOutputContract(True, output_count=1, output_channels=1)


SEG_DEFAULT_ALIAS = "seg-default"
SEG_DEFAULT_ARTIFACT_ID = "mep_20260727_seg_skeleton_resnet50_v1"
SEG_FETCH_COMMAND = f"python -m branch.models fetch {SEG_DEFAULT_ARTIFACT_ID}"
SEG_SOMA_DEFAULT_ALIAS = "seg-soma-default"
SEG_SOMA_DEFAULT_ARTIFACT_ID = "mep_20260727_seg_soma_2025_resnet50_v1"
SEG_SOMA_FETCH_COMMAND = (
    f"python -m branch.models fetch {SEG_SOMA_DEFAULT_ARTIFACT_ID}"
)
AGE_DEFAULT_ALIAS = "age-default"
AGE_DEFAULT_ARTIFACT_ID = "mep_20260727_age_weighted_resnet50_v1"
AGE_FETCH_COMMAND = f"python -m branch.models fetch {AGE_DEFAULT_ARTIFACT_ID}"
BUD_DEFAULT_ALIAS = "bud-default"
BUD_DEFAULT_ARTIFACT_ID = "mep_20260727_bud_historical_resnet50_v1"
BUD_FETCH_COMMAND = f"python -m branch.models fetch {BUD_DEFAULT_ARTIFACT_ID}"

# How a missing canonical model is installed. The four fetch commands above
# stay because the release records cite them, but ``fetch`` has no registered
# download address: the published route is the models ZIP of the Zenodo record
# (DOI 10.5281/zenodo.23762033), which holds all four models. Every dock offers
# it through its "Get models..." button (``_qt.GetModelsDialog``), which
# downloads the ZIP or takes one the person already has, verifies it and
# installs the models; no terminal is needed. The wording below is shown, once,
# wherever a model is missing.
# From branch.locations, not branch.models: importing this module must not import PyTorch.
from branch.locations import MODEL_SNAPSHOT as _MODEL_SNAPSHOT

MODEL_SNAPSHOT_FILENAME = _MODEL_SNAPSHOT.filename
MODEL_SNAPSHOT_URL = _MODEL_SNAPSHOT.url
MODEL_RECORD_URL = _MODEL_SNAPSHOT.record_url
GET_MODELS_BUTTON_TEXT = "Get models..."
#: The route without the plugin, kept as the documented manual recovery path.
MODEL_INSTALL_COMMAND = "python -m branch.models download-snapshot"
#: One clause, plain text: status lines, gate reasons and tooltips.
MODEL_INSTALL_INSTRUCTION = (
    f"press {GET_MODELS_BUTTON_TEXT} in this dock (it downloads them from the BRANCH record "
    "on Zenodo, 2.4 GB, or takes a ZIP you already have)"
)
#: The same, for the rich-text Model line: the record is a link.
MODEL_INSTALL_INSTRUCTION_HTML = (
    f"press <b>{GET_MODELS_BUTTON_TEXT}</b> below (it downloads them from the "
    f'<a href="{MODEL_RECORD_URL}">BRANCH record on Zenodo</a>, 2.4 GB, or takes a ZIP you '
    "already have)"
)
#: For the error panel: the button, and the command for a session without the plugin.
MODEL_INSTALL_STEPS = (
    f"To install the four models (2.4 GB), press {GET_MODELS_BUTTON_TEXT} in this dock.\n"
    "Without the plugin, in a terminal where the environment is active:\n"
    f"{MODEL_INSTALL_COMMAND}"
)


def get_models_steps(
    archive: Optional[PathLike] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    poll_seconds: float = 0.2,
):
    """Download and install the models, or install them from ``archive``.

    A generator for ``as_thread_worker``: it yields ``(done, total)`` in bytes
    while the archive downloads and returns the importer's results. The work
    runs in a helper thread so that progress can be reported at a steady pace
    whatever the network does. Raises what the download or the import raises.
    """
    import time

    from branch.models.snapshot import get_models, install_snapshot

    state: Dict[str, Any] = {"done": 0, "total": 0, "result": None, "error": None, "finished": False}

    def progress(done: int, total: int) -> None:
        state["done"], state["total"] = done, total

    def run() -> None:
        try:
            if archive is not None:
                state["result"] = install_snapshot(archive)
            else:
                state["result"] = get_models(progress=progress, cancelled=cancelled)
        except BaseException as exc:  # reported to the dialog, never swallowed
            state["error"] = exc
        finally:
            state["finished"] = True

    thread = threading.Thread(target=run, name="branch-get-models", daemon=True)
    thread.start()
    while not state["finished"]:
        yield state["done"], state["total"]
        time.sleep(poll_seconds)
    thread.join()
    if state["error"] is not None:
        raise state["error"]
    return state["result"]


@dataclass
class SegArtifactLoad:
    """A registry-verified portable SEG artifact loaded off the GUI thread."""

    path: Path
    predictor: Any
    metadata: Dict[str, Any]
    contract: SegOutputContract
    promotion_record: Mapping[str, Any]


@dataclass
class SegModelBundleLoad:
    """The two independently verified portable models required by SEG UI runs."""

    membrane: SegArtifactLoad
    soma: SegArtifactLoad


@dataclass
class BudCheckpointLoad:
    """A validated BUD predictor loaded away from the GUI thread."""

    path: Path
    predictor: Any
    payload: Dict[str, Any]
    config: Any
    model_card: Optional[Dict[str, Any]]
    runtime_kind: str = "checkpoint"
    promotion_record: Optional[Mapping[str, Any]] = None


@dataclass
class AgeCheckpointLoad:
    """A validated AGE predictor loaded away from the GUI thread."""

    path: Path
    predictor: Any
    payload: Dict[str, Any]
    config: Any
    model_card: Optional[Dict[str, Any]]


def _verify_expected_checkpoint(path: PathLike, expected_sha256: Optional[str]) -> Path:
    target = Path(path).expanduser().resolve()
    if expected_sha256 is not None:
        actual = sha256_file(target)
        if actual.lower() != str(expected_sha256).lower():
            raise ValueError(
                f"Default checkpoint hash mismatch for {target}: expected "
                f"{expected_sha256}, got {actual}. The file was not loaded."
            )
    return target


def load_seg_artifact_for_plugin(
    artifact: str = SEG_DEFAULT_ALIAS,
    *,
    device: str = "cpu",
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
) -> SegArtifactLoad:
    """Resolve and safely load the promoted SEG safetensors artifact.

    This path performs no implicit fetch and contains no legacy checkpoint
    fallback. The shared registry verifies the content-addressed cache entry;
    the SEG owner loader validates the fixed manifest and strict-loads tensors.
    """
    from branch.models import load_promotion_record
    from branch.seg import load_seg_artifact

    promotion = load_promotion_record(artifact, registry_path=registry_path)
    predictor = load_seg_artifact(
        artifact,
        device=device,
        registry_path=registry_path,
        model_root=model_root,
    )
    record = promotion.record
    if predictor.artifact_sha256 != promotion.entry.sha256:
        raise ValueError("Loaded SEG artifact digest disagrees with its promotion record")
    if predictor.manifest_sha256 != promotion.entry.manifest_sha256:
        raise ValueError("Loaded SEG manifest digest disagrees with its promotion record")
    metadata: Dict[str, Any] = {
        "artifact_id": promotion.entry.artifact_id,
        "artifact_version": promotion.entry.artifact_version,
        "artifact_sha256": promotion.entry.sha256,
        "manifest_sha256": promotion.entry.manifest_sha256,
        "production_alias": promotion.entry.production_alias,
        "release_record_sha256": promotion.sha256,
        "promotion_decision": record["canonical"]["decision"],
        "role": promotion.entry.role,
        "remote_publication": record["publication"]["remote_publication"],
    }
    if promotion.entry.role == "skeleton_segmentation":
        inference = record["inference_contract"]
        gate = record["functional_gate"]
        parity = record["historical_float_parity"]
        metadata.update(
            {
                "preprocessing_profile": inference["preprocessing_profile"],
                "normalization_divisor": inference["normalization_divisor"],
                "sample_max_normalization": inference["sample_max_normalization"],
                "threshold": inference["threshold"],
                "functional_case_count": gate["case_count"],
                "functional_passing_case_count": gate["passing_case_count"],
                "provenance_outlier_count": gate["provenance_outliers"]["count"],
                "historical_float_parity": parity["achieved"],
            }
        )
    elif promotion.entry.role == "soma_segmentation":
        inference = record["inference_contract"]
        postprocessing = record["postprocessing_contract"]
        validation = record["validation"]
        metadata.update(
            {
                "preprocessing_profile": inference["movie_preprocessing_profile"],
                "sample_max_normalization": inference["sample_max_normalization"],
                "rescale_factor": inference["rescale_factor"],
                "threshold": postprocessing["threshold"],
                "postprocessing_rule": postprocessing["selection_rule"],
                "postprocessing_comparison": postprocessing["comparison"],
                "postprocessing_connectivity": postprocessing["connectivity"],
                "empty_later_frame": postprocessing["empty_later_frame"],
                "empty_first_frame": postprocessing["empty_first_frame"],
                "raw_probability_preserved": postprocessing["raw_probability_preserved"],
                "validation_case_count": validation["case_count"],
                "validation_reference_scope": validation["reference_scope"],
                "true_soma_retained_cases": validation["portable_true_soma_retained_cases"],
                "truth_positive_cases": validation["cases_with_class_3_truth"],
                "postprocessed_off_truth_components": validation[
                    "postprocessed_off_truth_components"
                ],
                "frozen_reference_same_model": validation["frozen_reference_same_model"],
            }
        )
    else:
        raise ValueError(f"Unsupported SEG registry role {promotion.entry.role!r}")
    contract = SegOutputContract(True, output_count=1, output_channels=1)
    return SegArtifactLoad(
        predictor.artifact_path,
        predictor,
        metadata,
        contract,
        record,
    )


def load_seg_model_bundle_for_plugin(
    *,
    device: str = "cpu",
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
) -> SegModelBundleLoad:
    """Load both canonical SEG models; never fetch or deserialize a pickle."""
    membrane = load_seg_artifact_for_plugin(
        SEG_DEFAULT_ALIAS,
        device=device,
        registry_path=registry_path,
        model_root=model_root,
    )
    soma = load_seg_artifact_for_plugin(
        SEG_SOMA_DEFAULT_ALIAS,
        device=device,
        registry_path=registry_path,
        model_root=model_root,
    )
    return SegModelBundleLoad(membrane=membrane, soma=soma)


def load_bud_checkpoint_for_plugin(
    path: PathLike,
    device: str = "cpu",
    expected_sha256: Optional[str] = None,
) -> BudCheckpointLoad:
    """Load one BUD checkpoint once and expose its validated predictor metadata."""
    target = _verify_expected_checkpoint(path, expected_sha256)
    from branch.bud.checkpoints import load_bud_checkpoint

    predictor = load_bud_checkpoint(target, device=device)
    payload = dict(predictor.checkpoint_metadata or {})
    return BudCheckpointLoad(
        target,
        predictor,
        payload,
        predictor.config,
        read_model_card(target),
    )


def load_bud_artifact_for_plugin(
    artifact: str = BUD_DEFAULT_ALIAS,
    *,
    device: str = "cpu",
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
) -> BudCheckpointLoad:
    """Resolve and safely load the canonical portable BUD artifact.

    Startup never downloads and never falls back to a pickle. The shared
    registry verifies the content-addressed bytes and release record; the BUD
    owner adapter strict-loads the fixed historical architecture in eval mode.
    """
    from branch.bud import load_historical_bud_artifact
    from branch.bud.config import BudConfig
    from branch.models import load_promotion_record

    promotion = load_promotion_record(artifact, registry_path=registry_path)
    predictor = load_historical_bud_artifact(
        artifact,
        device=device,
        registry_path=registry_path,
        model_root=model_root,
    )
    if predictor.artifact_sha256 != promotion.entry.sha256:
        raise ValueError("Loaded BUD artifact digest disagrees with its promotion record")
    if predictor.manifest_sha256 != promotion.entry.manifest_sha256:
        raise ValueError("Loaded BUD manifest digest disagrees with its promotion record")
    if predictor.status != "promoted_safe_eval_runtime":
        raise ValueError("Loaded BUD artifact is not in the promoted safe eval lifecycle")

    record = promotion.record
    inference = record["inference_contract"]
    gate = record["functional_gate_exception"]
    config = BudConfig()
    config.tiling.tile_size = int(inference["crop_size_px"])
    config.tiling.overlap = int(inference["margin_px"])
    config.tiling.batch_size = int(inference["batch_size"])
    config.tiling.__post_init__()
    config.postprocessing.probability_threshold = float(
        inference["probability_threshold"]
    )
    config.postprocessing.min_area_px = int(inference["minimum_area_px"])
    config.postprocessing.connectivity = int(inference["connectivity"])
    config.postprocessing.temporal_deduplication = bool(
        inference["temporal_deduplication"]
    )
    config.postprocessing.__post_init__()
    payload = {
        "artifact_id": promotion.entry.artifact_id,
        "artifact_version": promotion.entry.artifact_version,
        "artifact_sha256": promotion.entry.sha256,
        "manifest_sha256": promotion.entry.manifest_sha256,
        "production_alias": promotion.entry.production_alias,
        "release_record_sha256": promotion.sha256,
        "promotion_decision": record["canonical"]["decision"],
        "runtime_profile": inference["runtime_profile"],
        "model_mode": inference["model_mode"],
        "preprocessing_profile": inference["preprocessing_profile"],
        "functional_gate_passed": gate["functional_gate_passed"],
        "owner_approved_despite_failed_gate": gate[
            "owner_approved_despite_failed_gate"
        ],
        "reference_biological_f1": gate["reference_biological_f1"],
        "candidate_biological_f1": gate["candidate_biological_f1"],
        "changed_biological_case_count": gate["changed_biological_case_count"],
        "lost_true_components": gate["lost_previously_detected_true_components"],
        "new_false_positive_components": gate["new_false_positive_components"],
        "historical_numerical_equivalence_claimed": gate[
            "historical_numerical_equivalence_claimed"
        ],
        "remote_publication": record["publication"]["remote_publication"],
        "promoted": True,
        "provisional": False,
    }
    return BudCheckpointLoad(
        path=predictor.artifact_path,
        predictor=predictor,
        payload=payload,
        config=config,
        model_card=None,
        runtime_kind="portable_historical",
        promotion_record=record,
    )


# --------------------------------------------------------------------------
# SEG run
# --------------------------------------------------------------------------


@dataclass
class SegRunResult:
    probability: np.ndarray
    binary: Optional[np.ndarray]
    skeleton: Optional[np.ndarray]
    input_shape: Tuple[int, ...]
    run_id: int
    soma_probability: Optional[np.ndarray] = None
    soma_mask: Optional[np.ndarray] = None


@dataclass(frozen=True)
class SegTrackProgress:
    """One stage-specific update from the combined SEG + TRACK workflow."""

    stage: str
    record: ProgressRecord
    seg_result: Optional[SegRunResult] = None
    seg_reused: bool = False


@dataclass
class SegTrackRunResult:
    """The validated SEG boundary and the TRACK topology it produced."""

    seg_result: SegRunResult
    track_result: Any
    semantic_skeleton: np.ndarray
    run_id: int
    seg_reused: bool = False


class SegTrackStageError(RuntimeError):
    """Identify which half of the sequential workflow failed."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        self.stage = str(stage).upper()
        self.cause = cause
        super().__init__(f"{self.stage} failed: {cause}")


def seg_inference_steps(
    *,
    array: np.ndarray,
    model: Any,
    run_id: int = 0,
    patch_size: Tuple[int, int] = (256, 256),
    margin: Tuple[int, int] = (40, 40),
    coefficient: Tuple[float, float] = (5.0, 5.0),
    batch_size: int = 5,
    device: str = "cpu",
    threshold: Optional[float] = None,
    skeletonize: bool = False,
    frame_offset: int = 0,
    token: Optional[CancellationToken] = None,
) -> Iterator[ProgressRecord]:
    """Run SEG frame by frame, yielding once per frame.

    Frames are fully independent inside ``predict_tiled`` -- every access in its
    inner loop is sliced ``frame:frame+1`` with no temporal coupling -- so this
    external loop is numerically identical to one bulk call. It also lowers peak
    memory, because only one padded processing tensor is live at a time instead
    of ``T`` of them.

    ``array`` may be a slice of a longer movie. ``frame_offset`` is the source
    index of its first frame and affects the progress *message* only, so the
    operator reads real frame numbers; it never enters the computation.
    """
    from branch.seg.data import inference_tensor
    from branch.seg.inference import postprocess_probability, predict_tiled

    tensor = inference_tensor(array)
    frame_count = int(tensor.shape[0])
    offset = int(frame_offset)
    planes: List[np.ndarray] = []
    for index in range(frame_count):
        outputs = predict_tiled(
            model,
            tensor[index:index + 1],
            patch_size=patch_size,
            margin=margin,
            coefficient=coefficient,
            batch_size=batch_size,
            device=device,
            should_cancel=token,
        )
        stitched = outputs[0].numpy()
        planes.append(stitched[:, 0] if stitched.shape[1] == 1 else stitched)
        message = f"frame {index + 1} of {frame_count}"
        if offset:
            message += f" (source frame {offset + index})"
        yield ProgressRecord(index + 1, frame_count, message)
    probability = np.concatenate(planes, axis=0).astype(np.float32)
    binary = skeleton = None
    if threshold is not None:
        binary = postprocess_probability(probability, threshold)
        if skeletonize:
            skeleton = postprocess_probability(probability, threshold, skeletonize=True)
    return SegRunResult(probability, binary, skeleton, tuple(int(v) for v in np.shape(array)), run_id)


def seg_artifact_inference_steps(
    *,
    array: np.ndarray,
    predictor: Any,
    soma_predictor: Optional[Any] = None,
    soma_history: Optional[np.ndarray] = None,
    run_id: int = 0,
    device: str = "cpu",
    threshold: Optional[float] = 0.3,
    skeletonize: bool = True,
    frame_offset: int = 0,
    token: Optional[CancellationToken] = None,
) -> Iterator[ProgressRecord]:
    """Run canonical membrane and optional 2025 soma profiles once per frame."""
    import torch

    from branch.seg.inference import SegInferenceCancelled, postprocess_probability
    from branch.seg.portable import (
        HistoricalSomaFirstFrameEmptyError,
        postprocess_historical_soma_mask,
        predict_historical_seg_probabilities,
        predict_historical_soma_probabilities,
    )

    selected_device = str(device)
    if selected_device not in ("cpu", "cuda"):
        raise ValueError("SEG inference device must be cpu or cuda")
    if selected_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    values = np.asarray(array)
    if values.ndim == 2:
        frames = values[None, ...]
    elif values.ndim == 3:
        frames = values
    else:
        raise ValueError(f"Portable SEG input must be YX or TYX, got {values.shape}")
    offset = int(frame_offset)
    if offset < 0:
        raise ValueError("SEG frame_offset must be nonnegative")
    history_frames = None
    if soma_history is not None:
        if soma_predictor is None:
            raise ValueError("Soma history requires a soma predictor")
        history_values = np.asarray(soma_history)
        if history_values.ndim == 2:
            history_frames = history_values[None, ...]
        elif history_values.ndim == 3:
            history_frames = history_values
        else:
            raise ValueError(
                f"Soma history must be YX or TYX, got {history_values.shape}"
            )
        if history_frames.shape[-2:] != frames.shape[-2:]:
            raise ValueError(
                "Soma history and selected frames must share a spatial shape: "
                f"{history_frames.shape[-2:]} versus {frames.shape[-2:]}"
            )
        if int(history_frames.shape[0]) != offset:
            raise ValueError(
                "Soma history must contain every source frame before frame_offset: "
                f"expected {offset}, got {history_frames.shape[0]}"
            )
    elif soma_predictor is not None and offset:
        raise ValueError(
            "A partial soma run requires the preceding membrane frames so the "
            "historical prior-mask state can be reproduced"
        )
    predictor.device = selected_device
    predictor.model.to(selected_device)
    predictor.model.eval()
    if soma_predictor is not None:
        soma_predictor.device = selected_device
        soma_predictor.model.to(selected_device)
        soma_predictor.model.eval()
    frame_count = int(frames.shape[0])
    planes: List[np.ndarray] = []
    soma_planes: List[np.ndarray] = []
    for index in range(frame_count):
        if token is not None and token():
            raise SegInferenceCancelled("SEG inference cancelled")
        probability = predict_historical_seg_probabilities(
            frames[index],
            predictor=predictor,
        )
        planes.append(probability[:, 0])
        if soma_predictor is not None:
            if token is not None and token():
                raise SegInferenceCancelled("SEG inference cancelled")
            soma_probability = predict_historical_soma_probabilities(
                frames[index],
                predictor=soma_predictor,
            )
            soma_planes.append(soma_probability[:, 0])
        output_names = "membrane and soma" if soma_predictor is not None else "membrane"
        message = f"{output_names} frame {index + 1} of {frame_count}"
        if offset:
            message += f" (source frame {offset + index})"
        yield ProgressRecord(index + 1, frame_count, message)
    probability = np.concatenate(planes, axis=0).astype(np.float32, copy=False)
    soma_probability = soma_mask = None
    if soma_planes:
        soma_probability = np.concatenate(soma_planes, axis=0).astype(
            np.float32,
            copy=False,
        )
        if soma_probability.shape != probability.shape:
            raise RuntimeError(
                "Canonical membrane and soma probabilities are not temporally/spatially aligned: "
                f"{probability.shape} versus {soma_probability.shape}"
            )
        try:
            soma_mask = postprocess_historical_soma_mask(soma_probability)
        except HistoricalSomaFirstFrameEmptyError as first_error:
            if history_frames is None:
                raise
            yield ProgressRecord(
                frame_count,
                frame_count,
                f"Recovering historical soma state before source frame {offset}",
            )
            previous_mask = None
            for history_index in range(int(history_frames.shape[0]) - 1, -1, -1):
                if token is not None and token():
                    raise SegInferenceCancelled("SEG inference cancelled")
                historical_probability = predict_historical_soma_probabilities(
                    history_frames[history_index],
                    predictor=soma_predictor,
                )
                try:
                    previous_mask = postprocess_historical_soma_mask(
                        historical_probability[0, 0]
                    )
                except HistoricalSomaFirstFrameEmptyError:
                    continue
                break
            if previous_mask is None:
                raise first_error
            soma_mask = postprocess_historical_soma_mask(
                soma_probability,
                previous_mask=previous_mask,
            )
    binary = skeleton = None
    if threshold is not None:
        binary = postprocess_probability(probability, threshold)
        if skeletonize:
            skeleton = postprocess_probability(
                probability,
                threshold,
                skeletonize=True,
            )
    return SegRunResult(
        probability,
        binary,
        skeleton,
        tuple(int(value) for value in values.shape),
        run_id,
        soma_probability,
        soma_mask,
    )


def _seg_result_for_track(
    result: SegRunResult,
    *,
    expected_shape: Sequence[int],
    run_id: int,
) -> SegRunResult:
    """Validate and retag a SEG result before it crosses into TRACK."""
    shape = tuple(int(value) for value in expected_shape)
    if len(shape) != 3:
        raise ValueError(f"SEG + TRACK requires a TYX movie, got {shape}")
    if shape[0] < 2:
        raise ValueError("SEG + TRACK requires at least two selected frames")
    if tuple(int(value) for value in result.input_shape) != shape:
        raise ValueError(
            "Cached SEG input shape is incompatible with the selected movie frames: "
            f"{result.input_shape} versus {shape}"
        )
    if result.skeleton is None:
        raise ValueError("TRACK requires SEG''s thresholded one-pixel skeleton output")
    if result.binary is None:
        raise ValueError("TRACK requires SEG''s thresholded binary mask output")
    if result.soma_probability is None:
        raise ValueError("TRACK requires the aligned promoted SEG soma probability")
    if result.soma_mask is None:
        raise ValueError("TRACK requires the aligned promoted SEG soma mask")
    for name, values in (
        ("probability", result.probability),
        ("binary", result.binary),
        ("skeleton", result.skeleton),
        ("soma_probability", result.soma_probability),
        ("soma_mask", result.soma_mask),
    ):
        if tuple(int(value) for value in np.shape(values)) != shape:
            raise ValueError(
                f"SEG {name} shape {np.shape(values)} is not aligned with selected TYX input {shape}"
            )
    return SegRunResult(
        result.probability,
        result.binary,
        result.skeleton,
        shape,
        int(run_id),
        result.soma_probability,
        result.soma_mask,
    )


def seg_track_inference_steps(
    *,
    array: np.ndarray,
    predictor: Any,
    soma_predictor: Any,
    sequence_id: str,
    source_uri: Optional[str] = None,
    soma_history: Optional[np.ndarray] = None,
    reusable_seg: Optional[SegRunResult] = None,
    run_id: int = 0,
    device: str = "cpu",
    threshold: float = 0.3,
    frame_offset: int = 0,
    frames_available: Optional[int] = None,
    token: Optional[CancellationToken] = None,
) -> Iterator[SegTrackProgress]:
    """Run promoted SEG, then public TRACK, with one explicit boundary.

    reusable_seg is accepted only after the widget has matched its complete
    source/range/parameter/model/preprocessing signature. This worker still
    validates the array contract so a stale or constructed result cannot cross
    into TRACK silently.
    """
    values = np.asarray(array)
    offset = int(frame_offset)
    reused = reusable_seg is not None
    try:
        if reusable_seg is None:
            generator = seg_artifact_inference_steps(
                array=values,
                predictor=predictor,
                soma_predictor=soma_predictor,
                soma_history=soma_history,
                run_id=run_id,
                device=device,
                threshold=float(threshold),
                skeletonize=True,
                frame_offset=offset,
                token=token,
            )
            while True:
                try:
                    record = next(generator)
                except StopIteration as completed:
                    seg_result = completed.value
                    break
                yield SegTrackProgress("SEG", record)
        else:
            seg_result = reusable_seg
        seg_result = _seg_result_for_track(
            seg_result,
            expected_shape=values.shape,
            run_id=run_id,
        )
    except BaseException as exc:
        if isinstance(exc, SegTrackStageError):
            raise
        raise SegTrackStageError("SEG", exc) from exc

    frame_count = int(values.shape[0])
    seg_message = (
        f"Reused compatible SEG result for {frame_count} frames"
        if reused else f"SEG complete for {frame_count} frames"
    )
    yield SegTrackProgress(
        "SEG",
        ProgressRecord(frame_count, frame_count, seg_message),
        seg_result=seg_result,
        seg_reused=reused,
    )

    try:
        from branch.track import SequenceMetadata, semantic_skeleton, track_sequence

        labels = semantic_skeleton(seg_result.skeleton, soma=seg_result.soma_mask)
        metadata = SequenceMetadata(
            sequence_id=str(sequence_id),
            frame_indices=list(range(offset, offset + frame_count)),
            source_uri=source_uri,
        )
        pending: List[ProgressRecord] = []
        finished: List[Any] = []
        errors: List[BaseException] = []

        def _progress(event: Mapping[str, Any]) -> None:
            stage = str(event.get("stage", "tracking")).replace("_", " ")
            completed = int(event.get("completed", 0))
            total = int(event.get("total", 1))
            pending.append(ProgressRecord(
                completed,
                total,
                f"{stage}: {completed} of {total}",
            ))

        def _run_track() -> None:
            try:
                finished.append(track_sequence(
                    labels,
                    metadata=metadata,
                    progress=_progress,
                    should_cancel=token,
                ))
            except BaseException as exc:
                errors.append(exc)

        track_worker = threading.Thread(
            target=_run_track,
            name="branch-track-topology",
            daemon=True,
        )
        track_worker.start()
        yield SegTrackProgress("TRACK", ProgressRecord(0, frame_count, "graphs: 0 of frames"))
        while track_worker.is_alive() or pending:
            if pending:
                yield SegTrackProgress("TRACK", pending[-1])
                pending.clear()
            else:
                track_worker.join(timeout=0.05)
        track_worker.join()
        if errors:
            raise errors[0]
        if not finished:
            raise RuntimeError("TRACK produced no result and reported no error")
        track_result = finished[0]
        track_result.run["frame_range"] = [offset, offset + frame_count - 1]
        track_result.run["frames_available"] = int(
            frame_count if frames_available is None else frames_available
        )
        track_result.run["seg_boundary"] = {
            "adapter": "branch.track.semantic_skeleton",
            "skeleton": "thresholded_promoted_seg_skeleton",
            "soma": "promoted_historical_soma_mask",
        }
    except BaseException as exc:
        if isinstance(exc, SegTrackStageError):
            raise
        raise SegTrackStageError("TRACK", exc) from exc

    return SegTrackRunResult(
        seg_result=seg_result,
        track_result=track_result,
        semantic_skeleton=labels,
        run_id=int(run_id),
        seg_reused=reused,
    )


def save_seg_run(
    *,
    result: SegRunResult,
    output_directory: PathLike,
    input_path: PathLike,
    checkpoint_path: PathLike,
    checkpoint_metadata: Mapping[str, Any],
    device: str,
    patch_size: Sequence[int],
    margin: Sequence[int],
    coefficient: Sequence[float],
    batch_size: int,
    threshold: Optional[float],
    skeletonize: bool,
    axis_assertion: Optional[AxisAssertion] = None,
    memory: Optional[MemoryEstimate] = None,
    trust: Optional[TrustDecision] = None,
    warnings: Sequence[str] = (),
    frame_range: Optional[Any] = None,
    soma_checkpoint_path: Optional[PathLike] = None,
    soma_checkpoint_metadata: Optional[Mapping[str, Any]] = None,
    overwrite: bool = False,
) -> Path:
    """Publish SEG outputs plus a plugin-authored manifest, atomically."""
    from branch.shared.tiff import write_tiff

    staged = StagedOutput(output_directory, overwrite=overwrite)
    with staged as directory:
        outputs: Dict[str, Path] = {
            "probability": write_tiff(directory / "probability.tif", result.probability.astype(np.float32))
        }
        if result.binary is not None:
            outputs["binary_mask"] = write_tiff(directory / "binary_mask.tif", result.binary.astype(np.uint8))
        if result.skeleton is not None:
            outputs["skeleton"] = write_tiff(directory / "skeleton.tif", result.skeleton.astype(np.uint8))
        soma_probability = getattr(result, "soma_probability", None)
        soma_mask = getattr(result, "soma_mask", None)
        if soma_probability is not None:
            outputs["soma_probability"] = write_tiff(
                directory / "soma_probability.tif",
                soma_probability.astype(np.float32),
            )
        if soma_mask is not None:
            outputs["soma_mask"] = write_tiff(
                directory / "soma_mask.tif",
                soma_mask.astype(np.uint8),
            )
        if (soma_probability is None) != (soma_mask is None):
            raise ValueError(
                "A canonical soma result must retain both raw probability and postprocessed mask"
            )
        payload = seg_manifest_payload(
            input_path=input_path,
            input_sha256=sha256_file(input_path),
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=sha256_file(checkpoint_path),
            checkpoint_metadata=checkpoint_metadata,
            device=device,
            patch_size=patch_size,
            margin=margin,
            coefficient=coefficient,
            batch_size=batch_size,
            threshold=threshold,
            skeletonize=skeletonize,
            input_shape=result.input_shape,
            axis_assertion=axis_assertion,
            memory=memory,
            trust=trust,
            outputs=outputs,
            warnings=warnings,
            frame_range=frame_range,
            soma_checkpoint_path=soma_checkpoint_path,
            soma_checkpoint_metadata=soma_checkpoint_metadata,
        )
        import json

        manifest = directory / "run_manifest.json"
        with manifest.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        return staged.publish()


SEG_TRACK_TABLES_FOLDER = "track"
SEG_TRACK_TABLES_MANIFEST = "track_tables.json"
SEG_TRACK_TABLES_SCHEMA = "branch.napari.seg-track-tables/v1"


def save_track_tables(
    *,
    track_result: Any,
    output_directory: PathLike,
    frame_offset: int = 0,
    overwrite: bool = False,
) -> Path:
    """Save the trajectories of a SEG + TRACK run beside its SEG files, atomically.

    Two tables in the TRACK table format, ``tip_trajectories.npz`` and
    ``basis_trajectories.npz`` (rows ``[track_id, frame, row, column]``), with
    the frame numbers of the input movie. Pixels and frames: nothing here is
    calibrated to micrometres or seconds, and the small manifest says so.
    """
    from branch.track import write_track_table

    staged = StagedOutput(output_directory, overwrite=overwrite)
    with staged as directory:
        frame_indices = getattr(getattr(track_result, "metadata", None), "frame_indices", None)
        tables: Dict[str, Any] = {}
        for kind, filename in (
            ("tip", TOT_TIP_TRAJECTORIES_FILENAME),
            ("basis", TOT_BASIS_TRAJECTORIES_FILENAME),
        ):
            table = absolute_track_table(track_result.track_table(kind), frame_indices, frame_offset)
            write_track_table(directory / filename, table)
            tables[kind] = {
                "file": filename,
                "rows": int(table.shape[0]),
                "sha256": sha256_file(directory / filename),
            }
        payload = {
            "schema_version": SEG_TRACK_TABLES_SCHEMA,
            "tables": tables,
            "columns": ["track_id", "frame", "row", "column"],
            "frame_numbers": "frames of the input movie",
            "units": "pixels and frames; not calibrated to micrometres or seconds",
        }
        with open(directory / SEG_TRACK_TABLES_MANIFEST, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        return staged.publish()


# --------------------------------------------------------------------------
# BUD run
# --------------------------------------------------------------------------


@dataclass
class BudRunResult:
    result: Any
    frames: np.ndarray
    run_id: int


def bud_inference_steps(
    *,
    frames: np.ndarray,
    predictor: Any,
    metadata: Any,
    config: Any,
    runtime_kind: str = "checkpoint",
    artifact_metadata: Optional[Mapping[str, Any]] = None,
    run_id: int = 0,
    token: Optional[CancellationToken] = None,
) -> Iterator[ProgressRecord]:
    """Run BUD, yielding once per completed tile batch.

    Progress and cancellation come from the library's own optional hooks. A
    nested model proxy cannot work here: a ``forward`` cannot yield from this
    generator, and napari observes cancellation only at yield points, so nothing
    would interrupt the single synchronous ``detect_buds`` call.

    The queue below is what bridges the callback into this generator: the hook
    appends, and the generator drains between tile batches.
    """
    from branch.bud.inference import detect_buds, tile_unit_count

    pending: List[ProgressRecord] = []
    transitions = max(int(np.shape(frames)[0]) - 1, 0)
    total = (
        transitions
        if runtime_kind == "portable_historical"
        else tile_unit_count(
            transitions,
            np.shape(frames)[1],
            np.shape(frames)[2],
            config.tiling,
        )
    )

    unit_label = "frame pair" if runtime_kind == "portable_historical" else "tile batch"

    def _progress(completed: int, units: int) -> None:
        pending.append(
            ProgressRecord(completed, units, f"{unit_label} {completed} of {units}")
        )

    finished: List[Any] = []
    error: List[BaseException] = []

    def _run() -> None:
        try:
            if runtime_kind == "portable_historical":
                from branch.bud.contracts import BudResult
                from branch.bud.historical import predict_historical_bud_probabilities
                from branch.bud.postprocessing import extract_events

                raw = predict_historical_bud_probabilities(
                    frames,
                    predictor=predictor,
                    crop_size=256,
                    margin=128,
                    coefficient=5.0,
                    batch_size=5,
                    progress=_progress,
                    should_cancel=token,
                )
                probability = np.clip(raw, 0.0, 1.0).astype(np.float32, copy=False)
                labels, events = extract_events(
                    probability,
                    metadata,
                    config.postprocessing,
                )
                clipped = int(np.count_nonzero(raw != probability))
                warnings = [
                    "promoted_safe_eval_runtime_with_failed_functional_gate_exception",
                    "historical_numerical_equivalence_not_claimed",
                ]
                if clipped:
                    warnings.append("stitched_probability_clipped_to_unit_interval")
                manifest = {
                    "schema_version": "branch.bud.run/v1",
                    "module": "branch.bud",
                    "runtime_kind": runtime_kind,
                    "runtime_profile": "safe_eval_legacy_stitch_v1",
                    "artifact": dict(artifact_metadata or {}),
                    "sequence": metadata.to_dict(),
                    "postprocessing": config.to_dict()["postprocessing"],
                    "raw_probability_clipped_pixel_count": clipped,
                    "warnings": warnings,
                }
                finished.append(
                    BudResult(
                        probability,
                        labels,
                        events,
                        metadata,
                        manifest,
                        warnings,
                    )
                )
            else:
                finished.append(detect_buds(
                    frames, predictor=predictor, metadata=metadata, config=config,
                    progress=_progress, should_cancel=token,
                ))
        except BaseException as exc:  # re-raised on the generator's thread below
            error.append(exc)

    worker = threading.Thread(target=_run, name="branch-bud-inference", daemon=True)
    worker.start()
    yield ProgressRecord(0, total, f"0 of {total} {unit_label}s")
    while worker.is_alive() or pending:
        if pending:
            yield pending[-1]
            pending.clear()
        else:
            worker.join(timeout=0.05)
    worker.join()
    if error:
        raise error[0]
    if not finished:
        raise RuntimeError("Branch.Bud inference produced no result and reported no error")
    return BudRunResult(finished[0], np.asarray(frames), run_id)


def recompute_bud_events(
    *,
    probability: np.ndarray,
    metadata: Any,
    postprocessing: Any,
    auxiliary_masks: Any = None,
) -> Tuple[np.ndarray, List[Any]]:
    """Re-extract events from a cached probability stack, with no GPU work.

    Threshold and ``min_area_px`` change event extraction only; neither affects
    model logits. Calls the public ``branch.bud.extract_events`` rather than
    reimplementing labelling in the widget.
    """
    from branch.bud.postprocessing import extract_events

    return extract_events(probability, metadata, postprocessing, auxiliary_masks)


def save_bud_run(
    *,
    result: Any,
    output_directory: PathLike,
    overwrite: bool = False,
) -> Path:
    """Publish a BUD result atomically through its own writer."""
    from branch.bud.io import write_result

    staged = StagedOutput(output_directory, overwrite=overwrite)
    with staged as directory:
        write_result(directory, result, overwrite=False)
        return staged.publish()


# --------------------------------------------------------------------------
# AGE run
# --------------------------------------------------------------------------


def load_age_artifact_for_plugin(
    artifact: str = AGE_DEFAULT_ALIAS,
    *,
    device: str = "cpu",
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
) -> AgeCheckpointLoad:
    """Resolve and safely load the canonical AGE safetensors artifact.

    This path never downloads implicitly and never deserializes the legacy
    checkpoint. The shared cache verifies the registry-pinned bytes and
    embedded manifest; the AGE owner loader then strict-loads the fixed
    architecture and applies the hash-pinned release overlay. The runtime that
    release record promotes is the predictor's default runtime, recorded as
    ``payload['default_runtime_profile']`` (age-default: the historical runtime
    ``historical_train_bn_b1_v1`` since release record V2 of 2026-10-28).
    """
    from branch.age import load_age_artifact
    from branch.models import load_promotion_record

    promotion = load_promotion_record(artifact, registry_path=registry_path)
    predictor = load_age_artifact(
        artifact,
        device=device,
        registry_path=registry_path,
        model_root=model_root,
    )
    payload = dict(predictor.checkpoint_metadata or {})
    if predictor.checkpoint_sha256 != promotion.entry.sha256:
        raise ValueError("Loaded AGE artifact digest disagrees with its promotion record")
    if payload.get("manifest_sha256") != promotion.entry.manifest_sha256:
        raise ValueError("Loaded AGE manifest digest disagrees with its promotion record")
    if payload.get("release_record_sha256") != promotion.sha256:
        raise ValueError("Loaded AGE release-record digest disagrees with the registry")
    return AgeCheckpointLoad(
        path=Path(predictor.checkpoint_path),
        predictor=predictor,
        payload=payload,
        config=predictor.config,
        model_card=None,
    )


def load_age_checkpoint_for_plugin(
    path: PathLike,
    device: str = "cpu",
    expected_sha256: Optional[str] = None,
    allow_provisional: bool = False,
) -> AgeCheckpointLoad:
    """Load one AGE checkpoint once and expose its validated predictor metadata.

    ``allow_provisional`` has no SEG or BUD analogue. Every AGE checkpoint that
    exists is ``provisional: true``, and ``branch.age.checkpoints`` refuses to
    build a predictor from one unless the caller says so explicitly, so the flag
    is not optional in practice -- it is the widget's recorded consent. It stays
    a parameter rather than a hardcoded ``True`` so the consent decision lives in
    the widget, where it can differ between the pinned default and a file the
    operator picked.

    The hash is still verified first, before any deserialization.
    """
    target = _verify_expected_checkpoint(path, expected_sha256)
    from branch.age.checkpoints import load_age_checkpoint

    predictor = load_age_checkpoint(
        target, device=device, allow_provisional=allow_provisional
    )
    payload = dict(predictor.checkpoint_metadata or {})
    return AgeCheckpointLoad(
        target,
        predictor,
        payload,
        predictor.config,
        read_model_card(target),
    )


@dataclass
class AgeMembraneDisplay:
    """The AGE dock's picture of one run over the membrane (owner decisions D60-D67).

    ``masks`` are the promoted seg-default membrane masks (probability above the
    release-record threshold, not skeletonized) of the AGE source frames: plane *i*
    is source frame start+63+i, like the AGE planes. ``composite`` is
    ``branch.age.visualization.compose_age_membrane_planes`` of those frames,
    ``contrast_limits`` the grey membrane's contrast over every frame of the
    loaded movie, and ``record`` names the model, threshold, contrast and colour
    lookup, so the picture is recomputable exactly from a saved mask.
    """

    masks: np.ndarray
    composite: np.ndarray
    contrast_limits: Tuple[float, float]
    record: Dict[str, Any]


@dataclass
class AgeRunResult:
    result: Any
    frames: np.ndarray
    run_id: int
    display: Optional[AgeMembraneDisplay] = None
    display_error: Optional[str] = None
    seg_load: Optional[SegArtifactLoad] = None


def age_inference_steps(
    *,
    frames: np.ndarray,
    predictor: Any,
    metadata: Any,
    config: Any,
    run_id: int = 0,
    token: Optional[CancellationToken] = None,
    runtime: Optional[str] = None,
) -> Iterator[ProgressRecord]:
    """Run AGE, yielding once per completed tile batch.

    Structurally identical to :func:`bud_inference_steps`, and for the same
    reason: ``estimate_age_movie`` is one synchronous call, so a background
    thread plus a drained queue is the only way to keep yielding -- and napari
    observes cancellation only at yield points.

    One real difference. AGE's ``progress`` hook receives a single
    ``AgeProgress`` object rather than ``(completed, units)``, and it carries a
    ``phase`` that is ``forward_inference`` or ``reverse_inference``. Reverse
    inference doubles the unit total, so the phase belongs in the message or the
    bar appears to restart halfway through a run.

    Results are allocated in memory, not through ``DiskArrayStore``. The CLI uses
    the disk-backed allocator and then tears the directory down, which would
    leave napari holding unmapped memmaps.

    ``runtime`` ``None`` runs the predictor's default runtime: the runtime its
    release record promotes (age-default: ``historical_train_bn_b1_v1``), else
    ``safe_eval_minimal_cover_v1``. The progress total counts the tile groups
    of the runtime that runs.

    One loaded model must never run two inferences at once: the historical
    runtime swaps the BatchNorm running statistics out for each forward. So this
    generator never finishes, and never hands a record back on a cancelled run,
    while its inference thread lives: once the token is cancelled it joins the
    thread before yielding again, and when it is closed early it cancels the
    token (one is created when none is passed) and joins the thread before
    returning.
    """
    from branch.age.config import HISTORICAL_RUNTIME_PROFILE
    from branch.age.inference import (
        estimate_age_movie,
        historical_tile_unit_count,
        resolve_age_runtime,
        tile_unit_count,
    )

    selected = resolve_age_runtime(predictor, runtime)
    shape = np.shape(frames)
    windows = max(int(shape[0]) - 63, 0)
    directions = 2 if config.inference.include_reverse else 1
    if selected == HISTORICAL_RUNTIME_PROFILE:
        units = historical_tile_unit_count(windows, shape[1], shape[2])
    else:
        units = tile_unit_count(windows, shape[1], shape[2], config.tiling)
    total = units * directions
    if token is None:
        token = CancellationToken()

    pending: List[ProgressRecord] = []

    def _progress(event: Any) -> None:
        phase = str(getattr(event, "phase", "inference")).replace("_", " ")
        pending.append(ProgressRecord(
            int(event.completed), int(event.total),
            f"{phase} {int(event.completed)} of {int(event.total)} tile batches",
        ))

    finished: List[Any] = []
    error: List[BaseException] = []

    def _run() -> None:
        try:
            finished.append(estimate_age_movie(
                frames, predictor=predictor, metadata=metadata, config=config,
                progress=_progress, should_cancel=token, runtime=selected,
            ))
        except BaseException as exc:  # re-raised on the generator's thread below
            error.append(exc)

    worker = threading.Thread(target=_run, name="branch-age-inference", daemon=True)
    worker.start()
    closed_early = True
    try:
        yield ProgressRecord(0, total, f"0 of {total} tile batches")
        while worker.is_alive() or pending:
            if token.cancelled and worker.is_alive():
                worker.join()
            elif pending:
                yield pending[-1]
                pending.clear()
            else:
                worker.join(timeout=0.05)
        closed_early = False
    finally:
        if closed_early:
            token.cancel()
            worker.join()
    worker.join()
    if error:
        raise error[0]
    if not finished:
        raise RuntimeError("Branch.Age inference produced no result and reported no error")
    return AgeRunResult(finished[0], np.asarray(frames), run_id)


#: Schema of the AGE dock's membrane-display record (saved as display_manifest.json).
AGE_DISPLAY_SCHEMA = "branch_napari.age.membrane-display/v1"

#: Subfolder of a saved AGE run that holds the membrane mask and its record.
AGE_DISPLAY_DIRECTORY = "membrane_display"

#: After a cancellation the display generator yields one "cancelled" record, at
#: which napari's worker (whose abort flag Cancel has set) emits ``aborted``. Only
#: if it is resumed again does it yield at most this many further records, this
#: many seconds apart -- the moment between ``token.cancel()`` and ``quit()`` --
#: and then raise the cancellation, so a Qt-free drain still ends with it.
AGE_DISPLAY_CANCEL_GRACE_RECORDS = 20
AGE_DISPLAY_CANCEL_GRACE_SECONDS = 0.05


def _raise_if_display_cancelled(token: CancellationToken) -> None:
    if token():
        from branch.seg.inference import SegInferenceCancelled

        raise SegInferenceCancelled("SEG inference cancelled")


def membrane_mask_steps(
    *,
    frames: np.ndarray,
    seg_load: SegArtifactLoad,
    token: CancellationToken,
) -> Iterator[ProgressRecord]:
    """Compute the seg-default membrane mask of every frame, yielding once per frame.

    The rule of the supplementary movie S10 (``tools/supplementary_movies``):
    ``predict_historical_seg_probabilities`` on the full frame, then
    ``probability > threshold`` of the release record (``seg_load.metadata``),
    not skeletonized. Returns a bool ``[N, Y, X]`` array. The token is checked
    before the first frame and right after every yield, so a cancelled run starts
    no further SEG forward.
    """
    from branch.seg.inference import SegInferenceCancelled, postprocess_probability
    from branch.seg.portable import predict_historical_seg_probabilities

    source = np.asarray(frames)
    count = int(source.shape[0])
    threshold = float(seg_load.metadata["threshold"])
    masks = np.zeros(source.shape, dtype=bool)
    if token():
        raise SegInferenceCancelled("SEG inference cancelled")
    for index in range(count):
        probability = predict_historical_seg_probabilities(
            source[index], predictor=seg_load.predictor
        )[0, 0]
        masks[index] = postprocess_probability(probability, threshold, skeletonize=False)
        yield ProgressRecord(index + 1, count, f"membrane mask frame {index + 1} of {count}")
        if token():
            raise SegInferenceCancelled("SEG inference cancelled")
    return masks


def age_display_inference_steps(
    *,
    frames: np.ndarray,
    predictor: Any,
    metadata: Any,
    config: Any,
    run_id: int = 0,
    token: Optional[CancellationToken] = None,
    runtime: Optional[str] = None,
    contrast_frames: np.ndarray,
    seg_load: Optional[SegArtifactLoad] = None,
    seg_loader: Callable[..., SegArtifactLoad] = load_seg_artifact_for_plugin,
    seg_device: str = "cpu",
) -> Iterator[ProgressRecord]:
    """Run AGE, then draw it over the membrane, in one worker (owner decisions D60-D67).

    The AGE part is :func:`age_inference_steps`, unchanged, so the one-inference-
    at-a-time guarantee of the dock (D58) covers the whole run. Then the display
    part, with a progress record after each step:

    1. the grey contrast over ``contrast_frames`` (every frame of the loaded movie,
       the supplementary movies' rule);
    2. seg-default, loaded through ``seg_loader`` on ``seg_device`` unless
       ``seg_load`` is already loaded on that device;
    3. its membrane mask of every AGE source frame (``frames[63:]``, plane *i* =
       AGE plane *i*), one record per frame (:func:`membrane_mask_steps`);
    4. the "AGE on membrane" picture,
       ``branch.age.visualization.compose_age_membrane_planes``.

    The mask never enters the AGE computation. Any failure of the display part
    other than a cancellation (a missing seg-default, CUDA out of memory, ...)
    keeps the AGE result: ``display`` is None and ``display_error`` names the
    cause. A cancellation (the token, ``SegInferenceCancelled`` or
    ``AgeInferenceCancelled``, also one raised during AGE's setup) is never left
    to escape a generator that napari's worker runs, which would leave the dock's
    worker set for good: one final ``cancelled`` record is yielded, at which the
    worker emits ``aborted``; only if resumed again does this generator raise the
    cancellation, after at most ``AGE_DISPLAY_CANCEL_GRACE_RECORDS`` further
    records ``AGE_DISPLAY_CANCEL_GRACE_SECONDS`` apart.
    """
    from branch.age.inference import AgeInferenceCancelled
    from branch.age.visualization import (
        AGE_COLORMAP_ID,
        AGE_COMPOSITE_MAX_ALPHA,
        AGE_MEMBRANE_COMPOSITE_PROFILE,
        MEMBRANE_CONTRAST_PERCENTILES,
        VIRIDIS_RGB_U8_SHA256,
        compose_age_membrane_planes,
        membrane_contrast_limits,
    )
    from branch.seg.inference import SegInferenceCancelled

    if token is None:
        token = CancellationToken()
    cancellation: Optional[BaseException] = None
    age_run: Optional[AgeRunResult] = None
    try:
        age_run = yield from age_inference_steps(
            frames=frames,
            predictor=predictor,
            metadata=metadata,
            config=config,
            run_id=run_id,
            token=token,
            runtime=runtime,
        )
    except (AgeInferenceCancelled, SegInferenceCancelled) as exc:
        cancellation = exc
    except Exception as exc:
        if not token():
            raise
        cancellation = exc
    display: Optional[AgeMembraneDisplay] = None
    display_error: Optional[str] = None
    if cancellation is None:
        try:
            limits = membrane_contrast_limits(contrast_frames)
            yield ProgressRecord(0, 1, "membrane mask: contrast computed; loading seg-default")
            _raise_if_display_cancelled(token)
            device = str(seg_device)
            if seg_load is None or str(getattr(seg_load.predictor, "device", "")) != device:
                seg_load = seg_loader(SEG_DEFAULT_ALIAS, device=device)
            yield ProgressRecord(1, 1, "membrane mask: seg-default loaded")
            _raise_if_display_cancelled(token)
            result = age_run.result
            source = np.asarray(frames)[AGE_TEMPORAL_HISTORY - 1:]
            if source.shape != np.shape(result.age_frames):
                raise RuntimeError(
                    f"AGE planes {np.shape(result.age_frames)} do not align with their source frames {source.shape}"
                )
            masks = yield from membrane_mask_steps(frames=source, seg_load=seg_load, token=token)
            composite = compose_age_membrane_planes(
                source,
                limits,
                result.age_frames,
                result.validity_mask,
                result.confidence_map,
                masks,
            )
            record = {
                "schema": AGE_DISPLAY_SCHEMA,
                "composite_function": "branch.age.visualization.compose_age_membrane_rgb",
                "composite_profile": AGE_MEMBRANE_COMPOSITE_PROFILE,
                "colormap_id": AGE_COLORMAP_ID,
                "colormap_table_sha256": VIRIDIS_RGB_U8_SHA256,
                "max_alpha": AGE_COMPOSITE_MAX_ALPHA,
                "contrast": {
                    "low": float(limits[0]),
                    "high": float(limits[1]),
                    "percentiles": list(MEMBRANE_CONTRAST_PERCENTILES),
                    "rule": "every frame of the loaded movie",
                    "frame_count": int(np.shape(contrast_frames)[0]),
                },
                "membrane_mask": {
                    "alias": SEG_DEFAULT_ALIAS,
                    "artifact_id": seg_load.metadata.get("artifact_id"),
                    "artifact_sha256": seg_load.metadata.get("artifact_sha256"),
                    "manifest_sha256": seg_load.metadata.get("manifest_sha256"),
                    "release_record_sha256": seg_load.metadata.get("release_record_sha256"),
                    "threshold": float(seg_load.metadata["threshold"]),
                    "comparison": "probability > threshold",
                    "skeletonize": False,
                    "device": str(getattr(seg_load.predictor, "device", device)),
                },
                "planes": int(masks.shape[0]),
                "source_frame_indices": [int(value) for value in np.asarray(result.source_frame_indices)],
            }
            display = AgeMembraneDisplay(masks, composite, (float(limits[0]), float(limits[1])), record)
            yield ProgressRecord(int(masks.shape[0]), int(masks.shape[0]), "membrane mask: AGE on membrane drawn")
            _raise_if_display_cancelled(token)
        except (AgeInferenceCancelled, SegInferenceCancelled) as exc:
            cancellation = exc
        except Exception as exc:  # the AGE result is kept (owner's answer OQ3 (a))
            if token():
                cancellation = exc
            else:
                display = None
                display_error = f"{type(exc).__name__}: {exc}"
    if cancellation is not None:
        yield ProgressRecord(0, 1, "cancelled")
        for _ in range(AGE_DISPLAY_CANCEL_GRACE_RECORDS):
            time.sleep(AGE_DISPLAY_CANCEL_GRACE_SECONDS)
            yield ProgressRecord(0, 1, "cancelled")
        raise cancellation
    return AgeRunResult(
        age_run.result,
        age_run.frames,
        run_id,
        display=display,
        display_error=display_error,
        seg_load=seg_load,
    )


def write_age_display(
    display: AgeMembraneDisplay,
    run_directory: PathLike,
    *,
    include_composite: bool = False,
) -> Path:
    """Publish ``<run>/membrane_display/`` beside a saved AGE run (owner's answer OQ5).

    ``membrane_mask.tif`` (uint8 0/1, one plane per AGE plane, TYX) and
    ``display_manifest.json`` (the display record, the SHA-256 of the run's
    ``run_manifest.json`` and of every file written here); ``composite.tif`` only
    when asked. The AGE files themselves are not touched, and
    ``branch.age.io.load_age_result`` verifies only its manifest-listed outputs.
    """
    import tifffile

    run_path = Path(run_directory).expanduser().resolve()
    manifest_path = run_path / "run_manifest.json"
    staged = StagedOutput(run_path / AGE_DISPLAY_DIRECTORY)
    with staged as directory:
        outputs: Dict[str, str] = {}
        mask_path = directory / "membrane_mask.tif"
        tifffile.imwrite(
            str(mask_path),
            np.asarray(display.masks, dtype=np.uint8),
            photometric="minisblack",
            compression="zlib",
            metadata={"axes": "TYX"},
        )
        outputs[mask_path.name] = sha256_file(mask_path)
        if include_composite:
            composite_path = directory / "composite.tif"
            tifffile.imwrite(
                str(composite_path),
                np.asarray(display.composite, dtype=np.uint8),
                photometric="rgb",
                compression="zlib",
            )
            outputs[composite_path.name] = sha256_file(composite_path)
        payload = dict(display.record)
        payload["age_run_manifest_sha256"] = sha256_file(manifest_path)
        payload["outputs"] = outputs
        with open(directory / "display_manifest.json", "w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
        return staged.publish()


def save_age_run(
    *,
    result: Any,
    output_directory: PathLike,
    overwrite: bool = False,
    display: Optional[AgeMembraneDisplay] = None,
    include_composite: bool = False,
) -> Path:
    """Publish an AGE result through its own writer.

    Deliberately *not* wrapped in :class:`StagedOutput`, unlike the SEG and BUD
    save paths. ``branch.age.io.write_age_result`` already stages into a sibling
    directory, hashes every artifact, re-reads the staged tree to validate it,
    and publishes with ``os.replace`` plus a rollback path. Nesting a second
    staging layer would add a rename without adding a guarantee.

    With ``display`` (the dock's membrane display), :func:`write_age_display`
    then publishes ``membrane_display/`` inside the published run; the AGE files
    are written exactly as without it.
    """
    from branch.age.io import write_age_result

    written = write_age_result(output_directory, result, overwrite=overwrite)
    if display is not None:
        write_age_display(display, written, include_composite=include_composite)
    return written


# --------------------------------------------------------------------------
# TOT run: SEG, TRACK, BUD and AGE on one movie, drawn as Movie S9 (repo S10)
# --------------------------------------------------------------------------

#: Schema of a saved TOT run's ``run_manifest.json``.
TOT_RUN_SCHEMA = "branch_napari.tot.run/v1"

#: File name of the saved overall-dynamics picture inside a TOT run directory.
TOT_PICTURE_FILENAME = "overall_dynamics.tif"

#: TRACK's trajectories in TRACK's own table format (``branch.track``'s
#: ``write_track_table``: one ``track`` array, ``(N, 4)`` float64
#: ``[track_id, frame, row, column]``), with absolute source frames.
TOT_TIP_TRAJECTORIES_FILENAME = "tip_trajectories.npz"
TOT_BASIS_TRAJECTORIES_FILENAME = "basis_trajectories.npz"

#: BUD's new-branch events in BUD's own format (``branch.bud.events/v1``).
TOT_EVENTS_FILENAME = "events.json"

#: Stages a TOT progress record can name, in run order.
TOT_PROGRESS_STAGES = ("SEG", "TRACK", "BUD", "AGE", "RENDER")

#: The fetch commands that provision each TOT model, by the stage needing it.
TOT_FETCH_COMMANDS: Dict[str, Tuple[str, ...]] = {
    "SEG": (SEG_FETCH_COMMAND, SEG_SOMA_FETCH_COMMAND),
    "BUD": (BUD_FETCH_COMMAND,),
    "AGE": (AGE_FETCH_COMMAND,),
}

#: The same cancellation grace as the AGE display (see AGE_DISPLAY_CANCEL_GRACE_*).
TOT_CANCEL_GRACE_RECORDS = AGE_DISPLAY_CANCEL_GRACE_RECORDS
TOT_CANCEL_GRACE_SECONDS = AGE_DISPLAY_CANCEL_GRACE_SECONDS


@dataclass
class TotModelLoad:
    """The canonical models a TOT run uses, each ``None`` when it could not load.

    ``errors`` maps a model group (``SEG``, ``BUD``, ``AGE``) to why it is
    missing; a stage whose model is missing is refused before the run, and the
    other stages stay usable.
    """

    seg: Optional[SegModelBundleLoad] = None
    bud: Optional[BudCheckpointLoad] = None
    age: Optional[AgeCheckpointLoad] = None
    errors: Dict[str, str] = field(default_factory=dict)
    device: str = "cpu"

    def missing_for(self, stages: Sequence[str]) -> Dict[str, str]:
        """``{model group: reason}`` for every model the chosen stages need but lack.

        TRACK and AGE need SEG (TRACK its skeleton, AGE its membrane mask), BUD
        needs BUD and AGE needs AGE.
        """
        chosen = tot_stage_set(stages)
        missing: Dict[str, str] = {}
        needs = {
            "SEG": bool(set(chosen) & {"SEG", "TRACK", "AGE"}),
            "BUD": "BUD" in chosen,
            "AGE": "AGE" in chosen,
        }
        loaded = {"SEG": self.seg, "BUD": self.bud, "AGE": self.age}
        for group, needed in needs.items():
            if needed and loaded[group] is None:
                missing[group] = self.errors.get(group, f"The canonical {group} model is not loaded.")
        return missing


def load_tot_models_for_plugin(
    *,
    device: str = "cpu",
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
) -> TotModelLoad:
    """Load the four canonical models of a TOT run, each independently.

    The same loaders as the three single-module docks, so the same verified
    cache and the same refusals: no fetch, no pickle fallback. SEG loads on the
    CPU and moves to the run device when SEG runs (as in the SEG dock); BUD and
    AGE load on ``device``. One missing model never hides the others: its
    group's ``errors`` entry names what failed and the fetch command.
    """
    load = TotModelLoad(device=str(device))
    try:
        bundle = load_seg_model_bundle_for_plugin(
            device="cpu", registry_path=registry_path, model_root=model_root
        )
        for part in (bundle.membrane, bundle.soma):
            if not part.contract.accepted:
                raise ValueError(part.contract.reason)
        load.seg = bundle
    except Exception as exc:
        load.errors["SEG"] = f"{type(exc).__name__}: {exc}"
    try:
        load.bud = load_bud_artifact_for_plugin(
            BUD_DEFAULT_ALIAS, device=device, registry_path=registry_path, model_root=model_root
        )
    except Exception as exc:
        load.errors["BUD"] = f"{type(exc).__name__}: {exc}"
    try:
        load.age = load_age_artifact_for_plugin(
            AGE_DEFAULT_ALIAS, device=device, registry_path=registry_path, model_root=model_root
        )
    except Exception as exc:
        load.errors["AGE"] = f"{type(exc).__name__}: {exc}"
    return load


@dataclass(frozen=True)
class TotProgress:
    """One update of a TOT run, tagged with the stage that produced it."""

    stage: str
    record: ProgressRecord


class TotStageError(Exception):
    """A TOT stage failed (not cancelled).

    Deliberately not a ``RuntimeError``: napari's generator worker (superqt)
    returns a ``RuntimeError`` raised by its generator instead of emitting
    ``errored`` and ``finished``, which would leave the dock running for good.
    """

    def __init__(self, stage: str, cause: BaseException) -> None:
        self.stage = str(stage).upper()
        self.cause = cause
        super().__init__(f"{self.stage} failed: {type(cause).__name__}: {cause}")


class TotInferenceCancelled(Exception):
    """A TOT run was cancelled; nothing was kept. Not a ``RuntimeError`` (see above)."""

    def __init__(self, stage: str) -> None:
        self.stage = str(stage).upper()
        super().__init__(f"TOT cancelled during {self.stage}")


@dataclass
class TotRunResult:
    """Everything one TOT run produced, aligned to one frame base.

    ``frames`` is the processed range and ``frame_indices`` its absolute frame
    numbers (``frame_offset`` onward), shared by SEG, TRACK, BUD and AGE.
    ``composite`` is the overall-dynamics picture: one uint8 RGB plane per AGE
    plane when AGE ran (frame 63 of the range onward), else one per frame.
    """

    stages: Tuple[str, ...]
    frames: np.ndarray
    frame_indices: Tuple[int, ...]
    composite: np.ndarray
    transform: Any
    render_record: Dict[str, Any]
    run_id: int
    input_sha256: str
    calibration: Dict[str, Any]
    seg: Optional[SegRunResult] = None
    track: Optional[Any] = None
    semantic: Optional[np.ndarray] = None
    bud: Optional[BudRunResult] = None
    age: Optional[AgeRunResult] = None

    @property
    def frame_offset(self) -> int:
        return int(self.frame_indices[0]) if self.frame_indices else 0


def _relay_tot_progress(generator: Iterator[Any], stage: Optional[str] = None) -> Iterator[TotProgress]:
    """Re-tag a stage generator's progress as :class:`TotProgress` and return its value.

    ``SegTrackProgress`` keeps its own stage (SEG or TRACK); a plain
    ``ProgressRecord`` takes ``stage``. Closing this relay closes the stage
    generator too, so AGE still joins its inference thread when a TOT run is
    abandoned (owner decision D58).
    """
    try:
        while True:
            try:
                item = next(generator)
            except StopIteration as completed:
                return completed.value
            if isinstance(item, SegTrackProgress):
                yield TotProgress(item.stage, item.record)
            else:
                yield TotProgress(str(stage), item)
    finally:
        close = getattr(generator, "close", None)
        if close is not None:
            close()


def _raise_if_tot_cancelled(token: CancellationToken, stage: str) -> None:
    if token():
        raise TotInferenceCancelled(stage)


def _is_cancellation(exc: BaseException, token: CancellationToken) -> bool:
    """A cancellation is the token, or any library ``*Cancelled`` exception."""
    return bool(token()) or type(exc).__name__.endswith("Cancelled")


def _release_cuda_cache(device: str) -> None:
    """Hand cached CUDA blocks back between stages; harmless on the CPU."""
    if str(device) != "cuda":
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def tot_inference_steps(
    *,
    frames: np.ndarray,
    contrast_frames: np.ndarray,
    models: TotModelLoad,
    stages: Sequence[str],
    sequence_id: str,
    source_path: PathLike,
    frame_offset: int = 0,
    frames_available: Optional[int] = None,
    soma_history: Optional[np.ndarray] = None,
    storage_axes: str = "TYX",
    axis_assertion: Optional[AxisAssertion] = None,
    frame_interval_s: Optional[float] = None,
    pixel_size_um: Optional[Tuple[float, float]] = None,
    input_sha256: Optional[str] = None,
    device: str = "cpu",
    run_id: int = 0,
    token: Optional[CancellationToken] = None,
) -> Iterator[TotProgress]:
    """Run the chosen stages on one frame range, then draw the overall-dynamics picture.

    ``frames`` is the processed range of the loaded movie, starting at source
    frame ``frame_offset``; ``contrast_frames`` is the whole loaded movie (the
    grey contrast is taken over every frame, the S10 rule). The stages run in
    order, each through the same generator as its own dock, on the same frames
    and one frame base (``frame_offset`` onward):

    * SEG (with TRACK: :func:`seg_track_inference_steps`; alone:
      :func:`seg_artifact_inference_steps`), once, at the release-record
      threshold. Its membrane mask (probability above the threshold, not
      skeletonized: the S10 mask) supports the AGE colour, its skeleton feeds
      TRACK, and both become hidden layers.
    * BUD with the canonical artifact's release configuration.
    * AGE on its promoted runtime (``runtime=None``), forward age only.
    * RENDER: :func:`branch.presentation.overall_dynamics.render_overall_dynamics_frames`,
      one progress record per plane.

    Errors never escape as ``RuntimeError`` (napari's worker would swallow them):
    a failure raises :class:`TotStageError`; a cancellation (the token, or any
    ``*Cancelled``) yields one ``cancelled`` record, at which the worker, whose
    abort flag Cancel has set, emits ``aborted``. Only when resumed again does
    this generator raise :class:`TotInferenceCancelled`, after at most
    ``TOT_CANCEL_GRACE_RECORDS`` further records.
    """
    from branch.presentation.overall_dynamics import (
        AGE_OVERLAY_MAX_ALPHA,
        BUD_DISPLAY_SCHEDULE,
        MEMBRANE_CONTRAST_PERCENTILES,
        contrast_transform,
        overall_dynamics_positions,
        overall_dynamics_render_record,
        render_overall_dynamics_frames,
    )

    if token is None:
        token = CancellationToken()
    current = "SEG"
    cancellation: Optional[TotInferenceCancelled] = None
    result: Optional[TotRunResult] = None
    try:
        chosen = tot_stage_set(stages)
        if not chosen:
            raise ValueError("Choose at least one stage to run.")
        current = chosen[0]
        movie = np.asarray(frames)
        if movie.ndim != 3 or movie.size == 0:
            raise ValueError(f"TOT needs a non-empty TYX movie, got {movie.shape}")
        count = int(movie.shape[0])
        floor = tot_frame_floor(chosen)
        if count < floor:
            raise ValueError(
                f"The chosen stages need at least {floor} frames; {count} were given."
            )
        whole = np.asarray(contrast_frames)
        if whole.ndim != 3 or whole.shape[1:] != movie.shape[1:]:
            raise ValueError("The contrast movie must be the loaded TYX movie of the same frame size")
        missing = models.missing_for(chosen)
        if missing:
            group, reason = next(iter(missing.items()))
            current = group
            raise ValueError(f"The {group} model is not available: {reason}")
        offset = int(frame_offset)
        if offset < 0:
            raise ValueError("frame_offset must be nonnegative")
        frame_indices = tuple(range(offset, offset + count))
        available = int(count if frames_available is None else frames_available)
        assertion = axis_assertion or AxisAssertion(True, storage_axes, count)
        calibration = {
            "frame_interval_s": None if frame_interval_s is None else float(frame_interval_s),
            "pixel_size_um": None if pixel_size_um is None else [float(v) for v in pixel_size_um],
        }
        yield TotProgress(current, ProgressRecord(0, 1, "hashing the movie and setting the contrast"))
        _raise_if_tot_cancelled(token, current)
        # Hashed here, on the worker thread: a movie is hundreds of megabytes.
        digest = input_sha256 if input_sha256 is not None else sha256_file(source_path)
        transform = contrast_transform(whole, MEMBRANE_CONTRAST_PERCENTILES)
        _raise_if_tot_cancelled(token, current)

        seg_result: Optional[SegRunResult] = None
        track_result: Any = None
        semantic: Optional[np.ndarray] = None
        if "SEG" in chosen:
            current = "SEG"
            membrane = models.seg.membrane
            threshold = float(membrane.metadata["threshold"])
            if "TRACK" in chosen:
                seg_track = yield from _relay_tot_progress(seg_track_inference_steps(
                    array=movie,
                    predictor=membrane.predictor,
                    soma_predictor=models.seg.soma.predictor,
                    sequence_id=str(sequence_id),
                    source_uri=str(source_path),
                    soma_history=soma_history,
                    run_id=run_id,
                    device=device,
                    threshold=threshold,
                    frame_offset=offset,
                    frames_available=available,
                    token=token,
                ))
                seg_result = seg_track.seg_result
                track_result = seg_track.track_result
                semantic = seg_track.semantic_skeleton
                track_range = list(track_result.run.get("frame_range", []))
                if track_range != [offset, offset + count - 1]:
                    raise RuntimeError(
                        f"TRACK covered frames {track_range}, not {offset}-{offset + count - 1}"
                    )
            else:
                seg_result = yield from _relay_tot_progress(seg_artifact_inference_steps(
                    array=movie,
                    predictor=membrane.predictor,
                    soma_predictor=models.seg.soma.predictor,
                    soma_history=soma_history,
                    run_id=run_id,
                    device=device,
                    threshold=threshold,
                    skeletonize=True,
                    frame_offset=offset,
                    token=token,
                ), "SEG")
            if seg_result.binary is None or np.shape(seg_result.binary) != movie.shape:
                raise RuntimeError("SEG produced no membrane mask aligned with the frames")
            _release_cuda_cache(device)
            _raise_if_tot_cancelled(token, current)

        bud_run: Optional[BudRunResult] = None
        if "BUD" in chosen:
            current = "BUD"
            bud_metadata = bud_sequence_metadata(
                sequence_id=str(sequence_id),
                first_frame=offset,
                count=count,
                source_path=source_path,
                input_sha256=str(digest),
                frame_interval_s=calibration["frame_interval_s"],
                pixel_size_um=None if pixel_size_um is None else tuple(calibration["pixel_size_um"]),
                axis_assertion=assertion,
            )
            bud_run = yield from _relay_tot_progress(bud_inference_steps(
                frames=movie,
                predictor=models.bud.predictor,
                metadata=bud_metadata,
                config=models.bud.config,
                runtime_kind=models.bud.runtime_kind,
                artifact_metadata=models.bud.payload,
                run_id=run_id,
                token=token,
            ), "BUD")
            if tuple(int(v) for v in bud_run.result.metadata.frame_indices) != frame_indices:
                raise RuntimeError("BUD frame indices differ from the processed frames'")
            _release_cuda_cache(device)
            _raise_if_tot_cancelled(token, current)

        age_run: Optional[AgeRunResult] = None
        if "AGE" in chosen:
            current = "AGE"
            age_metadata = age_sequence_metadata(
                sequence_id=str(sequence_id),
                first_frame=offset,
                count=count,
                storage_axes=storage_axes,
                source_path=source_path,
                input_sha256=str(digest),
                frame_interval_s=calibration["frame_interval_s"],
                pixel_size_um=None if pixel_size_um is None else tuple(calibration["pixel_size_um"]),
                axis_assertion=assertion,
            )
            age_run = yield from _relay_tot_progress(age_inference_steps(
                frames=movie,
                predictor=models.age.predictor,
                metadata=age_metadata,
                config=models.age.config,
                run_id=run_id,
                token=token,
                runtime=None,
            ), "AGE")
            if tuple(int(v) for v in age_run.result.metadata.frame_indices) != frame_indices:
                raise RuntimeError("AGE frame indices differ from the processed frames'")
            _release_cuda_cache(device)
            _raise_if_tot_cancelled(token, current)

        current = "RENDER"
        age_result = None if age_run is None else age_run.result
        positions = overall_dynamics_positions(frame_indices, age_result)
        planes = len(positions)
        composite = np.zeros((planes,) + tuple(movie.shape[1:]) + (3,), dtype=np.uint8)
        yield TotProgress("RENDER", ProgressRecord(0, planes, f"0 of {planes} planes drawn"))
        _raise_if_tot_cancelled(token, current)
        drawn = render_overall_dynamics_frames(
            movie,
            frame_indices,
            transform,
            membrane_mask=None if seg_result is None else seg_result.binary,
            track_result=track_result,
            bud_result=None if bud_run is None else bud_run.result,
            age_result=age_result,
            age_max_alpha=AGE_OVERLAY_MAX_ALPHA,
            bud_schedule=BUD_DISPLAY_SCHEDULE,
        )
        for index, rgb in enumerate(drawn):
            composite[index] = rgb
            yield TotProgress(
                "RENDER", ProgressRecord(index + 1, planes, f"plane {index + 1} of {planes} drawn")
            )
            _raise_if_tot_cancelled(token, current)
        record = overall_dynamics_render_record(
            transform,
            with_track=track_result is not None,
            with_bud=bud_run is not None,
            with_age=age_run is not None,
            contrast_frame_count=int(whole.shape[0]),
        )
        if seg_result is not None:
            record["membrane_mask"] = {
                "alias": SEG_DEFAULT_ALIAS,
                "threshold": float(models.seg.membrane.metadata["threshold"]),
                "comparison": "probability > threshold",
                "skeletonize": False,
                "source": "the SEG stage of this run (SEG runs once)",
            }
        result = TotRunResult(
            stages=chosen,
            frames=movie,
            frame_indices=frame_indices,
            composite=composite,
            transform=transform,
            render_record=record,
            run_id=int(run_id),
            input_sha256=str(digest),
            calibration=calibration,
            seg=seg_result,
            track=track_result,
            semantic=semantic,
            bud=bud_run,
            age=age_run,
        )
        _raise_if_tot_cancelled(token, current)
    except Exception as exc:
        stage = exc.stage if isinstance(exc, (SegTrackStageError, TotInferenceCancelled)) else current
        cause = exc.cause if isinstance(exc, SegTrackStageError) else exc
        if _is_cancellation(cause, token):
            cancellation = exc if isinstance(exc, TotInferenceCancelled) else TotInferenceCancelled(stage)
        else:
            raise TotStageError(stage, cause) from cause
    if cancellation is not None:
        yield TotProgress(cancellation.stage, ProgressRecord(0, 1, "cancelled"))
        for _ in range(TOT_CANCEL_GRACE_RECORDS):
            time.sleep(TOT_CANCEL_GRACE_SECONDS)
            yield TotProgress(cancellation.stage, ProgressRecord(0, 1, "cancelled"))
        raise cancellation
    return result


def _jsonable(value: Any) -> Any:
    """A JSON-ready copy: numpy values to Python, paths to text, NaN to None."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else value
        return [_jsonable(item) for item in items]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return str(value)


def _tot_model_records(models: TotModelLoad, stages: Sequence[str]) -> Dict[str, Any]:
    """The verified identity of every model the run used."""
    chosen = tot_stage_set(stages)
    records: Dict[str, Any] = {}
    if "SEG" in chosen and models.seg is not None:
        records[SEG_DEFAULT_ALIAS] = {
            "path": str(models.seg.membrane.path), **dict(models.seg.membrane.metadata)
        }
        records[SEG_SOMA_DEFAULT_ALIAS] = {
            "path": str(models.seg.soma.path), **dict(models.seg.soma.metadata)
        }
    if "BUD" in chosen and models.bud is not None:
        bud_record: Dict[str, Any] = {
            "path": str(models.bud.path),
            "runtime_kind": models.bud.runtime_kind,
            **dict(models.bud.payload),
        }
        to_dict = getattr(models.bud.config, "to_dict", None)
        if to_dict is not None:
            bud_record["postprocessing"] = to_dict().get("postprocessing")
        records[BUD_DEFAULT_ALIAS] = bud_record
    if "AGE" in chosen and models.age is not None:
        records[AGE_DEFAULT_ALIAS] = {"path": str(models.age.path), **dict(models.age.payload)}
    return records


def tot_run_manifest(
    result: TotRunResult,
    *,
    models: TotModelLoad,
    frame_range: Mapping[str, Any],
    input_path: PathLike,
    movie_name: str,
    frames_available: int,
    device: str,
    picture: Mapping[str, Any],
    outputs: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """The ``run_manifest.json`` of a saved TOT run (JSON-ready).

    ``outputs`` names every saved file relative to the run directory, with its
    SHA-256 and size.
    """
    manifest: Dict[str, Any] = {
        "schema_version": TOT_RUN_SCHEMA,
        "produced_by": "branch_napari",
        "workflow": "BRANCH.TOT overall dynamics (supplementary Movie S9, repository id S10)",
        "stages": list(result.stages),
        "input": {
            "path": str(input_path),
            "sha256": result.input_sha256,
            "movie_name": str(movie_name),
            "frame_count": int(frames_available),
            "frame_shape": [int(value) for value in np.shape(result.frames)[1:]],
        },
        "frame_range": {
            **dict(frame_range),
            "frame_base": (
                "zero-based index into the loaded stack, shared by SEG, TRACK, BUD and AGE"
            ),
            "first_frame": int(result.frame_indices[0]),
            "last_frame": int(result.frame_indices[-1]),
        },
        "calibration": dict(result.calibration),
        "device": str(device),
        "models": _tot_model_records(models, result.stages),
        "render": dict(result.render_record),
        "picture": dict(picture),
        "outputs": dict(outputs or {}),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    try:
        import torch

        manifest["runtime"]["torch"] = torch.__version__
    except Exception:
        pass
    if result.seg is not None:
        manifest["seg"] = {
            "threshold": None if models.seg is None else float(models.seg.membrane.metadata["threshold"]),
            "outputs_kept_in_viewer": ["membrane mask", "skeleton", "soma mask"],
            "soma": result.seg.soma_mask is not None,
        }
    if result.track is not None:
        manifest["track"] = {
            "run": dict(getattr(result.track, "run", {}) or {}),
            "tip_observations": int(np.asarray(result.track.track_table("tip")).shape[0]),
            "basis_observations": int(np.asarray(result.track.track_table("basis")).shape[0]),
            "saved_tables": {
                "tip": TOT_TIP_TRAJECTORIES_FILENAME,
                "basis": TOT_BASIS_TRAJECTORIES_FILENAME,
                "format": (
                    "branch.track track table: npz array 'track', (N, 4) float64 "
                    "[track_id, frame, row, column]"
                ),
                "frame_column": (
                    "absolute source frame (zero-based index into the loaded movie), as in the "
                    "napari tracks layers. TRACK's own tables count 0 to n-1 over the range, "
                    "local frame 0 being frame_range.first_frame; subtract first_frame to "
                    "recover them"
                ),
            },
            "note": (
                "TRACK numbers tips from the first processed frame and rescales its costs over "
                "every frame pair it was given (cost_rescale above), so the ids and links of an "
                "interval may differ from those of the entire movie."
            ),
        }
    if result.bud is not None:
        manifest["bud"] = {
            "run_manifest": dict(result.bud.result.run_manifest),
            "warnings": list(result.bud.result.warnings),
            "event_count": len(result.bud.result.events),
            "saved_events": TOT_EVENTS_FILENAME,
        }
    if result.age is not None:
        indices = np.asarray(result.age.result.source_frame_indices)
        manifest["age"] = {
            "run_manifest": dict(result.age.result.run_manifest),
            "warnings": list(result.age.result.warnings),
            "planes": int(indices.size),
            "first_source_frame": int(indices[0]) if indices.size else None,
            "last_source_frame": int(indices[-1]) if indices.size else None,
        }
    return _jsonable(manifest)


def save_tot_run(
    *,
    result: TotRunResult,
    output_directory: PathLike,
    models: TotModelLoad,
    frame_range: Mapping[str, Any],
    input_path: PathLike,
    movie_name: str,
    frames_available: int,
    device: str,
    overwrite: bool = False,
) -> Path:
    """Publish a TOT run's results: the picture, the tables and the manifest.

    ``overall_dynamics.tif`` is written by ``branch.shared.tiff.write_tiff_stack``,
    the supplementary-movie writer: uint8 RGB ``TYXS``, lossless deflate, ImageJ
    (BigTIFF from 4 GiB), with ``finterval`` when the frame interval is known.
    When TRACK ran, ``tip_trajectories.npz`` and ``basis_trajectories.npz`` hold
    its tables in TRACK's own format, with absolute source frames as in the
    napari tracks layers; when BUD ran, ``events.json`` holds the new-branch
    events in BUD's own format (``branch.bud.events/v1``: onset frame, centroid,
    bounding box, area). Everything is staged and published together
    (:class:`StagedOutput`). The dense stage results (probabilities, masks, the
    age map) are not saved here; their own docks save them.
    """
    from branch.shared.tiff import write_tiff_stack
    from branch.track import write_track_table

    composite = np.asarray(result.composite, dtype=np.uint8)
    staged = StagedOutput(output_directory, overwrite=overwrite)
    with staged as directory:
        written = dict(write_tiff_stack(
            directory / TOT_PICTURE_FILENAME,
            iter(composite),
            shape=composite.shape,
            axes="TYXS",
            photometric="rgb",
            compression="deflate",
            frame_interval_s=result.calibration.get("frame_interval_s"),
        ))
        # The staging directory is renamed on publication, so the records name
        # every file relative to the run directory.
        written["path"] = TOT_PICTURE_FILENAME
        saved = [TOT_PICTURE_FILENAME]
        if result.track is not None:
            frame_indices = getattr(getattr(result.track, "metadata", None), "frame_indices", None)
            for kind, filename in (
                ("tip", TOT_TIP_TRAJECTORIES_FILENAME),
                ("basis", TOT_BASIS_TRAJECTORIES_FILENAME),
            ):
                table = absolute_track_table(
                    result.track.track_table(kind), frame_indices, result.frame_offset
                )
                write_track_table(directory / filename, table)
                saved.append(filename)
        if result.bud is not None:
            with open(directory / TOT_EVENTS_FILENAME, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(result.bud.result.events_payload(), stream, sort_keys=True, indent=2,
                          allow_nan=False)
                stream.write("\n")
            saved.append(TOT_EVENTS_FILENAME)
        # write_tiff_stack already hashed the picture; a second read of a
        # multi-gigabyte picture would double the save time.
        digests = {TOT_PICTURE_FILENAME: str(written["sha256"])}
        outputs = {
            name: {
                "path": name,
                "sha256": digests.get(name) or sha256_file(directory / name),
                "bytes": int((directory / name).stat().st_size),
            }
            for name in saved
        }
        manifest = tot_run_manifest(
            result,
            models=models,
            frame_range=frame_range,
            input_path=input_path,
            movie_name=movie_name,
            frames_available=frames_available,
            device=device,
            picture=written,
            outputs=outputs,
        )
        with open(directory / "run_manifest.json", "w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n")
        return staged.publish()


# --------------------------------------------------------------------------
# napari binding
# --------------------------------------------------------------------------


class WorkerFailure(Exception):
    """Carries a ``RuntimeError`` out of a generator worker, so that the dock hears of it.

    napari's thread workers come from superqt, whose generator worker takes *any*
    ``RuntimeError`` raised by the generator for the sign of a deleted Qt object:
    it prints a warning and emits neither ``errored`` nor ``finished``. The dock
    then stays "running" for ever, with no message. Every failure of PyTorch on a
    card is a ``RuntimeError`` (out of memory, no kernel for the card), and so is
    :class:`SegTrackStageError`; measured under Linux on 2026-12-14, an
    out-of-memory error left the SEG dock at 0% for twenty minutes. Wrapped in
    this class, which is not a ``RuntimeError``, the failure is delivered like any
    other; :func:`worker_error` gives the handler the original exception back.
    """

    def __init__(self, cause: BaseException) -> None:
        self.cause = cause
        super().__init__(f"{type(cause).__name__}: {cause}")


def carrying_runtime_errors(function: Callable[..., Any]) -> Callable[..., Any]:
    """Make a generator function raise :class:`WorkerFailure` in place of a ``RuntimeError``.

    Progress records, values sent in and the returned result pass through
    unchanged. A function that is not a generator is returned as it is: superqt
    delivers its errors properly.
    """
    if not inspect.isgeneratorfunction(function):
        return function

    @functools.wraps(function)
    def carrying(*args: Any, **kwargs: Any) -> Any:
        try:
            return (yield from function(*args, **kwargs))
        except RuntimeError as exc:
            raise WorkerFailure(exc) from exc

    return carrying


def worker_error(exc: BaseException) -> BaseException:
    """The exception a worker really raised: first line of every ``errored`` handler of a generator worker."""
    return exc.cause if isinstance(exc, WorkerFailure) else exc


def as_thread_worker(function: Callable[..., Any], **kwargs: Any) -> Callable[..., Any]:
    """Wrap a function or a generator function with napari's ``thread_worker``, lazily.

    Imported at call time so this module stays usable -- and testable -- in an
    environment without napari installed. A generator's ``RuntimeError`` is
    carried out as a :class:`WorkerFailure`; see there why.
    """
    from napari.qt.threading import thread_worker

    return thread_worker(carrying_runtime_errors(function), **kwargs)


def napari_available() -> bool:
    try:
        import napari  # noqa: F401
    except Exception:
        return False
    return True
