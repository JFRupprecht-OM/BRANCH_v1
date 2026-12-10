"""Canonical BRANCH inference orchestration, reachable only after catalog gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np


@dataclass
class SegTrackBundle:
    membrane_mask: np.ndarray
    semantic_skeleton: np.ndarray
    track_result: Any
    parent_labels: Optional[np.ndarray]
    model_records: Mapping[str, Any]
    #: Tracked branch paths, ``branch_index + 1`` per pixel (``draw_tracks``, ungated).
    branch_labels: Optional[np.ndarray] = None


@dataclass
class InferenceBundle:
    seg_track: Optional[SegTrackBundle] = None
    bud: Optional[Any] = None
    age: Optional[Any] = None


@dataclass
class MembraneMaskBundle:
    masks: np.ndarray
    positions: np.ndarray
    threshold: float
    model_record: Mapping[str, Any]


def _model_record(alias: str) -> Mapping[str, Any]:
    from branch.models import load_promotion_record

    promotion = load_promotion_record(alias)
    return {
        "registry_alias": alias,
        "artifact_id": promotion.entry.artifact_id,
        "artifact_sha256": promotion.entry.sha256,
        "manifest_sha256": promotion.entry.manifest_sha256,
        "release_record_sha256": promotion.sha256,
        "promotion_decision": promotion.record["canonical"]["decision"],
        "remote_publication": promotion.record["publication"]["remote_publication"],
    }


def _track_metadata(source_id: str, source: Mapping[str, Any]):
    from branch.track import SequenceMetadata

    frame_count = int(source["shape_tyx"][0])
    pixel = source["pixel_size_um"]
    return SequenceMetadata(
        sequence_id=source_id,
        frame_indices=list(range(frame_count)),
        source_uri=source["processing_source"],
        input_sha256=source["processing_sha256"],
        frame_interval_s=source["frame_interval_s"],
        pixel_size_um=None if pixel is None else (pixel, pixel),
        specimen_id=source["specimen_id"],
        acquisition_id=source["acquisition_id"],
    )


def run_seg_track(
    frames: np.ndarray,
    source_id: str,
    source: Mapping[str, Any],
    *,
    device: str = "cpu",
    require_parent_labels: bool = False,
    with_branch_labels: bool = False,
) -> SegTrackBundle:
    """Run promoted SEG skeleton/soma followed by canonical Branch.Track.

    ``with_branch_labels`` also paints every tracked branch path of
    ``track_sequence``'s result, ``branch_index + 1`` per pixel, with TRACK's own
    ``draw_tracks`` over the same frame graphs (no calibration needed; the S3
    branch-colour rendering of 2026-10-31).
    """
    # Import SEG before torch-dependent work to preserve the characterized
    # Windows image-library-before-PyTorch order in branch.seg.__init__.
    from branch.seg import (
        load_seg_artifact,
        postprocess_historical_soma_mask,
        postprocess_probability,
        predict_historical_seg_probabilities,
        predict_historical_soma_probabilities,
    )
    from branch.models import load_promotion_record
    from branch.track import TrackConfig, semantic_skeleton, track_movie, track_sequence

    movie = np.asarray(frames)
    if movie.ndim != 3:
        raise ValueError(f"SEG/Track membrane input must be TYX, got {movie.shape}")
    skeleton_promotion = load_promotion_record("seg-default")
    soma_promotion = load_promotion_record("seg-soma-default")
    skeleton_predictor = load_seg_artifact("seg-default", device=device)
    soma_predictor = load_seg_artifact("seg-soma-default", device=device)
    if skeleton_predictor.artifact_sha256 != skeleton_promotion.entry.sha256:
        raise ValueError("Loaded SEG skeleton artifact disagrees with its promotion record")
    if soma_predictor.artifact_sha256 != soma_promotion.entry.sha256:
        raise ValueError("Loaded SEG soma artifact disagrees with its promotion record")
    threshold = float(skeleton_promotion.record["inference_contract"]["threshold"])
    membrane_masks = np.zeros(movie.shape, dtype=bool)
    skeletons = np.zeros(movie.shape, dtype=bool)
    soma_masks = np.zeros(movie.shape, dtype=bool)
    previous_soma = None
    for index, frame in enumerate(movie):
        probability = predict_historical_seg_probabilities(
            frame, predictor=skeleton_predictor
        )[0, 0]
        membrane_masks[index] = postprocess_probability(
            probability, threshold, skeletonize=False
        )
        skeletons[index] = postprocess_probability(
            probability, threshold, skeletonize=True
        )
        soma_probability = predict_historical_soma_probabilities(
            frame, predictor=soma_predictor
        )[0, 0]
        soma_masks[index] = postprocess_historical_soma_mask(
            soma_probability, previous_mask=previous_soma
        )
        previous_soma = soma_masks[index]
    semantic = semantic_skeleton(skeletons, soma=soma_masks)
    metadata = _track_metadata(source_id, source)
    parent_labels = None
    if require_parent_labels:
        if source["pixel_size_um"] is None or source["frame_interval_s"] is None:
            raise ValueError(
                f"{source_id} lacks verified calibration required for S9 parent labels"
            )
        config = TrackConfig(
            min_time_points=3,
            frame_interval_s=float(source["frame_interval_s"]),
            pixels_per_um=1.0 / float(source["pixel_size_um"]),
        )
        tracked = track_movie(
            semantic,
            config=config,
            metadata=metadata,
            gate_trajectories=False,
        )
        if tracked.renders is None:
            raise RuntimeError("Track did not render parent branch labels")
        track_result = tracked.result
        parent_labels = np.asarray(tracked.renders.tracked_trajectories)
    else:
        track_result = track_sequence(semantic, metadata=metadata)
    branch_labels = None
    if with_branch_labels:
        if require_parent_labels:
            raise ValueError("with_branch_labels uses track_sequence; do not combine it with parent labels")
        from branch.track.graph.paths import coordinate_index
        from branch.track.pipeline import prepare_sequence
        from branch.track.reporting.visualization import draw_tracks

        selected, graphs = prepare_sequence(semantic)
        branch_labels = np.asarray(draw_tracks(
            track_result.branches,
            [coordinate_index(graph) for graph in graphs],
            selected.shape,
        ))
    return SegTrackBundle(
        membrane_mask=membrane_masks,
        semantic_skeleton=semantic,
        track_result=track_result,
        parent_labels=parent_labels,
        model_records={
            "seg-default": _model_record("seg-default"),
            "seg-soma-default": _model_record("seg-soma-default"),
            "track": track_result.run,
        },
        branch_labels=branch_labels,
    )


def run_membrane_mask(
    frames: np.ndarray,
    positions: Any,
    *,
    device: str = "cpu",
) -> MembraneMaskBundle:
    """Promoted seg-default membrane mask (probability > the release threshold, not skeletonized) of the given frames; the S10 rule of run_seg_track."""
    # Import SEG before torch-dependent work to preserve the characterized
    # Windows image-library-before-PyTorch order in branch.seg.__init__.
    from branch.seg import load_seg_artifact, postprocess_probability, predict_historical_seg_probabilities
    from branch.models import load_promotion_record

    movie = np.asarray(frames)
    if movie.ndim != 3:
        raise ValueError(f"SEG/Track membrane input must be TYX, got {movie.shape}")
    index = np.asarray(positions, dtype=np.int64)
    if index.ndim != 1 or np.any(index < 0) or np.any(index >= movie.shape[0]):
        raise ValueError("Membrane-mask positions must be a one-dimensional sequence of frame positions in the movie")
    promotion = load_promotion_record("seg-default")
    predictor = load_seg_artifact("seg-default", device=device)
    if predictor.artifact_sha256 != promotion.entry.sha256:
        raise ValueError("Loaded SEG skeleton artifact disagrees with its promotion record")
    threshold = float(promotion.record["inference_contract"]["threshold"])
    masks = np.zeros((int(index.size),) + movie.shape[1:], dtype=bool)
    for number, position in enumerate(index):
        probability = predict_historical_seg_probabilities(
            movie[int(position)], predictor=predictor
        )[0, 0]
        masks[number] = postprocess_probability(probability, threshold, skeletonize=False)
    return MembraneMaskBundle(masks, index, threshold, _model_record("seg-default"))


def _bud_metadata(source_id: str, source: Mapping[str, Any]):
    from branch.bud import SequenceMetadata

    frame_count = int(source["shape_tyx"][0])
    pixel = source["pixel_size_um"]
    return SequenceMetadata(
        sequence_id=source_id,
        frame_indices=list(range(frame_count)),
        source_uri=source["processing_source"],
        input_sha256=source["processing_sha256"],
        frame_interval_s=source["frame_interval_s"],
        pixel_size_um=None if pixel is None else (pixel, pixel),
        specimen_id=source["specimen_id"],
        acquisition_id=source["acquisition_id"],
        split_group=source["set_relationship"],
        channel="membrane fluorescence",
        extras={"preexisting_transformations": source["preexisting_transformations"]},
    )


def _promoted_bud_config(record: Mapping[str, Any]):
    from branch.bud.config import BudConfig

    inference = record["inference_contract"]
    config = BudConfig()
    config.tiling.tile_size = int(inference["crop_size_px"])
    config.tiling.overlap = int(inference["margin_px"])
    config.tiling.batch_size = int(inference["batch_size"])
    config.tiling.__post_init__()
    config.postprocessing.probability_threshold = float(inference["probability_threshold"])
    config.postprocessing.min_area_px = int(inference["minimum_area_px"])
    config.postprocessing.connectivity = int(inference["connectivity"])
    config.postprocessing.temporal_deduplication = bool(inference["temporal_deduplication"])
    config.postprocessing.__post_init__()
    return config


def run_bud(
    frames: np.ndarray,
    source_id: str,
    source: Mapping[str, Any],
    *,
    device: str = "cpu",
    prior_structure: Optional[np.ndarray] = None,
    parent_labels: Optional[np.ndarray] = None,
) -> Any:
    """Run the promoted safe-eval Bud profile; return canonical BudResult."""
    from branch.bud import AuxiliaryMasks, load_historical_bud_artifact
    from branch.bud.contracts import BudResult
    from branch.bud.historical import predict_historical_bud_probabilities
    from branch.bud.postprocessing import extract_events
    from branch.models import load_promotion_record

    movie = np.asarray(frames)
    metadata = _bud_metadata(source_id, source)
    promotion = load_promotion_record("bud-default")
    predictor = load_historical_bud_artifact("bud-default", device=device)
    if predictor.artifact_sha256 != promotion.entry.sha256:
        raise ValueError("Loaded Bud artifact disagrees with its promotion record")
    if predictor.status != "promoted_safe_eval_runtime":
        raise ValueError("Bud artifact is not in the promoted safe-eval lifecycle")
    config = _promoted_bud_config(promotion.record)
    raw = predict_historical_bud_probabilities(
        movie,
        predictor=predictor,
        crop_size=256,
        margin=128,
        coefficient=5.0,
        batch_size=5,
    )
    probability = np.clip(raw, 0.0, 1.0).astype(np.float32, copy=False)
    auxiliary = None
    if prior_structure is not None or parent_labels is not None:
        auxiliary = AuxiliaryMasks(
            prior_structure=prior_structure,
            parent_labels=parent_labels,
            provenance={"producer": "branch.track", "source": source_id},
        )
        auxiliary.validate(movie.shape)
    labels, events = extract_events(
        probability,
        metadata,
        config.postprocessing,
        auxiliary,
    )
    warnings = [
        "promoted_safe_eval_runtime_with_failed_functional_gate_exception",
        "historical_numerical_equivalence_not_claimed",
    ]
    if np.any(raw != probability):
        warnings.append("stitched_probability_clipped_to_unit_interval")
    return BudResult(
        probability,
        labels,
        events,
        metadata,
        {
            "schema_version": "branch.bud.run/v1",
            "runtime_kind": "portable_historical",
            "artifact": _model_record("bud-default"),
            "sequence": metadata.to_dict(),
            "postprocessing": config.to_dict()["postprocessing"],
            "warnings": warnings,
        },
        warnings,
    )


def _age_metadata(source_id: str, source: Mapping[str, Any]):
    from branch.age.contracts import AgeSequenceMetadata

    frame_count = int(source["shape_tyx"][0])
    pixel = source["pixel_size_um"]
    verified_timing = source["frame_interval_evidence"].startswith("original TIFF")
    return AgeSequenceMetadata(
        sequence_id=source_id,
        frame_indices=list(range(frame_count)),
        storage_axes="ZYX",
        axis_assertion_verified=True,
        sampling_verified=verified_timing,
        registration_state="registered",
        source_uri=source["processing_source"],
        input_sha256=source["processing_sha256"],
        frame_interval=source["frame_interval_s"],
        time_unit="s",
        pixel_size=None if pixel is None else (pixel, pixel),
        pixel_unit=None if pixel is None else "um",
        provenance={
            "membrane_evidence": source["membrane_evidence"],
            "preexisting_transformations": source["preexisting_transformations"],
        },
    )


def run_age(
    frames: np.ndarray,
    source_id: str,
    source: Mapping[str, Any],
    *,
    device: str = "cpu",
) -> Any:
    """Run age-default with its release record's promoted runtime on the membrane movie."""
    from branch.age import load_age_artifact
    from branch.age.inference import estimate_age_movie
    from branch.models import load_promotion_record

    metadata = _age_metadata(source_id, source)
    promotion = load_promotion_record("age-default")
    predictor = load_age_artifact("age-default", device=device)
    if predictor.checkpoint_sha256 != promotion.entry.sha256:
        raise ValueError("Loaded Age artifact disagrees with its promotion record")
    result = estimate_age_movie(
        np.asarray(frames),
        predictor=predictor,
        metadata=metadata,
        config=predictor.config,
    )
    result.run_manifest["supplementary_movie_artifact"] = _model_record("age-default")
    return result
