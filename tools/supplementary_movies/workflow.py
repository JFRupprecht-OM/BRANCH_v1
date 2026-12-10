"""Safe execution of provenance-ready supplementary-movie candidates."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np
import tifffile

from .catalog import (
    CatalogError,
    audit_catalog,
    candidate_gate,
    expand_candidates,
    require_candidate_ready,
    resolve_repository_path,
    select_candidate,
    sha256_file,
)
from .inference import run_age, run_bud, run_membrane_mask, run_seg_track
from .io import write_tiff_stack
from .provenance import output_directory, prepare_provenance_bundle, record_generated_output
from .render import (
    age_source_positions,
    contrast_transform,
    render_age_frames,
    render_bud_frames,
    render_membrane_frames,
    render_s10_frames,
    render_s9_frames,
    render_track_branch_frames,
    render_track_frames,
)


class UnsupportedGenerationError(CatalogError):
    """A required, provenance-controlled rendering input is unavailable."""


def _cached_inference(
    cache: Optional[Dict[tuple[str, str], Any]],
    source_id: str,
    kind: str,
    producer: Callable[[], Any],
) -> Any:
    if cache is None:
        return producer()
    key = (source_id, kind)
    if key not in cache:
        cache[key] = producer()
    return cache[key]


def _recorded_output_complete(
    directory: Path,
    candidate: Mapping[str, Any],
) -> bool:
    target = directory / candidate["output_filename"]
    if not target.exists():
        return False
    if not target.is_file():
        raise CatalogError(f"Completed candidate path is not a file: {target}")
    manifest = directory / "movie_manifest.tsv"
    with manifest.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="	"))
    row = next(
        (item for item in rows
         if item["movie_id"] == candidate["movie"]
         and item["version"] == candidate["version"]),
        None,
    )
    if row is None or not row["output_sha256"]:
        raise CatalogError(
            f"Existing candidate is not recorded as complete in {manifest}: {target}"
        )
    actual = sha256_file(target)
    if actual != row["output_sha256"]:
        raise CatalogError(
            f"Existing candidate hash disagrees with {manifest}: {target}"
        )
    return True


def load_membrane(source: Mapping[str, Any]) -> np.ndarray:
    """Read the cataloged processing TIFF without changing dtype or axes."""
    path = resolve_repository_path(source["processing_source"])
    try:
        values = tifffile.memmap(str(path), mode="r")
    except (ValueError, OSError):
        values = tifffile.imread(str(path), out="memmap")
    array = np.asarray(values)
    expected_shape = tuple(int(item) for item in source["shape_tyx"])
    if array.shape != expected_shape or str(array.dtype) != source["dtype"]:
        raise CatalogError(
            f"Membrane source contract changed: expected {expected_shape} {source['dtype']}, "
            f"got {array.shape} {array.dtype}"
        )
    return array


def _audit_ready(
    catalog: Mapping[str, Any],
    candidate: Mapping[str, Any],
    audit: Optional[Mapping[str, Any]] = None,
) -> Mapping[str, Any]:
    if audit is None:
        audit = audit_catalog(catalog, verify_hashes=True)
    row = next(
        item for item in audit["candidates"]
        if item["candidate_id"] == candidate["candidate_id"]
    )
    if not row["sources_valid"]:
        raise CatalogError(f"{candidate['candidate_id']} has an invalid or changed source TIFF")
    if not row["models_valid"]:
        raise CatalogError(f"{candidate['candidate_id']} references an invalid model registry entry")
    require_candidate_ready(catalog, candidate)
    return audit


def _ensure_provenance(catalog: Mapping[str, Any], audit: Mapping[str, Any]) -> Path:
    directory = output_directory(catalog)
    manifest = directory / "movie_manifest.tsv"
    if manifest.is_file():
        for filename, expected in (
            ("catalog_snapshot.json", catalog),
            ("audit_report.json", audit),
        ):
            snapshot = directory / filename
            if not snapshot.is_file():
                raise CatalogError(
                    f"Output provenance is incomplete; missing {snapshot}"
                )
            try:
                recorded = json.loads(snapshot.read_text(encoding="utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise CatalogError(f"Output provenance is invalid: {snapshot}: {exc}") from exc
            if recorded != expected:
                raise CatalogError(
                    f"Current inputs disagree with frozen output provenance: {snapshot}"
                )
        return directory
    if directory.exists() and any(directory.iterdir()):
        raise CatalogError(f"Output directory contains files but no movie manifest: {directory}")
    return prepare_provenance_bundle(catalog, audit)


def generate_candidate(
    catalog: Mapping[str, Any],
    movie: str,
    version: str,
    *,
    command: Optional[str] = None,
    device: str = "cpu",
    s9_cohort: Optional[Mapping[str, Any]] = None,
    _verified_audit: Optional[Mapping[str, Any]] = None,
    _inference_cache: Optional[Dict[tuple[str, str], Any]] = None,
) -> Dict[str, Any]:
    """Generate one candidate only after source and training-exclusion audit."""
    candidate = select_candidate(catalog, movie, version)
    audit = _audit_ready(catalog, candidate, _verified_audit)
    directory = _ensure_provenance(catalog, audit)
    target = directory / candidate["output_filename"]
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite completed candidate {target}")
    display = catalog["display"]
    # Optional since 2026-10-31: the grey membrane of S7, S8, S10 and of the
    # branch-coloured S3/S4 drawn at this opacity over black (S1/S2, S5/S6, S9
    # and the trail-style S3/S4 keep the full membrane).
    membrane_opacity = float(display.get("membrane_opacity", 1.0))
    frame_interval_s = None

    if candidate["movie"] == "S9":
        if s9_cohort is None:
            raise UnsupportedGenerationError(
                "S9 requires an authoritative branch.supplementary-movies.s9-cohort/v1 "
                "record before any inference or TIFF output is started"
            )
        ci_id, civ_id = candidate["sources"]
        ci_source, civ_source = catalog["sources"][ci_id], catalog["sources"][civ_id]
        ci_frames, civ_frames = load_membrane(ci_source), load_membrane(civ_source)
        ci_transform = contrast_transform(ci_frames, display["contrast_percentiles"])
        civ_transform = contrast_transform(civ_frames, display["contrast_percentiles"])
        ci_track = run_seg_track(
            ci_frames, ci_id, ci_source, device=device, require_parent_labels=True
        )
        civ_track = run_seg_track(
            civ_frames, civ_id, civ_source, device=device, require_parent_labels=True
        )
        ci_bud = run_bud(
            ci_frames,
            ci_id,
            ci_source,
            device=device,
            prior_structure=ci_track.semantic_skeleton > 0,
            parent_labels=ci_track.parent_labels,
        )
        civ_bud = run_bud(
            civ_frames,
            civ_id,
            civ_source,
            device=device,
            prior_structure=civ_track.semantic_skeleton > 0,
            parent_labels=civ_track.parent_labels,
        )
        ci_age = run_age(ci_frames, ci_id, ci_source, device=device)
        civ_age = run_age(civ_frames, civ_id, civ_source, device=device)
        frame_count = min(ci_age.age_frames.shape[0], civ_age.age_frames.shape[0])
        height = max(ci_frames.shape[1], civ_frames.shape[1])
        width = ci_frames.shape[2] + civ_frames.shape[2]
        rendered = render_s9_frames(
            ci_frames,
            ci_age,
            ci_bud,
            ci_transform,
            civ_frames,
            civ_age,
            civ_bud,
            civ_transform,
            cohort_curve=s9_cohort,
            age_max_alpha=display["age_overlay_max_alpha"],
            bud_schedule=display["bud_alpha_by_display_offset"],
        )
        output_shape = (int(frame_count), int(height), int(width), 3)
        transform_record = {
            "class_i": ci_transform.to_dict(),
            "class_iv": civ_transform.to_dict(),
        }
    else:
        source_id = candidate["sources"][0]
        source = catalog["sources"][source_id]
        membrane = load_membrane(source)
        transform = contrast_transform(membrane, display["contrast_percentiles"])
        transform_record = transform.to_dict()
        frame_interval_s = source["frame_interval_s"]
        movie_id = candidate["movie"]
        if movie_id in ("S1", "S2"):
            rendered = render_membrane_frames(membrane, transform)
            output_shape = membrane.shape
        elif movie_id in ("S3", "S4") and display.get("track_style", "trails") == "branch_colors":
            seg_track = _cached_inference(
                _inference_cache,
                source_id,
                "seg_track_branch_labels",
                lambda: run_seg_track(
                    membrane, source_id, source, device=device, with_branch_labels=True
                ),
            )
            rendered = render_track_branch_frames(
                membrane,
                seg_track.branch_labels,
                seg_track.track_result,
                transform,
                membrane_opacity=membrane_opacity,
            )
            output_shape = (*membrane.shape, 3)
        elif movie_id in ("S3", "S4"):
            seg_track = _cached_inference(
                _inference_cache,
                source_id,
                "seg_track",
                lambda: run_seg_track(membrane, source_id, source, device=device),
            )
            rendered = render_track_frames(
                membrane,
                seg_track.semantic_skeleton,
                seg_track.track_result,
                transform,
                trail_frames=display["track_trail_frames"],
            )
            output_shape = (*membrane.shape, 3)
        elif movie_id in ("S5", "S6"):
            bud = _cached_inference(
                _inference_cache,
                source_id,
                "bud",
                lambda: run_bud(membrane, source_id, source, device=device),
            )
            rendered = render_bud_frames(
                membrane, bud, transform, display["bud_alpha_by_display_offset"]
            )
            output_shape = (*membrane.shape, 3)
        elif movie_id in ("S7", "S8"):
            age = _cached_inference(
                _inference_cache,
                source_id,
                "age",
                lambda: run_age(membrane, source_id, source, device=device),
            )
            masks = _cached_inference(
                _inference_cache,
                source_id,
                "membrane_mask",
                lambda: run_membrane_mask(membrane, age_source_positions(age), device=device),
            )
            rendered = render_age_frames(
                membrane,
                age,
                transform,
                masks.masks,
                max_alpha=display["age_overlay_max_alpha"],
                membrane_opacity=membrane_opacity,
            )
            output_shape = (int(age.age_frames.shape[0]), *membrane.shape[1:], 3)
        elif movie_id == "S10":
            seg_track = _cached_inference(
                _inference_cache,
                source_id,
                "seg_track",
                lambda: run_seg_track(membrane, source_id, source, device=device),
            )
            bud = _cached_inference(
                _inference_cache,
                source_id,
                "bud",
                lambda: run_bud(membrane, source_id, source, device=device),
            )
            age = _cached_inference(
                _inference_cache,
                source_id,
                "age",
                lambda: run_age(membrane, source_id, source, device=device),
            )
            rendered = render_s10_frames(
                membrane,
                seg_track.membrane_mask,
                seg_track.track_result,
                bud,
                age,
                transform,
                age_max_alpha=display["age_overlay_max_alpha"],
                bud_schedule=display["bud_alpha_by_display_offset"],
                membrane_opacity=membrane_opacity,
            )
            output_shape = (int(age.age_frames.shape[0]), *membrane.shape[1:], 3)
        else:
            raise UnsupportedGenerationError(f"No renderer is defined for {movie_id}")

    overlay = len(output_shape) == 4
    output = write_tiff_stack(
        target,
        rendered,
        shape=output_shape,
        axes="TYXS" if overlay else "TYX",
        photometric="rgb" if overlay else "minisblack",
        compression=display["lossless_compression"],
        frame_interval_s=frame_interval_s,
    )
    output = {**output, "contrast": transform_record}
    record_generated_output(
        directory,
        candidate["candidate_id"],
        output,
        command=command or f"python -m tools.supplementary_movies generate {movie} {version}",
    )
    return {"candidate": candidate, "sources": candidate["sources"], "output": output}


def generate_ready_candidates(
    catalog: Mapping[str, Any],
    *,
    movies: Optional[Sequence[str]] = None,
    command: Optional[str] = None,
    device: str = "cpu",
    s9_cohort: Optional[Mapping[str, Any]] = None,
) -> list[Dict[str, Any]]:
    """Resume eligible candidates and reuse exact in-process inference results."""
    selected = None if movies is None else {item.upper() for item in movies}
    audit = audit_catalog(catalog, verify_hashes=True)
    directory = _ensure_provenance(catalog, audit)
    generated = []
    inference_cache: Dict[tuple[str, str], Any] = {}
    for candidate in expand_candidates(catalog):
        if selected is not None and candidate["movie"] not in selected:
            continue
        if not candidate_gate(catalog, candidate)["ready"]:
            continue
        if _recorded_output_complete(directory, candidate):
            continue
        generated.append(generate_candidate(
            catalog,
            candidate["movie"],
            candidate["version"],
            command=command,
            device=device,
            s9_cohort=s9_cohort,
            _verified_audit=audit,
            _inference_cache=inference_cache,
        ))
    return generated
