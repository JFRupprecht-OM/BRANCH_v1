"""Human- and machine-readable provenance bundles for movie candidates."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from branch.age.visualization import (
    AGE_COLORMAP_ID,
    AGE_MEMBRANE_COMPOSITE_PROFILE,
    VIRIDIS_RGB_U8_SHA256,
)
from branch.shared.paths import repository_root

from .catalog import candidate_gate, expand_candidates, resolve_repository_path, sha256_file
from .io import OutputExistsError, atomic_json, atomic_text, atomic_tsv


MANIFEST_FIELDS = (
    "schema_version", "movie_id", "version", "candidate_status",
    "proposed_output_filename", "output_sha256", "source_count", "output_axes",
    "output_dtype", "photometric", "output_frame_count", "output_height",
    "output_width", "source_frame_start", "source_frame_stop_exclusive",
    "recommended_playback_fps", "render_config_sha256", "contrast_limits_json",
    "model_run_ids",
    "training_exclusion_status", "training_exclusion_evidence_refs",
    "manual_intervention", "manual_actor", "manual_reason", "generator_commit",
    "generator_sources_sha256",
    "generator_command", "created_utc", "qc_status", "qc_reviewer", "qc_utc",
    "notes",
)

SOURCE_FIELDS = (
    "schema_version", "movie_id", "version", "source_role", "source_id",
    "acquisition_id", "specimen_id", "neuron_class", "original_source_path",
    "original_source_filename", "original_sha256", "processing_source_path",
    "processing_source_sha256", "membrane_channel_name", "membrane_channel_evidence",
    "source_axes", "source_dtype", "source_frame_count", "source_height",
    "source_width", "frame_interval_s", "frame_interval_evidence", "pixel_size_um",
    "pixel_size_evidence", "frames_used", "crop_yxhw",
    "preexisting_spatial_transform", "generation_spatial_resampling",
    "preexisting_temporal_transform", "generation_temporal_resampling",
    "dataset_split", "split_evidence", "notes",
)

MODEL_FIELDS = (
    "schema_version", "movie_id", "version", "source_id", "model_role",
    "registry_alias", "artifact_id", "resolved_artifact_path", "artifact_sha256",
    "source_checkpoint_sha256", "training_exclusion_status",
    "training_exclusion_evidence", "inference_parameters_json", "run_id",
    "run_output_sha256",
)


def _git(arguments: Sequence[str]) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=str(repository_root()),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return completed.stdout.strip()


def _commit() -> str:
    return _git(("rev-parse", "HEAD"))


def _dirty_status() -> str:
    return _git(("status", "--short", "--untracked-files=all"))


_GENERATOR_SOURCE_PATHS = (
    "config/supplementary_movies.json",
    "tools/supplementary_movies/__init__.py",
    "tools/supplementary_movies/__main__.py",
    "tools/supplementary_movies/catalog.py",
    "tools/supplementary_movies/inference.py",
    "tools/supplementary_movies/io.py",
    "tools/supplementary_movies/provenance.py",
    "tools/supplementary_movies/render.py",
    "tools/supplementary_movies/workflow.py",
    "src/branch/age/visualization.py",
    # Since 2026-10-30 render.py and io.py re-export the S10 compositor and the
    # stack writer from these two modules, so their bytes are what render.
    "src/branch/presentation/overall_dynamics.py",
    "src/branch/shared/tiff.py",
)


def _generator_source_inventory() -> Dict[str, Any]:
    files = []
    for relative in _GENERATOR_SOURCE_PATHS:
        path = resolve_repository_path(relative)
        if not path.is_file():
            raise FileNotFoundError(f"Generator source is missing: {path}")
        files.append({
            "path": relative,
            "sha256": sha256_file(path),
        })
    return {
        "schema_version": "branch.supplementary-movies.generator-sources/v1",
        "repository_commit": _commit(),
        "files": files,
    }


def _record_generator_source_revision(directory: Path) -> str:
    """Freeze the exact generator sources used by one completed output."""
    value = json.dumps(
        _generator_source_inventory(),
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    path = directory / f"generator_sources_{digest}.json"
    if path.exists():
        if sha256_file(path) != digest:
            raise ValueError(f"Generator source revision is corrupt: {path}")
    else:
        atomic_text(path, value)
    return digest


def _candidate_rows(catalog: Mapping[str, Any], audit: Mapping[str, Any]) -> list[Dict[str, Any]]:
    audit_rows = {row["candidate_id"]: row for row in audit["candidates"]}
    rows = []
    for candidate in expand_candidates(catalog):
        checked = audit_rows[candidate["candidate_id"]]
        source = catalog["sources"][candidate["sources"][0]]
        if candidate["frame_policy"] == "all":
            start = 0
            stop = min(catalog["sources"][item]["shape_tyx"][0] for item in candidate["sources"])
        else:
            start = 63
            stop = min(catalog["sources"][item]["shape_tyx"][0] for item in candidate["sources"])
        overlay = bool(candidate["models"] or candidate["algorithms"])
        rows.append({
            "schema_version": "branch.supplementary-movies.manifest/v1",
            "movie_id": candidate["movie"],
            "version": candidate["version"],
            "candidate_status": "eligible" if checked["eligible"] else "blocked",
            "proposed_output_filename": candidate["output_filename"],
            "output_sha256": "",
            "source_count": len(candidate["sources"]),
            "output_axes": "TYXS" if overlay else "TYX",
            "output_dtype": "uint8",
            "photometric": "rgb" if overlay else "minisblack",
            "output_frame_count": stop - start,
            "output_height": source["shape_tyx"][1] if len(candidate["sources"]) == 1 else "pending_S9_layout",
            "output_width": source["shape_tyx"][2] if len(candidate["sources"]) == 1 else "pending_S9_layout",
            "source_frame_start": start,
            "source_frame_stop_exclusive": stop,
            "recommended_playback_fps": 8,
            "render_config_sha256": "pending",
            "contrast_limits_json": "",
            "model_run_ids": "",
            "training_exclusion_status": checked["training_exclusion_status"],
            "training_exclusion_evidence_refs": ";".join(
                checked["unresolved"] + checked["included"] + checked["assumed"]
            ),
            "manual_intervention": "none",
            "manual_actor": "",
            "manual_reason": "",
            "generator_commit": _commit(),
            "generator_sources_sha256": "pending",
            "generator_command": "pending",
            "created_utc": "",
            "qc_status": "not_run",
            "qc_reviewer": "",
            "qc_utc": "",
            "notes": (
                "training exclusion passed; independent scientific/runtime gates still apply"
                if checked["eligible"] else "candidate rejected or held before inference"
            ),
        })
    return rows


def _source_rows(catalog: Mapping[str, Any]) -> list[Dict[str, Any]]:
    rows = []
    for candidate in expand_candidates(catalog):
        for position, source_id in enumerate(candidate["sources"]):
            source = catalog["sources"][source_id]
            role = "single"
            if candidate["movie"] == "S9":
                role = "class_i" if position == 0 else "class_iv"
            start = 0 if candidate["frame_policy"] == "all" else 63
            stop = min(catalog["sources"][item]["shape_tyx"][0] for item in candidate["sources"])
            rows.append({
                "schema_version": "branch.supplementary-movies.sources/v1",
                "movie_id": candidate["movie"],
                "version": candidate["version"],
                "source_role": role,
                "source_id": source_id,
                "acquisition_id": source["acquisition_id"],
                "specimen_id": source["specimen_id"],
                "neuron_class": source["neuron_class"],
                "original_source_path": source["original_source"],
                "original_source_filename": source["original_filename"],
                "original_sha256": "pending_raw_source_inventory",
                "processing_source_path": source["processing_source"],
                "processing_source_sha256": source["processing_sha256"],
                "membrane_channel_name": source["membrane_channel"],
                "membrane_channel_evidence": source["membrane_evidence"],
                "source_axes": "TYX scientific assertion; legacy TIFF may report ZYX",
                "source_dtype": source["dtype"],
                "source_frame_count": source["shape_tyx"][0],
                "source_height": source["shape_tyx"][1],
                "source_width": source["shape_tyx"][2],
                "frame_interval_s": source["frame_interval_s"],
                "frame_interval_evidence": source["frame_interval_evidence"],
                "pixel_size_um": "" if source["pixel_size_um"] is None else source["pixel_size_um"],
                "pixel_size_evidence": source["pixel_size_evidence"],
                "frames_used": f"{start}:{stop}",
                "crop_yxhw": "none",
                "preexisting_spatial_transform": source["preexisting_transformations"],
                "generation_spatial_resampling": "none",
                "preexisting_temporal_transform": source["preexisting_transformations"],
                "generation_temporal_resampling": "none",
                "dataset_split": source["set_relationship"],
                "split_evidence": "config/datasets.json plus audited historical artifacts",
                "notes": "processing source is read-only membrane fluorescence",
            })
    return rows


def _model_rows(catalog: Mapping[str, Any]) -> list[Dict[str, Any]]:
    rows = []
    for candidate in expand_candidates(catalog):
        for source_id in candidate["sources"]:
            source = catalog["sources"][source_id]
            for alias in candidate["models"]:
                model = catalog["models"][alias]
                exclusion = source["model_exclusions"][alias]
                rows.append({
                    "schema_version": "branch.supplementary-movies.models/v1",
                    "movie_id": candidate["movie"],
                    "version": candidate["version"],
                    "source_id": source_id,
                    "model_role": model["role"],
                    "registry_alias": alias,
                    "artifact_id": model["artifact_id"],
                    "resolved_artifact_path": "pending_verified_cache_resolution",
                    "artifact_sha256": model["artifact_sha256"],
                    "source_checkpoint_sha256": "recorded_in_promotion_release",
                    "training_exclusion_status": exclusion["status"],
                    "training_exclusion_evidence": exclusion["evidence"],
                    "inference_parameters_json": "pending",
                    "run_id": "",
                    "run_output_sha256": "",
                })
    return rows


def _provenance_markdown(catalog: Mapping[str, Any], audit: Mapping[str, Any]) -> str:
    status = _dirty_status()
    lines = [
        "# Supplementary movie provenance",
        "",
        f"- Schema: `branch.supplementary-movies.provenance/v1`",
        f"- Generated UTC: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Repository commit: `{_commit()}`",
        f"- Catalog: `config/supplementary_movies.json`",
        f"- Candidate count: `{audit['summary']['candidate_count']}`",
        f"- Eligible candidates: `{audit['summary']['eligible_candidate_count']}`",
        f"- Blocked candidates: `{audit['summary']['blocked_candidate_count']}`",
        "- Manual intervention: `none`",
        "",
        "## Biological-image contract",
        "",
        "Every output uses the cataloged registered membrane-fluorescence TIFF as its biological background. Soma predictions, segmentation probabilities, Age fields, tracks, and Bud detections may only be presentation overlays. Synthetic data are never a displayed background.",
        "",
        "## Training-exclusion gate",
        "",
        "Only the exact promoted pipeline aliases are audited. verified_excluded and pass_by_construction pass from evidence; owner_assumed_excluded passes by an explicitly recorded owner instruction; verified_included rejects; unresolved holds the candidate.",
        "",
        "AGE passes for every experimental source by construction because the promoted AGE artifact was trained on synthetic stacks. The promoted BUD fine-tuning corpus excludes all six selected acquisitions, and the promoted SEG-soma corpus excludes all six.",
        "",
        "## Current blockers",
        "",
        "- S9 lacks a validated cohort curve: no cohort record exists, and the article shows this curve as a schematic.",
        "",
        "## Owner-approved assumptions",
        "",
        "- CI24 (23.11.24 221NG Roper movie-1) skeleton-SEG exclusion is not verified. On 2026-08-21 the repository owner instructed this workflow to proceed as if it was excluded. S3_v2, S7_v2 and S9_v2 depend on this assumption; evidence of inclusion would invalidate those outputs.",
        "- CI23 (23.11.23 221NG Roper movie-1) skeleton-SEG exclusion is not verified either. On 2026-10-28 the repository owner instructed this workflow to proceed as if it was excluded (D72). S3_v3, S7_v3 and S9_v3 depend on this assumption; evidence of inclusion would invalidate those outputs.",
        "- These instructions change the execution gate only. They do not convert the missing producer membership record into evidence.",
        "",
        "## Model discrepancies",
        "",
        "- The four promoted safetensors aliases are portable conversions of retained producer checkpoints; failed or non-promoted July 2026 candidates are not part of this exclusion audit.",
        "- Current Bud is promoted under an owner exception despite changed event identities.",
        "- Current Age runs the promoted historical runtime historical_train_bn_b1_v1 of age-default (class R against the stored historical outputs, not bitwise); movies rendered before the 2026-10-28 promotion used the superseded safe runtime. Its bitwise validation covers CUDA only: this tool runs on the CPU unless --device cuda is given, and CPU results of this runtime are not validated bitwise (they differed from CUDA by up to 0.0929 frames on sampled planes).",
        "- S7, S8 and S10 draw AGE in viridis over the seg-default membrane mask (D63, D67); outputs rendered before this change used the former canonical ramp, and the production S7/S8 were unmasked.",
        "- Current soma inference differs from the missing historical four-output producer.",
        "- Current Track uses the characterized 48-pixel tip gate, as the article prints.",
        "",
        "## Working-tree state",
        "",
        "```text",
        status or "clean",
        "```",
        "",
        "The TSV files are authoritative for candidate, source, and model records. `checksums.sha256` covers every provenance file except itself and every generated TIFF present when it is refreshed.",
        "",
    ]
    return "\n".join(lines)


def output_directory(catalog: Mapping[str, Any]) -> Path:
    return resolve_repository_path(catalog["output_directory"])


def write_checksums(directory: Path) -> Path:
    entries = []
    for path in sorted(item for item in directory.iterdir() if item.is_file() and item.name != "checksums.sha256"):
        entries.append(f"{sha256_file(path)}  {path.name}")
    return atomic_text(directory / "checksums.sha256", "\n".join(entries) + "\n", overwrite=True)


def prepare_provenance_bundle(
    catalog: Mapping[str, Any],
    audit: Mapping[str, Any],
    *,
    refresh: bool = False,
) -> Path:
    directory = output_directory(catalog)
    if directory.exists() and any(directory.glob("*.tif")) and refresh:
        raise OutputExistsError("Refusing to refresh provenance around completed TIFF outputs")
    directory.mkdir(parents=True, exist_ok=True)
    existing = [path for path in directory.iterdir() if path.is_file()]
    if existing and not refresh:
        raise OutputExistsError(f"Output provenance directory is not empty: {directory}")
    overwrite = bool(refresh)
    atomic_json(directory / "catalog_snapshot.json", catalog, overwrite=overwrite)
    atomic_json(directory / "audit_report.json", audit, overwrite=overwrite)
    atomic_json(directory / "generator_sources.json", _generator_source_inventory(), overwrite=overwrite)
    generator_hash = sha256_file(directory / "generator_sources.json")
    rendering = {
        "schema_version": "branch.supplementary-movies.rendering/v1",
        **catalog["display"],
        "age_colormap": AGE_COLORMAP_ID,
        "age_colormap_table_sha256": VIRIDIS_RGB_U8_SHA256,
        "age_composite": "branch.age.visualization.compose_age_membrane_rgb",
        "age_composite_profile": AGE_MEMBRANE_COMPOSITE_PROFILE,
        "track_colors_rgb": {"basis": [230, 159, 0], "tip": [0, 190, 196]},
        "bud_color_rgb": [204, 121, 167],
        "reconstruction_color_rgb": [242, 242, 242],
        "s7_s8_age_support": "promoted_seg_membrane_mask",
        "membrane_mask_rule": "seg-default probability > release-record threshold, not skeletonized",
        "s9_age_colormap": "canonical_branch_age_rgb_ramp",
        "s9_age_support": "age_validity_only",
        "s10_age_support": "promoted_seg_membrane_mask",
        "s10_branch_base_symbol": "hollow_diamond_radius_3",
        "s10_tip_rendering": "persistent_numeric_ids_without_markers",
        "s10_hidden_layers": ["soma", "reconstruction", "tip_markers", "trails", "base_ids"],
        "manual_contrast_override": None,
    }
    if "membrane_opacity" in catalog["display"]:
        rendering["membrane_opacity_rule"] = (
            "grey membrane of S7, S8, S10 and of branch-coloured S3/S4 drawn as "
            "round(grey x membrane_opacity) before any overlay; S1, S2, S5, S6 and S9 "
            "keep the full membrane"
        )
    if catalog["display"].get("track_style") == "branch_colors":
        import numpy as np

        from .render import BRANCH_ALPHA, BRANCH_COLORMAP, _turbo_table

        table = np.round(_turbo_table() * 255.0).astype(np.uint8)
        rendering["s3_s4_branch_colormap"] = (
            f"napari's default tracks colormap, matplotlib {BRANCH_COLORMAP} (256 entries, linear), "
            "at frac(tip_track_id x (sqrt(5) - 1) / 2); tip ids written only where the branch is painted"
        )
        rendering["s3_s4_branch_colormap_table_sha256"] = hashlib.sha256(table.tobytes()).hexdigest()
        rendering["s3_s4_branch_alpha"] = float(BRANCH_ALPHA)
        rendering["s3_s4_rendering"] = (
            "tracked branch paths (draw_tracks, branch_index + 1, dilated 1 px, higher label wins) "
            "in the napari colour of their tip track id; S10 hollow orange base diamonds and tip ids; "
            "no trails, tip markers or reconstruction"
        )
    atomic_json(directory / "rendering_config.json", rendering, overwrite=overwrite)
    render_hash = sha256_file(directory / "rendering_config.json")
    manifest_rows = _candidate_rows(catalog, audit)
    for row in manifest_rows:
        row["render_config_sha256"] = render_hash
        row["generator_sources_sha256"] = generator_hash
    atomic_tsv(directory / "movie_manifest.tsv", MANIFEST_FIELDS, manifest_rows, overwrite=overwrite)
    atomic_tsv(directory / "movie_sources.tsv", SOURCE_FIELDS, _source_rows(catalog), overwrite=overwrite)
    atomic_tsv(directory / "movie_models.tsv", MODEL_FIELDS, _model_rows(catalog), overwrite=overwrite)
    atomic_text(directory / "PROVENANCE.md", _provenance_markdown(catalog, audit), overwrite=overwrite)
    write_checksums(directory)
    return directory


def record_generated_output(
    directory: Path,
    candidate_id: str,
    output: Mapping[str, Any],
    *,
    command: str,
) -> None:
    manifest = directory / "movie_manifest.tsv"
    with manifest.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        rows = list(reader)
        fields = tuple(reader.fieldnames or ())
    if fields != MANIFEST_FIELDS:
        raise ValueError("movie_manifest.tsv schema changed unexpectedly")
    movie, version = candidate_id.split("_", 1)
    matches = [row for row in rows if row["movie_id"] == movie and row["version"] == version]
    if len(matches) != 1:
        raise ValueError(f"Manifest does not contain exactly one row for {candidate_id}")
    row = matches[0]
    if row["output_sha256"]:
        raise OutputExistsError(f"Manifest already records a generated output for {candidate_id}")
    generator_hash = _record_generator_source_revision(directory)
    row.update({
        "candidate_status": "generated_unreviewed",
        "output_sha256": output["sha256"],
        "output_axes": output["scientific_axes"],
        "output_dtype": output["dtype"],
        "output_frame_count": output["shape"][0],
        "output_height": output["shape"][1],
        "output_width": output["shape"][2],
        "contrast_limits_json": json.dumps(
            output["contrast"], sort_keys=True, separators=(",", ":"), allow_nan=False
        ),
        "generator_sources_sha256": generator_hash,
        "generator_command": command,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "qc_status": "not_run",
    })
    atomic_tsv(manifest, MANIFEST_FIELDS, rows, overwrite=True)
    write_checksums(directory)
