"""Strict catalog validation and source/model training-exclusion gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

import tifffile

from branch.shared.paths import repository_root

PathLike = Union[str, Path]

SCHEMA_VERSION = "branch.supplementary-movies/v3"
AUDIT_SCHEMA_VERSION = "branch.supplementary-movies.audit/v1"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MOVIES = tuple(f"S{index}" for index in range(1, 11))
_VERSIONS = ("v1", "v2", "v3")
_EXCLUSION_STATUSES = frozenset(
    ("verified_excluded", "verified_included", "pass_by_construction",
     "owner_assumed_excluded", "unresolved")
)


class CatalogError(ValueError):
    """The supplementary-movie catalog or a referenced source is invalid."""


class TrainingExclusionError(CatalogError):
    """A candidate is included in or unresolved against promoted-model training."""


def default_catalog_path() -> Path:
    return repository_root() / "config" / "supplementary_movies.json"


def _object_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise CatalogError(f"Catalog contains duplicate key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise CatalogError(f"Catalog contains forbidden JSON constant {value}")


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise CatalogError(f"{label} must be an object with string keys")
    return value


def _exact(value: Mapping[str, Any], fields: Iterable[str], label: str) -> None:
    expected = set(fields)
    missing = expected - set(value)
    unknown = set(value) - expected
    if missing:
        raise CatalogError(f"{label} is missing field(s): {', '.join(sorted(missing))}")
    if unknown:
        raise CatalogError(f"{label} has unknown field(s): {', '.join(sorted(unknown))}")


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
        raise CatalogError(f"{label} must be a non-empty trimmed string")
    return value


def _relative(value: Any, label: str) -> str:
    text = _text(value, label)
    windows = PureWindowsPath(text)
    posix = PurePosixPath(text.replace("\\", "/"))
    if windows.is_absolute() or windows.drive or posix.is_absolute() or ".." in posix.parts:
        raise CatalogError(f"{label} must be a repository-relative path")
    return posix.as_posix()


def resolve_repository_path(value: str) -> Path:
    relative = _relative(value, "repository path")
    root = repository_root().resolve()
    target = root.joinpath(*PurePosixPath(relative).parts).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise CatalogError(f"Repository path escapes the checkout: {value!r}") from exc
    return target


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_model(alias: str, raw: Any) -> None:
    value = _object(raw, f"models.{alias}")
    _exact(value, ("artifact_id", "artifact_sha256", "role"), f"models.{alias}")
    _text(value["artifact_id"], f"models.{alias}.artifact_id")
    digest = _text(value["artifact_sha256"], f"models.{alias}.artifact_sha256")
    if not _HEX64.fullmatch(digest):
        raise CatalogError(f"models.{alias}.artifact_sha256 must be a lowercase SHA-256")
    _text(value["role"], f"models.{alias}.role")


_SOURCE_FIELDS = (
    "acquisition_id", "neuron_class", "specimen_id", "original_source",
    "original_filename", "processing_source", "processing_sha256", "shape_tyx",
    "dtype", "frame_interval_s", "frame_interval_evidence", "pixel_size_um",
    "pixel_size_evidence", "membrane_channel", "membrane_evidence",
    "set_relationship", "preexisting_transformations", "model_exclusions",
)


def _validate_source(source_id: str, raw: Any, model_aliases: Sequence[str]) -> None:
    label = f"sources.{source_id}"
    value = _object(raw, label)
    _exact(value, _SOURCE_FIELDS, label)
    for field in (
        "acquisition_id", "specimen_id", "original_filename", "dtype",
        "frame_interval_evidence", "pixel_size_evidence", "membrane_channel",
        "membrane_evidence", "set_relationship", "preexisting_transformations",
    ):
        _text(value[field], f"{label}.{field}")
    if value["neuron_class"] not in ("I", "IV"):
        raise CatalogError(f"{label}.neuron_class must be I or IV")
    _relative(value["original_source"], f"{label}.original_source")
    _relative(value["processing_source"], f"{label}.processing_source")
    if not _HEX64.fullmatch(str(value["processing_sha256"])):
        raise CatalogError(f"{label}.processing_sha256 must be a lowercase SHA-256")
    shape = value["shape_tyx"]
    if not isinstance(shape, list) or len(shape) != 3 or any(type(item) is not int or item <= 0 for item in shape):
        raise CatalogError(f"{label}.shape_tyx must contain three positive integers")
    interval = value["frame_interval_s"]
    if interval is not None and (isinstance(interval, bool) or float(interval) <= 0):
        raise CatalogError(f"{label}.frame_interval_s must be positive or null")
    pixel = value["pixel_size_um"]
    if pixel is not None and (isinstance(pixel, bool) or float(pixel) <= 0):
        raise CatalogError(f"{label}.pixel_size_um must be positive or null")
    exclusions = _object(value["model_exclusions"], f"{label}.model_exclusions")
    _exact(exclusions, model_aliases, f"{label}.model_exclusions")
    for alias, raw_exclusion in exclusions.items():
        exclusion = _object(raw_exclusion, f"{label}.model_exclusions.{alias}")
        _exact(exclusion, ("status", "evidence"), f"{label}.model_exclusions.{alias}")
        if exclusion["status"] not in _EXCLUSION_STATUSES:
            raise CatalogError(
                f"{label}.model_exclusions.{alias}.status is not an accepted exclusion verdict"
            )
        _text(exclusion["evidence"], f"{label}.model_exclusions.{alias}.evidence")


_SPEC_FIELDS = ("movie", "class", "function", "models", "algorithms", "frame_policy")
_OPTIONAL_DISPLAY_FIELDS = ("membrane_opacity", "track_style")
#: How S3 and S4 draw TRACK. "trails": tip discs, base squares and five-frame
#: trails over the reconstruction; "branch_colors": each tracked branch in the
#: napari colour of its tip id, S10 base diamonds and tip ids.
_TRACK_STYLES = ("trails", "branch_colors")


def _validate_spec(raw: Any, model_aliases: Sequence[str]) -> None:
    value = _object(raw, "movie_specs entry")
    _exact(value, _SPEC_FIELDS, f"movie_specs.{value.get('movie', '?')}")
    movie = value["movie"]
    if movie not in _MOVIES:
        raise CatalogError(f"Unknown supplementary movie {movie!r}")
    if value["class"] not in ("I", "IV", "I+IV"):
        raise CatalogError(f"movie_specs.{movie}.class is invalid")
    function = _text(value["function"], f"movie_specs.{movie}.function")
    if not re.fullmatch(r"[A-Za-z0-9_]+", function):
        raise CatalogError(f"movie_specs.{movie}.function is not filename-safe")
    models = value["models"]
    if not isinstance(models, list) or len(models) != len(set(models)):
        raise CatalogError(f"movie_specs.{movie}.models must be a unique list")
    unknown_models = set(models) - set(model_aliases)
    if unknown_models:
        raise CatalogError(f"movie_specs.{movie} has unknown model(s): {sorted(unknown_models)}")
    if not isinstance(value["algorithms"], list):
        raise CatalogError(f"movie_specs.{movie}.algorithms must be a list")
    if value["frame_policy"] not in ("all", "age-valid", "paired-age-valid"):
        raise CatalogError(f"movie_specs.{movie}.frame_policy is invalid")


def load_catalog(path: Optional[PathLike] = None) -> Dict[str, Any]:
    target = Path(path).expanduser().resolve() if path else default_catalog_path().resolve()
    try:
        payload = json.loads(
            target.read_text(encoding="utf-8"),
            object_pairs_hook=_object_pairs,
            parse_constant=_invalid_constant,
        )
    except FileNotFoundError as exc:
        raise CatalogError(f"Supplementary-movie catalog was not found: {target}") from exc
    except CatalogError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CatalogError(f"Supplementary-movie catalog is invalid UTF-8 JSON: {exc}") from exc
    value = _object(payload, "catalog")
    _exact(
        value,
        ("schema_version", "output_directory", "display", "models", "version_sources", "sources", "movie_specs"),
        "catalog",
    )
    if value["schema_version"] != SCHEMA_VERSION:
        raise CatalogError(f"Unsupported catalog schema {value['schema_version']!r}")
    _relative(value["output_directory"], "output_directory")
    display = _object(value["display"], "display")
    # membrane_opacity and track_style are optional (2026-10-31); absent, the
    # renders keep the full-intensity membrane and the S3/S4 trail drawing.
    optional = tuple(key for key in _OPTIONAL_DISPLAY_FIELDS if key in display)
    _exact(
        display,
        ("contrast_percentiles", "bud_alpha_by_display_offset", "track_trail_frames", "age_overlay_max_alpha", "lossless_compression", *optional),
        "display",
    )
    if "membrane_opacity" in display and not (
        isinstance(display["membrane_opacity"], (int, float))
        and not isinstance(display["membrane_opacity"], bool)
        and 0 < float(display["membrane_opacity"]) <= 1
    ):
        raise CatalogError("display.membrane_opacity must be in (0, 1]")
    if "track_style" in display and display["track_style"] not in _TRACK_STYLES:
        raise CatalogError(f"display.track_style must be one of {list(_TRACK_STYLES)}")
    percentiles = display["contrast_percentiles"]
    if not isinstance(percentiles, list) or len(percentiles) != 2 or not 0 <= float(percentiles[0]) < float(percentiles[1]) <= 100:
        raise CatalogError("display.contrast_percentiles must be increasing values in [0, 100]")
    alpha = display["bud_alpha_by_display_offset"]
    if alpha != [1.0, 1.0, 1.0, 0.67, 0.33]:
        raise CatalogError("display.bud_alpha_by_display_offset must preserve the approved fade")
    if display["track_trail_frames"] != 5:
        raise CatalogError("display.track_trail_frames must be 5")
    if not 0 < float(display["age_overlay_max_alpha"]) <= 1:
        raise CatalogError("display.age_overlay_max_alpha must be in (0, 1]")
    if display["lossless_compression"] != "deflate":
        raise CatalogError("display.lossless_compression must be deflate")
    models = _object(value["models"], "models")
    for alias, raw in models.items():
        _text(alias, "model alias")
        _validate_model(alias, raw)
    sources = _object(value["sources"], "sources")
    for source_id, raw in sources.items():
        _text(source_id, "source ID")
        _validate_source(source_id, raw, tuple(models))
    version_sources = _object(value["version_sources"], "version_sources")
    _exact(version_sources, ("I", "IV"), "version_sources")
    for neuron_class in ("I", "IV"):
        source_ids = version_sources[neuron_class]
        if not isinstance(source_ids, list) or len(source_ids) != 3 or len(set(source_ids)) != 3:
            raise CatalogError(f"version_sources.{neuron_class} must contain three unique sources")
        for source_id in source_ids:
            if source_id not in sources or sources[source_id]["neuron_class"] != neuron_class:
                raise CatalogError(f"version_sources.{neuron_class} references invalid source {source_id!r}")
    specs = value["movie_specs"]
    if not isinstance(specs, list) or len(specs) != 10:
        raise CatalogError("movie_specs must contain exactly S1-S10")
    for raw in specs:
        _validate_spec(raw, tuple(models))
    if [entry["movie"] for entry in specs] != list(_MOVIES):
        raise CatalogError("movie_specs must be ordered exactly S1 through S10")
    return dict(value)


def expand_candidates(catalog: Mapping[str, Any]) -> list[Dict[str, Any]]:
    """Expand the compact ten-spec matrix into the required 30 candidate rows."""
    result = []
    source_sets = catalog["version_sources"]
    for spec in catalog["movie_specs"]:
        for index, version in enumerate(_VERSIONS):
            if spec["class"] == "I+IV":
                sources = [source_sets["I"][index], source_sets["IV"][index]]
            else:
                sources = [source_sets[spec["class"]][index]]
            result.append({
                "candidate_id": f"{spec['movie']}_{version}",
                "movie": spec["movie"],
                "version": version,
                "class": spec["class"],
                "sources": sources,
                "models": list(spec["models"]),
                "algorithms": list(spec["algorithms"]),
                "frame_policy": spec["frame_policy"],
                "output_filename": f"{spec['movie']}_{spec['function']}_{version}.tif",
            })
    if len(result) != 30 or len({row["output_filename"] for row in result}) != 30:
        raise CatalogError("Expanded catalog did not produce 30 unique output filenames")
    return result


def candidate_gate(catalog: Mapping[str, Any], candidate: Mapping[str, Any]) -> Dict[str, Any]:
    unresolved = []
    included = []
    assumed = []
    evidence = []
    for source_id in candidate["sources"]:
        source = catalog["sources"][source_id]
        for alias in candidate["models"]:
            exclusion = source["model_exclusions"][alias]
            evidence.append({
                "source_id": source_id,
                "model": alias,
                "status": exclusion["status"],
                "evidence": exclusion["evidence"],
            })
            if exclusion["status"] == "unresolved":
                unresolved.append(f"{source_id}:{alias}")
            elif exclusion["status"] == "verified_included":
                included.append(f"{source_id}:{alias}")
            elif exclusion["status"] == "owner_assumed_excluded":
                assumed.append(f"{source_id}:{alias}")
    return {
        "ready": not unresolved and not included,
        "training_exclusion_status": (
            "not_applicable" if not candidate["models"] else
            "verified_included" if included else
            "unresolved" if unresolved else
            "passed_with_owner_assumption" if assumed else "passed"
        ),
        "unresolved": unresolved,
        "included": included,
        "assumed": assumed,
        "evidence": evidence,
    }


def select_candidate(catalog: Mapping[str, Any], movie: str, version: str) -> Dict[str, Any]:
    matches = [
        row for row in expand_candidates(catalog)
        if row["movie"] == movie.upper() and row["version"] == version.lower()
    ]
    if not matches:
        raise CatalogError(f"Unknown candidate {movie}_{version}")
    return matches[0]


def require_candidate_ready(catalog: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
    gate = candidate_gate(catalog, candidate)
    if gate["included"]:
        raise TrainingExclusionError(
            f"{candidate['candidate_id']}: VERIFIED INCLUDED IN PROMOTED MODEL TRAINING for "
            f"{', '.join(gate['included'])}; candidate rejected before inference or TIFF output"
        )
    if gate["unresolved"]:
        raise TrainingExclusionError(
            f"{candidate['candidate_id']}: TRAINING EXCLUSION NOT YET VERIFIED for "
            f"{', '.join(gate['unresolved'])}; no inference or TIFF output was started"
        )


def _audit_source(source_id: str, source: Mapping[str, Any], verify_hashes: bool) -> Dict[str, Any]:
    original = resolve_repository_path(source["original_source"])
    processing = resolve_repository_path(source["processing_source"])
    record: Dict[str, Any] = {
        "source_id": source_id,
        "original_exists": original.exists(),
        "processing_exists": processing.is_file(),
        "expected_sha256": source["processing_sha256"],
    }
    if not processing.is_file():
        record.update({"sha256": None, "shape": None, "dtype": None, "tiff_axes": None, "valid": False})
        return record
    with tifffile.TiffFile(str(processing)) as tif:
        series = tif.series[0]
        record["shape"] = [int(item) for item in series.shape]
        record["dtype"] = str(series.dtype)
        record["tiff_axes"] = str(series.axes)
    record["sha256"] = sha256_file(processing) if verify_hashes else None
    record["valid"] = (
        record["original_exists"]
        and record["shape"] == source["shape_tyx"]
        and record["dtype"] == source["dtype"]
        and (not verify_hashes or record["sha256"] == source["processing_sha256"])
    )
    return record


def audit_catalog(
    catalog: Optional[Mapping[str, Any]] = None,
    *,
    catalog_path: Optional[PathLike] = None,
    verify_hashes: bool = True,
) -> Dict[str, Any]:
    """Verify source TIFF headers/hashes, registry identities, and all 30 gates."""
    value = load_catalog(catalog_path) if catalog is None else dict(catalog)
    source_records = {
        source_id: _audit_source(source_id, source, verify_hashes)
        for source_id, source in value["sources"].items()
    }
    from branch.models import load_registry

    registry = load_registry()
    model_records = {}
    for alias, expected in value["models"].items():
        try:
            entry = registry.get(alias)
            valid = (
                entry.artifact_id == expected["artifact_id"]
                and entry.sha256 == expected["artifact_sha256"]
                and entry.production_alias == alias
                and entry.scientifically_promoted
                and not entry.disabled
            )
            model_records[alias] = {
                "valid": valid,
                "artifact_id": entry.artifact_id,
                "artifact_sha256": entry.sha256,
                "scientifically_promoted": entry.scientifically_promoted,
                "disabled": entry.disabled,
            }
        except Exception as exc:
            model_records[alias] = {"valid": False, "error": str(exc)}
    candidates = []
    for candidate in expand_candidates(value):
        gate = candidate_gate(value, candidate)
        sources_valid = all(source_records[source_id]["valid"] for source_id in candidate["sources"])
        models_valid = all(model_records[alias]["valid"] for alias in candidate["models"])
        candidates.append({
            **candidate,
            **gate,
            "sources_valid": sources_valid,
            "models_valid": models_valid,
            "eligible": bool(gate["ready"] and sources_valid and models_valid),
        })
    ready = sum(1 for row in candidates if row["eligible"])
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "catalog_schema_version": value["schema_version"],
        "sources": source_records,
        "models": model_records,
        "candidates": candidates,
        "summary": {
            "source_count": len(source_records),
            "valid_source_count": sum(1 for row in source_records.values() if row["valid"]),
            "model_count": len(model_records),
            "valid_model_count": sum(1 for row in model_records.values() if row["valid"]),
            "candidate_count": len(candidates),
            "eligible_candidate_count": ready,
            "blocked_candidate_count": len(candidates) - ready,
        },
    }
