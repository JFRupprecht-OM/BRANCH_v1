"""Independent read-only verification of a published movie bundle."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import tifffile

from .catalog import (
    candidate_gate,
    CatalogError,
    expand_candidates,
    load_catalog,
    sha256_file,
)
from .provenance import MANIFEST_FIELDS, output_directory
from .render import ContrastTransform, display_membrane
from .workflow import load_membrane


class OutputVerificationError(CatalogError):
    """The release bundle disagrees with its frozen provenance."""


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise OutputVerificationError(f"Missing provenance file: {path}") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise OutputVerificationError(f"Invalid provenance JSON {path}: {exc}") from exc


def _manifest(path: Path) -> list[Dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            rows = list(reader)
            fields = tuple(reader.fieldnames or ())
    except FileNotFoundError as exc:
        raise OutputVerificationError(f"Missing movie manifest: {path}") from exc
    if fields != MANIFEST_FIELDS:
        raise OutputVerificationError("movie_manifest.tsv has an unexpected schema")
    if len(rows) != 30:
        raise OutputVerificationError(f"Expected 30 manifest rows, found {len(rows)}")
    return rows


def _checksum_records(path: Path) -> Dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise OutputVerificationError(f"Missing checksum manifest: {path}") from exc
    records: Dict[str, str] = {}
    for line in lines:
        digest, separator, name = line.partition("  ")
        if not separator or len(digest) != 64 or not name or name in records:
            raise OutputVerificationError(f"Malformed checksum line: {line!r}")
        records[name] = digest
    return records


def _verify_checksums(directory: Path) -> None:
    recorded = _checksum_records(directory / "checksums.sha256")
    files = {
        path.name: path
        for path in directory.iterdir()
        if path.is_file() and path.name != "checksums.sha256"
    }
    if set(recorded) != set(files):
        raise OutputVerificationError(
            "checksums.sha256 does not enumerate every release file exactly once"
        )
    for name, path in files.items():
        if sha256_file(path) != recorded[name]:
            raise OutputVerificationError(f"Release checksum mismatch: {name}")


def _verify_generator_sources(directory: Path, rows: list[Mapping[str, str]]) -> None:
    paths = [
        directory / "generator_sources.json",
        *sorted(directory.glob("generator_sources_*.json")),
    ]
    inventories: Dict[str, Path] = {}
    for path in paths:
        inventory = _json(path)
        if inventory.get("schema_version") != "branch.supplementary-movies.generator-sources/v1":
            raise OutputVerificationError(f"Unsupported generator source inventory: {path.name}")
        digest = sha256_file(path)
        expected_name = f"generator_sources_{digest}.json"
        if path.name != "generator_sources.json" and path.name != expected_name:
            raise OutputVerificationError(
                f"Content-addressed generator inventory has the wrong name: {path.name}"
            )
        inventories[digest] = path
    referenced = {row["generator_sources_sha256"] for row in rows}
    missing = sorted(referenced - set(inventories))
    if missing:
        raise OutputVerificationError(
            f"Manifest references missing generator-source inventories: {missing}"
        )


def _verify_raw_pixels(
    path: Path,
    source: Mapping[str, Any],
    transform_record: Mapping[str, Any],
) -> list[int]:
    membrane = load_membrane(source)
    transform = ContrastTransform(
        low=float(transform_record["low"]),
        high=float(transform_record["high"]),
        low_percentile=float(transform_record["low_percentile"]),
        high_percentile=float(transform_record["high_percentile"]),
    )
    samples = sorted({0, membrane.shape[0] // 2, membrane.shape[0] - 1})
    with tifffile.TiffFile(path) as tif:
        for index in samples:
            stored = tif.pages[index].asarray()
            expected = display_membrane(membrane[index], transform)
            if not np.array_equal(stored, expected):
                raise OutputVerificationError(
                    f"{path.name} frame {index} is not the declared membrane transform"
                )
    return samples


def verify_output_bundle(
    catalog: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify hashes, TIFF contracts, timing, and raw membrane reproduction."""
    value = load_catalog() if catalog is None else dict(catalog)
    directory = output_directory(value)
    if not directory.is_dir():
        raise OutputVerificationError(f"Movie output directory is missing: {directory}")
    partials = sorted(path.name for path in directory.iterdir() if ".partial" in path.name)
    if partials:
        raise OutputVerificationError(f"Partial outputs remain: {partials}")
    if _json(directory / "catalog_snapshot.json") != value:
        raise OutputVerificationError("Current catalog differs from the frozen snapshot")
    audit = _json(directory / "audit_report.json")
    summary = audit["summary"]
    if (
        summary["candidate_count"] != 30
        or summary["eligible_candidate_count"] + summary["blocked_candidate_count"] != 30
    ):
        raise OutputVerificationError("Frozen audit candidate counts are inconsistent")

    rows = _manifest(directory / "movie_manifest.tsv")
    _verify_generator_sources(directory, rows)
    candidates = {
        candidate["candidate_id"]: candidate
        for candidate in expand_candidates(value)
    }
    generated = [
        row for row in rows
        if row["candidate_status"] == "generated_unreviewed"
    ]
    for row in generated:
        candidate_id = f"{row['movie_id']}_{row['version']}"
        if not candidate_gate(value, candidates[candidate_id])["ready"]:
            raise OutputVerificationError(
                f"Generated candidate does not pass its training-exclusion gate: {candidate_id}"
            )
    expected_tiffs = {row["proposed_output_filename"] for row in generated}
    actual_tiffs = {path.name for path in directory.glob("*.tif")}
    if actual_tiffs != expected_tiffs:
        raise OutputVerificationError("Generated TIFF set disagrees with the manifest")
    output_records = []
    for row in generated:
        candidate_id = f"{row['movie_id']}_{row['version']}"
        candidate = candidates[candidate_id]
        path = directory / row["proposed_output_filename"]
        if sha256_file(path) != row["output_sha256"]:
            raise OutputVerificationError(f"Manifest SHA-256 mismatch: {path.name}")
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            metadata = tif.imagej_metadata or {}
            shape = tuple(int(item) for item in series.shape)
            axes = str(series.axes)
            dtype = str(series.dtype)
            photometric = tif.pages[0].photometric.name
            compression = tif.pages[0].compression.name
            is_imagej = bool(tif.is_imagej)
            is_bigtiff = bool(tif.is_bigtiff)
        overlay = row["output_axes"] == "TYXS"
        expected_shape = (
            int(row["output_frame_count"]),
            int(row["output_height"]),
            int(row["output_width"]),
        ) + ((3,) if overlay else ())
        if shape != expected_shape or axes != row["output_axes"] or dtype != "uint8":
            raise OutputVerificationError(f"TIFF array contract mismatch: {path.name}")
        expected_photometric = "RGB" if overlay else "MINISBLACK"
        if photometric != expected_photometric or compression != "DEFLATE":
            raise OutputVerificationError(f"TIFF encoding contract mismatch: {path.name}")
        if is_imagej == is_bigtiff:
            raise OutputVerificationError(f"Unexpected TIFF container mode: {path.name}")
        source = value["sources"][candidate["sources"][0]]
        expected_interval = float(source["frame_interval_s"])
        if not np.isclose(float(metadata.get("finterval", np.nan)), expected_interval):
            raise OutputVerificationError(f"TIFF frame interval mismatch: {path.name}")
        transform = json.loads(row["contrast_limits_json"])
        samples = (
            [] if overlay
            else _verify_raw_pixels(path, source, transform)
        )
        output_records.append({
            "filename": path.name,
            "sha256": row["output_sha256"],
            "shape": list(shape),
            "axes": axes,
            "finterval_s": float(metadata["finterval"]),
            "sampled_frames_exact": samples,
        })
    _verify_checksums(directory)
    return {
        "schema_version": "branch.supplementary-movies.output-verification/v1",
        "directory": str(directory),
        "verified_output_count": len(output_records),
        "outputs": output_records,
        "blocked_output_count": summary["blocked_candidate_count"],
        "ungenerated_output_count": 30 - len(output_records),
        "status": "automated_release_checks_passed_scientific_qc_pending",
    }


def main() -> int:
    try:
        print(json.dumps(verify_output_bundle(), sort_keys=True, indent=2))
        return 0
    except (CatalogError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
