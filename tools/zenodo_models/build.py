"""Build the D46 Zenodo folder of the promoted models as one reproducible ZIP.

The archive holds ``zenodo_branch_models_<YYYYMMDD>/`` with README.md, LICENSE,
SHA256SUMS.txt and ``models/<alias>/`` (model.safetensors, release_record.json,
runtime_specification.json, README.md) for every promoted alias.  Model bytes
are streamed from the verified registry cache and re-hashed while they are
written; release records are byte copies of the registry-pinned records.  The
build reads the repository and the cache and writes only into ``output_dir``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence, Union
import zipfile

from branch.models.artifact import ArtifactLimits, inspect_artifact
from branch.models.cache import cached_artifact_path, model_root as resolve_model_root, require_usable_entry
from branch.models.importing import CHECKSUM_FILE, MODEL_FILE, RELEASE_RECORD_FILE
from branch.models.promotion import load_promotion_record
from branch.models.registry import RegistryEntry, load_registry
from branch.shared.paths import repository_root

PathLike = Union[str, Path]

SIDECAR_SCHEMA = "branch.zenodo-models-snapshot/v1"
RUNTIME_SPECIFICATION_SCHEMA = "branch.zenodo-runtime-specification/v1"
PROMOTED_ALIASES = ("age-default", "bud-default", "seg-default", "seg-soma-default")
RUNTIME_BLOCKS = ("model_contract", "inference_contract", "postprocessing_contract")
EVIDENCE_BLOCKS = (
    "functional_gate",
    "functional_gate_exception",
    "historical_float_parity",
    "validation",
    "historical_reference_validation",
    "stabilized_runtime_validation",
    "historical_runtime_validation",
    "known_limits",
)
PROMOTION_DOCUMENTS = {
    "branch.seg/skeleton_segmentation": "docs/BRANCH_SEG_MODEL_PROMOTION.md",
    "branch.seg/soma_segmentation": "docs/BRANCH_SEG_SOMA_MODEL_PROMOTION.md",
    "branch.bud/historical_bud_detection": "docs/BRANCH_BUD_MODEL_PROMOTION.md",
    "branch.age/age_estimation": "docs/BRANCH_AGE_MODEL_PROMOTION.md",
}
# Owner decision 2026-10-29: the licensor is the author list of the manuscript
# (a test compares the two when BRANCH_MANUSCRIPT_TEX names the live draft).
MANUSCRIPT_TITLE = "Inference of Dendrite Dynamics: the BRANCH suite"
MANUSCRIPT_AUTHORS = (
    "Marc-Eric Perrin",
    "Yan Plotze",
    "Claire Bertet",
    "Maximilien Courgeon",
    "Thomas Lecuit",
    "Jean-François Rupprecht",
)
LICENSE_NAME = "Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
LICENSE_TEXT_FILE = Path(__file__).resolve().parent / "CC-BY-NC-4.0.txt"
# SHA-256 of https://creativecommons.org/licenses/by-nc/4.0/legalcode.txt (fetched 2026-10-29).
LICENSE_TEXT_SHA256 = "41003d4a74749c0220e33dd415042164b5a1093ed401f36277234f772d22d3d0"
_DATE = re.compile(r"^(20[0-9]{2})(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])$")
_CHUNK_BYTES = 8 * 1024 * 1024


class SnapshotBuildError(RuntimeError):
    """The snapshot could not be built from verified inputs."""


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _code_block(value: Any) -> str:
    return "```json\n" + _json_text(value) + "```\n"


def _license_text() -> bytes:
    payload = LICENSE_TEXT_FILE.read_bytes()
    if hashlib.sha256(payload).hexdigest() != LICENSE_TEXT_SHA256:
        raise SnapshotBuildError(f"{LICENSE_TEXT_FILE} does not match the pinned CC BY-NC 4.0 text")
    return payload


def copyright_line(year: int) -> str:
    return f"Copyright (c) {year} {', '.join(MANUSCRIPT_AUTHORS)} (authors of the BRANCH manuscript)"


def license_file(year: int) -> bytes:
    header = (
        f"{copyright_line(year)}\n\n"
        f"The model files, release records, runtime specifications and README files in this\n"
        f"folder are licensed under the {LICENSE_NAME}.\n"
        f"{LICENSE_URL}\n\n"
        "The full legal code follows.\n\n"
    )
    return header.encode("utf-8") + _license_text()


def runtime_specification(entry: RegistryEntry, record_path: str, record_sha256: str, record: Mapping[str, Any]) -> dict:
    blocks = {name: record[name] for name in RUNTIME_BLOCKS if name in record}
    if "inference_contract" not in blocks:
        raise SnapshotBuildError(f"Release record of {entry.artifact_id!r} has no inference_contract")
    return {
        "schema_version": RUNTIME_SPECIFICATION_SCHEMA,
        "artifact_id": entry.artifact_id,
        "artifact_version": entry.artifact_version,
        "production_alias": entry.production_alias,
        "module": entry.module,
        "role": entry.role,
        "architecture_profile": entry.architecture_profile,
        "release_record": record_path,
        "release_record_sha256": record_sha256,
        "authority": (
            "Informational copy. BRANCH takes the runtime from the repository's "
            "registry-pinned release record, never from this file."
        ),
        "blocks": blocks,
    }


def _identity_rows(entry: RegistryEntry, record_path: str) -> list[tuple[str, str]]:
    return [
        ("Production alias", f"`{entry.production_alias}`"),
        ("Artifact ID", f"`{entry.artifact_id}`"),
        ("Artifact version", entry.artifact_version),
        ("Module / role", f"`{entry.module}` / `{entry.role}`"),
        ("Architecture profile", f"`{entry.architecture_profile}`"),
        ("model.safetensors bytes", str(entry.byte_size)),
        ("model.safetensors SHA-256", f"`{entry.sha256}`"),
        ("Embedded manifest SHA-256", f"`{entry.manifest_sha256}`"),
        ("Release record (repository)", f"`config/{record_path}`"),
        ("Release record SHA-256", f"`{entry.release_record_sha256}`"),
        ("Release authorization", f"`{entry.release_authorization_id}`"),
        ("Validation run", f"`{entry.validation_run_manifest_id}`"),
    ]


def model_readme(entry: RegistryEntry, record_path: str, record: Mapping[str, Any]) -> str:
    alias = entry.production_alias
    lines = [
        f"# `{alias}`: `{entry.artifact_id}`",
        "",
        f"One of the four promoted models of the BRANCH suite ({MANUSCRIPT_TITLE}). "
        "Licence: CC BY-NC 4.0, see `../../LICENSE`.",
        "",
        "Everything below is generated from the BRANCH model registry and from the "
        "registry-pinned release record (`release_record.json`, a byte copy). Where this "
        "text and the release record differ, the release record governs.",
        "",
        "## Identity",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    lines += [f"| {name} | {value} |" for name, value in _identity_rows(entry, record_path)]
    lines += ["", "## Allowed use (registry)", "", entry.allowed_use, ""]
    lines += [
        "## Runtime",
        "",
        "BRANCH reads the runtime from the repository's release record "
        f"(`config/{record_path}`), never from this folder. `runtime_specification.json` "
        "copies the record's model, inference and post-processing contracts for reference.",
        "",
    ]
    profile = record.get("inference_contract", {}).get("runtime_profile")
    if profile:
        lines += [f"Runtime profile of record: `{profile}`.", ""]
    for name in ("provenance", "conversion"):
        if name in record:
            lines += [f"## {name.capitalize()} (release record `{name}`)", "", _code_block(record[name])]
    present = [name for name in EVIDENCE_BLOCKS if name in record]
    if present:
        lines += ["## Validation evidence (verbatim from the release record)", ""]
        for name in present:
            lines += [f"### `{name}`", "", _code_block(record[name])]
    risks = record.get("remaining_risks")
    if risks:
        lines += ["## Remaining risks and limits (verbatim from the release record)", ""]
        lines += [f"- {risk}" for risk in risks]
        lines.append("")
    publication = record.get("publication", {})
    lines += [
        "## Publication status written in the release record",
        "",
        "The release record is frozen as of promotion and is copied unchanged. Its "
        "`publication` block still reads as follows; it describes the state when the "
        "record was frozen. This folder is a private, unpublished Zenodo draft "
        "snapshot, and the registry download URL of this model remains unset.",
        "",
        _code_block(publication),
    ]
    document = PROMOTION_DOCUMENTS.get(f"{entry.module}/{entry.role}")
    lines += [
        "## How to install and run",
        "",
        "From a BRANCH checkout in the `branch` environment:",
        "",
        "```powershell",
        "python -m branch.models import-snapshot <path-to-snapshot.zip-or-folder>",
        f"python -m branch.models verify {alias}",
        "```",
        "",
        "`import-snapshot` checks every file against `SHA256SUMS.txt`, the release record "
        "against the registry-pinned SHA-256, and the model bytes against the registry "
        "before it installs them into the content-addressed model cache. The BRANCH "
        f"module CLIs and the Napari plugin then resolve `{alias}` from that cache.",
    ]
    if document:
        lines += ["", f"Promotion decision and limits in detail: `{document}` in the BRANCH repository."]
    return "\n".join(lines) + "\n"


def top_readme(
    top: str,
    rows: Sequence[RegistryEntry],
    year: int,
) -> str:
    lines = [
        f"# BRANCH promoted models: snapshot `{top}`",
        "",
        f"The four promoted neural-network models of the BRANCH suite ({MANUSCRIPT_TITLE}; "
        f"{', '.join(MANUSCRIPT_AUTHORS)}), exported from the BRANCH model registry "
        "(`config/model_registry.json`). Each model is a safetensors file with an embedded, "
        "hash-pinned manifest, accompanied by its release record, its runtime specification "
        "and a model card.",
        "",
        "| Alias | Module / role | Artifact ID | Bytes | SHA-256 |",
        "|---|---|---|---|---|",
    ]
    for entry in rows:
        lines.append(
            f"| `{entry.production_alias}` | `{entry.module}` / `{entry.role}` | "
            f"`{entry.artifact_id}` | {entry.byte_size} | `{entry.sha256}` |"
        )
    lines += [
        "",
        "## Licence",
        "",
        f"{copyright_line(year)}.",
        "",
        f"Licensed under the {LICENSE_NAME}, {LICENSE_URL}. The full legal code is in `LICENSE`.",
        "",
        "## Status",
        "",
        "This snapshot is stored in a private, unpublished Zenodo draft. It is not a published "
        "release, and the BRANCH registry has no download URL for these models. The release "
        "records are copied unchanged as frozen at promotion, so their `publication` blocks "
        "still say that the Zenodo folder is not yet prepared and that remote publication is "
        "owner-blocked; read them as the state at freezing.",
        "",
        "## Layout",
        "",
        "```text",
        f"{top}/",
        "  README.md",
        "  LICENSE",
        f"  {CHECKSUM_FILE}",
        "  models/<alias>/",
        f"    {MODEL_FILE}",
        f"    {RELEASE_RECORD_FILE}",
        "    runtime_specification.json",
        "    README.md",
        "```",
        "",
        "## Verify the checksums",
        "",
        f"`{CHECKSUM_FILE}` lists the SHA-256 of every other file, relative to this folder. "
        "Run one of these from inside the folder; each must report no mismatch.",
        "",
        "```powershell",
        f"Get-Content {CHECKSUM_FILE} | ForEach-Object {{ $hash, $name = $_ -split '  ', 2; "
        "if ((Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash.ToLower() -ne $hash) { \"MISMATCH $name\" } }",
        "```",
        "",
        "```bash",
        f"sha256sum --check {CHECKSUM_FILE}",
        "```",
        "",
        "## Install into BRANCH",
        "",
        "From a BRANCH checkout in the `branch` environment (the ZIP need not be extracted):",
        "",
        "```powershell",
        "python -m branch.models import-snapshot <path-to-snapshot.zip-or-folder>",
    ]
    lines += [f"python -m branch.models verify {entry.production_alias}" for entry in rows]
    lines += [
        "```",
        "",
        "Each model folder's `README.md` gives its provenance, validation evidence and limits, "
        "copied from its release record.",
    ]
    return "\n".join(lines) + "\n"


def _checksums_text(digests: Mapping[str, str]) -> bytes:
    return "".join(f"{digests[name]}  {name}\n" for name in sorted(digests)).encode("utf-8")


def _zip_info(name: str, date_time: tuple[int, int, int, int, int, int], size: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=date_time)
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 0
    info.create_version = 45
    info.extract_version = 45
    info.external_attr = 0
    info.file_size = size
    return info


def _write_stream_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    source: Path,
    entry: RegistryEntry,
) -> None:
    digest = hashlib.sha256()
    written = 0
    with source.open("rb") as reader, archive.open(info, "w", force_zip64=True) as writer:
        for block in iter(lambda: reader.read(_CHUNK_BYTES), b""):
            written += len(block)
            if written > entry.byte_size:
                raise SnapshotBuildError(f"Cached model of {entry.artifact_id!r} grew while archiving")
            digest.update(block)
            writer.write(block)
    if written != entry.byte_size or digest.hexdigest() != entry.sha256:
        raise SnapshotBuildError(
            f"Cached model of {entry.artifact_id!r} changed while archiving; nothing was published"
        )


def _file_digests(path: Path) -> tuple[str, str, int]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            sha256.update(block)
            md5.update(block)
            size += len(block)
    return sha256.hexdigest(), md5.hexdigest(), size


def build_snapshot(
    output_dir: PathLike,
    *,
    release_date: str,
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
    aliases: Sequence[str] = PROMOTED_ALIASES,
) -> dict:
    """Write ``zenodo_branch_models_<date>_<sha8>.zip`` and its JSON sidecar."""
    match = _DATE.fullmatch(release_date)
    if match is None:
        raise SnapshotBuildError("release_date must be YYYYMMDD")
    year, month, day = (int(part) for part in match.groups())
    datetime(year, month, day)
    date_time = (year, month, day, 0, 0, 0)
    top = f"zenodo_branch_models_{release_date}"
    if not aliases or len(set(aliases)) != len(aliases):
        raise SnapshotBuildError("aliases must be a non-empty list without repeats")
    output = Path(output_dir).expanduser().resolve()
    for protected in {
        (repository_root() / "data" / "models").resolve(),
        resolve_model_root(model_root),
    }:
        if output == protected or protected in output.parents:
            raise SnapshotBuildError(f"Refusing to write a snapshot inside the model cache {protected}")
    output.mkdir(parents=True, exist_ok=True)

    registry = load_registry(registry_path)
    models = []
    for alias in sorted(aliases):
        entry = require_usable_entry(registry, alias)
        if entry.production_alias != alias or not entry.scientifically_promoted:
            raise SnapshotBuildError(f"{alias!r} is not a scientifically promoted production alias")
        promotion = load_promotion_record(alias, registry_path=registry.path)
        record_bytes = promotion.path.read_bytes()
        if hashlib.sha256(record_bytes).hexdigest() != entry.release_record_sha256:
            raise SnapshotBuildError(f"Release record of {alias!r} changed after validation")
        source = cached_artifact_path(entry, model_root)
        verified = inspect_artifact(
            source,
            expectation=entry.expectation,
            limits=ArtifactLimits(maximum_total_bytes=entry.byte_size),
            load_tensors=False,
        )
        if not verified.manifest["conversion"]["converter_clean"]:
            raise SnapshotBuildError(f"Cached model of {alias!r} came from a dirty converter tree")
        models.append((entry, promotion, record_bytes, source))

    small: dict[str, bytes] = {
        "README.md": top_readme(top, [item[0] for item in models], year).encode("utf-8"),
        "LICENSE": license_file(year),
    }
    digests: dict[str, str] = {}
    for entry, promotion, record_bytes, _ in models:
        base = f"models/{entry.production_alias}"
        record_path = entry.release_record
        small[f"{base}/{RELEASE_RECORD_FILE}"] = record_bytes
        small[f"{base}/runtime_specification.json"] = _json_text(
            runtime_specification(entry, record_path, promotion.sha256, promotion.record)
        ).encode("utf-8")
        small[f"{base}/README.md"] = model_readme(entry, record_path, promotion.record).encode("utf-8")
        digests[f"{base}/{MODEL_FILE}"] = entry.sha256
    for name, payload in small.items():
        digests[name] = hashlib.sha256(payload).hexdigest()
    small[CHECKSUM_FILE] = _checksums_text(digests)

    partial = output / f".{top}.zip.partial"
    members = []
    with partial.open("xb") as handle:
        try:
            with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                large = {f"models/{entry.production_alias}/{MODEL_FILE}": (entry, source) for entry, _, _, source in models}
                for name in sorted(set(small) | set(large)):
                    arcname = f"{top}/{name}"
                    if name in large:
                        entry, source = large[name]
                        _write_stream_member(archive, _zip_info(arcname, date_time, entry.byte_size), source, entry)
                        members.append({"path": name, "bytes": entry.byte_size, "sha256": entry.sha256})
                    else:
                        payload = small[name]
                        archive.writestr(_zip_info(arcname, date_time, len(payload)), payload)
                        members.append(
                            {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                        )
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            partial.unlink(missing_ok=True)
            raise
    sha256, md5, size = _file_digests(partial)
    final = output / f"{top}_{sha256[:8]}.zip"
    sidecar = output / f"{final.name}.json"
    if final.exists() or sidecar.exists():
        partial.unlink()
        raise SnapshotBuildError(f"{final} already exists; it was not overwritten")
    os.replace(partial, final)
    payload = {
        "schema_version": SIDECAR_SCHEMA,
        "zip_name": final.name,
        "top_folder": top,
        "release_date": release_date,
        "bytes": size,
        "sha256": sha256,
        "md5": md5,
        "registry_sha256": hashlib.sha256(registry.path.read_bytes()).hexdigest(),
        "aliases": [entry.production_alias for entry, _, _, _ in models],
        "members": members,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "reproducibility": "Same inputs, release date and Python minor version give the same ZIP bytes.",
    }
    with sidecar.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(_json_text(payload))
    payload["zip_path"] = str(final)
    payload["sidecar_path"] = str(sidecar)
    return payload
