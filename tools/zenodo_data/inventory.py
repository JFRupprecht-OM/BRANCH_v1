"""Read-only inventory of the retraining-data bundles.

Hashes every selected file, records its TIFF shape and dtype, and checks the
hashes against the per-file manifests the repository already wrote (BUD
``manifest.jsonl``, AGE ``dataset_manifest.json``).  Sources are only read;
the inventory JSON goes to an output folder outside the data root.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Optional, Union

from branch.shared.paths import resolve_dataset

from .spec import BUNDLES, Source, sources_for

PathLike = Union[str, Path]
INVENTORY_SCHEMA = "branch.zenodo-data-inventory/v1"
_CHUNK_BYTES = 8 * 1024 * 1024


class InventoryError(RuntimeError):
    """The selected files do not match the bundle specification."""


def source_directory(source: Source, data_root: Path) -> Path:
    if source.catalog_key is not None:
        return resolve_dataset(source.catalog_key, data_root=data_root)
    base = data_root.resolve().parent if source.base == "repository" else data_root.resolve()
    directory = (base / source.path).resolve()
    if base not in directory.parents or not directory.is_dir():
        raise InventoryError(f"{source.name}: {directory} is not a folder under {base}")
    return directory


def relative_source_path(directory: Path, data_root: Path) -> str:
    """Path of a source folder relative to the data root; repository sources start with ``../``."""
    return Path(os.path.relpath(directory, data_root.resolve())).as_posix()


def source_relative_path(source: Source, data_root: Path) -> str:
    return relative_source_path(source_directory(source, data_root), data_root)


def select_files(source: Source, directory: Path) -> List[Path]:
    selected = set()
    for pattern in source.patterns:
        matches = [path for path in directory.glob(pattern) if path.is_file() and not path.is_symlink()]
        if not matches:
            raise InventoryError(f"{source.name}: pattern {pattern!r} matched nothing under {directory}")
        selected.update(matches)
    files = sorted(selected, key=lambda path: path.relative_to(directory).as_posix())
    if len(files) != source.expected_files:
        raise InventoryError(f"{source.name}: expected {source.expected_files} files, found {len(files)}")
    return files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def tiff_description(path: Path) -> Optional[Dict[str, Any]]:
    if path.suffix.lower() not in (".tif", ".tiff"):
        return None
    import tifffile

    with tifffile.TiffFile(str(path)) as tiff:
        series = tiff.series[0]
        return {"shape": list(series.shape), "dtype": str(series.dtype)}


def archive_path(source: Source, relative_source: str, relative_file: str) -> str:
    relative = PurePosixPath(relative_file)
    for old, new in source.renames:
        if relative.name.startswith(old):
            relative_file = str(relative.with_name(new + relative.name[len(old):]))
    if source.archive_prefix is not None:
        return str(PurePosixPath(source.archive_prefix) / relative_file)
    if source.kind == "provenance":
        return str(PurePosixPath("provenance") / source.name / relative_file)
    return str(PurePosixPath("data") / relative_source / relative_file)


def inventory_bundle(bundle: str, data_root: PathLike) -> Dict[str, Any]:
    root = Path(data_root).expanduser().resolve()
    sources = []
    files = []
    for source in sources_for(bundle):
        directory = source_directory(source, root)
        relative_source = relative_source_path(directory, root)
        selected = select_files(source, directory)
        sources.append(
            {
                "name": source.name,
                "catalog_key": source.catalog_key,
                "source_path": relative_source,
                "kind": source.kind,
                "archive_prefix": source.archive_prefix,
                "patterns": list(source.patterns),
                "files": len(selected),
                "bytes": sum(path.stat().st_size for path in selected),
                "purpose": source.purpose,
            }
        )
        for path in selected:
            relative_file = path.relative_to(directory).as_posix()
            row = {
                "source": source.name,
                "source_file": f"{relative_source}/{relative_file}",
                "archive_path": archive_path(source, relative_source, relative_file),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            description = tiff_description(path)
            if description is not None:
                row.update(description)
            files.append(row)
    names = [row["archive_path"] for row in files]
    if len(set(names)) != len(names):
        raise InventoryError(f"{bundle}: two files map to the same archive path")
    return {
        "schema_version": INVENTORY_SCHEMA,
        "bundle": bundle,
        "sources": sources,
        "files": files,
        "file_count": len(files),
        "bytes": sum(row["bytes"] for row in files),
    }


def _by_source(inventory: Mapping[str, Any], name: str) -> Dict[str, str]:
    prefix_length = None
    rows = {}
    for row in inventory["files"]:
        if row["source"] != name:
            continue
        source = next(item for item in inventory["sources"] if item["name"] == name)
        prefix_length = len(source["source_path"]) + 1
        rows[row["source_file"][prefix_length:]] = row["sha256"]
    return rows


def cross_check(inventory: Mapping[str, Any], data_root: PathLike) -> Dict[str, Any]:
    """Compare inventory hashes with the repository's own per-file manifests."""
    root = Path(data_root).expanduser().resolve()
    bundle = inventory["bundle"]
    checks: Dict[str, Any] = {}
    if bundle == "bud":
        hashes = _by_source(inventory, "new_branch_training")
        manifest = root / "outputs/bud/exploratory/20260724T225039Z/inputs/manifest.jsonl"
        expected = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            expected[record["image_path"]] = record["input_sha256"]
            expected[record["annotation_path"]] = record["annotation_sha256"]
        checks["bud_manifest"] = _compare(hashes, expected)
    elif bundle == "age":
        hashes = _by_source(inventory, "age_training")
        manifest = root / "outputs/age/age_training/preflight/20260725T232908Z/dataset_manifest.json"
        expected = {}
        for record in json.loads(manifest.read_text(encoding="utf-8"))["records"]:
            for key, value in record.items():
                if key.endswith("_path") and isinstance(value, str) and f"{key[:-5]}_sha256" in record:
                    expected[value] = record[f"{key[:-5]}_sha256"]
        checks["age_manifest"] = _compare(hashes, expected)
    elif bundle == "seg":
        top = _by_source(inventory, "seg_default_legacy_training_data")
        rounds = skeleton_rounds(root)
        checks["rounds_are_copies_of_top_level"] = {
            name: {"files": len(files), "ok": True} for name, files in rounds.items()
        }
        legacy = {name: digest for name, digest in top.items() if name.startswith("image/")}
        catalog = {name: digest for name, digest in _by_source(inventory, "skeletonization_training").items() if name.startswith("image/")}
        checks["skeletonization_training_images_equal_legacy"] = _compare(catalog, legacy)
    elif bundle == "track":
        checks.update(track_cross_checks(inventory, root))
    elif bundle == "age_real":
        checks["d_originals_identical"] = discovery_cross_check(inventory, root)
    elif bundle == "movies":
        checks.update(movie_cross_checks(inventory, root))
    elif bundle == "cut":
        checks.update(cut_cross_checks(inventory, root))
    return checks


def _cut_wmae(folders: Mapping[str, Path]) -> Dict[str, Dict[str, Any]]:
    """The loop-opening error of each method, computed by ``branch.cut`` with its defaults."""
    from branch.cut.evaluation import evaluate_open_cycles

    report = evaluate_open_cycles(
        folders["mask"],
        {
            "age_default": (folders["age_default"], "structure"),
            "maps_2024": (folders["maps_2024"], "structure"),
            "trees": (folders["trees"], "skeleton"),
        },
    )
    return {
        label: {
            "wmae": float(method["wmae"]),
            "scored_pairs": int(method["scored_pairs"]),
            "rejected_probes": int(method["rejected_probes"]),
        }
        for label, method in report["methods"].items()
    }


def cut_cross_checks(inventory: Mapping[str, Any], root: Path) -> Dict[str, Any]:
    """The CUT benchmark: same frames everywhere, the run's own checksums, and the published error."""
    from .spec import CUT_AGE_DEFAULT_FOLDER, CUT_AGE_DEFAULT_RUN, CUT_WMAE_EXPECTED, SKELETON_LOOP

    benchmark = _by_source(inventory, "skeleton_loop_cut_benchmark")
    structures = _by_source(inventory, "cut_age_default_structures")
    dataset = next(item["source_path"] for item in inventory["sources"] if item["name"] == "skeleton_loop_cut_benchmark")
    checks: Dict[str, Any] = {}

    # The structures of the released model go next to the 2024 ones, inside the dataset folder.
    prefix = next(item["archive_prefix"] for item in inventory["sources"] if item["name"] == "cut_age_default_structures")
    checks["structures_sit_in_the_dataset_folder"] = {
        "archive_prefix": prefix,
        "ok": dataset == SKELETON_LOOP and prefix == f"data/{dataset}/{CUT_AGE_DEFAULT_FOLDER}",
    }

    # Every method holds one file for every reference frame.
    frames = sorted(name[len("mask/"):] for name in benchmark if name.startswith("mask/"))
    missing = {
        "neuron_structure_age": [f for f in frames if f"neuron_structure_age/{f}" not in benchmark],
        "trees": [f for f in frames if f"trees/{f}" not in benchmark],
        CUT_AGE_DEFAULT_FOLDER: [f for f in frames if f not in structures],
    }
    extra = sorted(set(structures) - set(frames))
    checks["one_file_per_reference_frame"] = {
        "frames": len(frames), "missing": missing, "structures_without_a_frame": extra,
        "ok": bool(frames) and not any(missing.values()) and not extra,
    }

    # The structures are the files the run recorded.
    recorded = {}
    for line in (root / CUT_AGE_DEFAULT_RUN / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition(" ")
        name = name.strip().lstrip("*")
        if name.startswith("./structure_age_default/"):
            recorded[name[len("./structure_age_default/"):]] = digest
    checks["structures_match_the_run_checksums"] = _compare(structures, recorded)

    # The published numbers come out of the selected files.
    measured = _cut_wmae({
        "mask": root / dataset / "mask",
        "maps_2024": root / dataset / "neuron_structure_age",
        "trees": root / dataset / "trees",
        "age_default": root / CUT_AGE_DEFAULT_RUN / "structure_age_default",
    })
    differ = sorted(
        label for label, expected in CUT_WMAE_EXPECTED.items()
        if label not in measured or abs(measured[label]["wmae"] - expected) > 1e-9
    )
    checks["wmae"] = {"expected": dict(CUT_WMAE_EXPECTED), "measured": measured, "differ": differ, "ok": not differ}
    return checks


def movie_cross_checks(inventory: Mapping[str, Any], root: Path) -> Dict[str, Any]:
    """The movie folder's own checksums, its manifest and its last verification
    must all list exactly the selected files with the same SHA-256."""
    import csv

    from .spec import MOVIE_DIRECTORY, MOVIE_VERIFY

    directory = root.parent / MOVIE_DIRECTORY
    prefix = relative_source_path(directory, root) + "/"
    actual = {
        row["source_file"][len(prefix):]: row["sha256"]
        for row in inventory["files"]
        if row["source_file"].startswith(prefix)
    }
    actual.pop("checksums.sha256", None)
    checks: Dict[str, Any] = {"movie_checksums": _compare(actual, _sealed_checksums(directory))}
    movies = {name: digest for name, digest in actual.items() if name.endswith(".tif")}
    with (directory / "movie_manifest.tsv").open(encoding="utf-8", newline="") as stream:
        manifest = {
            row["proposed_output_filename"]: row["output_sha256"]
            for row in csv.DictReader(stream, delimiter="\t")
            if row["output_sha256"]
        }
    checks["movie_manifest"] = _compare(movies, manifest)
    verify = json.loads((root / MOVIE_VERIFY).read_text(encoding="utf-8"))
    if verify.get("exit_code") != 0:
        raise InventoryError(f"{MOVIE_VERIFY} does not record a passing verification")
    verified = {item["filename"]: item["sha256"] for item in json.loads(verify["stdout"])["outputs"]}
    checks["movie_last_verification"] = _compare(movies, verified)
    return checks


def discovery_cross_check(inventory: Mapping[str, Any], root: Path) -> Dict[str, Any]:
    """Compare with the SHA-256 the D: discovery run recorded for the originals whose
    local copies it found byte-identical (``class: identical_local``)."""
    from .spec import DISCOVERY_HASHES

    expected: Dict[str, str] = {}
    with (root / DISCOVERY_HASHES).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("class") != "identical_local":
                continue
            for match in record.get("matches", []):
                if match.startswith("data/"):
                    expected[match[len("data/"):]] = record["sha256"]
    actual = {row["source_file"]: row["sha256"] for row in inventory["files"]}
    return _compare(actual, {name: expected.get(name) for name in actual})


def _sealed_checksums(run: Path) -> Dict[str, str]:
    rows = {}
    for line in (run / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        rows[name] = digest
    return rows


def _working_copies(run: Path) -> Dict[str, str]:
    rows = {}
    for line in (run / "working_copies.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("action") != "copied_verified":
            raise InventoryError(f"{run.name}: working copy {record.get('copy')} is not copied_verified")
        rows["working_copies/" + record["copy"].replace("\\", "/")] = record["sha256"]
    return rows


def track_cross_checks(inventory: Mapping[str, Any], root: Path) -> Dict[str, Any]:
    """Every TRACK file must match its sealed run's records: working copies their
    ``working_copies.jsonl``, everything else the run's ``checksums.sha256``, and the
    u-track tree also the run's ``tools/utrack/MANIFEST.sha256``."""
    from .spec import TRACK_RUNS, UTRACK_RUN

    checks: Dict[str, Any] = {}
    for run_path in TRACK_RUNS:
        run = root / run_path
        expected = _sealed_checksums(run)
        if (run / "working_copies.jsonl").is_file():
            expected.update(_working_copies(run))
        actual = {
            row["source_file"][len(run_path) + 1:]: row["sha256"]
            for row in inventory["files"]
            if row["source_file"].startswith(run_path + "/")
        }
        # A run's checksums.sha256 cannot list itself.
        actual.pop("checksums.sha256", None)
        checks[f"sealed_{run.name}"] = _compare(actual, {name: expected.get(name) for name in actual})
    manifest_prefix = "reference/call_utrack/"
    manifest = {}
    for line in (root / UTRACK_RUN / "tools/utrack/MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        manifest[name[len(manifest_prefix):] if name.startswith(manifest_prefix) else name] = digest
    code = {
        row["archive_path"][len("code/utrack/"):]: row["sha256"]
        for row in inventory["files"]
        if row["archive_path"].startswith("code/utrack/")
    }
    code.pop("MANIFEST.sha256", None)
    checks["utrack_code_equals_manifest"] = _compare(code, manifest)
    return checks


def skeleton_rounds(data_root: PathLike) -> Dict[str, List[str]]:
    """List the delivered first_round/second_round files, refusing any that are not
    byte-identical copies of the top-level legacy skeleton training files."""
    from .spec import SKELETON_CODE

    directory = Path(data_root).expanduser().resolve() / SKELETON_CODE / "training_data"
    rounds: Dict[str, List[str]] = {}
    for round_name in ("first_round", "second_round"):
        names = []
        for path in sorted((directory / round_name).glob("*/*")):
            relative = path.relative_to(directory / round_name).as_posix()
            original = directory / relative
            if not path.is_file() or not original.is_file() or sha256_file(path) != sha256_file(original):
                raise InventoryError(f"{round_name}/{relative} is not a copy of the top-level {relative}")
            names.append(relative)
        rounds[round_name] = names
    return rounds


def _compare(actual: Mapping[str, str], expected: Mapping[str, Optional[str]]) -> Dict[str, Any]:
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    differ = sorted(name for name in set(actual) & set(expected) if actual[name] != expected[name])
    return {
        "compared": len(set(actual) & set(expected)),
        "equal": len(set(actual) & set(expected)) - len(differ),
        "differ": differ,
        "missing_in_inventory": missing,
        "not_in_reference": extra,
        "ok": not (missing or extra or differ),
    }


def write_inventory(bundle: str, data_root: PathLike, output_dir: PathLike) -> Path:
    if bundle not in BUNDLES:
        raise InventoryError(f"Unknown bundle {bundle!r}")
    output = Path(output_dir).expanduser().resolve()
    root = Path(data_root).expanduser().resolve()
    if output == root or root in output.parents:
        raise InventoryError("The inventory must be written outside the data root")
    inventory = inventory_bundle(bundle, root)
    inventory["cross_checks"] = cross_check(inventory, root)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"inventory_{bundle}.json"
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(inventory, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return target
