"""Files of Branch.Cut: inputs read, results written with their provenance.

Inputs are read through ``branch.shared`` and never modified. A run writes
three files into one directory:

* ``neuron_structure.tif``: the ``uint8`` structure stack (1 skeleton, 2 cut,
  3 soma node), the delivered code's output name and contract;
* ``cuts.json``: every cut in the order it was made, with the value that
  selected it;
* ``manifest.json``: configuration, input and output SHA-256, library
  versions, and the SHA-256 of this package's sources. Written last, so its
  presence marks a complete run.
"""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

from branch.shared.tiff import read_tiff, sha256_file, write_tiff

from .config import CutConfig
from .contracts import PASS_KINDS, RUN_SCHEMA, CutError, CutMovieResult

PathLike = Union[str, Path]

STRUCTURE_NAME = "neuron_structure.tif"
CUTS_NAME = "cuts.json"
MANIFEST_NAME = "manifest.json"

#: The delivered files this package ports, with the SHA-256 of the copies it
#: was ported from. Recorded in every manifest; a test compares them with the
#: files when they are on disk.
LEGACY_VERSION = "2025-06-04"
LEGACY_SOURCES = {
    "neuron_structure_run_script.py":
        "567faa1e04d444fb50db8f5dbe3b6d644f64a61316c99ef3356f6efc2753c6e0",
    "tree_structure/acyclic_functions.py":
        "8d041e60623f6ce5a29e933b8cc958dcf579217f71b09344798e286380dcafd5",
    "graph_handling/graph_handling.py":
        "ccbc33545f23da2643ee7cf65ba6ee82772b77edc0b34e35275cc1db6077f160",
}

_LIBRARIES = ("numpy", "scipy", "scikit-image", "skan", "networkx", "tifffile")


class CutIOError(CutError):
    """A file Branch.Cut cannot read, or an output it refuses to overwrite."""


def read_stack(path: PathLike, what: str) -> np.ndarray:
    """Read a ``[T, Y, X]`` TIFF without changing its dtype."""
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise CutIOError(f"{what} was not found: {target}")
    array = read_tiff(target)
    if array.ndim != 3:
        raise CutIOError(f"{what} must have shape [T, Y, X], got {array.shape}: {target}")
    return array


def library_versions() -> Dict[str, str]:
    """Versions of the libraries that decide the result."""
    versions = {"python": platform.python_version()}
    for name in _LIBRARIES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def source_sha256() -> Dict[str, str]:
    """SHA-256 of every Python file of this package."""
    package = Path(__file__).resolve().parent
    return {path.name: sha256_file(path) for path in sorted(package.glob("*.py"))}


def _describe(path: Path, array: Optional[np.ndarray] = None) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"path": str(path), "sha256": sha256_file(path)}
    if array is not None:
        entry["shape"] = [int(item) for item in array.shape]
        entry["dtype"] = str(array.dtype)
    return entry


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=1, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _partial(target: Path) -> Path:
    return target.with_name(target.stem + ".partial" + target.suffix)


def run_manifest(result: CutMovieResult, inputs: Mapping[str, Mapping[str, Any]],
                 outputs: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """The ``manifest.json`` document of one run."""
    config = CutConfig.from_dict(result.config)
    return {
        "schema_version": RUN_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": config.to_dict(),
        "config_is_legacy": config.is_legacy,
        "stability_rule": "min(forward age, persistence); exact 0 read as no value (+inf)",
        "inputs": {name: dict(entry) for name, entry in inputs.items()},
        "outputs": {name: dict(entry) for name, entry in outputs.items()},
        "summary": {
            "frames": int(result.labels.shape[0]),
            "empty_frames": sum(1 for frame in result.frames if frame.empty),
            "cuts": {kind: sum(1 for cut in result.cuts if cut.pass_kind == kind)
                     for kind in PASS_KINDS},
            "frames_at_iteration_cap": [int(frame.frame) for frame in result.frames
                                        if frame.iteration_cap_reached],
        },
        "libraries": library_versions(),
        "implementation": {
            "package": "branch.cut",
            "source_sha256": source_sha256(),
            "ported_from": {"version": LEGACY_VERSION, "sha256": dict(LEGACY_SOURCES)},
        },
    }


def write_cut_result(directory: PathLike, result: CutMovieResult,
                     inputs: Optional[Mapping[str, Mapping[str, Any]]] = None,
                     overwrite: bool = False) -> Dict[str, Path]:
    """Write the three result files into ``directory``.

    ``inputs`` maps a role (``labels``, ``forward``, ``persistence``) to its
    manifest entry, as built by :func:`describe_input`. An existing result is
    never replaced unless ``overwrite`` is set. Each file is written under a
    ``.partial`` name and renamed, so an interrupted run leaves no file that
    looks complete.
    """
    root = Path(directory).expanduser().resolve()
    targets = {name: root / name for name in (STRUCTURE_NAME, CUTS_NAME, MANIFEST_NAME)}
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing and not overwrite:
        raise CutIOError(
            "refusing to overwrite " + ", ".join(existing)
            + ". Pass overwrite, or write to a new directory.")
    if result.labels.dtype != np.uint8 or result.labels.ndim != 3:
        raise CutIOError(
            f"the structure stack must be uint8 [T, Y, X], got {result.labels.dtype} "
            f"{result.labels.shape}")
    root.mkdir(parents=True, exist_ok=True)

    structure, cuts, manifest = (targets[STRUCTURE_NAME], targets[CUTS_NAME],
                                 targets[MANIFEST_NAME])
    # A stale manifest must not vouch for files that are being replaced.
    if manifest.exists():
        manifest.unlink()

    partial = _partial(structure)
    write_tiff(partial, result.labels)
    os.replace(str(partial), str(structure))

    partial = _partial(cuts)
    _write_json(partial, result.cuts_payload())
    os.replace(str(partial), str(cuts))

    outputs = {STRUCTURE_NAME: {"sha256": sha256_file(structure),
                                "shape": [int(item) for item in result.labels.shape],
                                "dtype": str(result.labels.dtype)},
               CUTS_NAME: {"sha256": sha256_file(cuts)}}
    partial = _partial(manifest)
    _write_json(partial, run_manifest(result, inputs or {}, outputs))
    os.replace(str(partial), str(manifest))
    return targets


def describe_input(path: PathLike, array: np.ndarray) -> Dict[str, Any]:
    """Manifest entry of one input file: path, SHA-256, shape and dtype."""
    return _describe(Path(path).expanduser().resolve(), array)
