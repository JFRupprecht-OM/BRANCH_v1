"""Resolve BRANCH data paths independently of the current working directory.

This is a package-local adaptation of ``reference/common/data_paths.py``.  It
keeps the validated catalog and output policy available without importing the
immutable reference tree at runtime.
"""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable, Mapping, Optional, Union

from branch.locations import checkout_root, default_data_root, resource_path

PathLike = Union[os.PathLike, str]


class DataPathError(ValueError):
    """A requested path is missing, ambiguous, or escapes its root."""


class CatalogError(DataPathError):
    """The tracked dataset catalog is malformed."""


def repository_root() -> Path:
    """Return the repository root derived from this module, never the CWD.

    Meaningful in a source checkout only. In an installed package there is no
    repository and the value is merely the folder above the package: nothing
    may be read from or written to it. Code that can run from an installed
    package uses :func:`default_data_root` and ``branch.locations.resource_path``;
    code that needs the source tree calls :func:`require_checkout`.
    """
    return Path(__file__).resolve().parents[3]


def require_checkout(purpose: str) -> Path:
    """Return the checkout root, or explain that ``purpose`` needs one."""
    root = checkout_root()
    if root is None:
        raise DataPathError(
            f"{purpose} needs a BRANCH source checkout (its config/ folder and Git history); "
            "this is an installed package. Clone the repository and use the reference "
            "environment for this command."
        )
    return root


def _relative_parts(value: str, label: str) -> tuple:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{label} must be a non-empty relative path or null")
    windows = PureWindowsPath(value)
    posix = PurePosixPath(value.replace("\\", "/"))
    if windows.is_absolute() or windows.drive or posix.is_absolute():
        raise CatalogError(f"{label} must be relative, got {value!r}")
    parts = tuple(part for part in posix.parts if part not in ("", "."))
    if not parts or ".." in parts:
        raise CatalogError(f"{label} must not contain '..': {value!r}")
    return parts


def _join_beneath(root: Path, value: str, label: str) -> Path:
    candidate = root.joinpath(*_relative_parts(value, label)).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise DataPathError(f"{label} escapes its configured root: {value!r}") from exc
    return candidate


def load_catalog(catalog_path: Optional[PathLike] = None) -> dict:
    """Load and validate the dataset catalog.

    ``config/datasets.json`` in a checkout; the copy shipped inside the package
    otherwise.
    """
    path = Path(catalog_path).expanduser() if catalog_path else resource_path("datasets.json")
    try:
        with path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except FileNotFoundError as exc:
        raise CatalogError(f"Dataset catalog not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CatalogError(f"Invalid JSON in dataset catalog {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise CatalogError(f"Catalog {path} must be a version 1 JSON object")
    unknown = set(raw) - {"version", "datasets", "models"}
    if unknown:
        raise CatalogError(f"Catalog {path} has unknown fields: {', '.join(sorted(unknown))}")
    for section in ("datasets", "models"):
        values = raw.get(section)
        if not isinstance(values, dict):
            raise CatalogError(f"Catalog {path} field {section!r} must be an object")
        for key, value in values.items():
            if not isinstance(key, str) or not key:
                raise CatalogError(f"Catalog {path} contains an invalid {section} key")
            if value is not None:
                _relative_parts(value, f"{section}.{key}")
    return raw


def _root(explicit: Optional[PathLike], env_name: str, default: Path) -> Path:
    value = explicit if explicit is not None else os.environ.get(env_name)
    return Path(value).expanduser().resolve() if value else default.resolve()


def resolve_dataset(key: str, data_root: Optional[PathLike] = None, required: Iterable[str] = ()) -> Path:
    """Resolve an existing catalog dataset and validate required children."""
    datasets: Mapping[str, Optional[str]] = load_catalog()["datasets"]
    if key not in datasets:
        raise DataPathError(f"Unknown dataset key {key!r}; choose one of: {', '.join(sorted(datasets))}")
    value = datasets[key]
    if value is None:
        raise DataPathError(f"Dataset {key!r} is cataloged but not provisioned")
    root = _root(data_root, "VALIDATION_DATA_ROOT", default_data_root())
    path = _join_beneath(root, value, f"dataset {key!r}")
    if not path.is_dir():
        raise DataPathError(f"Dataset {key!r} was not found at {path}")
    missing = [item for item in required if not _join_beneath(path, item, f"required path for dataset {key!r}").exists()]
    if missing:
        raise DataPathError(f"Dataset {key!r} is missing required path(s): {', '.join(map(repr, missing))} (under {path})")
    return path


def resolve_checkpoint(model_directory: PathLike) -> Path:
    """Return the only supported checkpoint in a model directory."""
    directory = Path(model_directory).expanduser().resolve()
    present = [directory / name for name in ("model.pth", "states_dicts.pth") if (directory / name).is_file()]
    if len(present) == 1:
        return present[0]
    if not present:
        raise DataPathError(
            f"No checkpoint found for model at {directory}; expected exactly one of model.pth or states_dicts.pth"
        )
    raise DataPathError(f"Ambiguous model at {directory}; both model.pth and states_dicts.pth are present")


def resolve_model(key: str, data_root: Optional[PathLike] = None, required_checkpoint: bool = True) -> Path:
    """Resolve a catalog model directory, optionally requiring its checkpoint."""
    models: Mapping[str, Optional[str]] = load_catalog()["models"]
    if key not in models:
        raise DataPathError(f"Unknown model key {key!r}; choose one of: {', '.join(sorted(models))}")
    data = _root(data_root, "VALIDATION_DATA_ROOT", default_data_root())
    model_root = _root(None, "VALIDATION_MODEL_ROOT", data / "models")
    value = models[key]
    directory = _join_beneath(data, value, f"model {key!r}") if value is not None else _join_beneath(model_root, key, f"model {key!r}")
    if required_checkpoint:
        resolve_checkpoint(directory)
    return directory


def resolve_output(workflow: str, dataset_key: str, relative_path: str = "", output_root: Optional[PathLike] = None) -> Path:
    """Resolve and create a path below the configured output root.

    Without a flag or ``VALIDATION_OUTPUT_ROOT`` the root is ``<checkout>/data/outputs``
    in a checkout and ``~/BRANCH/outputs`` for an installed package.
    """
    root = _root(output_root, "VALIDATION_OUTPUT_ROOT", default_data_root() / "outputs")
    base = _join_beneath(root, f"{workflow}/{dataset_key}", "output workflow")
    path = _join_beneath(base, relative_path, "output relative path") if relative_path else base
    (path.parent if relative_path and path.suffix else path).mkdir(parents=True, exist_ok=True)
    return path


def safe_child(root: PathLike, relative_path: str) -> Path:
    """Resolve a user-provided relative filename beneath an established root."""
    return _join_beneath(Path(root).resolve(), relative_path, "relative file path")
