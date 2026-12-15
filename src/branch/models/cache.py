"""Exact content-addressed cache resolution for registered artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional, Union

from branch.locations import default_data_root

from .artifact import ArtifactLimits, VerifiedArtifact, inspect_artifact
from .errors import RegistryError
from .registry import ModelRegistry, RegistryEntry, load_registry

PathLike = Union[str, Path]


@dataclass(frozen=True)
class ResolvedArtifact:
    entry: RegistryEntry
    path: Path


def model_root(explicit: Optional[PathLike] = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    configured = os.environ.get("VALIDATION_MODEL_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    data_root = os.environ.get("VALIDATION_DATA_ROOT")
    if data_root:
        return (Path(data_root).expanduser().resolve() / "models").resolve()
    # <checkout>/data/models in a checkout, ~/BRANCH/models for an installed package.
    return (default_data_root() / "models").resolve()


def cache_directory(entry: RegistryEntry, root: Optional[PathLike] = None) -> Path:
    return model_root(root) / "registry" / entry.artifact_id / entry.sha256


def cached_artifact_path(entry: RegistryEntry, root: Optional[PathLike] = None) -> Path:
    return cache_directory(entry, root) / "model.safetensors"


def require_usable_entry(registry: ModelRegistry, artifact_id_or_alias: str) -> RegistryEntry:
    entry = registry.get(artifact_id_or_alias)
    if not entry.registered:
        raise RegistryError(
            f"Artifact {entry.artifact_id!r} is not registered for cache resolution or fetching"
        )
    if entry.disabled:
        raise RegistryError(f"Artifact {entry.artifact_id!r} is disabled by registry policy")
    if not entry.conversion_validated:
        raise RegistryError(
            f"Artifact {entry.artifact_id!r} has not passed conversion validation"
        )
    return entry


def resolve_cached_artifact(
    artifact_id: str,
    *,
    registry_path: Optional[PathLike] = None,
    root: Optional[PathLike] = None,
    limits: Optional[ArtifactLimits] = None,
    load_tensors: bool = False,
) -> tuple[ResolvedArtifact, VerifiedArtifact]:
    """Resolve only the registry-pinned digest and verify it on every call."""
    registry = load_registry(registry_path)
    entry = require_usable_entry(registry, artifact_id)
    path = cached_artifact_path(entry, root)
    if not path.is_file():
        raise RegistryError(
            f"Artifact {entry.artifact_id!r} is not cached at {path}; install the models of "
            "the Zenodo record (https://doi.org/10.5281/zenodo.23762033) with "
            "`python -m branch.models download-snapshot`, or with Get models... in the napari "
            "plugin"
        )
    verified = inspect_artifact(
        path,
        expectation=entry.expectation,
        limits=limits,
        load_tensors=load_tensors,
    )
    if not verified.manifest["conversion"]["converter_clean"]:
        raise RegistryError(
            f"Artifact {entry.artifact_id!r} was produced from a dirty converter tree and cannot be "
            "resolved from the registered cache"
        )
    return ResolvedArtifact(entry=entry, path=path), verified
