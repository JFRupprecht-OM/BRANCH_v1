"""Where BRANCH finds its immutable resources and keeps its data.

BRANCH runs in two situations:

* from a source **checkout** (the editable install of the reference
  environment): resources are read from ``<checkout>/config`` and data live
  under ``<checkout>/data``, as they always have;
* as an **installed package** (a wheel or a Conda package, no checkout):
  resources are read from the copies the build placed inside the package, and
  data live under ``~/BRANCH``.

This module only answers "which situation, and where", and names the published
models archive (``MODEL_SNAPSHOT``), which the downloader and the plugin both need. It imports nothing
beyond the standard library on purpose: ``branch.models`` uses it and must not
import ``branch.shared`` (and through it the TIFF stack) after PyTorch, which
would change the import order the Windows stack relies on.
``branch.shared.paths`` builds the validated resolvers on top of it.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.resources
from pathlib import Path
from typing import Optional

#: Folder of an installed package that holds the copies of the runtime files.
PACKAGED_RESOURCE_FOLDER = "_resources"

#: Folder under the user's home that an installed package uses for its data:
#: models in ``~/BRANCH/models``, results in ``~/BRANCH/outputs``.
USER_FOLDER_NAME = "BRANCH"

#: The files an installed package needs at run time, relative to ``config/``.
#: ``setup.py`` copies exactly these into the wheel and ``MANIFEST.in`` puts
#: them in the source archive; ``tests/shared/test_resources.py`` checks that
#: the three lists agree and that nothing the registry references is missing.
RUNTIME_RESOURCES = (
    "datasets.json",
    "datasets.schema.json",
    "model_registry.json",
    "model_releases/mep_20260727_age_weighted_resnet50_v1.json",
    "model_releases/mep_20260727_age_weighted_resnet50_v1_historical_runtime_20261028.json",
    "model_releases/mep_20260727_bud_historical_resnet50_v1.json",
    "model_releases/mep_20260727_seg_skeleton_resnet50_v1.json",
    "model_releases/mep_20260727_seg_soma_2025_resnet50_v1.json",
)


@dataclass(frozen=True)
class SnapshotIdentity:
    """Everything that identifies the published archive."""

    filename: str
    url: str
    byte_size: int
    md5: str
    sha256: str
    record_url: str
    doi: str
    license_name: str
    license_url: str
    allowed_hosts: tuple


#: The models archive of the BRANCH Zenodo record. Size and MD5 are those the
#: record publishes; the SHA-256 was measured on three round trips, the last from
#: the public record on 2026-12-13 (docs/BRANCH_ZENODO_HANDOFF.md). The file name
#: ends with its first eight digits. Zenodo serves the file from its own host and
#: honours range requests (checked 2026-12-14).
MODEL_SNAPSHOT = SnapshotIdentity(
    filename="zenodo_branch_models_20261029_838a9345.zip",
    url="https://zenodo.org/records/23762033/files/zenodo_branch_models_20261029_838a9345.zip?download=1",
    byte_size=2_367_193_461,
    md5="c15c0a65d14897455bd300acbb4dda6e",
    sha256="838a9345dddbf066edc658487724dc08efc358b7354058914b8abf10fe9584d0",
    record_url="https://zenodo.org/records/23762033",
    doi="10.5281/zenodo.23762033",
    license_name="CC BY-NC 4.0",
    license_url="https://creativecommons.org/licenses/by-nc/4.0/",
    allowed_hosts=("zenodo.org",),
)


def checkout_root() -> Optional[Path]:
    """Return the source checkout this code runs from, or ``None`` when installed.

    A checkout is recognised by its layout: this file lies in
    ``<root>/src/branch/`` and ``<root>`` holds ``pyproject.toml`` and
    ``config/datasets.json``. Never the current working directory.
    """
    module = Path(__file__).resolve()
    root = module.parents[2]
    if (
        module.parents[1].name == "src"
        and (root / "pyproject.toml").is_file()
        and (root / "config" / "datasets.json").is_file()
    ):
        return root
    return None


def resource_root() -> Path:
    """Return the folder that holds the runtime resources.

    ``<checkout>/config`` in a checkout, which stays the single source;
    ``<package>/_resources`` in an installed package.
    """
    root = checkout_root()
    if root is not None:
        return root / "config"
    return Path(str(importlib.resources.files("branch"))) / PACKAGED_RESOURCE_FOLDER


def resource_path(relative: str) -> Path:
    """Return the path of one runtime resource, for example ``model_registry.json``.

    The path is returned whether or not the file exists, so that the caller's
    own "not found" message names the place that was searched.
    """
    parts = [part for part in str(relative).replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"resource name must be a relative path without '..': {relative!r}")
    return resource_root().joinpath(*parts)


def default_data_root() -> Path:
    """Return the data root used when no flag or environment variable sets one.

    ``<checkout>/data`` in a checkout; ``~/BRANCH`` for an installed package, so
    that models go to ``~/BRANCH/models`` and results to ``~/BRANCH/outputs``.
    Nothing is created here.
    """
    root = checkout_root()
    if root is not None:
        return root / "data"
    return Path.home() / USER_FOLDER_NAME
