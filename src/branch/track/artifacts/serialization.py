"""Strict file boundaries and atomic export for Branch.Track.

Writes are atomic (temporary file plus ``os.replace``) and every output is
hashed, following ``branch/bud/io.py``. Reads are strict about dtype and column
order, because those are compatibility invariants: the legacy ``.npz`` layout
``[track_id, frame, row, column]`` in float64 is also napari's ``Tracks``
layout, and the legacy label stacks are ``int32``.

The ``int32`` is not cosmetic. The reference wrote ``np.zeros(shape, dtype=int)``
which is ``int32`` on Windows and ``int64`` on Linux; the packaged files are
``int32``, so a bit-exactness criterion cannot rest on the platform default.

No networkx, no skan, no torch.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

from ..contracts import (
    BRANCHES_SCHEMA,
    DETECTIONS_SCHEMA,
    Detection,
    LINKS_SCHEMA,
    Link,
    RUN_SCHEMA,
    SequenceMetadata,
    TRAJECTORIES_SCHEMA,
    TrackResult,
    TrackedBranch,
    Trajectory,
)

PathLike = Union[str, Path]

#: Label stacks are written as int32 -- see the module docstring.
LABEL_DTYPE = np.int32

#: The legacy track table: 4 float64 columns, [track_id, frame, row, column].
TRACK_COLUMNS = 4

#: The five historical columns of ``length_over_time.csv``, in order. Derived
#: columns never join them -- plan section A.8 declares this layout compatible.
CSV_COLUMNS = ("time", "length", "angle", "surrounding", "is_contact")

#: Rendered stack -> the dtype the packaged artifact carries. ``tips`` and
#: ``roots`` came from ``np.zeros(shape, dtype=int)`` on Windows; the branch
#: trajectory mask was written ``uint16`` outright.
RENDER_DTYPES = {"tips": np.int32, "roots": np.int32,
                 "tracked_trajectories": np.uint16}

#: The one legacy alias, written beside the canonical name under
#: ``legacy_filenames``.
LEGACY_ALIASES = {"tracked_trajectories": "flowtrack_tracked_trajectories.tif"}

#: Written artifact -> the trajectory kind it holds.
#:
#: ``junctions`` maps to ``basis`` deliberately: the reference tracks branch
#: bases and stores them under that filename. Every kind named here must be one
#: the pipeline actually produces, which
#: ``tests/track/test_io.py::WriterPipelineContractTests`` asserts against
#: ``track_graphs`` output rather than against a hand-built fixture.
ARTIFACT_TABLE_KINDS = {"tips": "tip", "junctions": "basis"}


class TrackIOError(ValueError):
    """Raised for a malformed or unreadable Branch.Track artifact."""


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, write) -> Path:
    """Write via a temporary file in the same directory, then replace.

    Same directory so ``os.replace`` stays on one filesystem and is atomic. A
    half-written result is never visible under the final name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=path.suffix + ".tmp")
    os.close(handle)
    temporary_path = Path(temporary)
    try:
        write(temporary_path)
        os.replace(str(temporary_path), str(path))
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def write_json(path: PathLike, payload: Mapping[str, Any]) -> Path:
    target = Path(path).expanduser()

    def _write(temporary: Path) -> None:
        temporary.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                             encoding="utf-8")

    return _atomic_write(target, _write)


def read_json(path: PathLike) -> Dict[str, Any]:
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise TrackIOError(f"file was not found: {target}")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TrackIOError(f"{target} is not valid JSON: {exc}") from exc


def write_track_table(path: PathLike, table: np.ndarray) -> Path:
    """Write the legacy ``.npz`` with its single ``track`` array."""
    array = np.asarray(table, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != TRACK_COLUMNS:
        raise TrackIOError(
            f"a track table is (N, {TRACK_COLUMNS}) [track_id, frame, row, column]; "
            f"got shape {array.shape}")
    target = Path(path).expanduser()

    def _write(temporary: Path) -> None:
        with temporary.open("wb") as stream:
            np.savez(stream, track=array)

    return _atomic_write(target, _write)


def read_track_table(path: PathLike) -> np.ndarray:
    """Read a legacy or canonical ``.npz`` track table."""
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise TrackIOError(f"track table was not found: {target}")
    with np.load(str(target)) as payload:
        if "track" not in payload:
            raise TrackIOError(
                f"{target} has no 'track' array; found {sorted(payload.files)}")
        array = np.asarray(payload["track"], dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != TRACK_COLUMNS:
        raise TrackIOError(
            f"{target} holds shape {array.shape}; expected (N, {TRACK_COLUMNS})")
    return array


def write_label_stack(path: PathLike, stack: np.ndarray,
                      *, dtype: Optional[np.dtype] = None) -> Path:
    """Write an integer label stack, matching the packaged artifacts.

    ``dtype`` defaults to ``int32`` -- what ``np.zeros(shape, dtype=int)`` meant
    on the Windows machine that produced ``tips.tif`` and ``roots.tif``. The
    branch rasters are ``uint16`` instead, because ``extract_branches`` says so
    outright, so they pass it explicitly. One dtype for all four would fail
    bit-exactness on one pair or the other.
    """
    import tifffile

    array = np.asarray(stack)
    if array.ndim != 3:
        raise TrackIOError(f"a label stack is (time, row, column); got shape {array.shape}")
    if array.dtype.kind not in "ui":
        raise TrackIOError(f"a label stack must be integer, got {array.dtype}")
    if np.any(array < 0):
        raise TrackIOError("label stacks are non-negative; 0 is background")
    target = Path(path).expanduser()
    encoded = array.astype(dtype or LABEL_DTYPE, copy=False)

    def _write(temporary: Path) -> None:
        # photometric is explicit: without it tifffile infers RGB whenever the
        # last axis is 3 or 4, so a narrow label stack would be written with the
        # wrong interpretation and the meaning would depend on the image width.
        tifffile.imwrite(str(temporary), encoded, photometric="minisblack")

    return _atomic_write(target, _write)


def read_label_stack(path: PathLike) -> np.ndarray:
    import tifffile

    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise TrackIOError(f"label stack was not found: {target}")
    array = np.asarray(tifffile.imread(str(target)))
    if array.ndim != 3:
        raise TrackIOError(f"{target} holds shape {array.shape}; expected (time, row, column)")
    return array


def _csv_field(value: Any) -> str:
    """Format one CSV cell the way ``pandas.to_csv`` did for the artifacts.

    Measured against a packaged file, not assumed: floats use Python's shortest
    round-tripping ``repr`` (``0.016666666666666666``), infinity is ``inf``,
    booleans are ``True``/``False``, and NaN is the empty string -- pandas'
    ``na_rep`` default. The columns are declared compatible in plan section A.8,
    so the format is part of the contract even though the ``.npz`` beside it is
    the precise artifact.
    """
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    number = float(value)
    if np.isnan(number):
        return ""
    return repr(number)


def write_length_series(directory: PathLike, series) -> Dict[str, Path]:
    """One branch's ``length_over_time.npz`` and ``.csv``.

    The ``.npz`` carries the four arrays under their historical names, and the
    ``.csv`` the five historical columns. Derived columns -- displacement and
    velocity -- go in ``result.json`` only; adding them here would break the
    column compatibility the CSV exists for.
    """
    target = Path(directory).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    arrays = series.to_arrays()

    def _write_npz(temporary: Path) -> None:
        with temporary.open("wb") as stream:
            np.savez(stream, **arrays)

    written = {"npz": _atomic_write(target / "length_over_time.npz", _write_npz)}

    rows = [",".join(CSV_COLUMNS)]
    table = arrays["length"]
    for index in range(table.shape[0]):
        rows.append(",".join(_csv_field(value) for value in (
            table[index, 0], table[index, 1], arrays["angle"][index],
            arrays["surrounding"][index], arrays["is_contact"][index])))

    def _write_csv(temporary: Path) -> None:
        # CRLF, explicitly rather than os.linesep. The packaged CSVs carry CRLF
        # because pandas wrote them on Windows, and a byte-compatibility claim
        # cannot depend on the platform doing the writing -- the same reasoning
        # as the int32 label stacks.
        temporary.write_text("\r\n".join(rows) + "\r\n", encoding="utf-8", newline="")

    written["csv"] = _atomic_write(target / "length_over_time.csv", _write_csv)
    return written


def result_payload(result: TrackResult) -> Dict[str, Any]:
    """Serialise a :class:`TrackResult` to plain JSON-ready dictionaries."""
    return {
        "sequence": result.metadata.to_dict(),
        "detections": {"schema_version": DETECTIONS_SCHEMA,
                       "items": [d.to_dict() for d in result.detections]},
        "links": {"schema_version": LINKS_SCHEMA,
                  "items": [link.to_dict() for link in result.links]},
        "trajectories": {"schema_version": TRAJECTORIES_SCHEMA,
                         "items": [t.to_dict() for t in result.trajectories]},
        "branches": {"schema_version": BRANCHES_SCHEMA,
                     "items": [b.to_dict() for b in result.branches]},
        "run": {"schema_version": RUN_SCHEMA, **dict(result.run)},
    }


def result_from_payload(payload: Mapping[str, Any]) -> TrackResult:
    for key in ("sequence", "detections", "links", "trajectories", "branches", "run"):
        if key not in payload:
            raise TrackIOError(f"result payload is missing {key!r}")
    return TrackResult(
        metadata=SequenceMetadata.from_dict(payload["sequence"]),
        detections=[Detection.from_dict(d) for d in payload["detections"]["items"]],
        links=[Link.from_dict(x) for x in payload["links"]["items"]],
        trajectories=[Trajectory.from_dict(t) for t in payload["trajectories"]["items"]],
        branches=[TrackedBranch.from_dict(b) for b in payload["branches"]["items"]],
        run={k: v for k, v in payload["run"].items() if k != "schema_version"},
    )


def write_track_result(
    output_dir: PathLike,
    result: TrackResult,
    *,
    overwrite: bool = False,
    legacy_filenames: bool = False,
    renders=None,
    series: Optional[Mapping[int, Any]] = None,
) -> Dict[str, Path]:
    """Write the canonical result plus the legacy-compatible sidecars.

    Returns the written paths keyed by name, and records a SHA-256 for each
    under ``run["outputs"]`` so a later reader can tell whether a file was
    replaced out from under a manifest. **Everything** goes through this one
    manifest, rendered stacks and per-branch series included: an artifact
    written outside it is an artifact nothing can check.

    ``renders`` is a ``reporting.visualization.RenderedArtifacts``; ``series``
    maps a branch index to its ``analysis.dynamics.BranchSeries``. Both are optional because
    ``track_graphs`` can produce a result without a raw stack to render or
    measure against.
    """
    directory = Path(output_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)

    written: Dict[str, Path] = {}
    # `junctions.npz` holds **basis** trajectories. The legacy name is a
    # misnomer inherited from the reference, which tracks branch bases and then
    # saves them under that filename (`script_tracking.py:183` writes
    # `list_positions_reconstruct`, produced by
    # `junction_tracking.reconstruct_tracks(list_positions)` where
    # `list_positions` are basis positions). Junction *detections* are extracted
    # but never tracked, so `track_table("junction")` is always empty -- asking
    # for it here silently wrote a 0-row file over a 1,999-row artifact.
    tables = {name: result.track_table(kind)
              for name, kind in ARTIFACT_TABLE_KINDS.items()}
    # The four canonical outputs keep their short manifest keys, which are an
    # existing contract. Everything M7 added is keyed by its **relative path**,
    # because `tips` already means `tips.npz` here and `tips.tif` collided with
    # it -- silently, writing the table to the TIFF's name and then overwriting
    # it, so `tips.npz` never appeared at all. `_plan` refuses a repeat.
    planned: Dict[str, Path] = {}

    def _plan(key: str, path: Path) -> None:
        clash = next((k for k, p in planned.items() if p == path), None)
        if clash is not None:
            raise TrackIOError(
                f"outputs {clash!r} and {key!r} both resolve to {path.name}; one would "
                "silently overwrite the other")
        planned[key] = path

    for name in tables:
        _plan(name, directory / f"{name}.npz")
    _plan("result", directory / "result.json")
    _plan("run", directory / "run.json")
    stacks = {} if renders is None else renders.stacks()
    for name in stacks:
        _plan(f"{name}.tif", directory / f"{name}.tif")
    if legacy_filenames:
        for name, alias in LEGACY_ALIASES.items():
            if name in stacks:
                _plan(alias, directory / alias)
    if not overwrite:
        existing = sorted(p.name for p in planned.values() if p.exists())
        if existing:
            raise TrackIOError(
                f"refusing to overwrite existing output: {existing}. "
                "Pass overwrite=True, or write to a new directory.")
    if legacy_filenames and not stacks:
        raise TrackIOError(
            "legacy_filenames aliases flowtrack_tracked_trajectories.tif, but no "
            "rendered stacks were supplied, so there is nothing to alias. Pass "
            "renders= as well, or omit the flag.")

    for name, table in tables.items():
        written[name] = write_track_table(planned[name], table)

    for name, stack in stacks.items():
        written[f"{name}.tif"] = write_label_stack(planned[f"{name}.tif"], stack,
                                                   dtype=RENDER_DTYPES[name])
        alias = LEGACY_ALIASES.get(name)
        if alias in planned:
            written[alias] = write_label_stack(planned[alias], stack,
                                               dtype=RENDER_DTYPES[name])

    for index, measured in sorted((series or {}).items()):
        branch_directory = directory / "branches" / str(int(index))
        for path in write_length_series(branch_directory, measured).values():
            written[path.relative_to(directory).as_posix()] = path
        if renders is not None and index in renders.branch_masks:
            mask = write_label_stack(branch_directory / "skel_mask.tif",
                                     renders.branch_masks[index], dtype=np.uint16)
            written[mask.relative_to(directory).as_posix()] = mask

    payload = result_payload(result)
    written["result"] = write_json(planned["result"], payload)

    run = dict(payload["run"])
    run["outputs"] = {name: {"path": path.relative_to(directory).as_posix(),
                             "sha256": sha256_file(path)}
                      for name, path in sorted(written.items())}
    written["run"] = write_json(planned["run"], run)
    return written


def read_track_result(path: PathLike) -> TrackResult:
    """Read a ``result.json`` written by :func:`write_track_result`."""
    target = Path(path).expanduser().resolve()
    if target.is_dir():
        target = target / "result.json"
    return result_from_payload(read_json(target))
