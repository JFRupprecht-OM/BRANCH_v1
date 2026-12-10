"""Small TIFF boundary used by BRANCH modules."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import tifffile

PathLike = Union[str, Path]


def read_tiff(path: PathLike) -> np.ndarray:
    """Read a TIFF without changing its dtype or axis order."""
    return np.asarray(tifffile.imread(str(Path(path))))


def write_tiff(path: PathLike, array: np.ndarray) -> Path:
    """Write a TIFF, creating only its output parent directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(target), np.asarray(array))
    return target


# --------------------------------------------------------------------------
# Lossless movie stacks (the supplementary-movie format), moved verbatim from
# tools/supplementary_movies/io.py on 2026-10-30 so the napari BRANCH.TOT dock
# writes the same files; the tool re-exports these names.
# --------------------------------------------------------------------------


class OutputExistsError(FileExistsError):
    """A completed or partial output would be overwritten."""


def sha256_file(path: PathLike) -> str:
    """SHA-256 of a file's bytes, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _temporary_path(target: Path) -> Path:
    return target.with_name(target.stem + ".partial" + target.suffix)


def write_tiff_stack(
    path: PathLike,
    frames: Iterable[np.ndarray],
    *,
    shape: Sequence[int],
    axes: str,
    photometric: str,
    compression: str = "deflate",
    frame_interval_s: Optional[float] = None,
) -> Mapping[str, Any]:
    """Write a lossless stack atomically from an iterator and verify its series."""
    target = Path(path).expanduser().resolve()
    temporary = _temporary_path(target)
    if target.exists():
        raise OutputExistsError(f"Refusing to overwrite TIFF {target}")
    if temporary.exists():
        raise OutputExistsError(f"Refusing to overwrite partial TIFF {temporary}")
    expected_shape = tuple(int(item) for item in shape)
    if axes not in ("TYX", "TYXS") or len(expected_shape) != len(axes):
        raise ValueError(f"Shape {expected_shape} does not match supported axes {axes!r}")
    if axes == "TYXS" and expected_shape[-1] != 3:
        raise ValueError("RGB output must have three samples")
    estimated = int(np.prod(expected_shape, dtype=np.int64))
    bigtiff = estimated >= (4 * 1024 ** 3 - 128 * 1024 ** 2)
    metadata = {"axes": axes}
    if frame_interval_s is not None:
        metadata.update({"finterval": float(frame_interval_s), "timeunit": "s"})
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        tifffile.imwrite(
            str(temporary),
            data=iter(frames),
            shape=expected_shape,
            dtype=np.uint8,
            photometric=photometric,
            compression=compression,
            metadata=metadata,
            bigtiff=bigtiff,
            imagej=not bigtiff,
        )
        with tifffile.TiffFile(str(temporary)) as tif:
            series = tif.series[0]
            actual_shape = tuple(int(item) for item in series.shape)
            actual_dtype = str(series.dtype)
            actual_axes = str(series.axes)
        if actual_shape != expected_shape or actual_dtype != "uint8":
            raise RuntimeError(
                f"Written TIFF contract mismatch: shape {actual_shape}, dtype {actual_dtype}"
            )
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": str(target),
        "sha256": sha256_file(target),
        "shape": list(expected_shape),
        "dtype": "uint8",
        "axes": actual_axes,
        "scientific_axes": axes,
        "photometric": photometric,
        "compression": compression,
        "bigtiff": bigtiff,
    }
