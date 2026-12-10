"""Atomic, non-overwriting TIFF and text publication helpers.

``write_tiff_stack`` and ``OutputExistsError`` live in :mod:`branch.shared.tiff`
since 2026-10-30, so the napari BRANCH.TOT dock writes the same files; they are
re-exported here unchanged (same objects).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Union

from branch.shared.tiff import (  # noqa: F401  re-exported
    OutputExistsError,
    _temporary_path,
    write_tiff_stack,
)

PathLike = Union[str, Path]


def atomic_text(path: PathLike, value: str, *, overwrite: bool = False) -> Path:
    target = Path(path).expanduser().resolve()
    temporary = target.with_name(target.name + ".partial")
    if target.exists() and not overwrite:
        raise OutputExistsError(f"Refusing to overwrite {target}")
    if temporary.exists():
        raise OutputExistsError(f"Refusing to overwrite partial output {temporary}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def atomic_json(path: PathLike, payload: Mapping[str, Any], *, overwrite: bool = False) -> Path:
    value = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return atomic_text(path, value, overwrite=overwrite)


def atomic_tsv(
    path: PathLike,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> Path:
    target = Path(path).expanduser().resolve()
    temporary = target.with_name(target.name + ".partial")
    if target.exists() and not overwrite:
        raise OutputExistsError(f"Refusing to overwrite {target}")
    if temporary.exists():
        raise OutputExistsError(f"Refusing to overwrite partial output {temporary}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fieldnames), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for row in rows:
                unknown = set(row) - set(fieldnames)
                if unknown:
                    raise ValueError(f"TSV row has unknown field(s): {sorted(unknown)}")
                writer.writerow({name: row.get(name, "") for name in fieldnames})
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return target
