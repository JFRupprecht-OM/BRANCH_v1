"""Leakage-aware AGE pair manifests, preflight, and memory-mapped crop datasets."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
import tifffile
import torch
from torch.utils.data import Dataset

from .config import AgeConfig
from .contracts import DATASET_SCHEMA, TEMPORAL_HISTORY
from .io import sha256_file
from .preprocessing import legacy_crop_with_window_max
from .targets import (
    AMBIGUITY_RING_R2_FOOTPRINT,
    AgeTrainingTarget,
    confirmed_legacy_target,
    legacy_index_from_target,
    provisional_legacy_target,
)

PathLike = Union[str, Path]
_GROUP_PATTERN = re.compile(r"^(?P<group>.+)_branch_id_\d+_64$")
MAX_CROP_RESAMPLE_ATTEMPTS = 16


@dataclass
class AgePairRecord:
    sample_id: str
    image_path: str
    target_path: str
    split_group: str
    packaged_split: str
    image_shape: Sequence[int] = (TEMPORAL_HISTORY, 0, 0)
    target_shape: Sequence[int] = (1, 0, 0)
    image_dtype: str = "unknown"
    target_dtype: str = "unknown"
    image_storage_axes: str = "QYX"
    target_storage_axes: str = "QYX"
    image_sha256: Optional[str] = None
    target_sha256: Optional[str] = None
    image_content_sha256: Optional[str] = None
    target_content_sha256: Optional[str] = None
    raw_max: Optional[float] = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("sample_id", "image_path", "target_path", "split_group", "packaged_split"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"AGE manifest field {name} must be non-empty")
        if self.packaged_split not in ("train", "test"):
            raise ValueError("packaged_split must be train or test")
        self.image_shape = tuple(int(value) for value in self.image_shape)
        self.target_shape = tuple(int(value) for value in self.target_shape)
        self.raw_max = None if self.raw_max is None else float(self.raw_max)
        self.provenance = dict(self.provenance)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["schema_version"] = "branch.age.manifest-record/v1"
        payload["image_shape"] = list(self.image_shape)
        payload["target_shape"] = list(self.target_shape)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AgePairRecord":
        values = dict(payload)
        schema = values.pop("schema_version", "branch.age.manifest-record/v1")
        if schema != "branch.age.manifest-record/v1":
            raise ValueError(f"Unsupported AGE manifest record schema {schema!r}")
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown AGE manifest fields: {', '.join(sorted(unknown))}")
        return cls(**values)


def infer_source_group(filename: PathLike) -> str:
    stem = Path(filename).stem
    match = _GROUP_PATTERN.match(stem)
    if match is None:
        raise ValueError(
            f"AGE pair filename does not match '<history>_branch_id_<id>_64.tif': {Path(filename).name!r}"
        )
    return match.group("group")


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _tiff_metadata(path: Path) -> Tuple[Tuple[int, ...], str, str]:
    with tifffile.TiffFile(str(path)) as tif:
        if not tif.series:
            raise ValueError(f"TIFF contains no series: {path}")
        series = tif.series[0]
        return tuple(int(value) for value in series.shape), np.dtype(series.dtype).name, str(series.axes).upper()


def discover_age_pairs(root: PathLike, *, inspect_metadata: bool = True) -> Tuple[List[AgePairRecord], List[str]]:
    dataset_root = Path(root).expanduser().resolve()
    records: List[AgePairRecord] = []
    errors: List[str] = []
    for packaged_split in ("train", "test"):
        image_root = dataset_root / packaged_split / "image"
        target_root = dataset_root / packaged_split / "mask"
        if not image_root.is_dir() or not target_root.is_dir():
            errors.append(f"Missing {packaged_split}/image or {packaged_split}/mask directory")
            continue
        image_names = {path.name: path for path in image_root.glob("*.tif")}
        target_names = {path.name: path for path in target_root.glob("*.tif")}
        for missing in sorted(set(image_names) - set(target_names)):
            errors.append(f"Missing target for {packaged_split}/{missing}")
        for missing in sorted(set(target_names) - set(image_names)):
            errors.append(f"Missing image for {packaged_split}/{missing}")
        for name in sorted(set(image_names) & set(target_names)):
            image, target = image_names[name], target_names[name]
            try:
                group = infer_source_group(name)
                if inspect_metadata:
                    image_shape, image_dtype, image_axes = _tiff_metadata(image)
                    target_shape, target_dtype, target_axes = _tiff_metadata(target)
                else:
                    image_shape, image_dtype, image_axes = (TEMPORAL_HISTORY, 0, 0), "unknown", "QYX"
                    target_shape, target_dtype, target_axes = (1, 0, 0), "unknown", "QYX"
                records.append(
                    AgePairRecord(
                        sample_id=f"{packaged_split}:{Path(name).stem}",
                        image_path=_relative(dataset_root, image),
                        target_path=_relative(dataset_root, target),
                        split_group=group,
                        packaged_split=packaged_split,
                        image_shape=image_shape,
                        target_shape=target_shape,
                        image_dtype=image_dtype,
                        target_dtype=target_dtype,
                        image_storage_axes=image_axes,
                        target_storage_axes=target_axes,
                        provenance={
                            "adapter": "legacy_age_pairs_v1",
                            "storage_axes_assertion": "QYX image leading axis is TYX; target leading axis is singleton",
                            "source_independence_verified": False,
                        },
                    )
                )
            except ValueError as exc:
                errors.append(f"{packaged_split}/{name}: {exc}")
    return records, errors


def _array_sha256(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    values = np.asarray(array)
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    view = memoryview(np.ascontiguousarray(values)).cast("B")
    for offset in range(0, len(view), 1024 * 1024):
        digest.update(view[offset : offset + 1024 * 1024])
    return digest.hexdigest()


def grouped_split(
    records: Sequence[AgePairRecord],
    *,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> Dict[str, Sequence[str]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must lie in (0,1)")
    train_groups = sorted({record.split_group for record in records if record.packaged_split == "train"})
    test_groups = sorted({record.split_group for record in records if record.packaged_split == "test"})
    overlap = set(train_groups) & set(test_groups)
    if overlap:
        raise ValueError(f"Packaged AGE train/test groups overlap: {', '.join(sorted(overlap))}")
    rng = np.random.RandomState(seed)
    order = np.asarray(train_groups, dtype=object)
    rng.shuffle(order)
    validation_count = max(1, int(round(len(train_groups) * validation_fraction)))
    validation = sorted(str(value) for value in order[:validation_count])
    training = sorted(str(value) for value in order[validation_count:])
    return {"train": training, "validation": validation, "test": test_groups}


def validate_splits(records: Sequence[AgePairRecord], splits: Mapping[str, Sequence[str]]) -> None:
    required = {"train", "validation", "test"}
    if set(splits) != required:
        raise ValueError("AGE split manifest must contain train, validation, and test")
    sets = {name: set(str(value) for value in splits[name]) for name in required}
    if sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]:
        raise ValueError("AGE source groups overlap across splits")
    known = {record.split_group for record in records}
    assigned = set().union(*sets.values())
    if known != assigned:
        raise ValueError(
            f"AGE split assignment mismatch: missing={sorted(known-assigned)}, unknown={sorted(assigned-known)}"
        )
    for record in records:
        selected = "test" if record.packaged_split == "test" else (
            "validation" if record.split_group in sets["validation"] else "train"
        )
        if record.split_group not in sets[selected]:
            raise ValueError(f"AGE record {record.sample_id} has inconsistent split assignment")
    digest_splits: Dict[str, str] = {}
    for record in records:
        split = next(name for name, values in sets.items() if record.split_group in values)
        for digest in (record.image_sha256, record.image_content_sha256):
            if not digest:
                continue
            previous = digest_splits.setdefault(digest, split)
            if previous != split:
                raise ValueError(f"AGE hash {digest} leaks across {previous} and {split}")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(dict(payload), stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def write_dataset_manifest(
    path: PathLike,
    records: Sequence[AgePairRecord],
    splits: Mapping[str, Sequence[str]],
    summary: Mapping[str, Any],
) -> Path:
    payload = {
        "schema_version": DATASET_SCHEMA,
        "target_base": "unknown",
        "age_target_profile": "legacy_index_v1",
        "support_rule": "ambiguity_ring_r2_provisional",
        "support_ring_radius_px": 2,
        "support_ring_footprint": AMBIGUITY_RING_R2_FOOTPRINT.astype(int).tolist(),
        "provisional": True,
        "promoted": False,
        "selection_scope": "internal_validation_only",
        "source_independence_verified": False,
        "splits": {name: list(values) for name, values in splits.items()},
        "records": [record.to_dict() for record in records],
        "summary": dict(summary),
    }
    return _atomic_json(Path(path).expanduser().resolve(), payload)


def load_dataset_manifest(path: PathLike) -> Tuple[List[AgePairRecord], Dict[str, Sequence[str]], Dict[str, Any]]:
    target = Path(path).expanduser().resolve()
    with target.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != DATASET_SCHEMA:
        raise ValueError(f"AGE dataset manifest must use {DATASET_SCHEMA}")
    required_status = {
        "target_base": "unknown",
        "age_target_profile": "legacy_index_v1",
        "support_rule": "ambiguity_ring_r2_provisional",
        "provisional": True,
        "promoted": False,
        "selection_scope": "internal_validation_only",
        "source_independence_verified": False,
    }
    for name, expected in required_status.items():
        if payload.get(name) != expected:
            raise ValueError(f"AGE dataset manifest field {name!r} must be {expected!r}")
    records = [AgePairRecord.from_dict(item) for item in payload.get("records", [])]
    splits = {name: tuple(str(value) for value in payload.get("splits", {}).get(name, [])) for name in ("train", "validation", "test")}
    validate_splits(records, splits)
    return records, splits, payload


def _aggregate_target_statistics(
    records: Sequence[AgePairRecord],
    groups: Sequence[str],
) -> Dict[str, Any]:
    selected = set(groups)
    bins = np.zeros(65, dtype=np.int64)
    totals = {
        "pixels": 0,
        "observed_support": 0,
        "youngest_observed": 0,
        "unknown_ring": 0,
        "known_background": 0,
    }
    record_count = 0
    missing_statistics: List[str] = []
    declared_record_count = 0
    for record in records:
        if record.split_group not in selected:
            continue
        declared_record_count += 1
        statistics = record.provenance.get("target_statistics", {})
        values = statistics.get("target_bin_counts_0_to_64")
        if not isinstance(values, Sequence) or len(values) != 65:
            missing_statistics.append(record.sample_id)
            continue
        bins += np.asarray(values, dtype=np.int64)
        for name in totals:
            totals[name] += int(statistics.get(name, 0))
        record_count += 1
    pixels = max(1, totals["pixels"])
    youngest = totals["youngest_observed"]
    return {
        "record_count": record_count,
        "declared_record_count": declared_record_count,
        "missing_target_statistics": missing_statistics,
        "target_bin_counts_0_to_64": bins.astype(int).tolist(),
        "positive_fraction": float(totals["observed_support"] / pixels),
        "ring": {
            **totals,
            "unknown_fraction": float(totals["unknown_ring"] / pixels),
            "known_background_fraction": float(totals["known_background"] / pixels),
            "unknown_to_youngest_ratio": (
                None if youngest == 0 else float(totals["unknown_ring"] / youngest)
            ),
            "coverage_proven": False,
        },
    }


def preflight_age_dataset(
    root: PathLike,
    *,
    hash_files: bool = False,
    content_hashes: bool = False,
) -> Tuple[List[AgePairRecord], Dict[str, Sequence[str]], Dict[str, Any]]:
    dataset_root = Path(root).expanduser().resolve()
    records, errors = discover_age_pairs(dataset_root)
    target_bins = np.zeros(65, dtype=np.int64)
    totals = {
        "pixels": 0,
        "observed_support": 0,
        "youngest_observed": 0,
        "unknown_ring": 0,
        "known_background": 0,
    }
    within_group_duplicates: List[Dict[str, str]] = []
    cross_group_target_duplicates: List[Dict[str, str]] = []
    per_image_ring = []
    image_digests: Dict[str, Tuple[str, str]] = {}
    target_digests: Dict[str, Tuple[str, str]] = {}
    for record in records:
        image = dataset_root / record.image_path
        target_path = dataset_root / record.target_path
        try:
            if tuple(record.image_shape[:1]) != (TEMPORAL_HISTORY,) or len(record.image_shape) != 3:
                raise ValueError(f"image shape must be [64,Y,X], got {record.image_shape}")
            if tuple(record.target_shape) != (1,) + tuple(record.image_shape[1:]):
                raise ValueError(
                    f"target shape {record.target_shape} does not match image endpoint {record.image_shape}"
                )
            if record.image_storage_axes != "QYX" or record.target_storage_axes != "QYX":
                raise ValueError(
                    f"expected generic QYX storage axes, got {record.image_storage_axes}/{record.target_storage_axes}"
                )
            target_array = np.asarray(tifffile.memmap(str(target_path), mode="r"))
            adapted = provisional_legacy_target(target_array)
            index = legacy_index_from_target(target_array)
            sample_bins = np.bincount(index.ravel(), minlength=65)
            target_bins += sample_bins
            stats = adapted.statistics()
            record.provenance = {
                **dict(record.provenance),
                "target_statistics": {
                    "target_bin_counts_0_to_64": sample_bins.astype(int).tolist(),
                    "pixels": stats["pixel_count"],
                    "observed_support": stats["observed_support_pixels"],
                    "youngest_observed": stats["youngest_observed_pixels"],
                    "unknown_ring": stats["unknown_pixels"],
                    "known_background": stats["known_background_pixels"],
                },
            }
            totals["pixels"] += stats["pixel_count"]
            totals["observed_support"] += stats["observed_support_pixels"]
            totals["youngest_observed"] += stats["youngest_observed_pixels"]
            totals["unknown_ring"] += stats["unknown_pixels"]
            totals["known_background"] += stats["known_background_pixels"]
            per_image_ring.append(
                {
                    "sample_id": record.sample_id,
                    "observed_support": stats["observed_support_pixels"],
                    "youngest_observed": stats["youngest_observed_pixels"],
                    "unknown_ring": stats["unknown_pixels"],
                    "known_background": stats["known_background_pixels"],
                    "unknown_to_youngest_ratio": stats["unknown_to_youngest_ratio"],
                }
            )
            image_memmap = tifffile.memmap(str(image), mode="r")
            record.raw_max = float(np.max(image_memmap))
            if not np.isfinite(record.raw_max) or record.raw_max < 0:
                raise ValueError("image maximum must be finite and nonnegative")
            if hash_files:
                record.image_sha256 = sha256_file(image)
                record.target_sha256 = sha256_file(target_path)
            if content_hashes:
                record.image_content_sha256 = _array_sha256(image_memmap)
                record.target_content_sha256 = _array_sha256(target_array)
            for digest, seen, label in (
                (record.image_content_sha256 or record.image_sha256, image_digests, "image"),
                (record.target_content_sha256 or record.target_sha256, target_digests, "target"),
            ):
                if digest:
                    previous = seen.setdefault(digest, (record.sample_id, record.split_group))
                    if previous[0] != record.sample_id:
                        if previous[1] != record.split_group:
                            message = {
                                "kind": label,
                                "first": previous[0],
                                "first_split_group": previous[1],
                                "duplicate": record.sample_id,
                                "duplicate_split_group": record.split_group,
                                "digest": digest,
                            }
                            if label == "image":
                                errors.append(
                                    f"Duplicate image content crosses source groups: "
                                    f"{previous[0]} ({previous[1]}) and "
                                    f"{record.sample_id} ({record.split_group})"
                                )
                            else:
                                cross_group_target_duplicates.append(message)
                        else:
                            within_group_duplicates.append(
                                {
                                    "kind": label,
                                    "first": previous[0],
                                    "duplicate": record.sample_id,
                                    "split_group": record.split_group,
                                    "digest": digest,
                                }
                            )
        except (ValueError, OSError, tifffile.TiffFileError) as exc:
            errors.append(f"{record.sample_id}: {exc}")
    splits = grouped_split(records, seed=0) if records else {"train": [], "validation": [], "test": []}
    if records:
        try:
            validate_splits(records, splits)
        except ValueError as exc:
            errors.append(str(exc))
    split_statistics = {
        name: _aggregate_target_statistics(records, groups)
        for name, groups in splits.items()
    }
    pixels = max(1, totals["pixels"])
    youngest = totals["youngest_observed"]
    summary = {
        "dataset_root": str(dataset_root),
        "record_count": len(records),
        "train_pair_count": sum(record.packaged_split == "train" for record in records),
        "test_pair_count": sum(record.packaged_split == "test" for record in records),
        "train_group_count": len({record.split_group for record in records if record.packaged_split == "train"}),
        "test_group_count": len({record.split_group for record in records if record.packaged_split == "test"}),
        "target_bin_counts_0_to_64": target_bins.astype(int).tolist(),
        "split_statistics": split_statistics,
        "positive_fraction": float(totals["observed_support"] / pixels),
        "ring": {
            **totals,
            "unknown_fraction": float(totals["unknown_ring"] / pixels),
            "known_background_fraction": float(totals["known_background"] / pixels),
            "unknown_to_youngest_ratio": None if youngest == 0 else float(totals["unknown_ring"] / youngest),
            "per_image": per_image_ring,
            "coverage_proven": False,
        },
        "within_group_duplicates": within_group_duplicates,
        "cross_group_target_duplicates": cross_group_target_duplicates,
        "hash_files": bool(hash_files),
        "content_hashes": bool(content_hashes),
        "errors": errors,
        "warnings": [
            "artificial target base is unknown",
            "ambiguity ring is a provisional exclusion and not newborn truth",
            "GAN/style-source provenance is unavailable",
            "source independence is not verified",
        ] + (
            [f"{len(within_group_duplicates)} duplicate arrays occur only within a declared source group"]
            if within_group_duplicates else []
        ) + (
            [f"{len(cross_group_target_duplicates)} duplicate target arrays cross source groups"]
            if cross_group_target_duplicates else []
        ),
        "is_valid_for_exact_legacy": not errors,
        "is_valid_for_provisional_training": not errors,
        "is_valid_for_canonical_training": False,
        "provisional": True,
        "promoted": False,
        "selection_scope": "internal_validation_only",
        "source_independence_verified": False,
    }
    return records, splits, summary


def _crop_bounds(rows: int, columns: int, size: int, row: int, column: int) -> Tuple[int, int]:
    top = min(max(int(row) - size // 2, 0), max(0, rows - size))
    left = min(max(int(column) - size // 2, 0), max(0, columns - size))
    return top, left


def _pad_crop(array: np.ndarray, top: int, left: int, size: int, *, constant: int | float | bool = 0) -> np.ndarray:
    values = np.asarray(array)
    cropped = values[..., top : top + size, left : left + size]
    if cropped.shape[-2:] == (size, size):
        return np.asarray(cropped)
    padding = [(0, 0)] * cropped.ndim
    padding[-2] = (0, size - cropped.shape[-2])
    padding[-1] = (0, size - cropped.shape[-1])
    return np.pad(cropped, padding, mode="constant", constant_values=constant)


def _dihedral(array: np.ndarray, code: int) -> np.ndarray:
    values = np.asarray(array)
    rotation = code % 4
    reflected = code >= 4
    if rotation:
        values = np.rot90(values, rotation, axes=(-2, -1))
    if reflected:
        values = np.flip(values, axis=-1)
    return np.ascontiguousarray(values)


class AgeCropDataset(Dataset):
    """Deterministic, memory-mapped AGE crops for training or validation."""

    def __init__(
        self,
        root: PathLike,
        records: Sequence[AgePairRecord],
        groups: Sequence[str],
        config: AgeConfig,
        *,
        training: bool,
        samples_per_epoch: Optional[int] = None,
        exhaustive_validation: bool = False,
        cache_size: int = 8,
    ):
        self.root = Path(root).expanduser().resolve()
        selected = set(groups)
        self.records = [record for record in records if record.split_group in selected]
        if not self.records:
            raise ValueError("AgeCropDataset contains no records for the requested groups")
        self.config = config
        self.training = bool(training)
        self.exhaustive_validation = bool(exhaustive_validation)
        if self.training and self.exhaustive_validation:
            raise ValueError("Exhaustive validation tiling cannot be used for training")
        if self.exhaustive_validation and samples_per_epoch is not None:
            raise ValueError(
                "samples_per_epoch is incompatible with exhaustive validation coverage"
            )
        validation_tiles: List[Tuple[int, int, int]] = []
        if self.exhaustive_validation:
            size = self.config.training.crop_size
            for record_index, record in enumerate(self.records):
                target_map = tifffile.memmap(str(self.root / record.target_path), mode="r")
                rows, columns = target_map.shape[-2:]
                del target_map
                validation_tiles.extend(
                    (record_index, top, left)
                    for top in range(0, rows, size)
                    for left in range(0, columns, size)
                )
        self._validation_tiles = tuple(validation_tiles)
        default_samples = (
            len(self._validation_tiles)
            if self.exhaustive_validation
            else (len(self.records) if not self.training else max(256, len(self.records)))
        )
        self.samples_per_epoch = int(
            default_samples if samples_per_epoch is None else samples_per_epoch
        )
        self.cache_size = max(1, int(cache_size))
        self.epoch = 0
        self._target_cache: OrderedDict[str, AgeTrainingTarget] = OrderedDict()
        self._max_cache: Dict[str, float] = {
            record.sample_id: record.raw_max for record in self.records if record.raw_max is not None
        }

    def __len__(self) -> int:
        return self.samples_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _target(self, record: AgePairRecord) -> AgeTrainingTarget:
        cached = self._target_cache.pop(record.sample_id, None)
        if cached is not None:
            self._target_cache[record.sample_id] = cached
            return cached
        target = np.asarray(tifffile.memmap(str(self.root / record.target_path), mode="r"))
        if self.config.training.profile in (
            "ambiguity_ring_r2_provisional",
            "exact_legacy_scalar",
            "historical_weighted_scalar",
        ):
            adapted = provisional_legacy_target(target)
        elif self.config.training.target_base in ("one_based", "zero_based"):
            adapted = confirmed_legacy_target(target, target_base=self.config.training.target_base)
        else:
            raise ValueError("AGE dataset cannot construct a canonical target from an unknown base")
        self._target_cache[record.sample_id] = adapted
        while len(self._target_cache) > self.cache_size:
            self._target_cache.popitem(last=False)
        return adapted

    def _raw_max(self, record: AgePairRecord, image: np.ndarray) -> float:
        value = self._max_cache.get(record.sample_id)
        if value is None:
            value = float(np.max(image))
            self._max_cache[record.sample_id] = value
        return value

    def sample_identity(self, index: int) -> Dict[str, Any]:
        if self.exhaustive_validation:
            record_index, _, _ = self._validation_tiles[int(index)]
            record = self.records[record_index]
        else:
            rng = np.random.RandomState(
                self.config.training.seed + self.epoch * 1_000_003 + int(index)
            )
            record = (
                self.records[int(rng.randint(len(self.records)))]
                if self.training
                else self.records[index % len(self.records)]
            )
        return {"sample_id": record.sample_id, "split_group": record.split_group}

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._sample(index, attempt=0)

    def _sample(self, index: int, *, attempt: int) -> Dict[str, Any]:
        rng = np.random.RandomState(
            self.config.training.seed
            + self.epoch * 1_000_003
            + int(index)
            + attempt * 10_000_019
        )
        if self.exhaustive_validation:
            record_index, top, left = self._validation_tiles[int(index)]
            record = self.records[record_index]
        else:
            record = (
                self.records[int(rng.randint(len(self.records)))]
                if self.training
                else self.records[index % len(self.records)]
            )
        target = self._target(record)
        rows, columns = target.stored_scalar.shape
        size = self.config.training.crop_size
        category = "validation_exhaustive" if self.exhaustive_validation else "validation"
        if self.training:
            choice = rng.rand()
            if choice < 0.5 and np.any(target.age_validity):
                category = "foreground"
                strata = ((0, 7), (8, 15), (16, 31), (32, 62), (63, 63))
                candidates = [
                    np.argwhere(target.age_validity & (target.age_class >= low) & (target.age_class <= high))
                    for low, high in strata
                ]
                available = [value for value in candidates if value.size]
                points = available[int(rng.randint(len(available)))] if available else np.argwhere(target.age_validity)
                row, column = points[int(rng.randint(len(points)))]
            elif choice < 0.75:
                category = "boundary"
                boundary = ndimage.binary_dilation(target.support_target) & ~target.support_target & target.support_supervision
                points = np.argwhere(boundary)
                if points.size:
                    row, column = points[int(rng.randint(len(points)))]
                else:
                    row, column = rng.randint(rows), rng.randint(columns)
            else:
                category = "uniform"
                row, column = rng.randint(rows), rng.randint(columns)
            top, left = _crop_bounds(rows, columns, size, int(row), int(column))
        elif not self.exhaustive_validation:
            points = np.argwhere(target.age_validity)
            if points.size:
                row, column = points[len(points) // 2]
            else:
                row, column = rows // 2, columns // 2
            top, left = _crop_bounds(rows, columns, size, int(row), int(column))
        image = tifffile.memmap(str(self.root / record.image_path), mode="r")
        input_crop = _pad_crop(image, top, left, size)
        normalized = legacy_crop_with_window_max(
            input_crop,
            self._raw_max(record, image),
            self.config.preprocessing,
        )
        planes = {
            "stored_scalar": _pad_crop(target.stored_scalar, top, left, size),
            "age_class": _pad_crop(target.age_class, top, left, size),
            "support_target": _pad_crop(target.support_target, top, left, size),
            "support_supervision": _pad_crop(target.support_supervision, top, left, size),
            "age_validity": _pad_crop(target.age_validity, top, left, size),
            "censored_mask": _pad_crop(target.censored_mask, top, left, size),
            "unknown_mask": _pad_crop(target.unknown_mask, top, left, size, constant=True),
        }
        if (
            self.training
            and self.config.model.head_kind == "two_head"
            and not np.any(planes["support_supervision"])
            and np.any(planes["unknown_mask"])
        ):
            if attempt + 1 >= MAX_CROP_RESAMPLE_ATTEMPTS:
                raise ValueError(
                    "AGE crop sampling found only ambiguity-ring pixels after "
                    f"{MAX_CROP_RESAMPLE_ATTEMPTS} deterministic attempts"
                )
            return self._sample(index, attempt=attempt + 1)
        if self.training:
            code = int(rng.randint(8))
            normalized = _dihedral(normalized, code)
            planes = {name: _dihedral(value, code) for name, value in planes.items()}
        return {
            "input": torch.from_numpy(normalized.astype(np.float32, copy=False)),
            "stored_scalar": torch.from_numpy(planes["stored_scalar"][None].astype(np.float32)),
            "age_class": torch.from_numpy(planes["age_class"].astype(np.int64)),
            "support_target": torch.from_numpy(planes["support_target"].astype(np.float32)),
            "support_supervision": torch.from_numpy(planes["support_supervision"].astype(bool)),
            "age_validity": torch.from_numpy(planes["age_validity"].astype(bool)),
            "censored_mask": torch.from_numpy(planes["censored_mask"].astype(bool)),
            "unknown_mask": torch.from_numpy(planes["unknown_mask"].astype(bool)),
            "sample_id": record.sample_id,
            "split_group": record.split_group,
            "category": category,
            "crop_origin_rc": torch.tensor((top, left), dtype=torch.int64),
        }
