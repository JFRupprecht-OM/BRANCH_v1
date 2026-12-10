"""Leakage-aware manifests, temporal pair datasets, and balanced sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
import tifffile

from .annotations import AnnotationSet, load_annotations
from .config import BudConfig
from .contracts import SequenceMetadata
from .io import load_tiff_sequence, sha256_file
from .preprocessing import normalize_pair

PathLike = Union[str, Path]


@dataclass
class BudSequenceRecord:
    sequence_id: str
    image_path: str
    annotation_path: str
    specimen_id: str
    acquisition_id: str
    split_group: str
    frame_indices: Sequence[int]
    axes: str = "TYX"
    timestamps_s: Optional[Sequence[float]] = None
    frame_interval_s: Optional[float] = None
    pixel_size_um: Optional[Sequence[float]] = None
    channel: Optional[str] = None
    input_sha256: Optional[str] = None
    annotation_sha256: Optional[str] = None
    flags: Sequence[str] = field(default_factory=tuple)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("sequence_id", "image_path", "annotation_path", "specimen_id", "acquisition_id", "split_group"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Manifest field {name} must be non-empty")
        if self.axes != "TYX":
            raise ValueError("Manifest axes must be TYX")
        self.frame_indices = [int(value) for value in self.frame_indices]
        if len(self.frame_indices) < 2:
            raise ValueError("Manifest sequence needs at least two frame indices")
        self.flags = tuple(sorted(set(str(value) for value in self.flags)))
        self.provenance = dict(self.provenance)

    def metadata(self, source_uri: str = None) -> SequenceMetadata:
        return SequenceMetadata(
            sequence_id=self.sequence_id,
            frame_indices=self.frame_indices,
            axes=self.axes,
            source_uri=source_uri or self.image_path,
            input_sha256=self.input_sha256,
            timestamps_s=self.timestamps_s,
            frame_interval_s=self.frame_interval_s,
            pixel_size_um=self.pixel_size_um,
            specimen_id=self.specimen_id,
            acquisition_id=self.acquisition_id,
            split_group=self.split_group,
            channel=self.channel,
            extras={"flags": list(self.flags), "provenance": dict(self.provenance)},
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "branch.bud.manifest-record/v1",
            "sequence_id": self.sequence_id, "image_path": self.image_path,
            "annotation_path": self.annotation_path, "specimen_id": self.specimen_id,
            "acquisition_id": self.acquisition_id, "split_group": self.split_group,
            "frame_indices": list(self.frame_indices), "axes": self.axes,
            "timestamps_s": None if self.timestamps_s is None else list(self.timestamps_s),
            "frame_interval_s": self.frame_interval_s,
            "pixel_size_um": None if self.pixel_size_um is None else list(self.pixel_size_um),
            "channel": self.channel, "input_sha256": self.input_sha256,
            "annotation_sha256": self.annotation_sha256, "flags": list(self.flags),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BudSequenceRecord":
        values = dict(payload)
        schema = values.pop("schema_version", "branch.bud.manifest-record/v1")
        if schema != "branch.bud.manifest-record/v1":
            raise ValueError(f"Unsupported manifest record schema {schema!r}")
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown manifest fields: {', '.join(sorted(unknown))}")
        return cls(**values)


@dataclass
class DatasetInventory:
    records: Sequence[BudSequenceRecord]
    quarantined: Sequence[str]
    errors: Sequence[str]
    warnings: Sequence[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict[str, Any]:
        usable = [record for record in self.records if record.sequence_id not in set(self.quarantined)]
        return {
            "record_count": len(self.records), "quarantined": list(self.quarantined),
            "usable_record_count": len(usable),
            "group_count": len({record.split_group for record in self.records}),
            "usable_group_count": len({record.split_group for record in usable}),
            "errors": list(self.errors), "warnings": list(self.warnings), "is_valid": self.is_valid,
        }


def _resolved_child(root: Path, value: str, allow_external: bool = False) -> Path:
    supplied = Path(value).expanduser()
    target = supplied.resolve() if supplied.is_absolute() else (root / supplied).resolve()
    if not allow_external:
        try:
            target.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"Manifest path escapes dataset root: {value!r}") from exc
    return target


def load_manifest(path: PathLike) -> Tuple[Path, List[BudSequenceRecord]]:
    target = Path(path).expanduser().resolve()
    records = []
    seen = set()
    try:
        with target.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid manifest JSON at line {line_number}: {exc}") from exc
                record = BudSequenceRecord.from_dict(payload)
                if record.sequence_id in seen:
                    raise ValueError(f"Duplicate sequence_id {record.sequence_id!r} in manifest")
                seen.add(record.sequence_id)
                records.append(record)
    except FileNotFoundError as exc:
        raise ValueError(f"Manifest was not found: {target}") from exc
    if not records:
        raise ValueError("Manifest contains no sequence records")
    return target.parent, records


def write_manifest(path: PathLike, records: Sequence[BudSequenceRecord]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def load_splits(path: PathLike) -> Dict[str, Sequence[str]]:
    target = Path(path).expanduser().resolve()
    with target.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != "branch.bud.splits/v1":
        raise ValueError("Split file must use schema branch.bud.splits/v1")
    allowed = {"schema_version", "train", "validation", "test", "split_sha256"}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"Unknown split fields: {', '.join(sorted(unknown))}")
    result = {name: tuple(str(item) for item in payload.get(name, [])) for name in ("train", "validation", "test")}
    for left_name, left in result.items():
        for right_name, right in result.items():
            if left_name < right_name and set(left) & set(right):
                raise ValueError(f"Split groups overlap between {left_name} and {right_name}")
    return result


def validate_splits(records: Sequence[BudSequenceRecord], splits: Mapping[str, Sequence[str]]) -> None:
    by_group: Dict[str, List[BudSequenceRecord]] = {}
    for record in records:
        by_group.setdefault(record.split_group, []).append(record)
    assigned = set().union(*(set(values) for values in splits.values()))
    unknown = assigned - set(by_group)
    if unknown:
        raise ValueError(f"Split file references unknown group(s): {', '.join(sorted(unknown))}")
    missing = set(by_group) - assigned
    if missing:
        raise ValueError(f"Manifest group(s) are not assigned to a split: {', '.join(sorted(missing))}")
    digest_splits: Dict[str, str] = {}
    specimen_splits: Dict[str, str] = {}
    acquisition_splits: Dict[str, str] = {}
    for split, groups in splits.items():
        for group in groups:
            for record in by_group[group]:
                for identity, mapping, label in (
                    (record.specimen_id, specimen_splits, "specimen"),
                    (record.acquisition_id, acquisition_splits, "acquisition"),
                ):
                    previous_identity_split = mapping.setdefault(identity, split)
                    if previous_identity_split != split:
                        raise ValueError(f"{label} {identity!r} leaks across {previous_identity_split} and {split}")
                if record.input_sha256:
                    previous = digest_splits.setdefault(record.input_sha256, split)
                    if previous != split:
                        raise ValueError(f"Input hash {record.input_sha256} leaks across {previous} and {split}")


def inspect_manifest(root: Path, records: Sequence[BudSequenceRecord], verify_hashes: bool = True) -> DatasetInventory:
    errors, warnings, quarantined = [], [], []
    for record in records:
        if "time_reversed" in record.flags or Path(record.image_path).name.startswith("inverted_"):
            quarantined.append(record.sequence_id)
        try:
            image = _resolved_child(root, record.image_path)
            annotation = _resolved_child(root, record.annotation_path)
        except ValueError as exc:
            errors.append(f"{record.sequence_id}: {exc}")
            continue
        if not image.is_file():
            errors.append(f"{record.sequence_id}: image not found: {image}")
        if not annotation.exists():
            errors.append(f"{record.sequence_id}: annotations not found: {annotation}")
        if verify_hashes and image.is_file() and record.input_sha256 and sha256_file(image) != record.input_sha256:
            errors.append(f"{record.sequence_id}: input hash mismatch")
        annotation_digest_path = annotation / "events.json" if annotation.is_dir() else annotation
        if verify_hashes and annotation_digest_path.is_file() and record.annotation_sha256 and sha256_file(annotation_digest_path) != record.annotation_sha256:
            errors.append(f"{record.sequence_id}: annotation hash mismatch")
        if record.timestamps_s is None and record.frame_interval_s is None:
            warnings.append(f"{record.sequence_id}: missing timing metadata")
        if record.pixel_size_um is None:
            warnings.append(f"{record.sequence_id}: missing spatial calibration")
    return DatasetInventory(records, sorted(quarantined), errors, warnings)


def infer_legacy_acquisition_group(filename: PathLike) -> str:
    """Infer the acquisition prefix encoded by a legacy pair filename."""
    stem = Path(filename).stem
    if stem.startswith("inverted_"):
        stem = stem[len("inverted_"):]
    match = re.search(r"_\d+$", stem)
    if match is None:
        raise ValueError(
            f"Legacy training filename must end in an underscore and frame number: {Path(filename).name!r}"
        )
    group = stem[:match.start()]
    if not group:
        raise ValueError(f"Legacy training filename has an empty acquisition prefix: {Path(filename).name!r}")
    return group


def legacy_training_records(root: PathLike) -> Tuple[List[BudSequenceRecord], DatasetInventory]:
    dataset_root = Path(root).expanduser().resolve()
    image_root, mask_root = dataset_root / "image", dataset_root / "mask"
    records = []
    errors = []
    for image in sorted(image_root.glob("*.tif")):
        mask = mask_root / image.name
        if not mask.is_file():
            errors.append(f"Missing mask for {image.name}")
            continue
        flags = ["legacy_import", "metadata_inferred"]
        if image.name.startswith("inverted_"):
            flags.append("time_reversed")
        sequence_id = image.stem
        acquisition_group = infer_legacy_acquisition_group(image.name)
        records.append(BudSequenceRecord(
            sequence_id=sequence_id,
            image_path=image.relative_to(dataset_root).as_posix(),
            annotation_path=mask.relative_to(dataset_root).as_posix(),
            specimen_id=f"provisional:{acquisition_group}",
            acquisition_id=acquisition_group,
            split_group=acquisition_group,
            frame_indices=(0, 1),
            input_sha256=sha256_file(image),
            annotation_sha256=sha256_file(mask),
            flags=flags,
            provenance={
                "adapter": "legacy_training_pairs_v1",
                "acquisition_group_rule": "remove inverted_ prefix and final _<frame-number>",
            },
        ))
    warnings = [
        "Legacy pair records are provisional: timing, calibration, annotation provenance, and source grouping require review",
        "Provisional records are blocked from normal training unless explicitly allowed for a non-production experiment",
    ]
    inventory = DatasetInventory(records, [r.sequence_id for r in records if "time_reversed" in r.flags], errors, warnings)
    return records, inventory


def augment_crop(pair: np.ndarray, target: np.ndarray, valid: np.ndarray, rng: np.random.RandomState, category: str, config: BudConfig):
    """Apply seeded spatially aligned and frame-aware training augmentation."""
    settings = config.augmentation
    x, y, v = pair.copy(), target.copy(), valid.copy()
    if not settings.enabled:
        return x, y, v
    if rng.rand() < settings.flip_probability:
        x, y, v = x[:, :, ::-1].copy(), y[:, :, ::-1].copy(), v[:, :, ::-1].copy()
    if rng.rand() < settings.flip_probability:
        x, y, v = x[:, ::-1, :].copy(), y[:, ::-1, :].copy(), v[:, ::-1, :].copy()
    if rng.rand() < settings.rotate90_probability:
        turns = int(rng.randint(1, 4))
        x = np.rot90(x, turns, axes=(-2, -1)).copy()
        y = np.rot90(y, turns, axes=(-2, -1)).copy()
        v = np.rot90(v, turns, axes=(-2, -1)).copy()
    common_gain = 1.0 + rng.uniform(-settings.common_gain_fraction, settings.common_gain_fraction)
    individual = 1.0 + rng.uniform(-settings.independent_gain_fraction, settings.independent_gain_fraction, size=(2, 1, 1))
    x *= np.float32(common_gain) * individual.astype(np.float32)
    if settings.blur_sigma_max > 0:
        for channel in range(2):
            sigma = rng.uniform(0.0, settings.blur_sigma_max)
            if sigma > 0:
                x[channel] = ndimage.gaussian_filter(x[channel], sigma=sigma, mode="nearest")
    if settings.gaussian_noise_std > 0:
        x += rng.normal(0.0, settings.gaussian_noise_std, size=x.shape).astype(np.float32)
    if settings.hot_pixel_probability > 0:
        selected = rng.rand(*x.shape) < settings.hot_pixel_probability
        x[selected] = rng.randint(0, 2, size=int(selected.sum())).astype(np.float32)
    if category != "positive" and settings.motion_max_shift_px > 0 and rng.rand() < settings.motion_hard_negative_probability:
        shift = rng.randint(-settings.motion_max_shift_px, settings.motion_max_shift_px + 1, size=2)
        if not np.any(shift):
            shift[0] = settings.motion_max_shift_px
        x[1] = ndimage.shift(x[1], shift=tuple(int(item) for item in shift), order=1, mode="nearest", prefilter=False)
    return np.clip(x, 0.0, 1.0).astype(np.float32), y, v


class BudDataset(Dataset):
    """Lazy canonical sequence dataset returning aligned temporal crops."""

    def __init__(self, root: Path, records: Sequence[BudSequenceRecord], config: BudConfig, training: bool = True):
        self.root = Path(root).resolve()
        self.records = [record for record in records if "time_reversed" not in record.flags]
        self.config = config
        self.training = training
        self.epoch = 0
        self.index: List[Tuple[int, int, str]] = []
        for record_index, record in enumerate(self.records):
            annotations = self._annotations(record)
            confirmed = {event.transition_index for event in annotations.events if event.status == "confirmed"}
            hard = {event.transition_index for event in annotations.events if event.status == "rejected"}
            for transition in annotations.reviewed_transitions:
                category = "positive" if transition in confirmed else "hard_negative" if transition in hard else "negative"
                self.index.append((record_index, transition, category))
        if not self.index:
            raise ValueError("BudDataset contains no reviewed transitions")

    def _annotations(self, record: BudSequenceRecord) -> AnnotationSet:
        path = _resolved_child(self.root, record.annotation_path)
        if path.is_file() and path.suffix.lower() in (".tif", ".tiff"):
            from .annotations import annotation_set_from_binary_mask
            mask = tifffile.imread(str(path))
            return annotation_set_from_binary_mask(mask, record.metadata(str(_resolved_child(self.root, record.image_path))))
        annotations = load_annotations(path)
        if annotations.metadata.sequence_id != record.sequence_id:
            raise ValueError(
                f"Annotation sequence {annotations.metadata.sequence_id!r} does not match manifest {record.sequence_id!r}"
            )
        if annotations.metadata.frame_count != len(record.frame_indices):
            raise ValueError(f"Annotation frame count does not match manifest for {record.sequence_id}")
        return annotations

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @property
    def categories(self) -> List[str]:
        return [item[2] for item in self.index]

    def __len__(self) -> int:
        return len(self.index)

    def sample_identity(self, index: int) -> Dict[str, Any]:
        record_index, transition, category = self.index[index]
        record = self.records[record_index]
        return {
            "sequence_id": record.sequence_id,
            "transition_index": int(transition),
            "split_group": record.split_group,
            "category": category,
        }

    def _crop(self, pair: np.ndarray, target: np.ndarray, valid: np.ndarray, rng: np.random.RandomState, positive: bool):
        size = self.config.training.crop_size
        rows, columns = target.shape
        if positive and np.any(target):
            row, column = np.argwhere(target)[rng.randint(int(target.sum()))]
            top = int(row) - rng.randint(size)
            left = int(column) - rng.randint(size)
        else:
            top = rng.randint(min(0, rows - size), max(1, rows)) if rows < size else rng.randint(0, rows - size + 1)
            left = rng.randint(min(0, columns - size), max(1, columns)) if columns < size else rng.randint(0, columns - size + 1)
        top = min(max(top, 0), max(0, rows - size))
        left = min(max(left, 0), max(0, columns - size))
        bottom, right = min(rows, top + size), min(columns, left + size)
        x = np.zeros((2, size, size), dtype=np.float32)
        y = np.zeros((1, size, size), dtype=np.float32)
        v = np.zeros((1, size, size), dtype=np.float32)
        height, width = bottom - top, right - left
        x[:, :height, :width] = pair[:, top:bottom, left:right]
        y[0, :height, :width] = target[top:bottom, left:right]
        v[0, :height, :width] = valid[top:bottom, left:right]
        return x, y, v

    def __getitem__(self, index: int):
        record_index, transition, category = self.index[index]
        record = self.records[record_index]
        image_path = _resolved_child(self.root, record.image_path)
        frames, _ = load_tiff_sequence(image_path, record.axes)
        annotations = self._annotations(record)
        target_stack, scorable_stack = annotations.target_and_scorable_mask()
        pair, _ = normalize_pair(np.stack((frames[transition], frames[transition + 1])), self.config.preprocessing)
        if not self.training:
            return (
                torch.from_numpy(pair.astype(np.float32, copy=False)),
                torch.from_numpy(target_stack[transition][None].astype(np.float32, copy=False)),
                torch.from_numpy(scorable_stack[transition][None].astype(np.float32, copy=False)),
            )
        rng = np.random.RandomState(self.config.training.seed + self.epoch * 1000003 + index)
        pair, target, valid = self._crop(pair, target_stack[transition], scorable_stack[transition], rng, category == "positive")
        pair, target, valid = augment_crop(pair, target, valid, rng, category, self.config)
        return torch.from_numpy(pair), torch.from_numpy(target), torch.from_numpy(valid)


def balanced_sampler(dataset: BudDataset, sample_count: Optional[int] = None) -> WeightedRandomSampler:
    requested = {
        "positive": dataset.config.training.positive_fraction,
        "negative": dataset.config.training.random_negative_fraction,
        "hard_negative": dataset.config.training.hard_negative_fraction,
    }
    counts = {name: dataset.categories.count(name) for name in requested}
    weights = []
    for category in dataset.categories:
        fraction = requested[category]
        weights.append(0.0 if counts[category] == 0 else fraction / counts[category])
    if not any(weights):
        raise ValueError("No sample category has a nonzero configured weight")
    generator = torch.Generator().manual_seed(dataset.config.training.seed + dataset.epoch)
    return WeightedRandomSampler(weights, sample_count or len(dataset), replacement=True, generator=generator)


def compute_pos_weight(dataset: BudDataset) -> float:
    positives = 0
    negatives = 0
    for index in range(len(dataset)):
        _, target, valid = dataset[index]
        mask = valid > 0
        positives += int(torch.logical_and(target > 0, mask).sum())
        negatives += int(torch.logical_and(target <= 0, mask).sum())
    if positives == 0:
        return 1.0
    return float(min(dataset.config.training.pos_weight_cap, max(1.0, negatives / positives)))
