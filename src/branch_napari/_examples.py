"""Catalog-resolved example movies and their relationship to training data.

Pure and Qt-free. Every path resolves through ``branch.shared.paths``; nothing
here hardcodes an absolute location or derives one from the working directory.

The independence claim this module supports is deliberately narrow:

    No overlap detected by the available filename, array-shape, hash, and
    inferred-group identifiers. Biological and specimen independence is *not*
    established.

That wording is load-bearing. The filename-derived groups the BUD training data
carries cannot show that two acquisitions came from different animals, and the
26-clip diagnostic set was inspected after the model was trained.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from ._core import TrainingRelation, TrainingRelationReport, sha256_file, training_relation_report

PathLike = Union[str, Path]

#: Catalog key holding the packaged diagnostic clips.
EXAMPLE_DATASET_KEY = "new_branch_validation"

#: The default clip, agreed with the user. A 2024-03 acquisition at (1464, 956).
EXAMPLE_MOVIE_DIRECTORY = "MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158"
EXAMPLE_MOVIE_FILENAME = "movie.tif"

#: The catalog root whose members warrant a SEG training-data warning.
SEG_TRAINING_DATASET_KEY = "membrane_training"

INDEPENDENCE_CLAIM = (
    "No overlap detected by the available filename, array-shape, hash, and inferred-group "
    "identifiers. Biological and specimen independence is not established."
)

DEFAULT_EXAMPLE_CAVEAT = (
    "This clip is the hardest case in the packaged diagnostic set: it carries 28 ground-truth "
    "events, more than any of the other 25, and the exploratory checkpoint recovers 13 of them "
    "at the legacy operating point where the packaged legacy predictions recover 20. Treat it as "
    "a functional demo and a known diagnostic case, never as an unbiased accuracy example."
)

# Deterministic BUD/AGE fallbacks used only when the configured model key has no
# direct checkpoint. SEG is intentionally absent: its production path is the
# shared, content-addressed model registry and never a legacy checkpoint.
DEFAULT_BUD_CAMPAIGN_RELATIVE = Path(
    "bud/exploratory/20260724T225039Z/runs/"
    "sweep_lr_2e-04_seed_20260723/best/model.pth"
)
DEFAULT_BUD_CAMPAIGN_SHA256 = (
    "164c139e0b9c6f93997ec86a376614735a8267dde0c6f8bdf50cd379105b7c05"
)
DEFAULT_BUD_OPERATING_THRESHOLD = 0.95
DEFAULT_BUD_MIN_AREA_PX = 1

# --------------------------------------------------------------------------
# AGE example data
# --------------------------------------------------------------------------

#: AGE cannot use the SEG/BUD example. That clip holds 11 frames and AGE needs
#: 64 for one temporal window, so three separate library guards refuse it. The
#: substitute is the *same acquisition at full length*: identical name, identical
#: (1464, 956) frame footprint, 360 frames. The 11-frame clip is a cut from it.
AGE_EXAMPLE_DATASET_KEY = "age_validation_real"
AGE_EXAMPLE_MOVIE_DIRECTORY = "class_IV/MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1"
AGE_EXAMPLE_MOVIE_FILENAME = "movie_dt60s_ij_sift.tif"

#: Every clip in this dataset carries the same relation, so the caveat is shared
#: rather than per-clip. The AGE checkpoints were selected on *synthetic* groups
#: from ``age_training``, so no real movie is selection data -- but these ten are
#: the real-movie evaluation set of record, which is not the same thing as an
#: untouched holdout.
AGE_EXAMPLE_CAVEAT = (
    "The AGE checkpoints were selected entirely on synthetic groups from the artificial "
    "age_training corpus, so no real movie here is model-selection data. These ten "
    "acquisitions are, however, the real-movie evaluation set of record. Treat them as a "
    "functional demo and the established evaluation corpus, never as an untouched holdout."
)

AGE_CLIP_NOTE = (
    "Outside the AGE training and selection data, which is synthetic. Part of the "
    "real-movie evaluation set of record."
)

#: The BRANCH.TOT dock's default movie: the CIV06 acquisition
#: (``class-iv-2024-03-06-ppkiii-ddac-e1-a4``), source of supplementary movie
#: S10 v2, which the owner prefers over v1 (2026-10-30). Same dataset and file
#: name as the AGE examples; the directory name really ends in ``.tif``.
TOT_EXAMPLE_MOVIE_DIRECTORY = "class_IV/MAX_24-03-06--ppkIII_ddaC_e1_A4_1m_10h_t1.tif"

DEFAULT_AGE_CAMPAIGN_RELATIVE = Path(
    "age/exploratory/20260725T235539Z_seven_hour/runs/"
    "legacy_scalar_unet_seed_2/best/model.pth"
)
DEFAULT_AGE_CAMPAIGN_SHA256 = (
    "b1e3fc29a9f4b9862863fdef73d8d4313372b7bbf8c091d4c4f1b8167df45d5e"
)
#: Where the campaign's split manifest sits relative to a run checkpoint:
#: ``<campaign>/runs/<run>/best/model.pth`` -> ``<campaign>/inputs/splits.json``.
AGE_CAMPAIGN_SPLITS_RELATIVE = Path("inputs/splits.json")
#: The campaign's locked synthetic test, written once *after* selection.
AGE_CAMPAIGN_LOCKED_TEST_RELATIVE = Path("selection/locked_synthetic_test.json")
_AGE_CAMPAIGN_PARENT_DEPTH = 3

#: The metric of record for AGE (`docs/BRANCH_AGE_IMPLEMENTATION_PLAN.md` §7).
AGE_METRIC_NAME = "age_category_mae"


class SplitRelation(str, Enum):
    """How a clip relates to a checkpoint's recorded splits."""

    TRAIN = "train"
    SELECTION = "selection"
    ABSENT = "not in training data"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ClipRecord:
    """One candidate example clip and what is known about its provenance."""

    directory: str
    path: Path
    acquisition_group: Optional[str]
    relation: SplitRelation
    note: str = ""

    @property
    def is_safe_default(self) -> bool:
        return self.relation is SplitRelation.ABSENT


@dataclass(frozen=True)
class ExampleMovie:
    """A resolved example, or a structured explanation of why there is none."""

    available: bool
    dataset_key: str = EXAMPLE_DATASET_KEY
    path: Optional[Path] = None
    directory: str = EXAMPLE_MOVIE_DIRECTORY
    reason: str = ""
    independence_claim: str = INDEPENDENCE_CLAIM
    caveat: str = DEFAULT_EXAMPLE_CAVEAT

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": bool(self.available),
            "dataset_key": self.dataset_key,
            "path": None if self.path is None else str(self.path),
            "directory": self.directory,
            "reason": self.reason,
            "independence_claim": self.independence_claim,
            "caveat": self.caveat,
        }


@dataclass(frozen=True)
class DefaultCheckpoint:
    """A reproducible automatic checkpoint choice, or why none is available."""

    available: bool
    module: str
    path: Optional[Path] = None
    source: str = ""
    reason: str = ""
    expected_sha256: Optional[str] = None
    probability_threshold: Optional[float] = None
    min_area_px: Optional[int] = None


def _resolve_movie(
    dataset_key: str,
    directory: str,
    filename: str,
    caveat: str,
    data_root: Optional[PathLike],
) -> ExampleMovie:
    """Resolve one catalog-relative movie, or report why it is unavailable.

    Returns a structured "not provisioned" result rather than raising, because a
    missing dataset is an ordinary state on a machine without ``data/``.
    """
    from branch.shared.paths import DataPathError, resolve_dataset

    try:
        root = resolve_dataset(dataset_key, data_root)
    except DataPathError as exc:
        return ExampleMovie(False, dataset_key=dataset_key, directory=directory,
                            reason=str(exc), caveat=caveat)
    candidate = root / directory / filename
    if not candidate.is_file():
        return ExampleMovie(
            False,
            dataset_key=dataset_key,
            directory=directory,
            caveat=caveat,
            reason=(
                f"Dataset {dataset_key!r} resolved to {root}, but the example clip "
                f"{directory}/{filename} is not present."
            ),
        )
    return ExampleMovie(True, dataset_key=dataset_key, path=candidate,
                        directory=directory, caveat=caveat)


def resolve_example(data_root: Optional[PathLike] = None) -> ExampleMovie:
    """Resolve the default SEG/BUD example clip."""
    return _resolve_movie(
        EXAMPLE_DATASET_KEY,
        EXAMPLE_MOVIE_DIRECTORY,
        EXAMPLE_MOVIE_FILENAME,
        DEFAULT_EXAMPLE_CAVEAT,
        data_root,
    )


def _dataset_movies(
    dataset_key: str,
    filename: str,
    data_root: Optional[PathLike],
) -> List[Path]:
    """Every movie of one filename under a catalog key, or nothing.

    An unprovisioned dataset yields an empty list rather than an exception: a
    picker with no entries is an ordinary state on a machine without ``data/``.
    """
    from branch.shared.paths import DataPathError, resolve_dataset

    try:
        root = resolve_dataset(dataset_key, data_root)
    except DataPathError:
        return []
    return sorted(root.rglob(filename))


def resolve_age_example(data_root: Optional[PathLike] = None) -> ExampleMovie:
    """Resolve the default AGE example movie.

    A different dataset key from SEG and BUD by necessity, not by preference:
    the shared 11-frame clip is shorter than AGE's 64-frame temporal window.
    """
    return _resolve_movie(
        AGE_EXAMPLE_DATASET_KEY,
        AGE_EXAMPLE_MOVIE_DIRECTORY,
        AGE_EXAMPLE_MOVIE_FILENAME,
        AGE_EXAMPLE_CAVEAT,
        data_root,
    )


def resolve_tot_example(data_root: Optional[PathLike] = None) -> ExampleMovie:
    """Resolve the BRANCH.TOT dock's default movie, the source of S10 v2 (CIV06).

    TOT runs AGE among its stages, so it draws from AGE's full-length real
    corpus (the 11-frame SEG/BUD clip is shorter than one AGE window).
    """
    return _resolve_movie(
        AGE_EXAMPLE_DATASET_KEY,
        TOT_EXAMPLE_MOVIE_DIRECTORY,
        AGE_EXAMPLE_MOVIE_FILENAME,
        AGE_EXAMPLE_CAVEAT,
        data_root,
    )


def resolve_default_checkpoint(
    module: str,
    data_root: Optional[PathLike] = None,
    output_root: Optional[PathLike] = None,
) -> DefaultCheckpoint:
    """Resolve a preferred BUD/AGE checkpoint, then one reviewed fallback.

    The configured ``data/models/<key>/`` checkpoint always wins. The fallbacks
    make the locally provisioned widgets immediately usable without moving large
    artifacts. BUD uses the exact campaign-selected checkpoint and pins its
    SHA-256 before deserialization; AGE uses its pinned campaign selection.

    SEG deliberately does not pass through this legacy checkpoint helper. Its
    widget resolves canonical aliases ``seg-default`` and ``seg-soma-default``
    through ``branch.models`` and loads only registry-verified safetensors.
    """
    from branch.shared.paths import (
        DataPathError,
        repository_root,
        resolve_checkpoint,
        resolve_model,
    )

    normalized = str(module).lower()
    keys = {
        "bud": "new_branch_detection",
        "age": "age_estimation",
    }
    if normalized == "seg":
        raise ValueError(
            "SEG models resolve through the shared branch.models registry; "
            "use canonical aliases 'seg-default' and 'seg-soma-default'"
        )
    if normalized not in keys:
        raise ValueError(f"module must be 'bud' or 'age', got {module!r}")

    failures: List[str] = []
    key = keys[normalized]
    try:
        configured = resolve_checkpoint(resolve_model(key, data_root))
        return DefaultCheckpoint(
            True,
            normalized,
            configured,
            source=f"configured model key {key}",
        )
    except DataPathError as exc:
        failures.append(str(exc))

    if output_root is not None:
        root = Path(output_root).expanduser().resolve()
    elif os.environ.get("VALIDATION_OUTPUT_ROOT"):
        root = Path(os.environ["VALIDATION_OUTPUT_ROOT"]).expanduser().resolve()
    else:
        root = (repository_root() / "data" / "outputs").resolve()
    if normalized == "bud":
        candidate = root / DEFAULT_BUD_CAMPAIGN_RELATIVE
        if candidate.is_file():
            return DefaultCheckpoint(
                True,
                normalized,
                candidate.resolve(),
                source="reviewed exploratory BUD campaign selection (provisional)",
                expected_sha256=DEFAULT_BUD_CAMPAIGN_SHA256,
                probability_threshold=DEFAULT_BUD_OPERATING_THRESHOLD,
                min_area_px=DEFAULT_BUD_MIN_AREA_PX,
            )
        failures.append(f"BUD campaign checkpoint is absent: {candidate}")
    else:
        candidate = root / DEFAULT_AGE_CAMPAIGN_RELATIVE
        if candidate.is_file():
            return DefaultCheckpoint(
                True,
                normalized,
                candidate.resolve(),
                source=(
                    "reviewed exploratory AGE campaign selection "
                    "(legacy_scalar_unet seed 2, provisional)"
                ),
                expected_sha256=DEFAULT_AGE_CAMPAIGN_SHA256,
            )
        failures.append(f"AGE campaign checkpoint is absent: {candidate}")

    return DefaultCheckpoint(
        False,
        normalized,
        reason="; ".join(failures),
    )


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitsRecord:
    """A checkpoint's recorded training splits, with hash verification state."""

    available: bool
    path: Optional[Path] = None
    train: Tuple[str, ...] = ()
    validation: Tuple[str, ...] = ()
    test: Tuple[str, ...] = ()
    hash_verified: Optional[bool] = None
    reason: str = ""

    def relation_for(self, acquisition_group: Optional[str]) -> SplitRelation:
        if not self.available or acquisition_group is None:
            return SplitRelation.UNKNOWN
        if acquisition_group in self.train:
            return SplitRelation.TRAIN
        if acquisition_group in self.validation or acquisition_group in self.test:
            return SplitRelation.SELECTION
        return SplitRelation.ABSENT


def read_checkpoint_splits(checkpoint_payload: Mapping[str, Any]) -> SplitsRecord:
    """Read and hash-verify the splits a BUD checkpoint points at.

    The checkpoint records ``training_provenance.splits`` as ``{path, sha256}``,
    so a moved *or modified* splits file is detectable. The path is absolute and
    machine-local under a gitignored tree, so absence is expected rather than
    exceptional -- it yields ``available=False``, never an exception.
    """
    provenance = checkpoint_payload.get("training_provenance")
    provenance = provenance if isinstance(provenance, Mapping) else {}
    entry = provenance.get("splits")
    if not isinstance(entry, Mapping) or not entry.get("path"):
        return SplitsRecord(False, reason="Checkpoint records no training splits reference")
    target = Path(str(entry["path"]))
    if not target.is_file():
        return SplitsRecord(
            False, path=target, hash_verified=False,
            reason=f"Recorded splits file is absent: {target}",
        )
    recorded = entry.get("sha256")
    verified: Optional[bool] = None
    if recorded:
        try:
            verified = sha256_file(target) == str(recorded).lower()
        except OSError:
            verified = False
    if verified is False:
        return SplitsRecord(
            False, path=target, hash_verified=False,
            reason=f"Splits file does not match its recorded hash: {target}",
        )
    try:
        with target.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError) as exc:
        return SplitsRecord(False, path=target, hash_verified=verified,
                            reason=f"Splits file is unreadable: {exc}")
    return SplitsRecord(
        True, path=target,
        train=tuple(payload.get("train", ())),
        validation=tuple(payload.get("validation", ())),
        test=tuple(payload.get("test", ())),
        hash_verified=verified,
    )


def acquisition_group_for(directory_name: str) -> Optional[str]:
    """Infer a clip's acquisition group with the same rule the training data uses.

    Reuses ``branch.bud.data.infer_legacy_acquisition_group`` rather than
    reimplementing it, so the picker and the training manifest can never drift.

    The ``.tif`` suffix is appended deliberately. That helper takes a *filename*
    and calls ``Path(...).stem``, which truncates at the last dot -- and these
    clip directories are named like ``23.12.07 221NG overnight 30s-cut_1_355``,
    so passing the bare directory name yields ``23.12`` and the rule then fails.
    Giving it an extension to strip makes the stem the full name.
    """
    from branch.bud.data import infer_legacy_acquisition_group

    try:
        return infer_legacy_acquisition_group(f"{directory_name}.tif")
    except ValueError:
        return None


def list_example_clips(
    splits: Optional[SplitsRecord] = None,
    data_root: Optional[PathLike] = None,
) -> List[ClipRecord]:
    """Enumerate every clip under the example dataset key, labelled by relation.

    Labelling *every* clip matters: several of the packaged clips belong to the
    campaign's own validation groups -- the ones that selected both the
    checkpoint and its operating threshold -- so an operator browsing away from
    the default can otherwise land silently on selection data.
    """
    records: List[ClipRecord] = []
    for movie in _dataset_movies(EXAMPLE_DATASET_KEY, EXAMPLE_MOVIE_FILENAME, data_root):
        directory = movie.parent.name
        group = acquisition_group_for(directory)
        relation = splits.relation_for(group) if splits is not None else SplitRelation.UNKNOWN
        note = ""
        if relation is SplitRelation.SELECTION:
            note = "Belongs to a group used to select the checkpoint and its operating point."
        elif relation is SplitRelation.TRAIN:
            note = "Belongs to a training group."
        elif relation is SplitRelation.UNKNOWN:
            note = "No verified splits available; relation to training data is unknown."
        records.append(ClipRecord(directory, movie, group, relation, note))
    return records


def read_age_campaign_splits(
    checkpoint_path: PathLike,
    expected_sha256: Optional[str] = None,
) -> SplitsRecord:
    """Read and hash-verify the split manifest of the AGE campaign that produced
    ``checkpoint_path``.

    AGE checkpoints cannot be read the way :func:`read_checkpoint_splits` reads
    BUD ones. A ``branch.age.checkpoint/v1`` payload records only
    ``split_manifest_sha256`` -- a hash, with no embedded group lists and no
    ``{path, sha256}`` reference. So the manifest has to be located by the
    campaign's own layout, ``<campaign>/runs/<run>/best/model.pth`` beside
    ``<campaign>/inputs/splits.json``, and then verified against that hash.

    ``expected_sha256`` is the value from the checkpoint metadata. It is optional
    so the caller may skip deserializing the checkpoint purely to label a picker;
    without it the groups are still read but ``hash_verified`` stays ``None``.

    Never raises. A campaign directory that has been moved, pruned, or was never
    laid out this way yields ``available=False`` with a reason.
    """
    target = Path(checkpoint_path).expanduser().resolve()
    parents = target.parents
    if len(parents) <= _AGE_CAMPAIGN_PARENT_DEPTH:
        return SplitsRecord(False, reason=f"Checkpoint path is too shallow to hold a campaign: {target}")
    manifest = parents[_AGE_CAMPAIGN_PARENT_DEPTH] / AGE_CAMPAIGN_SPLITS_RELATIVE
    if not manifest.is_file():
        return SplitsRecord(
            False, path=manifest,
            reason=f"AGE campaign split manifest is absent: {manifest}",
        )
    verified: Optional[bool] = None
    if expected_sha256:
        try:
            verified = sha256_file(manifest) == str(expected_sha256).lower()
        except OSError:
            verified = False
        if verified is False:
            return SplitsRecord(
                False, path=manifest, hash_verified=False,
                reason=f"AGE split manifest does not match its recorded hash: {manifest}",
            )
    try:
        with manifest.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError) as exc:
        return SplitsRecord(False, path=manifest, hash_verified=verified,
                            reason=f"AGE split manifest is unreadable: {exc}")
    return SplitsRecord(
        True, path=manifest,
        train=tuple(payload.get("train", ())),
        validation=tuple(payload.get("validation", ())),
        test=tuple(payload.get("test", ())),
        hash_verified=verified,
    )


@dataclass(frozen=True)
class AgeMetric:
    """One recorded ``age_category_mae`` and, critically, *what it was measured on*.

    The scope is not decoration. Three different ``age_category_mae`` values exist
    in this repository and they are not interchangeable:

    * **12.028** — this checkpoint on the campaign's locked synthetic test,
      evaluated once *after* selection. The only held-out number for this model.
    * **10.252** — this checkpoint's validation score, which *chose* it, so it is
      optimistically biased by selection.
    * **8.206** — the score of the **packaged legacy artifact** on the real
      ten-movie corpus (`docs/BRANCH_AGE_IMPLEMENTATION_RED_TEAM_REPORT.md`). It
      belongs to a different model entirely. It is the most flattering number and
      it is measured on exactly the movies this widget offers, which is precisely
      why attaching it to this checkpoint would be the easy mistake to make.
      ``docs/BRANCH_AGE_MODEL_SELECTION_DECISION.md`` states outright that the
      campaign numbers "are not comparable to the 8.206".

    Nothing here computes a metric; every value is read from a recorded artifact.
    """

    available: bool
    value: Optional[float] = None
    scope: str = ""
    reason: str = ""

    def render(self) -> str:
        """One short line for the widget, naming the metric and its scope."""
        if not self.available or self.value is None:
            return ""
        return f"{AGE_METRIC_NAME} {self.value:.3f} frames ({self.scope})."


def read_age_metric(
    checkpoint_path: PathLike,
    checkpoint_payload: Optional[Mapping[str, Any]] = None,
) -> AgeMetric:
    """The best available measured performance figure for one AGE checkpoint.

    Prefers the campaign's **locked synthetic test** over the checkpoint's own
    validation metric, because the validation split selected the checkpoint and a
    selection metric is not a performance estimate. The locked test was evaluated
    exactly once, afterwards.

    The test file is located by the campaign's own layout,
    ``<campaign>/runs/<run>/best/model.pth`` beside
    ``<campaign>/selection/locked_synthetic_test.json`` -- the same rule
    :func:`read_age_campaign_splits` already uses, because a checkpoint records no
    pointer to either file.

    Falls back to the checkpoint's recorded validation metric when the campaign
    directory has been moved or pruned, labelled as validation so the two can
    never be read as the same thing. Never raises.
    """
    target = Path(checkpoint_path).expanduser().resolve()
    parents = target.parents
    if len(parents) > _AGE_CAMPAIGN_PARENT_DEPTH:
        locked = parents[_AGE_CAMPAIGN_PARENT_DEPTH] / AGE_CAMPAIGN_LOCKED_TEST_RELATIVE
        if locked.is_file():
            try:
                with locked.open("r", encoding="utf-8") as stream:
                    payload = json.load(stream)
                value = payload.get(AGE_METRIC_NAME)
                if value is not None:
                    return AgeMetric(True, float(value), "locked synthetic test")
            except (OSError, ValueError, TypeError):
                pass  # fall through to the checkpoint's own metric

    metrics = (checkpoint_payload or {}).get("metrics")
    value = metrics.get(AGE_METRIC_NAME) if isinstance(metrics, Mapping) else None
    if value is not None:
        try:
            return AgeMetric(True, float(value), "internal validation, used for selection")
        except (TypeError, ValueError):
            pass
    return AgeMetric(False, reason="No recorded age_category_mae could be read.")


def list_age_example_clips(
    splits: Optional[SplitsRecord] = None,
    data_root: Optional[PathLike] = None,
) -> List[ClipRecord]:
    """Enumerate every real AGE movie, all labelled with the same relation.

    Unlike the BUD picker, this does not vary the label per clip, because the
    relation genuinely does not vary. The AGE splits are synthetic group names
    from ``age_training`` (``*_base_state_new_branches_age``), so no real
    acquisition can appear in any of them and every clip is outside the training
    and selection data. Reporting ten identical ``ABSENT`` labels through BUD's
    vocabulary would be true but would read as "clean holdout"; the shared note
    says what is actually the case.

    ``splits``, when supplied and hash-verified, upgrades that from an assertion
    to a checked fact: the disjointness is confirmed against the real group list
    rather than assumed.
    """
    return list_plugin_clips("age", splits, data_root)


#: The portable SEG release records source and conversion provenance, but no
#: complete historical training-membership manifest. Picker notes therefore make
#: no independence claim. The widget separately emits a warning only for paths
#: known to sit inside the catalogued SEG training root.
SEG_CLIP_UNKNOWN_RELATION = (
    "Relation to the SEG training data is unknown: the release records no complete "
    "training-membership manifest."
)

PACKAGED_CLIP_NOTE = (
    "Packaged diagnostic clip and the default for SEG and BUD -- 11 frames, the shortest "
    "movie offered, and too short for AGE."
)

FULL_MOVIE_NOTE = "Full-length real acquisition from the ten-movie evaluation corpus."


def list_plugin_clips(
    module: str,
    splits: Optional[SplitsRecord] = None,
    data_root: Optional[PathLike] = None,
) -> List[ClipRecord]:
    """The movies a widget's picker offers, for any module. One implementation.

    Ordering is deliberate and shared:

    1. the packaged 11-frame diagnostic clip that :func:`resolve_example`
       resolves, so the first entry is the movie SEG and BUD already autoload and
       their existing defaults are preserved rather than replaced;
    2. every full-length real acquisition from ``age_validation_real`` -- the
       ten-movie evaluation corpus, in one order for every widget.

    **AGE omits the packaged clip**, which is the single justified difference: it
    holds 11 frames and AGE needs 64 for one temporal window, so offering it would
    put a permanently unusable entry at the top of AGE's list. Every other module
    gets eleven entries; AGE gets ten.

    ``splits`` labels each entry when the selected checkpoint records any. Absent
    splits mean ``UNKNOWN``, never ``ABSENT``: "no record says this movie was
    used" is not "records show it was not".
    """
    normalized = str(module).lower()
    if normalized not in ("seg", "bud", "age"):
        raise ValueError(f"module must be 'seg', 'bud', or 'age', got {module!r}")

    records: List[ClipRecord] = []
    if normalized != "age":
        default = _resolve_movie(
            EXAMPLE_DATASET_KEY,
            EXAMPLE_MOVIE_DIRECTORY,
            EXAMPLE_MOVIE_FILENAME,
            DEFAULT_EXAMPLE_CAVEAT,
            data_root,
        )
        if default.available and default.path is not None:
            group = acquisition_group_for(EXAMPLE_MOVIE_DIRECTORY)
            relation = (
                splits.relation_for(group) if splits is not None else SplitRelation.UNKNOWN
            )
            records.append(ClipRecord(
                EXAMPLE_MOVIE_DIRECTORY, default.path, group, relation,
                f"{PACKAGED_CLIP_NOTE} {_clip_relation_note(normalized, relation, splits)}",
            ))
    recorded: set = set()
    if splits is not None and splits.available:
        recorded = set(splits.train) | set(splits.validation) | set(splits.test)
    for movie in _dataset_movies(
        AGE_EXAMPLE_DATASET_KEY, AGE_EXAMPLE_MOVIE_FILENAME, data_root
    ):
        directory = movie.parent.name
        group = acquisition_group_for(directory)
        if directory in recorded or (group is not None and group in recorded):
            # A real acquisition matching a recorded group means the corpora
            # overlap. Report it loudly rather than smoothing it over.
            records.append(ClipRecord(
                directory, movie, group,
                splits.relation_for(group if group in recorded else directory),
                "UNEXPECTED: this acquisition matches a recorded split group.",
            ))
            continue
        relation = (
            splits.relation_for(group) if splits is not None and normalized != "age"
            else (SplitRelation.ABSENT if normalized == "age" else SplitRelation.UNKNOWN)
        )
        records.append(ClipRecord(
            directory, movie, group, relation,
            f"{FULL_MOVIE_NOTE} {_clip_relation_note(normalized, relation, splits)}",
        ))
    return records


def _clip_relation_note(
    module: str,
    relation: SplitRelation,
    splits: Optional[SplitsRecord],
) -> str:
    """One sentence of module-specific evidence for a clip's relation."""
    if module == "seg":
        return SEG_CLIP_UNKNOWN_RELATION
    if module == "age":
        if splits is not None and splits.available:
            recorded = len(set(splits.train) | set(splits.validation) | set(splits.test))
            return AGE_CLIP_NOTE + (
                f" Disjointness confirmed against {recorded} recorded synthetic groups."
                if splits.hash_verified
                else f" Checked against {recorded} recorded groups; manifest hash unverified."
            )
        return AGE_CLIP_NOTE + " Split manifest unavailable, so this is asserted, not checked."
    if relation is SplitRelation.SELECTION:
        return "Belongs to a group used to select the checkpoint and its operating point."
    if relation is SplitRelation.TRAIN:
        return "Belongs to a training group."
    if relation is SplitRelation.ABSENT:
        return "Not listed in the checkpoint's recorded splits."
    return "No verified splits available; relation to training data is unknown."


def list_seg_example_clips(data_root: Optional[PathLike] = None) -> List[ClipRecord]:
    """The SEG picker's movies. Thin wrapper over :func:`list_plugin_clips`."""
    return list_plugin_clips("seg", None, data_root)


def list_bud_example_clips(
    splits: Optional[SplitsRecord] = None,
    data_root: Optional[PathLike] = None,
) -> List[ClipRecord]:
    """The BUD picker's movies, labelled by the checkpoint's recorded splits."""
    return list_plugin_clips("bud", splits, data_root)


#: Maps the split vocabulary onto the box's four verdicts.
_SPLIT_TO_RELATION = {
    SplitRelation.TRAIN: TrainingRelation.INSIDE_TRAINING,
    SplitRelation.SELECTION: TrainingRelation.INSIDE_SELECTION,
    SplitRelation.ABSENT: TrainingRelation.OUTSIDE,
    SplitRelation.UNKNOWN: TrainingRelation.UNKNOWN,
}


def training_relation_for(
    module: str,
    clip: Optional[ClipRecord],
    splits: Optional[SplitsRecord],
    directory_name: Optional[str] = None,
    metric: Optional[AgeMetric] = None,
) -> TrainingRelationReport:
    """The verdict and evidence for one movie against one model's splits.

    One function for all three widgets, so the same situation cannot read
    differently depending on which dock is open. What varies by module is only the
    *evidence* sentence, because the three record their provenance differently:

    * **SEG** has no complete historical training-membership manifest, so this
      generic report remains ``UNKNOWN``. The live widget instead uses
      :func:`seg_training_warning_for` and displays only a positive path match.
    * **BUD** reads ``training_provenance.splits`` and matches the movie's
      filename-derived acquisition group against it, so it can genuinely
      distinguish inside from outside.
    * **AGE** is ``OUTSIDE`` by construction: its checkpoints were selected on
      synthetic groups from ``age_training``, which no real acquisition can match.
      The evidence records whether that was *checked* against the hash-verified
      manifest or merely asserted.
    """
    normalized = str(module).lower()
    name = directory_name or (clip.directory if clip is not None else None)

    if normalized == "seg":
        return training_relation_report(
            TrainingRelation.UNKNOWN,
            "The SEG release records no complete training-membership manifest, so an "
            "arbitrary movie cannot be shown to be inside or outside its training data.",
        )

    if normalized == "age":
        if clip is not None and clip.relation is SplitRelation.SELECTION:
            # The loud case from list_plugin_clips: a real movie matched a
            # recorded group, which would mean the corpora overlap.
            return training_relation_report(
                TrainingRelation.INSIDE_SELECTION,
                "UNEXPECTED: this acquisition matches a recorded AGE split group. "
                "The synthetic and real corpora were believed disjoint.",
            )
        # AGE was selected on synthetic groups no real acquisition can match, so
        # the verdict is structural. Spelling that argument out again here was
        # four lines restating the headline; the measured metric is what an
        # operator cannot get anywhere else in the dock.
        measured = metric.render() if metric is not None else ""
        return training_relation_report(
            TrainingRelation.OUTSIDE,
            f"Measured {measured}" if measured
            else "No recorded age_category_mae could be read for this checkpoint.",
        )

    group = clip.acquisition_group if clip is not None else acquisition_group_for(name or "")
    if splits is None or not splits.available:
        detail = "" if splits is None else f" {splits.reason}"
        return training_relation_report(
            TrainingRelation.UNKNOWN,
            f"The selected BUD checkpoint's recorded splits could not be read, so its "
            f"relation to acquisition group {group or 'unknown'} cannot be established."
            + detail,
        )
    relation = _SPLIT_TO_RELATION[splits.relation_for(group)]
    evidence = f"Movie acquisition group: {group or 'unknown'}."
    if group is None:
        relation = TrainingRelation.UNKNOWN
        evidence = (
            "This movie's filename does not yield an acquisition group, so it cannot "
            "be matched against the checkpoint's recorded splits."
        )
    elif splits.path is not None:
        evidence += f" Checked against {splits.path.name}"
        evidence += (
            " (hash verified)." if splits.hash_verified
            else " (hash not verified)." if splits.hash_verified is False
            else "."
        )
    return training_relation_report(relation, evidence)


def seg_training_warning_for(
    movie_path: PathLike,
    data_root: Optional[PathLike] = None,
) -> Optional[TrainingRelationReport]:
    """Return a warning only when the selected movie is inside SEG training data.

    Absence of a path match is intentionally silent rather than rendered as
    ``OUTSIDE`` or ``UNKNOWN``: the requested widget contract is warning-only,
    and the repository has no complete manifest proving arbitrary copied files
    are independent of the historical training corpus.
    """
    from branch.shared.paths import DataPathError, resolve_dataset

    try:
        training_root = resolve_dataset(SEG_TRAINING_DATASET_KEY, data_root).resolve()
    except DataPathError:
        return None
    target = Path(movie_path).expanduser().resolve()
    try:
        relative = target.relative_to(training_root)
    except ValueError:
        return None
    return training_relation_report(
        TrainingRelation.INSIDE_TRAINING,
        f"Selected movie is inside catalog dataset {SEG_TRAINING_DATASET_KEY!r}: {relative.as_posix()}",
    )


def describe_independence(
    splits: Optional[SplitsRecord],
    directory_name: str = EXAMPLE_MOVIE_DIRECTORY,
) -> Dict[str, Any]:
    """Summarize what can and cannot be claimed about one clip."""
    group = acquisition_group_for(directory_name)
    relation = splits.relation_for(group) if splits is not None else SplitRelation.UNKNOWN
    return {
        "directory": directory_name,
        "acquisition_group": group,
        "relation": relation.value,
        "splits_available": bool(splits is not None and splits.available),
        "splits_hash_verified": None if splits is None else splits.hash_verified,
        "claim": INDEPENDENCE_CLAIM,
        "specimen_independence_established": False,
        "caveat": DEFAULT_EXAMPLE_CAVEAT,
    }
