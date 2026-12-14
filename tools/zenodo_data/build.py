"""Build one retraining-data bundle as a reproducible ZIP from a verified inventory.

The archive holds ``zenodo_branch_data_<bundle>_<YYYYMMDD>/`` with README.md,
LICENSE, SHA256SUMS.txt, ``data/<data-root relative paths>`` and
``provenance/``.  Every data file is streamed from the data root and re-hashed
while it is written; a byte that differs from the inventory stops the build.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Union
import zipfile
import zlib

from tools.zenodo_models.build import (
    LICENSE_NAME,
    LICENSE_URL,
    MANUSCRIPT_AUTHORS,
    MANUSCRIPT_TITLE,
    _DATE,
    _checksums_text,
    _file_digests,
    _json_text,
    _license_text,
    _zip_info,
    copyright_line,
)

from .inventory import INVENTORY_SCHEMA, skeleton_rounds
from .spec import ARCHIVE_TOPS, BUNDLES, DEFLATED_BUNDLES

PathLike = Union[str, Path]
SIDECAR_SCHEMA = "branch.zenodo-data-bundle/v1"
CHECKSUM_FILE = "SHA256SUMS.txt"
MINIMUM_FREE_BYTES = 70 * 2**30  # owner: at least 70 GB must stay free on C:
_CHUNK_BYTES = 8 * 1024 * 1024

TITLES = {
    "seg": "SEG: skeleton (seg-default), soma (seg-soma-default) and the repository SEG recipe",
    "bud": "BUD: new-branch detection (repository recipe; bud-default itself cannot be retrained)",
    "age": "AGE: branch-age estimation (age-default)",
}

USAGE = {
    "seg": [
        "Repository recipe (membrane model, preflight and promotion gate on `skeleton_loop`):",
        "",
        "```powershell",
        "$env:VALIDATION_DATA_ROOT = '<extracted>\\{top}\\data'",
        "python -m branch.seg preflight",
        "python -m branch.seg train --dataset membrane_training --help",
        "```",
        "",
        "`seg-soma-default` legacy set (98 pairs, soma = mask label 3):",
        "",
        "```powershell",
        "python -m branch.seg train <extracted>\\{top}\\data\\{soma_path} --interest-value 3 --help",
        "```",
        "",
        "`seg-default` legacy set: `data/{skeleton_path}` (multi-label masks) and the catalog copy "
        "`skeletonization_training` (same images, binary masks). The repository's strict pairing "
        "refuses both as delivered: one image has no mask and 25 pairs differ in shape.",
    ],
    "bud": [
        "```powershell",
        "$env:VALIDATION_DATA_ROOT = '<extracted>\\{top}\\data'",
        "python -m branch.bud preflight --help",
        "python -m branch.bud campaign --help   # needs CUDA; reads both catalog keys",
        "python -m branch.bud train --manifest <extracted>\\{top}\\provenance\\bud_training_manifest\\manifest.jsonl "
        "--splits <extracted>\\{top}\\provenance\\bud_training_manifest\\splits.json "
        "--config config\\bud\\training_v1.json --dataset-root <extracted>\\{top}\\data\\{bud_training_path} "
        "--allow-provisional-data --output-dir <out>",
        "```",
        "",
        "`new_branch_validation` holds only the three files per movie that `campaign` reads "
        "(`movie.tif`, `mask_middle_frame.tif`, `skeleton/skel_stack.tif`).",
    ],
    "age": [
        "```powershell",
        "$env:VALIDATION_DATA_ROOT = '<extracted>\\{top}\\data'",
        "python -m branch.age preflight --help",
        "python -m branch.age train --dataset age_training --help",
        "```",
        "",
        "The legacy weighted run read `train/` only (`provenance/age_default_legacy_run/param.json`, "
        "`provenance/age_default_legacy_command/readme_age.md`). `python -m branch.age preflight` "
        "also requires `test/`. The repository can build the promoted architecture "
        "(`historical_resnet50_scalar` with the `historical_weighted_scalar` profile), but "
        "`config/age/` holds no configuration for it yet, and the repository trainer differs from "
        "the legacy one (AdamW, a validation hold-out, a time limit).",
    ],
}

LIMITS = [
    "None of the four promoted models was trained by the BRANCH repository code; all are "
    "converted legacy checkpoints. Retraining with these data gives new models, not the "
    "promoted weights bit for bit (seeds, run logs and some recipes are unknown).",
    "`bud-default` cannot be retrained: its training set (`tot_data`) and its pretrained parent "
    "(`setup32`) were not delivered, and the repository trainer builds `bud_unet` only. The BUD "
    "bundle supports training a replacement model with the repository recipe.",
    "The training configuration of `seg-default` was not delivered; the scripts in "
    "`data/.../unet_dice/` show the last delivered state of the legacy training code.",
]


class DataBundleError(RuntimeError):
    """The bundle could not be built from verified inputs."""


UTRACK_LICENSE_NOTE = (
    "Exception: the files under code/utrack/u-track-master/ are u-track (Danuser lab),\n"
    "included unchanged under their own licence, the GNU General Public License v3\n"
    "(code/utrack/u-track-master/LICENSE and GPL-License.txt). The CC BY-NC 4.0\n"
    "licence below does not apply to them.\n\n"
)


def license_file(year: int, bundle: str = "") -> bytes:
    header = (
        f"{copyright_line(year)}\n\n"
        "The data, provenance and README files in this folder are licensed under the\n"
        f"{LICENSE_NAME}.\n"
        f"{LICENSE_URL}\n\n"
        + (UTRACK_LICENSE_NOTE if bundle == "track" else "")
        + "The full legal code follows.\n\n"
    )
    return header.encode("utf-8") + _license_text()


def _ratio(value: Any) -> str:
    return "-" if value is None else f"{value:.3f}"


def track_readme(top: str, inventory: Mapping[str, Any], year: int, data_root: Path) -> str:
    from .spec import UTRACK_RUN, VALIDATION_TRACKING

    benchmark = json.loads(
        (data_root / UTRACK_RUN / "results/benchmark_t1-20250921-utrack-vendored_v1.json").read_text(encoding="utf-8")
    )
    ratios = benchmark["corpus_aggregate"]["M4_M5_ratios"]
    gt = f"data/{VALIDATION_TRACKING}/<k>/0/tip_id.tif"
    lines = [
        f"# BRANCH TRACK benchmark t1-20250921 (BRANCH tracking and u-track): `{top}`",
        "",
        f"Data, results and code to re-check the tip-tracking validation of the BRANCH suite "
        f"({MANUSCRIPT_TITLE}; {', '.join(MANUSCRIPT_AUTHORS)}) and its comparison with u-track, "
        "on ten simulated movies generated on 2025-09-21.",
        "",
        "**This is the data set behind the TRACK table of the article**: the scores below are "
        "the ones it prints. The ten movies were benchmarked in 2026 as "
        "`t1-20250921-branch-track/v1` and `t1-20250921-utrack-vendored/v1`, two benchmarks "
        "with their own identity that tuned nothing. Earlier drafts of the article printed the "
        "scores of an earlier simulation corpus, which was not found with its tracker outputs.",
        "",
        "## Results of record (corpus, sum-then-recompute over the 10 scenarios)",
        "",
        "| Tracker | Link precision | Link recall | Link F1 | CT | TF | CT min20 | TF min20 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, name in (("branch_track", "BRANCH tracking"), ("utrack_vendored", "u-track (vendored)")):
        row = ratios[label]
        lines.append(
            f"| {name} | {_ratio(row['precision'])} | {_ratio(row['recall'])} | {_ratio(row['f1'])} | "
            f"{_ratio(row['CT'])} | {_ratio(row['TF'])} | {_ratio(row['CT_min20'])} | {_ratio(row['TF_min20'])} |"
        )
    lines += [
        "",
        "Both trackers link identical per-frame tip detections (the ground-truth tips); u-track ran "
        "with the unmodified settings script `scriptTrackGeneral_Tips.m` in MATLAB R2021b.",
        "",
        "## Contents",
        "",
        "| Part | Folder | Files | Bytes | Purpose |",
        "|---|---|---|---|---|",
    ]
    for source in inventory["sources"]:
        lines.append(
            f"| `{source['name']}` | `{source['archive_prefix']}/` | {source['files']} | {source['bytes']} | "
            f"{source['purpose']} |"
        )
    lines += [
        "",
        "Not included: the binarized stacks and the full tracker `result.json` files (both rebuilt "
        "by re-running the tracker), run logs, and the per-frame simulation pickles of the D: "
        "originals (nothing reads them).",
        "",
        "## Unpack",
        "",
        "The archive is a standard ZIP (deflate; the movies are sparse label images and expand "
        "about 400-fold). Extracting needs about 15.5 GB of free disk space and restores the exact "
        "original bytes. Use one of:",
        "",
        "```text",
        "python -m zipfile -e <archive>.zip <dest>     # any OS, Python 3",
        "tar -xf <archive>.zip -C <dest>               # Windows 10+, macOS, Linux",
        "7-Zip: Extract here",
        "```",
        "",
        f"Then, inside `<dest>/{top}`, check every file:",
        "",
        "```bash",
        f"sha256sum --check {CHECKSUM_FILE}",
        "```",
        "",
        "```powershell",
        f"Get-Content {CHECKSUM_FILE} | ForEach-Object {{ $hash, $name = $_ -split '  ', 2; "
        "if ((Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash.ToLower() -ne $hash) { \"MISMATCH $name\" } }",
        "```",
        "",
        "The SHA-256 of each `tip_id.tif` also equals the value recorded when it was copied from the "
        "original disk (`provenance/20261027T074314Z_d11-c-t1-track_01/working_copies.jsonl`).",
        "",
        "## Re-score (minutes, CPU, from a BRANCH checkout in the `branch` environment)",
        "",
        "For each scenario k = 0..9 (this is the command of record of the u-track run, which scores "
        "both trackers against one ground truth):",
        "",
        "```powershell",
        f"python -m branch.track evaluate --ground-truth {gt} "
        "--prediction branch_track=benchmark/branch_track/track/s<k>/tips.npz "
        "--prediction utrack_vendored=benchmark/utrack/results/utrack/s<k>/utrack_tracks.npz "
        "--graph-builder legacy_to_graph_v0 --min-track-length 20 --output <out>/s<k>/metrics.json",
        "```",
        "",
        "and compare with `benchmark/utrack/results/evaluate/s<k>/metrics.json`. Corpus figures sum "
        "the counts over scenarios, then recompute the ratios (`benchmark_*.json`).",
        "",
        "## Re-run the trackers (optional)",
        "",
        "- BRANCH tracking (about 1 h CPU for the ten movies): binarize `tip_id > 0` to a uint8 stack "
        "(`provenance/20261027T074314Z_d11-c-t1-track_01/tools/t1_binarize.py`), then",
        "",
        "  ```powershell",
        "  python -m branch.track track <binary.tif> --label-profile binary_v1 --graph-builder legacy_to_graph_v0 "
        "--detection-order reference_insertion_v0 --frame-interval-s 30 --pixels-per-um 16 --min-time-points 20 "
        "--no-branches --output-dir <out>",
        "  ```",
        "",
        "- u-track: MATLAB R2021b with `code/utrack/u-track-master` on the path; inputs "
        "`benchmark/utrack/work/utrack/s<k>/points.mat`, settings `scriptTrackGeneral_Tips.m`; the "
        "run-local driver and converters are in `provenance/20261028T091339Z_t1-utrack_01/tools`, and "
        "the exact steps in that run's `spec/spec.json` and `REPORT.md`. Compare with `tracks.mat`.",
        "",
        "## Licence",
        "",
        f"{copyright_line(year)}.",
        "",
        f"Everything except `code/utrack/u-track-master/` is licensed under the {LICENSE_NAME}, "
        f"{LICENSE_URL}. `code/utrack/u-track-master/` is u-track, included unchanged under the GNU "
        "General Public License v3 (its `LICENSE` and `GPL-License.txt`). Details in `LICENSE`.",
        "",
        "## Status",
        "",
        "Stored in a private, unpublished Zenodo draft; not a published release.",
    ]
    return "\n".join(lines) + "\n"


AGE_REAL_ROLES = (
    ("movie_dt60s_ij_sift.tif", "Registered real movie (ImageJ SIFT), one frame per minute; the AGE model input."),
    ("flow_track_opened_skel/sparse_age.tif", "Sparse ground-truth age, derived from tracking the movie's skeleton; zero where there is no truth."),
    ("ij_sift/age_64_forward.tif", "Packaged predictions of the legacy AGE model (forward age), as delivered with the movies."),
)


def age_real_readme(top: str, inventory: Mapping[str, Any], year: int) -> str:
    source = inventory["sources"][0]
    base = source["source_path"]
    movies: Dict[str, int] = {}
    for row in inventory["files"]:
        movie = "/".join(row["source_file"][len(base) + 1:].split("/")[:2])
        movies[movie] = movies.get(movie, 0) + row["bytes"]
    data = f"data/{base}"
    lines = [
        f"# BRANCH AGE validation on real movies: `{top}`",
        "",
        f"The experimental validation set of BRANCH.Age ({MANUSCRIPT_TITLE}; {', '.join(MANUSCRIPT_AUTHORS)}): "
        f"{len(movies)} real time-lapse movies of Drosophila sensory neurons with their sparse ground-truth age "
        "and the packaged predictions of the legacy AGE model. The models themselves are trained on synthetic "
        "data only and do not need this set; it serves to evaluate them on real data.",
        "",
        f"Catalog key `{source['catalog_key']}`; {source['files']} files, {source['bytes']} bytes once extracted.",
        "",
        "## Files per movie",
        "",
        "| File | Content |",
        "|---|---|",
    ]
    lines += [f"| `{name}` | {role} |" for name, role in AGE_REAL_ROLES]
    lines += ["", "## Movies", "", "| Class / movie | Bytes (3 files) |", "|---|---|"]
    lines += [f"| `{movie}` | {size} |" for movie, size in sorted(movies.items())]
    lines += [
        "",
        f"Paths are under `{data}/`.",
        "",
        "## Unpack",
        "",
        "The archive is a standard ZIP (deflate). Extracting needs about 18.1 GB of free disk space and "
        "restores the exact original bytes. Use one of:",
        "",
        "```text",
        "python -m zipfile -e <archive>.zip <dest>     # any OS, Python 3",
        "tar -xf <archive>.zip -C <dest>               # Windows 10+, macOS, Linux",
        "7-Zip: Extract here",
        "```",
        "",
        f"Then, inside `<dest>/{top}`, check every file with `sha256sum --check {CHECKSUM_FILE}`.",
        "",
        "## Evaluate (from a BRANCH checkout in the `branch` environment)",
        "",
        "`data/` keeps the BRANCH data-root paths, so it can serve as the data root:",
        "",
        "```powershell",
        f"$env:VALIDATION_DATA_ROOT = '<dest>\\{top}\\data'",
        "# Score the packaged legacy predictions against the sparse truth (no model needed):",
        "python -m branch.age evaluate --dataset age_validation_real --packaged-legacy --axes TYX --output <out>\\report.json",
        "# Score a model: run it on a movie, then compare with that movie's sparse truth:",
        "python -m branch.age infer <movie_dt60s_ij_sift.tif> --axes TYX --output <result>   # see infer --help",
        "python -m branch.age evaluate --result <result> --truth <sparse_age.tif> --output <out>\\report.json",
        "```",
        "",
        "Time is the first axis of every stack, although the TIFF metadata label it Z; `--axes TYX` "
        "asserts that reading explicitly.",
        "",
        "## Licence",
        "",
        f"{copyright_line(year)}.",
        "",
        f"Licensed under the {LICENSE_NAME}, {LICENSE_URL}. The full legal code is in `LICENSE`.",
        "",
        "## Status",
        "",
        "Stored in a private, unpublished Zenodo draft; not a published release.",
    ]
    return "\n".join(lines) + "\n"

# Promoted models drawn in each movie family (docs/SUPPLEMENTARY_MOVIES_PLAN.md catalog table).
MOVIE_MODELS = {
    "dynamics": "none (registered membrane fluorescence only)",
    "seg_track": "SEG skeleton/soma; Track",
    "bud": "Bud",
    "age": "Age",
    "overall_dynamics": "SEG/soma, Track, Bud, Age",
}


def _movie_function(file_name: str) -> str:
    # S7_ClassI_age_v1.tif -> age; S10_ClassIV_overall_dynamics_v1.tif -> overall_dynamics
    stem = file_name.rsplit("_v", 1)[0]
    return stem.split("_", 2)[2]


def movie_numbering_rows(inventory: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for row in inventory["files"]:
        if row["source"] != "supplementary_movies":
            continue
        published = PurePosixPath(row["archive_path"]).name
        repository = PurePosixPath(row["source_file"]).name
        rows.append(
            {
                "published_file": published,
                "published_movie_id": published.split("_", 1)[0],
                "repository_file": repository,
                "repository_movie_id": repository.split("_", 1)[0],
                "sha256": row["sha256"],
                "bytes": row["bytes"],
            }
        )
    return sorted(rows, key=lambda item: (int(item["published_movie_id"][1:]), item["published_file"]))


def movie_numbering_tsv(inventory: Mapping[str, Any]) -> bytes:
    columns = ("published_file", "published_movie_id", "repository_file", "repository_movie_id", "sha256", "bytes")
    lines = ["\t".join(columns)]
    lines += ["\t".join(str(row[name]) for name in columns) for row in movie_numbering_rows(inventory)]
    return ("\n".join(lines) + "\n").encode("utf-8")


def movies_readme(top: str, inventory: Mapping[str, Any], year: int, data_root: Path) -> str:
    import csv

    from .spec import MOVIE_DIRECTORY

    directory = data_root.parent / MOVIE_DIRECTORY
    with (directory / "movie_manifest.tsv").open(encoding="utf-8", newline="") as stream:
        manifest = {row["proposed_output_filename"]: row for row in csv.DictReader(stream, delimiter="\t")}
    with (directory / "movie_sources.tsv").open(encoding="utf-8", newline="") as stream:
        sources = {(row["movie_id"], row["version"]): row for row in csv.DictReader(stream, delimiter="\t")}
    rows = movie_numbering_rows(inventory)
    total = sum(row["bytes"] for row in rows)
    lines = [
        f"# BRANCH supplementary movies: `{top}`",
        "",
        f"The {len(rows)} current supplementary movies of the BRANCH manuscript ({MANUSCRIPT_TITLE}; "
        f"{', '.join(MANUSCRIPT_AUTHORS)}), as TIFF stacks ({total} bytes), with their provenance records. "
        "Every movie shows a registered membrane-fluorescence recording of a Drosophila embryonic sensory "
        "neuron (class I or class IV); model outputs are drawn only as overlays.",
        "",
        "## Movies",
        "",
        "| File | Class | Source acquisition | Models shown | Frames x height x width | Colour | Playback fps |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        record = manifest[row["repository_file"]]
        source = sources.get((record["movie_id"], record["version"]), {})
        neuron_class = "I" if "_ClassI_" in row["repository_file"] else "IV"
        acquisition = source.get("source_id", "")
        if source.get("acquisition_id"):
            acquisition = f"{acquisition} (`{source['acquisition_id']}`)"
        colour = "RGB" if record["output_axes"].endswith("S") else "grey"
        lines.append(
            f"| `{row['published_file']}` | {neuron_class} | {acquisition} | "
            f"{MOVIE_MODELS[_movie_function(row['repository_file'])]} | "
            f"{record['output_frame_count']} x {record['output_height']} x {record['output_width']} | {colour} | "
            f"{record['recommended_playback_fps']} |"
        )
    lines += [
        "",
        "Frames are about one minute apart (see `provenance/movie_sources.tsv` for each source's interval). "
        "The AGE and overall-dynamics movies start at the first frame with a full 64-frame history, so they "
        "are shorter than the source recording.",
        "",
        "## Status",
        "",
        "- Automated release checks passed for all 24 movies (`tools.supplementary_movies verify`). Scientific "
        "QC is pending: the manifest rows read `generated_unreviewed` and `qc_status not_run`.",
        "- Not rendered yet: S3 v3, S8 v3, S9 v3 and S10 (Class I vs Class IV parent-age analysis).",
        "- `provenance/PROVENANCE.md` records the models, runtimes, display settings, training-exclusion audit "
        "and known model discrepancies; it is copied unchanged.",
        "- Stored in a private, unpublished Zenodo draft; not a published release.",
        "",
        "## View and verify",
        "",
        "Open the TIFFs in Fiji/ImageJ or napari (each file is one time-lapse stack; the pixels are "
        "deflate-compressed inside the TIFF). Check every file from inside this folder with "
        f"`sha256sum --check {CHECKSUM_FILE}`.",
        "",
        "## Licence",
        "",
        f"{copyright_line(year)}.",
        "",
        f"Licensed under the {LICENSE_NAME}, {LICENSE_URL}. The full legal code is in `LICENSE`.",
    ]
    return "\n".join(lines) + "\n"


CUT_PARTS = (
    ("mask", "Reference", "Reference label images: `1` skeleton, `2` root region, `3` contact point between two "
     "branches. Dropping the contact points opens the loops of the reference."),
    ("neuron_structure_age_default", "BRANCH.Cut, released AGE model", "Structures cut by `branch.cut` on raw age "
     "maps of the released AGE model (`age-default`): `1` skeleton, `2` cut pixel, `3` root pixel."),
    ("neuron_structure_age", "BRANCH.Cut, 2024", "Structures cut in 2024 by the original code, on the age maps of "
     "an earlier AGE model; same labels."),
    ("trees", "TREES", "Skeletons rebuilt as trees with the TREES toolbox. 19 of the 21 match a reference frame."),
    ("topology_metrics_open_cycles", "Original evaluation", "`metrics.json` and `probe_points.json` written by the "
     "original evaluation script, which scores every path length."),
)
CUT_METHODS = (
    ("age_default", "BRANCH.Cut with the released AGE model", "neuron_structure_age_default"),
    ("maps_2024", "BRANCH.Cut, 2024 structures", "neuron_structure_age"),
    ("trees", "TREES", "trees"),
)


def cut_readme(top: str, inventory: Mapping[str, Any], year: int) -> str:
    dataset = _source_path(inventory, "skeleton_loop_cut_benchmark")
    data = f"data/{dataset}"
    counts: Dict[str, List[int]] = {}
    for row in inventory["files"]:
        if row["archive_path"].startswith(data + "/"):
            folder = row["archive_path"][len(data) + 1:].split("/")[0]
            entry = counts.setdefault(folder, [0, 0])
            entry[0] += 1
            entry[1] += row["bytes"]
    measured = inventory.get("cross_checks", {}).get("wmae", {}).get("measured")
    if not measured:
        raise DataBundleError("The CUT README needs the error measured by the inventory cross-check")
    lines = [
        f"# BRANCH CUT benchmark, loop opening on 19 annotated frames: `{top}`",
        "",
        f"The benchmark of BRANCH.Cut ({MANUSCRIPT_TITLE}; {', '.join(MANUSCRIPT_AUTHORS)}): 19 frames of "
        "Drosophila sensory neurons from seven recordings. Each frame comes with its reference skeleton, on "
        "which the contacts between branches are annotated, and with the loop-free skeleton of three methods. "
        "Scoring them needs no model.",
        "",
        f"All folders are under `{data}/`. One file per frame, with the same file name in every folder.",
        "",
        "| Folder | Method | Files | Bytes | Content |",
        "|---|---|---|---|---|",
    ]
    for folder, method, content in CUT_PARTS:
        files, size = counts.get(folder, (0, 0))
        lines.append(f"| `{folder}/` | {method} | {files} | {size} | {content} |")
    lines += [
        "",
        "`provenance/cut_age_default_run/` holds the record of the run that cut the structures of the released "
        "AGE model (model, runtime, counts per frame, errors per bin) and the script of that run.",
        "",
        "## Loop-opening error",
        "",
        "The error compares path lengths along the predicted and the reference skeletons, between pairs of "
        "points drawn on the reference. It is the weighted mean absolute error (WMAE), in pixels, over the pairs "
        "at most 50 pixels apart along the reference, in 50 bins of equal weight. Computed from the files of "
        "this archive:",
        "",
        "| Method | Folder | WMAE (pixels) | Pairs scored |",
        "|---|---|---|---|",
    ]
    for label, method, folder in CUT_METHODS:
        value = measured[label]
        lines.append(f"| {method} | `{folder}/` | {value['wmae']:.2f} | {value['scored_pairs']} |")
    lines += [
        "",
        "Each method is scored on its own pairs: a pair is left out when one of its points has no predicted "
        "pixel within 5 pixels, or when the prediction holds no path between the two.",
        "",
        "## Unpack",
        "",
        "The archive is a standard ZIP (deflate). Extracting needs about "
        f"{max(1, round(inventory['bytes'] / 1e6))} MB of free disk space and restores the exact original bytes. "
        "Use one of:",
        "",
        "```text",
        "python -m zipfile -e <archive>.zip <dest>     # any OS, Python 3",
        "tar -xf <archive>.zip -C <dest>               # Windows 10+, macOS, Linux",
        "7-Zip: Extract here",
        "```",
        "",
        f"Then, inside `<dest>/{top}`, check every file with `sha256sum --check {CHECKSUM_FILE}`.",
        "",
        "## Compute the error again (from a BRANCH checkout in the `branch` environment)",
        "",
        "`data/` keeps the BRANCH data-root paths, so `--data-root` can point at it; nothing else of the "
        "installation is affected. The command takes about a minute on a processor and writes a report whose "
        "fields `methods.<label>.wmae` are the three values of the table:",
        "",
        "```powershell",
        f"python -m branch.cut evaluate --data-root '<dest>\\{top}\\data' --dataset skeleton_loop `",
        "  --ground-truth mask `",
        "  --structure age_default=neuron_structure_age_default `",
        "  --structure maps_2024=neuron_structure_age `",
        "  --skeleton trees=trees --output <out>\\wmae.json",
        "```",
        "",
        "With `--max-distance none` the command scores every path length, as the original evaluation did.",
        "",
        "## Limits",
        "",
        "- The structures of the released AGE model were cut on the skeletons of 2024. Those skeleton stacks "
        "and the age maps are not in this archive: the cuts can be scored from it, not computed again.",
        "- The 2024 structures were cut by the original code, on the maps of an earlier AGE model than the "
        "released one. On the inputs of 2024, `branch.cut` gives the same structure for 18 of the 19 frames and "
        "differs by 2 pixels on the last.",
        "- The settings of the TREES runs are not recorded.",
        "- The CUT guide of the BRANCH repository (`src/branch/cut/README.md`) describes how the error is "
        "computed, including two behaviours of the original evaluation script that are kept.",
        "",
        "## Licence",
        "",
        f"{copyright_line(year)}.",
        "",
        f"Licensed under the {LICENSE_NAME}, {LICENSE_URL}. The full legal code is in `LICENSE`.",
    ]
    return "\n".join(lines) + "\n"


def _source_path(inventory: Mapping[str, Any], name: str) -> str:
    return next((item["source_path"] for item in inventory["sources"] if item["name"] == name), f"<{name}>")


def readme(top: str, inventory: Mapping[str, Any], year: int, data_root: Optional[Path] = None) -> str:
    bundle = inventory["bundle"]
    if bundle == "track":
        if data_root is None:
            raise DataBundleError("The TRACK README needs the data root to read the benchmark of record")
        return track_readme(top, inventory, year, data_root)
    if bundle == "age_real":
        return age_real_readme(top, inventory, year)
    if bundle == "movies":
        if data_root is None:
            raise DataBundleError("The movie README needs the data root to read the movie records")
        return movies_readme(top, inventory, year, data_root)
    if bundle == "cut":
        return cut_readme(top, inventory, year)
    paths = {"top": top}
    if bundle == "seg":
        paths["soma_path"] = _source_path(inventory, "seg_soma_default_legacy_training_data").replace("/", "\\")
        paths["skeleton_path"] = _source_path(inventory, "seg_default_legacy_training_data")
    if bundle == "bud":
        paths["bud_training_path"] = _source_path(inventory, "new_branch_training").replace("/", "\\")
    lines = [
        f"# BRANCH retraining data, {TITLES[bundle]}: `{top}`",
        "",
        f"Minimal data to retrain the promoted models of the BRANCH suite ({MANUSCRIPT_TITLE}; "
        f"{', '.join(MANUSCRIPT_AUTHORS)}). (L) marks the data a promoted checkpoint was trained "
        "on; (R) marks what the BRANCH repository's own commands read.",
        "",
        "| Part | Catalog key | Path under `data/` | Files | Bytes | Purpose |",
        "|---|---|---|---|---|---|",
    ]
    for source in inventory["sources"]:
        where = f"`{source['source_path']}`" if source["kind"] == "data" else f"`provenance/{source['name']}/`"
        lines.append(
            f"| `{source['name']}` | {('`' + source['catalog_key'] + '`') if source['catalog_key'] else '-'} | "
            f"{where} | {source['files']} | {source['bytes']} | {source['purpose']} |"
        )
    lines += [
        "",
        "## Use with BRANCH",
        "",
        "`data/` keeps the paths of the BRANCH data root, so after extraction it can serve as one "
        "(`VALIDATION_DATA_ROOT` or `--data-root`); the catalog keys then resolve through "
        "`config/datasets.json` of a BRANCH checkout.",
        "",
    ]
    lines += [line.format(**paths) for line in USAGE[bundle]]
    lines += ["", "## Limits", ""]
    lines += [f"- {item}" for item in LIMITS]
    lines += [
        "",
        "## Licence",
        "",
        f"{copyright_line(year)}.",
        "",
        f"Licensed under the {LICENSE_NAME}, {LICENSE_URL}. The full legal code is in `LICENSE`.",
        "",
        "## Status",
        "",
        "Stored in a private, unpublished Zenodo draft; not a published release.",
        "",
        "## Verify the checksums",
        "",
        f"`{CHECKSUM_FILE}` lists the SHA-256 of every other file, relative to this folder; "
        "`provenance/inventory.json` also records where each file came from.",
        "",
        "```bash",
        f"sha256sum --check {CHECKSUM_FILE}",
        "```",
    ]
    return "\n".join(lines) + "\n"


def _stream_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, source: Path, row: Mapping[str, Any]) -> None:
    digest = hashlib.sha256()
    written = 0
    with source.open("rb") as reader, archive.open(info, "w", force_zip64=True) as writer:
        for block in iter(lambda: reader.read(_CHUNK_BYTES), b""):
            written += len(block)
            if written > row["bytes"]:
                raise DataBundleError(f"{row['source_file']} grew after the inventory")
            digest.update(block)
            writer.write(block)
    if written != row["bytes"] or digest.hexdigest() != row["sha256"]:
        raise DataBundleError(f"{row['source_file']} changed after the inventory; nothing was built")


def build_bundle(
    inventory_path: PathLike,
    data_root: PathLike,
    output_dir: PathLike,
    *,
    release_date: str,
    minimum_free_bytes: int = MINIMUM_FREE_BYTES,
) -> Dict[str, Any]:
    """Write ``zenodo_branch_data_<bundle>_<date>_<sha8>.zip`` and its JSON sidecar."""
    match = _DATE.fullmatch(release_date)
    if match is None:
        raise DataBundleError("release_date must be YYYYMMDD")
    year, month, day = (int(part) for part in match.groups())
    datetime(year, month, day)
    date_time = (year, month, day, 0, 0, 0)
    inventory_bytes = Path(inventory_path).read_bytes()
    inventory = json.loads(inventory_bytes)
    if inventory.get("schema_version") != INVENTORY_SCHEMA or inventory.get("bundle") not in BUNDLES:
        raise DataBundleError(f"{inventory_path} is not a data-bundle inventory")
    failed = [name for name, check in inventory.get("cross_checks", {}).items() if check.get("ok") is False]
    if failed:
        raise DataBundleError(f"Inventory cross-checks failed: {', '.join(failed)}")
    bundle = inventory["bundle"]
    name = ARCHIVE_TOPS.get(bundle, f"zenodo_branch_data_{bundle}")
    top = f"{name}_{release_date}"
    root = Path(data_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output == root or root in output.parents:
        raise DataBundleError("The bundle must be written outside the data root")
    output.mkdir(parents=True, exist_ok=True)

    small: Dict[str, bytes] = {
        "README.md": readme(top, inventory, year, root).encode("utf-8"),
        "LICENSE": license_file(year, bundle),
        "provenance/inventory.json": inventory_bytes,
    }
    if bundle == "seg":
        small["provenance/seg_default_legacy_training_data/rounds.json"] = _json_text(
            {
                "note": "The delivered training_data/first_round and training_data/second_round folders "
                "hold byte-identical copies of these top-level files; they are listed here instead.",
                "rounds": skeleton_rounds(root),
            }
        ).encode("utf-8")
    if bundle == "movies":
        small["publication_numbering.tsv"] = movie_numbering_tsv(inventory)
    large: Dict[str, Mapping[str, Any]] = {row["archive_path"]: row for row in inventory["files"]}
    overlap = set(small) & set(large)
    if overlap:
        raise DataBundleError(f"Generated files collide with data files: {sorted(overlap)}")
    digests = {name: hashlib.sha256(payload).hexdigest() for name, payload in small.items()}
    digests.update({name: row["sha256"] for name, row in large.items()})
    small[CHECKSUM_FILE] = _checksums_text(digests)

    planned = sum(row["bytes"] for row in large.values()) + sum(len(payload) for payload in small.values())
    free = shutil.disk_usage(output).free
    if free - planned < minimum_free_bytes:
        raise DataBundleError(
            f"Building needs about {planned / 1e9:.1f} GB; only {free / 1e9:.1f} GB are free and "
            f"{minimum_free_bytes / 2**30:.0f} GiB must stay free. Nothing was written."
        )

    compression = zipfile.ZIP_DEFLATED if bundle in DEFLATED_BUNDLES else zipfile.ZIP_STORED

    def member_info(arcname: str, size: int) -> zipfile.ZipInfo:
        info = _zip_info(arcname, date_time, size)
        info.compress_type = compression
        return info

    partial = output / f".{top}.zip.partial"
    members: List[Dict[str, Any]] = []
    with partial.open("xb") as handle:
        try:
            with zipfile.ZipFile(handle, "w", compression=compression, allowZip64=True) as archive:
                for name in sorted(set(small) | set(large)):
                    arcname = f"{top}/{name}"
                    if name in large:
                        row = large[name]
                        _stream_member(archive, member_info(arcname, row["bytes"]), root / row["source_file"], row)
                        members.append({"path": name, "bytes": row["bytes"], "sha256": row["sha256"]})
                    else:
                        payload = small[name]
                        archive.writestr(member_info(arcname, len(payload)), payload)
                        members.append({"path": name, "bytes": len(payload), "sha256": digests.get(name) or hashlib.sha256(payload).hexdigest()})
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            partial.unlink(missing_ok=True)
            raise
    sha256, md5, size = _file_digests(partial)
    final = output / f"{top}_{sha256[:8]}.zip"
    sidecar = output / f"{final.name}.json"
    if final.exists() or sidecar.exists():
        partial.unlink()
        raise DataBundleError(f"{final} already exists; it was not overwritten")
    os.replace(partial, final)
    payload = {
        "schema_version": SIDECAR_SCHEMA,
        "zip_name": final.name,
        "top_folder": top,
        "bundle": bundle,
        "release_date": release_date,
        "bytes": size,
        "sha256": sha256,
        "md5": md5,
        "inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        "file_count": len(members),
        "members": members,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "compression": "deflate" if compression == zipfile.ZIP_DEFLATED else "stored",
        "zlib_version": zlib.ZLIB_VERSION,
        "reproducibility": "Same inventory, data and release date give the same ZIP bytes "
        "(for deflate, with the same zlib version).",
    }
    with sidecar.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(_json_text(payload))
    payload["zip_path"] = str(final)
    payload["sidecar_path"] = str(sidecar)
    return payload
