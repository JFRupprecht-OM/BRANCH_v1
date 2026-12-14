"""Which files make up the minimal retraining-data bundles, and why.

Owner decision 2026-10-29: upload the union of (L) the data each promoted
checkpoint was actually trained on, where it still exists, and (R) what the
repository's own ``train``/``preflight``/``campaign``/``benchmark`` commands
read.  Every source path is relative to the BRANCH data root; catalog keys are
resolved through ``config/datasets.json``.  Each bundle mirrors those relative
paths under ``<top>/data/`` so the extracted folder works as a data root.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

DELIVERY = "2026_07_27_MEP_data_and_neural_networks_method"
SKELETON_CODE = f"{DELIVERY}/0000Neurons_Code/segmentation_neuron_skeleton"
SOMA_CODE = f"{DELIVERY}/0000Neurons_Code/segmentation_soma_branche_principale"
AGE_EXPERIMENT = f"{DELIVERY}/0000Neurons_Expce/age_estimation_64_mse_mask_last_frame_only_weighted"
AGE_LEGACY_CODE = f"{DELIVERY}/0000Neurons_Code/unet_segmentation_public"

BUNDLES = ("seg", "bud", "age", "track", "age_real", "movies", "cut")
# The TRACK stacks are sparse label images that deflate to about 0.25 %, and the
# real AGE validation set to about two thirds (sparse truth 0.4 %, movies 61 %,
# packaged predictions 90 %). The CUT benchmark holds label images only. The
# other bundles hold TIFFs that barely compress and stay ZIP_STORED, so their
# archives rebuild byte for byte.
DEFLATED_BUNDLES = ("track", "age_real", "cut")

# Sealed validation runs that hold the TRACK benchmark t1-20250921 (owner
# decision 2026-10-29: upload it, labelled as a new benchmark). The article has
# since adopted it: its TRACK table prints the scores of this benchmark.
RECONCILIATION = "outputs/validation_reconciliation"
TRACK_RUN = f"{RECONCILIATION}/20261027T074314Z_d11-c-t1-track_01"
UTRACK_RUN = f"{RECONCILIATION}/20261028T091339Z_t1-utrack_01"
PARAMS_RUN = f"{RECONCILIATION}/20261028T091339Z_t1-params_01"
TRACK_RUNS = (TRACK_RUN, UTRACK_RUN, PARAMS_RUN)
VALIDATION_TRACKING = "0000NeuronsData/0000Validation_data_article_method/validation_tracking"
# SHA-256 of the D: originals, with the byte-identical local copies they match.
DISCOVERY_HASHES = f"{RECONCILIATION}/20261025T193811Z_d-discovery_01/work/hash_comparison_final.jsonl"
# Supplementary movies live in <repository>/output/movie, outside the data root.
MOVIE_DIRECTORY = "output/movie"
# Last verification of output/movie, recorded after the S10 v2 re-render of
# 2026-11-12 that completed the display revision (the 2026-11-01 bundle used
# verify_20261101/verify_before_zenodo.json; the 2026-10-29 bundle used the sealed
# run that retired the August AGE renders,
# 20261029T152138Z_movie-retire-v3_01/results/verify_after.json).
MOVIE_VERIFY = "outputs/supplementary_movies/verify_20261112/verify_after_batch4.json"
# Owner decision 2026-10-29: S9 and S10 swap numbers in the published set only; the
# current S10 (overall dynamics) is published as S9. Repository names are unchanged.
MOVIE_PUBLICATION_RENAMES = (("S10_ClassIV_overall_dynamics_", "S9_ClassIV_overall_dynamics_"),)
ARCHIVE_TOPS = {"movies": "zenodo_branch_supplementary_movies"}

# CUT benchmark (owner decision 2026-12-11): the loop-opening benchmark on the 19
# annotated frames of `skeleton_loop`, so that its error can be computed again
# from the record. The structures cut on raw maps of the released AGE model come
# from the run below; inside the archive they sit next to the 2024 structures,
# in the dataset folder, so that one `branch.cut evaluate` command reads all.
SKELETON_LOOP = "transfer_13144390_files_f3836b6e/final_skeleton_and_loop/final_skeleton_and_loop"
CUT_AGE_DEFAULT_RUN = "outputs/cut/age_default_19frames_20261210"
CUT_AGE_DEFAULT_FOLDER = "neuron_structure_age_default"
# The loop-opening error of the paper's benchmark, as `branch.cut evaluate` gives
# it with its defaults (pairs up to 50 px, 50 bins). The inventory computes it
# again from the selected files and stops the build when a value differs.
CUT_WMAE_EXPECTED = {
    "age_default": 4.620238854949961,
    "maps_2024": 3.9806145426967454,
    "trees": 11.437680849898383,
}


@dataclass(frozen=True)
class Source:
    bundle: str
    name: str
    # Exactly one of ``catalog_key`` / ``path`` (relative to the data root).
    catalog_key: Optional[str]
    path: Optional[str]
    patterns: Tuple[str, ...]
    expected_files: int
    purpose: str
    # ``data`` sources keep their data-root path; ``provenance`` files go flat
    # under ``<top>/provenance/<name>/``.
    kind: str = "data"
    # When set, files go under ``<top>/<archive_prefix>/`` instead.
    archive_prefix: Optional[str] = None
    # ``repository``: ``path`` is relative to the repository root (the data root's parent).
    base: str = "data"
    # (old prefix, new prefix) pairs applied to file names inside the archive.
    renames: Tuple[Tuple[str, str], ...] = ()


SOURCES: Tuple[Source, ...] = (
    # --- SEG -----------------------------------------------------------------
    Source(
        "seg", "seg_default_legacy_training_data", None, f"{SKELETON_CODE}/training_data",
        ("image/*.tif", "mask/*.tif"),
        261,
        "(L) seg-default: skeleton training set of the delivered legacy script "
        "(segmentation_neuron_skeleton/unet_dice/training_loop.py), multi-label masks, "
        "131 images / 130 masks. The delivered first_round/ and second_round/ folders are "
        "byte-identical copies of these files (verified 2026-10-29) and are replaced by "
        "provenance/seg_default_legacy_training_data/rounds.json.",
    ),
    Source(
        "seg", "seg_default_legacy_code", None, f"{SKELETON_CODE}/unet_dice", ("*.py",), 12,
        "(L) seg-default: delivered legacy training/inference scripts (recipe evidence; "
        "the training configuration of the promoted checkpoint was not delivered).",
    ),
    Source(
        "seg", "seg_soma_default_legacy_training_data", None, f"{SOMA_CODE}/training_data_2025_05_29",
        ("image/*.tif", "mask/*.tif"), 196,
        "(L) seg-soma-default: 98 image/mask pairs of the 2025-05-29 soma training set "
        "(no catalog key; soma = mask label 3).",
    ),
    Source(
        "seg", "seg_soma_default_legacy_code", None, f"{SOMA_CODE}/unet_dice_multi_outputs", ("*.py",), 12,
        "(L) seg-soma-default: delivered legacy training script training_loop.py and helpers.",
    ),
    Source(
        "seg", "skeletonization_training", "skeletonization_training", None, ("image/*.tif", "mask/*.tif"), 261,
        "(R) catalog key skeletonization_training: same images as the legacy skeleton set, "
        "binary masks.",
    ),
    Source(
        "seg", "membrane_training", "membrane_training", None, ("image/*.tif", "mask/*.tif"), 294,
        "(R) catalog key membrane_training: 147 pairs read by `python -m branch.seg preflight` "
        "and `train --dataset membrane_training` (the duplicate pairs/ folder is omitted).",
    ),
    Source(
        "seg", "skeleton_loop", "skeleton_loop", None,
        ("image/*.tif", "mask/*.tif", "topology_metrics/probe_points.json"), 40,
        "(R) catalog key skeleton_loop subset: the 19-case topology fixture read by "
        "`branch.seg preflight` and the `benchmark --promote` gate.",
    ),
    # --- BUD -----------------------------------------------------------------
    Source(
        "bud", "new_branch_training", "new_branch_training", None, ("image/*.tif", "mask/*.tif"), 396,
        "(R) catalog key new_branch_training: 198 pairs (13 inverted_* included; the "
        "campaign inventory gate needs all 198).",
    ),
    Source(
        "bud", "new_branch_validation", "new_branch_validation", None,
        ("*/movie.tif", "*/mask_middle_frame.tif", "*/skeleton/skel_stack.tif"), 78,
        "(R) catalog key new_branch_validation subset: the three files per movie that "
        "`python -m branch.bud campaign` reads for its 26-movie diagnostic evaluation.",
    ),
    Source(
        "bud", "bud_training_manifest", None, "outputs/bud/exploratory/20260724T225039Z/inputs",
        ("manifest.jsonl", "splits.json", "preflight.json", "base_config.json"), 4,
        "Per-file SHA-256 manifest, splits and preflight of the 2026-07-24 BUD campaign "
        "(paths relative to new_branch_training).",
        kind="provenance",
    ),
    # --- AGE -----------------------------------------------------------------
    Source(
        "age", "age_training", "age_training", None,
        ("train/image/*.tif", "train/mask/*.tif", "test/image/*.tif", "test/mask/*.tif"), 330,
        "(L)+(R) catalog key age_training: 132 train + 33 test pairs. The legacy weighted "
        "run read train/ only; `python -m branch.age preflight` also requires test/.",
    ),
    Source(
        "age", "age_default_legacy_run", None, AGE_EXPERIMENT, ("param.json", "loss.csv"), 2,
        "(L) age-default: parameters and loss curve of the legacy weighted training run.",
        kind="provenance",
    ),
    Source(
        "age", "age_default_legacy_command", None, AGE_LEGACY_CODE, ("readme_age.md",), 1,
        "(L) age-default: legacy training commands (block 'With weighted volumetric loss').",
        kind="provenance",
    ),
    Source(
        "age", "age_dataset_manifest", None, "outputs/age/age_training/preflight/20260725T232908Z",
        ("dataset_manifest.json",), 1,
        "Per-file SHA-256 manifest of age_training written by the 2026-07-25 preflight.",
        kind="provenance",
    ),
    # --- TRACK ---------------------------------------------------------------
    Source(
        "track", "track_ground_truth", None, f"{TRACK_RUN}/working_copies/{VALIDATION_TRACKING}",
        ("[0-9]/0/tip_id.tif",), 10,
        "Ten simulated movies of 2025-09-21 (300 x 1600 x 1600 uint16 tip identities): tracker "
        "input after binarization (tip_id > 0) and ground-truth source. Verified copies of "
        f"D:/{VALIDATION_TRACKING}/<k>/0/tip_id.tif (working_copies.jsonl of the TRACK run).",
        archive_prefix=f"data/{VALIDATION_TRACKING}",
    ),
    Source(
        "track", "track_scenario_parameters", None, f"{PARAMS_RUN}/working_copies/{VALIDATION_TRACKING}",
        ("[0-9]/0/simulation_parameters.json", "[0-9]/0/time_parameters.json"), 20,
        "Simulation and time parameters (seeds) of the ten scenarios, verified copies from D:.",
        archive_prefix=f"data/{VALIDATION_TRACKING}",
    ),
    Source(
        "track", "branch_track_results", None, f"{TRACK_RUN}/results",
        ("track/s[0-9]/tips.npz", "track/s[0-9]/junctions.npz", "track/s[0-9]/run.json",
         "census/s[0-9]/gt_tracks.npz", "census/s[0-9]/census.json", "evaluate/s[0-9]/metrics.json",
         "benchmark_t1-20250921-branch-track_v1.json"), 61,
        "Benchmark t1-20250921-branch-track/v1: BRANCH tip and junction tracks, ground-truth "
        "tracks, per-scenario metrics and the corpus benchmark (the full result.json files and "
        "the binarized stacks are left out; both are rebuilt by re-running the tracker).",
        archive_prefix="benchmark/branch_track",
    ),
    Source(
        "track", "utrack_results", None, UTRACK_RUN,
        ("work/utrack/s[0-9]/points.mat", "work/utrack/s[0-9]/tracks.mat",
         "results/utrack/s[0-9]/utrack_tracks.npz", "results/utrack/s[0-9]/parameters.json",
         "results/utrack/s[0-9]/convert.json", "results/points/s[0-9].json",
         "results/evaluate/s[0-9]/metrics.json", "results/benchmark_t1-20250921-utrack-vendored_v1.json"), 71,
        "Benchmark t1-20250921-utrack-vendored/v1: u-track input points and raw tracks (MATLAB), "
        "converted track tables, applied settings, and metrics scoring both trackers on the "
        "same detections.",
        archive_prefix="benchmark/utrack",
    ),
    Source(
        "track", "utrack_code", None, f"{UTRACK_RUN}/tools/utrack", ("**/*",), 577,
        "The vendored u-track used by the comparison (reference/call_utrack of the BRANCH "
        "repository, hash-checked copy, MANIFEST.sha256), under its own licence (GPL; "
        "u-track-master/LICENSE and GPL-License.txt).",
        archive_prefix="code/utrack",
    ),
    Source(
        "track", "track_run_records", None, TRACK_RUN,
        ("REPORT.md", "LEAD_NOTES.md", "run_manifest.json", "checksums.sha256", "working_copies.jsonl",
         "spec/*", "tools/*.py"), 26,
        "Records of the sealed TRACK run 20261027T074314Z_d11-c-t1-track_01: report, frozen "
        "specification with the exact commands, run-local tools, checksums.",
        archive_prefix="provenance/20261027T074314Z_d11-c-t1-track_01",
    ),
    Source(
        "track", "utrack_run_records", None, UTRACK_RUN,
        ("REPORT.md", "LEAD_NOTES.md", "run_manifest.json", "checksums.sha256", "spec/*", "tools/*.py",
         "tools/*.m"), 24,
        "Records of the sealed u-track run 20261028T091339Z_t1-utrack_01.",
        archive_prefix="provenance/20261028T091339Z_t1-utrack_01",
    ),
    Source(
        "track", "params_run_records", None, PARAMS_RUN,
        ("REPORT.md", "LEAD_NOTES.md", "run_manifest.json", "checksums.sha256", "working_copies.jsonl",
         "spec/*", "tools/*.py"), 15,
        "Records of the sealed parameter run 20261028T091339Z_t1-params_01.",
        archive_prefix="provenance/20261028T091339Z_t1-params_01",
    ),
)


# The experimental AGE validation set was left out of the retraining data
# (retraining does not need it); owner decision 2026-10-29: upload it as its own
# archive, all 30 files as delivered.
AGE_REAL_SOURCES: Tuple[Source, ...] = (
    Source(
        "age_real", "age_validation_real", "age_validation_real", None,
        ("class_*/*/movie_dt60s_ij_sift.tif", "class_*/*/flow_track_opened_skel/sparse_age.tif",
         "class_*/*/ij_sift/age_64_forward.tif"), 30,
        "Ten real movies (5 class I, 5 class IV): registered movie at 1-min frames (model input), "
        "tracking-derived sparse ground-truth age, and the packaged predictions of the legacy AGE "
        "model as delivered.",
    ),
)
SOURCES = SOURCES + AGE_REAL_SOURCES

# Owner decision 2026-10-29: upload the 24 current supplementary movies of
# output/movie (TIFF; already deflate-compressed inside, so the ZIP stores them),
# with their provenance records; the archived superseded renders stay out.
MOVIE_SOURCES: Tuple[Source, ...] = (
    Source(
        "movies", "supplementary_movies", None, MOVIE_DIRECTORY, ("S*_v[0-9].tif",), 24,
        "The 24 current supplementary movies (S1-S8 and the overall-dynamics movie), TIFF.",
        archive_prefix="movies", base="repository", renames=MOVIE_PUBLICATION_RENAMES,
    ),
    Source(
        "movies", "supplementary_movie_records", None, MOVIE_DIRECTORY,
        ("PROVENANCE.md", "checksums.sha256", "movie_manifest.tsv", "movie_models.tsv", "movie_sources.tsv",
         "catalog_snapshot.json", "audit_report.json", "rendering_config*.json", "generator_sources*.json"), 20,
        "Provenance records of output/movie, byte copies in repository numbering.",
        archive_prefix="provenance", base="repository",
    ),
)
SOURCES = SOURCES + MOVIE_SOURCES


CUT_SOURCES: Tuple[Source, ...] = (
    Source(
        "cut", "skeleton_loop_cut_benchmark", "skeleton_loop", None,
        (
            "mask/*.tif", "neuron_structure_age/*.tif", "trees/*.tif",
            "topology_metrics_open_cycles/metrics.json", "topology_metrics_open_cycles/probe_points.json",
        ),
        61,
        "(R) catalog key skeleton_loop subset read by `python -m branch.cut evaluate`: the 19 reference "
        "masks, the 19 BRANCH.Cut structures of 2024, the TREES skeletons (21, of which 19 match a "
        "reference frame), and the metrics and probe points of the original evaluation.",
    ),
    Source(
        "cut", "cut_age_default_structures", None, f"{CUT_AGE_DEFAULT_RUN}/structure_age_default", ("*.tif",), 19,
        "The 19 frames cut by `branch.cut` on raw age maps of the released AGE model (`age-default`), on "
        "the skeletons of 2024.",
        archive_prefix=f"data/{SKELETON_LOOP}/{CUT_AGE_DEFAULT_FOLDER}",
    ),
    Source(
        "cut", "cut_age_default_run", None, CUT_AGE_DEFAULT_RUN,
        ("age_default_19frames.json", "scripts/age_default_19frames.py"), 2,
        "Record of the run that cut them (model, runtime, counts per frame, errors per bin) and its script.",
        kind="provenance",
    ),
)
SOURCES = SOURCES + CUT_SOURCES


def sources_for(bundle: str) -> Tuple[Source, ...]:
    if bundle not in BUNDLES:
        raise ValueError(f"Unknown bundle {bundle!r}; choose one of {', '.join(BUNDLES)}")
    return tuple(source for source in SOURCES if source.bundle == bundle)
