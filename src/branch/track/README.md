# BRANCH-TRACK

Structure-aware tracking of dendritic branch tips and junctions through a skeleton
movie, and the length-over-time series that comes out of it.

This is a conservative port of the legacy `flow_matching` / `branchtrack` code
described in the manuscript. It reproduces
that code rather than improving on it: where the two could differ, the reference wins
and the divergence is written down.

> **Read [Scientific caveats](#scientific-caveats) before publishing anything derived
> from this module.** Three of them change numbers rather than wording: the packaged
> time axis is wrong by 30× or 60×, the cost rescale is non-causal, and CT and TF
> filter track length differently.

---

## At a glance

| | |
|---|---|
| Input | a skeleton **label** stack, `(time, row, column)`, integer, labels in `{0,1,2,3}` |
| Output | two track tables, three label stacks, one directory per branch, plus canonical JSON |
| Model | **none.** Track is algorithmic; there is no `models.py`, no checkpoint, no training |
| Entry point | `python -m branch.track {preflight,track,render,evaluate}` |
| Heavy imports | `networkx` and `skan`, both loaded lazily — `import branch.track` pulls in neither |
| Agreement | reproduces the reference's `tips.npz` byte for byte on **19 of 26** corpus movies, which is the reference's own score under the installed skan |

Track consumes skeletons; it does **not** segment. `branch.seg` stops at a binary
skeleton, and `labels.semantic_skeleton` is the pure-array adapter that turns that plus
soma/root/contact masks into the labelled stack this module expects. Nothing here
imports `branch.seg`, `branch.bud` or `branch.age`, and a boundary test enforces it.

---

## Tutorial

[`notebooks/01_track_minimal_workflows.ipynb`](../../../notebooks/01_track_minimal_workflows.ipynb)
is the practical entry point. It shows what Track reads, runs its two stages (branch
bases, then tips) on the skeleton of an 11-frame example recording, and runs the whole
module in one command. Its last sections redraw Figure 2 of the BRANCH article: the two
cases of panel (b) on a recording, and the benchmark of panel (c) on ten simulated
sequences. The notebook names the data each section needs and skips a section whose
data are absent. It is stored without cell outputs, uses the `Python 3 (BRANCH)`
kernel, and writes only beneath `data/outputs/track/tutorials/`;
`tests/track/test_tutorials.py` holds those contracts.

---

## File map

| File | Owns |
|---|---|
| `__init__.py` | The lazy 51-name public Python API; the only public facade |
| `contracts.py` | Versioned schemas: `SequenceMetadata`, `Detection`, `Link`, `Trajectory`, `TrackedBranch`, `TrackResult`. numpy + stdlib only |
| `config.py` | `TrackConfig`, the reference parameter table, `PROVENANCE_UNKNOWN` |
| `labels.py` | Label alphabet, profile adaptation, `semantic_skeleton`, `track_id_mask` |
| `graph/construction.py` | Both graph builders and all algorithmic skan use |
| `graph/paths.py` | All-pairs shortest paths, path coordinates, path length |
| `graph/detection.py` | Tips, junctions, branch bases, angles, detection ordering |
| `matching/assignment.py` | `flow_match`, the min-cost-flow assignment |
| `matching/costs.py` | Distances, `jaccard`, the basis and tip cost matrices |
| `matching/linking.py` | Gating, the movie-wide rescale, per-pair solving, link diagnostics |
| `analysis/trajectories.py` | Chaining matchings into trajectories with stable ids |
| `analysis/branches.py` | Branch reconstruction, the persistence sort and the `branches/<i>/` numbering |
| `analysis/dynamics.py` | Length, the basis-change correction, angle, surrounding, `is_contact` |
| `artifacts/serialization.py` | Atomic writes, SHA-256, the legacy `.npz`/`.csv`/`.tif` layouts |
| `artifacts/export.py` | Optional adapters out of Track. Today: the sparse-age exporter |
| `reporting/evaluation.py` | Link P/R/F1, CT, TF, ground truth from `tip_id.tif`, corpus aggregation |
| `reporting/visualization.py` | `draw_roots`, `draw_tracks`, the gated trajectory mask, crop boxes |
| `pipeline.py` | `track_sequence`, `track_movie`, `track_graphs`, the run record |
| `cli.py`, `__main__.py` | The four subcommands |

Each subpackage `__init__.py` contains only a docstring: internal code imports
concrete modules, and public callers continue to import from `branch.track`.

---

## Verified quick start

Run from the repository root with the `branch` environment active. Every command and
every number below was executed on `new_branch_validation`, movie
`23.11.24 221NG overnight 30s Roper_movie-2_515`.

```powershell
conda activate branch
$movie = "data/.../23.11.24 221NG overnight 30s Roper_movie-2_515"

python -m branch.track preflight "$movie/skeleton/skel_stack.tif" `
  --label-profile soma_marked_v1
```

```json
{ "contact_semantics": "soma", "dtype": "uint8",
  "has_contact": false, "has_root": true,
  "label_counts": {"0": 4284997, "1": 26247, "2": 65953, "3": 0},
  "label_profile": "soma_marked_v1", "shape": [11, 919, 433] }
```

Note `"3": 0` — there is no root label in the file. `soma_marked_v1` *creates* one from
the soma rim during adaptation, which is why preflight reports `has_root: true` on a
stack containing no 3s.

```powershell
python -m branch.track track "$movie/skeleton/skel_stack.tif" `
  --frame-interval-s 30 --pixels-per-um 16 --min-time-points 3 `
  --output-dir data/outputs/track/quickstart
```

```json
{ "frames": 11, "tip_tracks": 158, "basis_tracks": 297, "branches": 51,
  "outputs": ["branches/0/length_over_time.csv", ..., "tips.npz", "tips.tif",
              "tracked_trajectories.tif", "junctions.npz", "result.json", "run.json"] }
```

```
tips.npz                     18,056 bytes      roots.tif             17,510,840 bytes
junctions.npz                60,200 bytes      tips.tif              17,510,840 bytes
result.json               1,596,321 bytes      tracked_trajectories.tif  8,756,310 bytes
run.json                     30,801 bytes      branches/  51 directories, 0..50
```

On this movie every raster is **byte-identical** to the packaged artifact, and
`tips.npz` has the same SHA-256. That is not true of all 26 — see
[Agreement with the packaged artifacts](#agreement-with-the-packaged-artifacts).

```powershell
python -m branch.track evaluate `
  --ground-truth "$movie/flow_track/tips.npz" `
  --prediction port=data/outputs/track/quickstart/tips.npz --min-track-length 20
```

```json
{ "metrics": {"port": {
    "link": {"TP": 398, "FP": 0, "FN": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
    "complete_track": {"Trc": 158, "Tgt": 158, "Tpred": 158, "CT": 1.0},
    "complete_track_min": {"Trc": 0, "Tgt": 0, "Tpred": 0, "CT": null} }} }
```

`complete_track_min` is `null` because **every movie in this corpus is 11 frames**, so
`--min-track-length 20` filters both sides away. That is a property of the data, not a
failure; see [the CT/TF asymmetry](#ct-and-tf-filter-differently).

---

## Command overview

```
python -m branch.track preflight   validate inputs and report the label profile
python -m branch.track track       skeleton stack -> the full result
python -m branch.track render      a written result -> label stacks
python -m branch.track evaluate    N predicted track tables vs one ground truth
```

`detect` and `migrate` are named in the plan and not implemented; nothing depends on
them. `python -m branch.track --help` lists exactly the four above.

### `track`

Three flags are **required and have no default**:

```
--frame-interval-s   seconds per frame
--pixels-per-um      pixels per micron
--min-time-points    gate for skel_mask.tif and the trajectory mask
```

Omitting one is refused by argparse with exit 2 naming the flag;
`TrackConfig.require_*` raises `TrackConfigError` for library callers who bypass the
CLI. See [provenance-unknown parameters](#three-parameters-that-refuse-to-default).

Other flags worth knowing:

| Flag | Effect |
|---|---|
| `--frame-range FIRST-LAST` | **changes the answer** — the rescale is movie-wide |
| `--no-branches` | the reference's `--do_not_do_branch`: tables only, markedly cheaper |
| `--legacy-filenames` | also writes `flowtrack_tracked_trajectories.tif` |
| `--graph-builder` | `legacy_to_graph_v0` (default) or the **experimental** `dendrotree_mask2nx_v1` |
| `--label-profile` | what label `2` means. **Never inferred from the filename** |

### `render`

Redraws the three stacks from a stored `result.json`, rebuilding the graphs from the
same input. **Ungated by default** — that is `draw_tracks`, which shows every
reconstructed branch and is therefore *not* the packaged artifact. Pass
`--min-time-points` to reproduce the gated one; the summary reports which ran.

### `evaluate`

Loads no model. The ground truth and each prediction may be a track table (`.npz`) or a
tip-identity TIFF; only a TIFF builds a graph, so only a TIFF takes
`--prediction-builder LABEL=BUILDER`.

```powershell
python -m branch.track evaluate --ground-truth tip_id.tif `
  --prediction flowtrack=flow_track_simu/tips.npz `
  --prediction utrack=utrack/tips.npz --min-track-length 20 --output metrics.json
```

Several predictions are accepted from the start because the comparison this reproduces
has two of them (`validation_tracking.py:212`). Every metric is reported with **and**
without the length restriction.

---

## Inputs

Paths resolve through logical keys in `config/datasets.json` via
`branch.shared.paths` — never from the working directory, never hardcoded.
`--dataset KEY` plus a relative path, or an explicit path, and nothing else.

### The label alphabet, and the label-2 trap

`0` background · `1` skeleton · `2` **contact or soma** · `3` root.

Which meaning `2` carries is a property of the acquisition, and the legacy pipeline
switched on substrings of the input path to decide. This module refuses to:
`--label-profile` states it.

| Profile | Label 2 means | `(has_contact, has_root)` |
|---|---|---|
| `soma_marked_v1` | soma | `(False, True)` |
| `contact_marked_v1` | contact | `(True, True)` |
| `binary_v1` | nothing; no 2s expected | `(False, False)` |

`binary_v1` is the only profile with `has_root=False`, which is a **structural graph
difference** rather than bookkeeping: with no root there is no root node and no
radius-3 disk punched out of the skeleton.

A tip-identity stack (`tip_id.tif`, where each tip pixel carries its *track id*) is not
a label array — a track id of 2 is not a soma. `labels.track_id_mask` binarises it
explicitly, and `branch.track.generate_ground_truth_tracks` reads the identities back out
of the original stack at the coordinates the graph found.

---

## Outputs

Written to `data/outputs/track/<dataset>/<stem>/` unless `--output-dir` says otherwise.
Every file is written atomically and hashed into `run.json`.

| File | Format | Inherited? |
|---|---|---|
| `tips.npz`, `junctions.npz` | `(N,4)` float64 `[track_id, frame, row, column]` | **byte-compatible** |
| `tips.tif`, `roots.tif` | **int32** label stack, `track_id + 1` | **byte-compatible** |
| `tracked_trajectories.tif` | **uint16** label stack, `branch_index + 1` | **byte-compatible** |
| `branches/<i>/length_over_time.csv` | `time,length,angle,surrounding,is_contact`, CRLF | **column-compatible — do not add columns** |
| `branches/<i>/length_over_time.npz` | `length, angle, surrounding, is_contact` | **byte-compatible** |
| `branches/<i>/skel_mask.tif` | **uint16** crop, `1` path / `2` root / `3` tip | **byte-compatible** |
| `result.json`, `run.json` | canonical `branch.track.*/v1` | new |

**`junctions.npz` holds *basis* trajectories.** The filename is a misnomer inherited
from the reference, which tracks branch bases and saves them under that name. Junction
*detections* are extracted but never tracked. Asking for the junction kind here once
wrote a 0-row file over a 1,999-row artifact in silence.

**The two dtype pairs differ on purpose.** `tips.tif`/`roots.tif` come from
`np.zeros(shape, dtype=int)` on the Windows machine that made the artifacts — int32 —
while the branch rasters were written `uint16` outright. One dtype for all four fails
bit-exactness on one pair or the other.

`result.json` is large (1.6 MB on an 11-frame movie) because it carries every
detection, trajectory and link. `--no-branches` shrinks the run considerably if you
only want the tables.

---

## What the numbers mean

### `length_over_time.csv`

| Column | Meaning |
|---|---|
| `time` | **minutes**, `dt/60 · (frame + first_frame)`. See the caveat below |
| `length` | path from the rooting basis to the tip, in µm, **plus a cumulative basis-change correction** |
| `angle` | chord over the last `angle_measurement_pixels` (8) of the path, in `(row, column)` space — so **east is +π/2**, not 0 |
| `surrounding` | distance in µm to the next skeleton pixel directly ahead of the tip, by ray cast; `inf` when nothing is in the way |
| `is_contact` | a raw label `2` lies within two pixels of the tip. **Read the caveat** |

The correction matters: without it a change of rooting basis reads as a jump in length.
It is cumulative, signed by whether the old basis lies on the new path, and offset so
its minimum is zero — which means **`length` is defined up to that offset**, not on an
absolute scale from the soma.

Displacement and velocity are computed and stored in `result.json` only. They are
deliberately **not** added to the CSV, which is declared column-compatible.

### Ages, from `branch.track.sparse_age_stack`

Age counts **frames since a piece of skeleton first appeared**, so it is only defined
for material that grew during the movie. Material present in a branch's first frame is
*unknown* — not zero — and stays unknown for the whole movie. In the `uint8` raster
that unknown is indistinguishable from background, which is a property of the artifact.

---

## Scientific caveats

Eight things that change numbers or their interpretation. None is a bug in this port;
all are properties of the method being reproduced.

### The packaged time axis is wrong by 30× or 60×

The packaged `length_over_time.csv` files encode `dt = 1 s` uniformly, measured across
all 2,973 branch CSVs in all 26 movies. **No movie in the corpus is a 1 s
acquisition** — 13 are 30 s and 13 are 60 s. Any velocity or rate read off the packaged
`time` column is therefore out by a factor of 30 or 60.

`--frame-interval-s` supplies the real interval. `TrackConfig(legacy_replay=True)`
reproduces the wrong axis **on purpose**, for provenance checking only; `run.json`
records `dt_source` as `explicit` or `legacy_replay` so a reader can tell a corrected
axis from a reproduced one.

### The cost rescale is non-causal

Costs are rescaled onto `[0, 1000]` using the minimum and maximum over **every frame
pair in the movie**, and the birth and death prices are fractions of that range. So the
linking of frame *t* depends on every other frame in the input: truncating or extending
`--frame-range` changes the answer. Two runs over different ranges of the same movie
are **not comparable**, which is why `run.json` records both the range and the
`(min, max)` pair actually used.

`max == min` is refused rather than reproduced. The reference divides by zero there,
turns every cost to `nan`, and links nothing — so two identical detections land in
different tracks, silently and maximally wrongly.

### `is_contact` does not mean contact under `soma_marked_v1`

It is computed against the **unadapted** stack, so it is true wherever a raw label `2`
sits within two pixels of the tip. Under `soma_marked_v1` label 2 is the *soma*, so a
`True` marks proximity to the soma rather than a contact event — 471 rows of 20,497 on
the corpus, not the "always false" it is sometimes assumed to be.

The column is ported verbatim rather than changed, because §A.8 declares it
column-compatible. The *meaning* is recorded once, in `run.json` as
`contact_semantics`: `soma`, `contact` or `none` depending on the profile.

### CT and TF filter differently

`complete_track_score` filters `length >= min_track_length` on **both** ground truth and
predictions. `track_fraction_score` filters `length > min_track_length` on the **ground
truth only** — the prediction-side filter exists in the reference and is commented out.

So a 20-frame track is counted by `CT_min20` and excluded from `TF_min20`, and a
two-frame prediction is invisible to `CT_min20` while still scoring under `TF_min20`.
Both published numbers depend on which convention was used, so both are preserved
verbatim and the `evaluate` report states each one. The supplement of the article states
the two conventions as the code applies them: tracks of at least 20 frames on both sides
for CT, ground-truth tracks of more than 20 frames for TF.

Two more properties of these metrics: coordinates are compared for **exact** equality
(these are simulated data on one pixel grid, and a tolerance would let a tracker score
for finding a *different* tip), and TF is quantised to `1e-5` by the integer flow it is
solved with.

### A corpus number is not a mean of per-movie numbers

`TP`/`FP`/`FN` and `Trc`/`Tgt`/`Tpred` are summed across movies and the ratios
*recomputed*; track fractions are concatenated and averaged over all tracks. Averaging
per-movie ratios gives a different answer — on this corpus the two differ by 4 × 10⁻⁵,
which is small enough to read as a floating-point tolerance and is a different
statistic. `aggregate_track_metrics` implements the correct rule.

### The article and the code agree on the costs and the gates

The supplement of the article prints the values this module uses:

| Quantity | Article and code |
|---|---|
| Basis cost | `d + 10·d_angle` |
| Basis gate | `d < 30` px and `d_angle < 2π/3` |
| Tip gate | `d < 48` px and `d_angle < π/2` |
| Tip dissimilarity `h` | `(m/2)/((m/2)+u) = m/(m+2u)` |

Earlier drafts printed `d + 10` for the basis cost, a basis gate on `d` alone and a tip
gate of 40 px. They were corrected to the code, which is authoritative by owner decision
(2026-07-27).

### Three parameters that refuse to default

`min_time_points`, `frame_interval_s` and `pixels_per_um` are `PROVENANCE_UNKNOWN`
until supplied. The packaged artifacts do not record them, two provably differ from the
reference script's defaults, and the original invocation is unrecoverable.

`PROVENANCE_UNKNOWN` is **not `None`**. `None` means "genuinely absent"; the sentinel
means "a value was used and we do not know which", and reading it raises. Do not give
these defaults to make a test pass.

What *is* known: `dx = 16 px/µm` was determined uniquely from the packaged
`surrounding` column (only 16 makes every `(d·dx)²` an integer, and the 30 px scan cap
rules out its multiple 32), and `min_time_points ≤ 3` — values 1, 2 and 3 are
indistinguishable from the artifacts because a separate `< 3` persistence drop removes
anything shorter first.

### `TrackCancelled`, not `TrackInferenceCancelled`

SEG, BUD and AGE all raise `<Module>InferenceCancelled`. Track deliberately does not:
it performs no inference, has no `models.py` and no `checkpoints.py`, so the house name
would assert a model boundary that does not exist. Recorded as a decision rather than
left to read as an oversight.

---

## Why `legacy_to_graph_v0` is the default

Two graph builders are implemented. `legacy_to_graph_v0` is `flow_matching`'s and is
what produced the packaged artifacts; `dendrotree_mask2nx_v1` is newer, is what
`branchtrack-copy`'s README calls, and is **experimental**.

Measured over 286 frames of the 26-movie corpus:

- the two builders agree on all counts in **3** frames of 286;
- `mask2nx` finds **3.1 % fewer tips**;
- every committed golden is `legacy_to_graph_v0`. `dendrotree_mask2nx_v1` has **no
  reference golden** — it is compared only against this package's own legacy builder,
  for divergence — and the source it was ported from lives in an untracked snapshot, so
  even its recorded hash cannot be checked.

Do not use `dendrotree_mask2nx_v1` for science until a reference golden exists.

The detection-order default has the same shape of justification: `row_major_v1` leaves
the detection *set* identical on 26/26 movies but changes the **trajectory partition on
5 of 26**, so `reference_insertion_v0` — the graph's own iteration order, which the
packaged artifacts encode — stays the default.

---

## Pins that are load-bearing

`skan` and `networkx` are pinned in `pyproject.toml` and asserted by
`tests/shared/test_environment.py`. They are not equally important:

- **skan is load-bearing.** Its path-endpoint placement moves **0.84 %** of junction
  nodes by exactly one pixel relative to whatever version made the artifacts, and that
  is what costs 7 of 26 movies their byte-identical `tips.npz`. A skan bump is a
  scientific event requiring re-characterization, not a routine upgrade.
- **numpy is load-bearing too, for the branch numbering.** `branches/<i>/` is ordered
  by `np.argsort(counts)[::-1]` with numpy's default unstable quicksort, and **93.3 %**
  of branches share their sort key, so the index-to-label mapping is decided by numpy's
  introsort. A numpy bump can renumber published branches.
- **networkx is prudential.** `min_cost_flow` returns *an* optimum and insertion order
  picks which, but only 0.10 % of basis and 0.16 % of tip decisions are settled by a
  tied truncated cost.

`scipy==1.11.4` is pinned for the whole repository for an unrelated reason (SEG's
topology oracle) and must not be relaxed here either.

---

## Agreement with the packaged artifacts

All 26 movies, `legacy_to_graph_v0`, `soma_marked_v1`. The right-hand column is what
the **reference implementation itself** scores under the installed skan, measured in
milestone M1 — so the two columns being equal is the result, not the left one alone.

| | this port | the reference |
|---|---:|---:|
| tip per-frame detection counts | 26/26 | 26/26 |
| tip positions identical | 26/26 | 26/26 |
| tip track counts | 24/26 | 24/26 |
| **`tips.npz` byte-identical** | **19/26** | **19/26** |
| junction track counts | 23/26 | 23/26 |

Scored with this module's own metrics against the packaged tables: **F1 0.999838**
(TP 18,494, FP 3, FN 3), **CT 0.998876**, **TF 0.999783**, with 22 of 26 movies at 1.0.
That is three more than are byte-identical, because three of the seven differing tables
hold the *same partition under a different numbering*.

Branch stage: 21 of 26 movies align branch for branch, and on those 2,510 branches
`time` and `is_contact` are exact, `angle` and `surrounding` differ on one movie, and
`length` differs on 52 — by exactly one pixel (1/16 µm) on 17 of the 21. That residual
was diagnosed directly against the packaged `path_coordinates.pickle`: a graph node
placed at `(1124, 368)` where the artifact run had `(1125, 368)`.

On the movies where skan displaces nothing, **the whole artifact set is reproduced byte
for byte** — all three label stacks, every `skel_mask.tif`, and 307 of 307 branch CSVs
and `.npz` across three movies under `legacy_replay`.

**The published scores come from another data set, and they are reproducible.** The
article's table (link precision 0.95, link F1 0.84, complete tracks 0.47, track
fraction 0.88, against 0.67, 0.64, 0.11 and 0.74 for u-track) is benchmark
`t1-20250921`: ten simulated sequences of 300 frames with known tip tracks, on which
both trackers link the same detections. The simulations, the tracks of both trackers and
their scores are archived in the TRACK ZIP of the
[Zenodo record](../../../README.md#zenodo-record),
`zenodo_branch_data_track_20261029_0f630beb.zip`. Section 8 of the
[tutorial](../../../notebooks/01_track_minimal_workflows.ipynb) pools the stored scores
into the article's values, then tracks a sequence again with this module and obtains the
stored tip table and the stored scores of both trackers. The 26 movies above are not
that benchmark: they are recordings without reference tracks, of 11 frames each, so the
`min20` restriction would empty both sides.

---

## Public Python API

```python
from branch.track import (
    TrackConfig, SequenceMetadata, LabelProfile,
    Detection, Link, Trajectory, TrackedBranch, TrackResult, TrackOutputs,
    semantic_skeleton, track_id_mask,      # label adapters, pure array functions
    build_graph, build_graphs,             # labels -> networkx graphs
    extract_detections,                    # graph -> tips, junctions, bases
    track_sequence,                        # the one-call entry point
    track_movie,                           # + length series + rendered stacks
    track_graphs,                          # branchtrack-compatible: graphs -> TrackResult
    reconstruct_branches, select_branches,
    branch_length_series,
    draw_roots, draw_tracks, render_artifacts,
    link_score, complete_track_score, track_fraction_score,
    evaluate_tracks, aggregate_track_metrics, generate_ground_truth_tracks,
    sparse_age_stack, sparse_age_from_branches,
    write_track_result, read_track_result,
    TrackCancelled, BranchError, EvaluationError, ExportError,
)
```

`track_sequence` and `track_movie` accept `progress=` and `should_cancel=` callbacks,
so a future napari widget is a plugin-only change. Exports resolve lazily: `import
branch.track` pulls in neither networkx nor skan, which a subprocess test asserts.

### Cross-module boundaries

`branch.track.sparse_age_stack` turns reconstructed branch paths into `sparse_age.tif`, which
is how the manuscript (line 454) says the real-image AGE ground truth was made. It is
an exporter Track **offers**; `branch.age` must not gain a dependency on Track. There
is no BUD adapter at all — `BRANCH_REFACTOR_PLAN.md:110` puts any Seg+Track comparison
in benchmark code.

---

## Tests and validation

```powershell
python -m unittest discover -s tests/track                # 489 tests, 2 skipped
python -m unittest tests.track.test_regression_synthetic  # never skips, needs no data/
$env:BRANCH_TRACK_RUN_CORPUS = "1"                        # all 26 movies, ~6 min
python -m unittest tests.track.test_regression_corpus
```

`test_regression_synthetic` is the no-provisioning guarantee: 20 fixtures built in
code, compared byte for byte against goldens generated from the reference, and it
**never skips**. `test_regression_corpus` skips without `data/`, and
`test_reference_agreement` skips without the legacy code, which is not distributed
here; inspect the skips before claiming coverage.

---

## Known gaps and ambiguous behaviour

- **No gap closing.** A missed detection ends a trajectory and starts a new one.
  `Trajectory` asserts frame contiguity and `analysis/branches.py` indexes on it, so adding gap
  closing fails loudly in both places by design — start there, not at the linker.
- **No state or phase inference, and no transition-rate timing.** Not in v1.
- **u-track is not run here.** No MATLAB dependency, by decision. The published
  comparison scores u-track tracks computed once in MATLAB (u-track 2.3, in two
  dimensions, with its default script for tips) and stored in the TRACK ZIP; `evaluate`
  takes them as a second prediction.
- **`detect` and `migrate` are unimplemented.**
- **`dendrotree_mask2nx_v1` is unvalidated**, as above.
- **The catalog key `branch_tracking_validation` is null.** The published benchmark is
  read by path from the unpacked TRACK ZIP, as the tutorial does, not through the
  catalog.
- **The `<3`-frame persistence drop can in principle leave holes in the numbering.** It
  never does on input from `get_branches`, because a branch spanning three frames
  emitted at least three tuples while a dropped one emitted at most two — so descending
  order puts every dropped branch last. All 26 packaged movies number `0..n-1`.
