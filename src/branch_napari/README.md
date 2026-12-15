# branch_napari — operator guide

Four Napari dock widgets — **BRANCH.SEG + TRACK — Inference**, **BRANCH.BUD —
Inference**, **BRANCH.AGE — Inference**, and **BRANCH.TOT — Overall dynamics** —
that run SEG→TRACK, BUD, and AGE inference over a movie, separately or (TOT)
together with the picture of supplementary Movie S9 (see
[BRANCH.TOT](#branchtot--overall-dynamics)). At startup each widget resolves its catalog demo and
selects its canonical registry alias; BUD may also be replaced manually with a
trusted compatible legacy checkpoint. Each widget selects a default frame range and enables
automatic saving. A run shows its primary output as the active visible layer
while preserving probability and provenance outputs.

The plugin is thin. It calls `branch.seg`, `branch.track`, `branch.bud`, and `branch.age`,
and `branch.presentation` for the TOT picture, and never reimplements
preprocessing, tiling, post-processing, or rendering. `src/branch/**` imports
nothing from here — an AST test enforces that in both directions.

## Install

Napari is an **optional extra**, never a runtime dependency of the science
packages. The `branch` environment was verified on 2026-07-25 with napari 0.6.6,
qtpy 2.4.3, and PyQt5.

```powershell
conda activate branch
pip install -e ".[tutorials,napari]"
napari                     # Plugins -> BRANCH.SEG + TRACK / BRANCH.BUD / BRANCH.AGE / BRANCH.TOT
```

The extra pins a verified matrix rather than resolving freely:

| pin | why |
|---|---|
| `napari>=0.5,<0.8` | releases from 0.8 are not installable on the Python 3.10 this environment requires |
| `scipy==1.11.4` | an unconstrained resolve upgrades scipy 1.11.4 → 1.15.3, and `scipy.ndimage.distance_transform_edt` produces the packaged topology oracle (65 rejected probes, 752,852 disconnected pairs) |
| `PyQt5>=5.15`, `qtpy>=2.3` | a Qt binding is required; `qtpy` keeps the code binding-agnostic |

With those pins, installation leaves **scipy, numpy, torch, torchvision,
scikit-image and tifffile untouched**. The currently verified installation has
napari 0.6.6.
Verify CUDA survives the install:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## What each widget needs

| | SEG + TRACK | BUD | AGE | TOT |
|---|---|---|---|---|
| Inference input | membrane grayscale `TYX`, `T >= 2` | membrane grayscale `TYX`, `T >= 2` | membrane grayscale `TYX`, `T >= 64` | membrane grayscale `TYX`; `T >= 64` with AGE, `>= 2` with TRACK or BUD |
| Model | registry-verified `seg-default` and `seg-soma-default` safetensors artifacts; TRACK is algorithmic and loads no model | registry-verified `bud-default` safetensors artifact; manually selected trusted `branch.bud.checkpoint/v1` remains supported | registry-verified `age-default` safetensors artifact; manually selected provisional checkpoint remains supported | the four canonical artifacts only |
| Output planes | SEG: `T`; TRACK tables use the same `T` frames | `T-1` | `T-63` | picture: `T-63` with AGE, else `T` |
| Temporal offset | 0 | 1 frame | 63 frames | 63 frames with AGE, else 0 |
| Post-hoc recompute | SEG threshold; the TRACK-required skeleton stays enabled | threshold, minimum area | none — display and export only | none — export only |

**SEG, canonical BUD, and canonical AGE load no legacy serialized checkpoint in production.** SEG resolves
`seg-default` and `seg-soma-default` through `branch.models`, verifies both
content-addressed cache entries, validates both embedded manifests, and
strict-loads safetensors. Neither `model.pth` nor `states_dicts.pth` is a widget
fallback. AGE independently resolves `age-default` through the same shared
registry/cache interfaces and strict-loads safetensors through `branch.age`.

### Startup defaults

SEG always selects canonical membrane alias `seg-default` and canonical 2025
soma alias `seg-soma-default`, both version 1.0.0. They load automatically only
when both exact artifacts are present in the verified local cache; the widget
never downloads during startup and never falls back to a legacy checkpoint. If
either cache entry is missing or corrupt, the widget names the missing aliases
and how to install them: the four models come as one ZIP of the Zenodo record
(DOI 10.5281/zenodo.23762033, `zenodo_branch_models_20261029_838a9345.zip`).
A **Get models...** button appears above the run controls; it opens a dialog
that states what will be downloaded, its licence, its size, the folder and
the free space there, and starts nothing before a button is pressed. The
dialog downloads the ZIP (an interrupted download is kept and resumed),
checks it against its published checksums, installs the four models through
the same verified importer as the command line, and every open dock then
loads them without a restart. **Import a ZIP...** in the same dialog installs
a copy that is already on the computer. The same from a terminal, as in the
project README:

```powershell
python -m branch.models download-snapshot
```

The **Model** line names the button and links to the record; the error panel
also shows the command. Every dock shows this one route
(`MODEL_INSTALL_INSTRUCTION` in `_worker.py`) for any missing canonical model.
The `python -m branch.models fetch <artifact id>` commands that the release
records cite are not shown: the registry intentionally has no URL, so
`fetch` stops before any download.

BUD selects canonical alias `bud-default`, verifies the content-addressed
safetensors artifact and release-record hashes, then strict-loads the fixed
historical architecture in eval mode. It uses the promoted 256/128/5 stitching
profile and event threshold 0.5 with `min_area_px` 12. Napari prominently shows
that the functional gate failed, that the owner accepted the near-equal
aggregate F1 as an exception, and that event identities changed. If the cache
entry is absent, the widget names `bud-default` and the install route above.

Startup never downloads or falls back automatically to a pickle checkpoint.

AGE selects canonical alias `age-default`. It loads automatically only when the
exact artifact is present in the verified local cache, never downloads at
startup, and never falls back automatically to a `.pth` checkpoint. If absent
or corrupt, the widget names `age-default` and the install route above.

A trusted
legacy AGE checkpoint may still be selected manually with explicit provisional
consent. Since release record V2 (2026-10-28) the canonical artifact runs its
promoted historical runtime `historical_train_bn_b1_v1`: it reproduces the
stored historical outputs at class R, not bitwise, and runs forward age only.
The **Model** line names the runtime, "forward age only" and the incomplete
31/33 synthetic-reference coverage; on the owner's request (2026-10-30) it does
not repeat the class-R clause, and the AGE dock shows no provenance rows and no
warning pointer. While that model is loaded, the dock locks the reverse-survival,
stability and tiling controls (tile 256, overlap 100, tile batch 1) with a
tooltip naming the runtime; a provisional checkpoint gets them back. One loaded
model must never run two inferences at once: the historical runtime swaps the
BatchNorm running statistics out for each forward, so an overlapping run can
return wrong ages with no error and leave the model without its running
statistics. The dock therefore keeps Run disabled while a run or its inference
thread is alive and re-enables it when the run ends, or after Cancel once that
thread has stopped. Python callers outside napari that share one loaded model
across threads remain unguarded. The superseded safe runtime
`safe_eval_minimal_cover_v1` stays selectable outside the dock
(`--runtime safe_eval_minimal_cover_v1`) to reproduce earlier outputs.
If any required artifact
is unavailable or incompatible, the widget remains open and shows an actionable
status instead of silently choosing another model.

Loading or reloading a movie recomputes the frame range from that movie's length
and discards any custom span, because a range valid for a 400-frame movie is
usually meaningless for a 90-frame one. A 3-D grayscale stack is treated as time
for that run and the manifest records that the assertion is unverifiable from TIFF
metadata.

**A declared `Z` axis asks for the assertion; it is not refused.** All ten real
acquisitions declare `ZYX` while genuinely being time series, so refusing `Z` made
that corpus unopenable — SEG and BUD did refuse it until their pickers began
offering those movies. An explicitly named TIFF `C` axis is split at the plugin
boundary before module validation; ambiguous C1/C2 order and colour/sample axes
stay refused because no assertion establishes their scientific roles.

### Raw membrane and soma display channels

The bundled files do **not** encode membrane as channel 1 and soma as channel 2.
Each diagnostic `movie.tif` is one `QYX`, uint8 membrane series. Its separately
generated `skeleton/soma.tif` is an aligned `QYX`, float32 continuous soma
probability. All 26 packaged pairs have identical `[T,Y,X]` shapes. The ten AGE
movies are one ImageJ `ZYX`, uint8 membrane series each and the retained AGE
transfer has no soma companion.

Those adjacent `skeleton/soma.tif`, `ij_sift/soma.tif`, and sibling `soma.tif`
files are generated predictions, not acquired movie channels. The plugin ignores
them at startup. A soma-probability or postprocessed soma-mask layer is an
inference result and may be created only after that inference completes
successfully; it must never be presented as raw input merely because a retained
file exists beside the movie.

A user-selected multi-channel or multi-series TIFF is handled only when
OME/ImageJ metadata or series names identify exactly one acquired membrane and
one acquired soma role. Their physical order may be reversed; names, never
numeric positions, choose them. These two raw signals are visible together by
default as a grayscale membrane layer and magenta additive soma layer. Ambiguous
files fail with an actionable error instead of silently discarding `series[1]`
or assuming C1/C2 semantics.

Only the membrane array is stored in the widget's inference state and passed to
both SEG models, BUD, or AGE. The acquired soma layer metadata records
`inference_input: false`; it is display context only, stays on the same time
axis, and is not affected by a selected inference frame range. Displaying an
acquired soma signal never changes inference. TRACK receives the generated SEG
skeleton plus the promoted historical soma mask through
`branch.track.semantic_skeleton`; it never consumes the acquired display layer.

After a successful SEG run, the 2025 soma model adds a hidden raw
`SEG soma probability (raw)` image and a visible
`SEG soma mask (historical)` labels layer. The mask is `probability >= 0.25`
followed by the recovered 8-connected
`min_size=largest_component_area-1` filter and later-empty-frame fallback. The
raw probability is retained unchanged. Neither generated layer exists before a
successful run, and rerunning replaces both. If a partial range begins on an
empty soma frame, the worker evaluates preceding membrane frames backwards only
until it recovers the nearest historical postprocessed mask, then uses that
exact mask as the source-defined prior state. It does not choose a new region or
change the raw selected-frame probabilities.

The default view is one short column, in the order of the work and without
numbered steps: a **Movie** row (the catalog selector, showing every movie's
frame count and provenance note, beside a **Browse…** button for any other
TIFF), the description of what was loaded (shape, axes and channels; the
movie's name is the picker entry itself and the file is in the tooltip, and a
membrane-only movie says just that), the time-axis assertion when it is
needed, the **Frame range** (with a RAM alert under it only when the run needs
more than a fifth of the available RAM), one **Model** line, the readiness line,
**Run** and **Cancel** with the progress bar, and a collapsed **Advanced
configuration** section (TOT puts its save box under it). SEG and BUD list the
packaged 11-frame demo clip plus the ten real acquisitions; AGE lists the ten
alone, because 11 frames is below its 64-frame window, and TOT lists the same
ten and starts on the CIV06 acquisition. One `list_plugin_clips` builds the
three single-module lists; TOT reuses AGE's.

The model is not a step. The canonical artifact loads itself from the verified
cache and the **Model** line names it (or, when it is missing, names the
**Get models...** button that installs it; see
[Startup defaults](#startup-defaults)). Everything about
choosing or inspecting a model lives under
**Advanced configuration**: SEG's one **Retry canonical models** action (it has
no alternative model); BUD's and AGE's **Choose alternative … model…** picker
with a **Use default model** button beside it, which reloads the canonical
artifact after an alternative was loaded; the **Model provenance** rows (SEG
and BUD; AGE shows none); and the **Relation to training data** box. The
**Model** line carries no provenance pointer in any dock (owner requests,
2026-10-30): the rows are one click away under Advanced configuration. Below
the model block the
section holds the inference device, the module parameters (SEG: the **Mask
threshold**, plus a note stating the profile fixed by the promotion: 256 px
tiles, margin 40, stitching coefficient 5, batch 5, mask and skeleton always
made for TRACK; AGE: the reverse, stability and tiling controls), the frame
metadata and calibration fields (BUD and AGE), and **Save runs automatically**
with the automatic output folder (TOT keeps only the folder there). The soma
profile is separately locked to
rescale 0.33, crop 256, margin 128, coefficient 5, and batch size 5 and is not
presented as an adjustable membrane setting. Every parameter name stays visible
in a narrowed dock and carries its definition as a tooltip; the dock still
narrows well inside the 320 px contract.

### Frame range

Every widget takes a **Frame range** directly under the description of the
loaded movie: two radio buttons, **Time interval** with its inclusive zero-based
span beside it, and **Entire movie**. There is no longer an **Inference scope**
combo above it: that control was frozen on "Full movie", could never be
changed, and the frame range does the same job for real.

A newly loaded movie starts on **Time interval** with its first frames as the
span, capped to the movie: `0-10` (11 frames) for SEG + TRACK and BUD, `0-128`
(129 frames, 66 age planes) for AGE, and `0-96` (97 frames, 34 age planes) for
TOT (owner decision, 2026-10-30; the previous shared default was the first 360
frames). A default run is therefore a short
preview whatever the movie's length, and processing everything is the explicit
choice of **Entire movie**, which greys the span out but keeps it for when the
interval is chosen again. Loading or reloading a movie puts the selector back
to that movie's default interval.

The span is `10-20` for that inclusive zero-based span, and a bare `15` for one
frame. Reversed, negative, malformed, and out-of-range values are refused with
a reason and disable **Run** — they are never silently clamped. A range shorter
than the module's own floor is refused too: SEG + TRACK needs two frames to
link, BUD needs two frames for one transition, and AGE needs the whole 64-frame
window; TOT's floor follows its ticked stages (64 with AGE, 2 with TRACK or
BUD, 1 for SEG alone). The run manifest records the choice as before: `-1` for
the entire movie, else the span.

An accepted range is not restated under the selector (owner request,
2026-10-30); a line appears there only when the range is refused, with the
reason, which is also why **Run** is disabled. Progress and cancellation cover
the selected frames only, and the memory preflight sizes itself to them —
which is what makes a movie too large to run whole runnable in pieces. The
estimate is recomputed whenever the movie or the range changes, but it is
shown, directly under the frame range, only when the run needs more than 20%
of the available RAM (owner request, 2026-10-30): "AGE needs about 2.10 GiB of
RAM; 9.80 GiB available" in orange, in red when the run is refused, and in
orange when the available RAM cannot be measured. A smaller run shows nothing.
The confirmation asked above 25% and the refusal above 60% are unchanged. Only
TOT adds a disk-space alert, for saving its results (see
[BRANCH.TOT](#branchtot--overall-dynamics)).

Outputs keep the original frame numbers. BUD and AGE offset
`metadata.frame_indices` by the range start, so exported `onset_frame`,
`source_frame_indices`, and `birth_frame_map` values stay absolute; SEG records
the span in `frame_range` of its run manifest. TRACK retains its documented
local scientific tables and maps them through `SequenceMetadata.frame_indices`
only when constructing Napari Tracks layers. Result layers are translated onto
the frames they describe, so a partial run does not render over the start of the
movie.

The plugin slices the primary arrays handed to the module APIs. Membrane and raw
soma probabilities for a sliced SEG run are bit-identical to the same frames of
a whole-movie run because both models preprocess and infer per frame. The
historical soma mask is also preserved: only when the first selected probability
is empty, the worker searches the preceding membrane prefix backwards for the
nearest source-defined prior mask and seeds the public postprocessor with it.
AGE's `legacy_window_max` reduces over one 64-frame window, so its sliced output
is likewise bit-identical. A sliced BUD run agrees to 9.1e-13 rather than
bit-exactly: normalization is per pair, but tile batches are packed across
pairs, so a different pair count changes float32 accumulation order.

The readiness line sits **above** the Run button in every dock, since it
carries readiness, the reason Run is disabled, and the running progress message
— all things to read before pressing the button. Once the canonical model is
loaded it says only "Ready for inference." (the **Model** line already names the
model; owner request, 2026-10-30); an alternative model reads "Model loaded:
<source>. Ready for inference.". It says "inference", not "full-movie
inference", because a run may cover a selected range.

BUD threshold and minimum-area controls appear only after a successful run,
directly above **Recompute events**. SEG's **Recompute mask** appears after a
run and applies the **Mask threshold** from Advanced configuration; SEG also
shows its two stage lines and bars (SEG, then TRACK) from the first run on. SEG
draws the soma mask with label value 2, so napari colours it apart from the
membrane mask and the skeleton (value 1); the saved soma mask is unchanged.
AGE's post-run block holds display and export controls only. Hover over any
option or form label for a concise explanation.

## Things that will surprise you

**The third axis cannot be verified.** The packaged diagnostic clips report `QYX`
and the ten real acquisitions report `ZYX`; no code can distinguish `TYX` from
`ZYX` by shape. A selected grayscale stack is asserted to be time and that
assertion is recorded — marked unverifiable — in the run manifest. The
BUD CLI's `--axes` check is a bare string comparison, so `--axes TYX` on a colour
stack passes there; the widget inspects the array instead and rejects it.

**BUD output is offset by one frame.** Plane *i* is the transition whose onset is
frame *i+1*. Layers carry `translate` so the time slider lines up. Point
coordinates are **local** (`transition_index + 1`); the absolute `onset_frame`
and `onset_time_s` live in the point `features`. Supplying a first-frame index of
100 shifts `onset_frame`, never the display position.

**Canonical membrane SEG preprocessing is division by 255, never sample-maximum
normalization.** Its production mask uses `probability > 0.3`. Crop size 256,
margin 40, stitching coefficient 5, and batch size 5 are fixed for every movie.

**Canonical 2025 soma preprocessing is per-frame sample-maximum normalization.**
It then uses spatial rescale 0.33, crop size 256, margin 128, coefficient 5, and
batch size 5 before resizing raw probability to the original frame shape. The
historical postprocessed mask uses `probability >= 0.25` and the exact recovered
component rule. This does not alter the membrane profile. The v2 run manifest
records both artifact/release-record digests and both processing contracts.

Tensor conversion is exact and strict portable loading passes, but exact
historical float prediction parity does not: maximum absolute discrepancy is
`0.0017228126525878906` and mean absolute discrepancy is
`7.462984740413958e-06` at the unchanged locked tolerance. Promotion was approved
after the separate tolerance-aware functional gate passed all 34 frozen cases.
Nineteen historical references remain documented mixed/undocumented tiling
provenance outliers; no margin is selected case by case.

**`min_area_px` keeps `area >= min_area_px`.** The legacy evaluator keeps
`area > min_size`, so legacy `min_size=11` is `min_area_px=12`. The default of 1
is **not validation-selected** and the widget says so.

**Threshold and `min_area_px` never rerun the network.** They change event
extraction only. After inference exposes the controls, **Recompute events**
calls `branch.bud.extract_events` on the cached probability. Save stays disabled
while the controls differ from the displayed result, so a saved manifest always
matches what was on screen.

**Cancelling writes nothing.** It raises inside the tile loop and returns no
array, because a half-filled probability stack would pass every shape and dtype
check while being meaningless. Cancellation is observed between tile batches;
budget about 2 s at the default clip size.

**Successful runs save automatically.** In TOT the box sits in the default
view, directly under the Advanced configuration section (see
[BRANCH.TOT](#branchtot--overall-dynamics)); in the three single-module docks
it sits inside Advanced configuration. Each saved run is
staged and published to a new directory under
`data/outputs/napari/<seg|bud|age|tot>/<movie-layer-name>/<movie-layer-name>__<UTC-run>/`
(or the equivalent `VALIDATION_OUTPUT_ROOT`). A descriptive filename supplies the movie name; for
shared dataset names such as `movie.tif` or the AGE corpus's `movie_dt60s_ij_sift.tif`, the acquisition directory supplies it. SEG writes `probability.tif`,
`binary_mask.tif`, `soma_probability.tif`, `soma_mask.tif`, and
`run_manifest.json` plus `skeleton.tif`; BUD writes `probability.tif`,
`event_labels.tif`, `events.json`, and `run_manifest.json`; AGE writes
`age_frames.tif`, `validity_mask.tif`, `confidence_map.tif`, `capped_mask.tif`,
`birth_frame_map.tif`, `source_frame_indices.json`, and `run_manifest.json`;
TOT writes `overall_dynamics.tif`, `tip_trajectories.npz` and
`basis_trajectories.npz` (with TRACK), `events.json` (with BUD), and
`run_manifest.json`. Untick the box for display-only work; in the three
single-module docks the automatic output folder is shown beside it, in TOT under
Advanced configuration. In every dock a run's summary ("Done — …") has its own
line and, under it, the save line reads "Automatically saving to <folder>..."
and then "Analysis and image output automatically saved to <folder>" (owner
requests, 2026-10-30); the status line above Run returns to "Ready for
inference.". In SEG and BUD a recompute replaces the summary and clears the save
line, since the visible result is then no longer the saved one. **Save output copy...**
appears only after inference succeeds, always chooses a new child run
directory, and never overwrites an existing result.

**Layers are qualified by their input movie.** Raw inputs are named `<movie> —
membrane signal` and, only for metadata-identified acquired channels, `<movie> —
soma signal`. For a movie identity `<movie>`, BUD adds separate `<movie> — BUD
probability`, `<movie> — BUD event labels`, and
`<movie> — BUD event centroids` layers. SEG uses the corresponding
`<movie> — SEG ...` names. The downstream result adds `<movie> — TRACK semantic
skeleton`, `<movie> — TRACK tip trajectories`, and `<movie> — TRACK basis
trajectories`; AGE adds `<movie> — AGE age map`, plus hidden
`confidence`, `validity`, `capped`, and `birth frame` companions. TOT adds the
visible `<movie> — TOT overall dynamics` picture and, hidden under it,
`<movie> — TOT ...` layers for the components of the stages that ran. The
SEG's generated set includes a distinct hidden raw soma probability and visible
historical soma mask; neither exists at startup. The primary
mask/event-label/age-map layer is selected and visible; the probability layer is
retained but hidden by default. Rerunning replaces these owned layers instead of
creating suffixed duplicates.

## AGE specifics

**AGE cannot open the SEG/BUD demo clip.** That clip has 11 frames and AGE needs
64 for one temporal window. The widget instead opens the *same acquisition at
full length* — 360 frames — from `age_validation_real`, and offers all ten real
movies in a selector that shows each one's frame count.

**All ten offered movies are the real-movie evaluation set of record.** None is
model-selection data: the checkpoints were selected entirely on synthetic groups
from the artificial `age_training` corpus, and the widget verifies that
disjointness against the campaign's hash-checked split manifest. None is an
untouched holdout either. Every entry carries that note.

**AGE is shown on the membrane** (owner decisions D60-D67). After AGE, the same
run computes the promoted `seg-default` membrane mask of every AGE source frame
(probability above the release threshold 0.3, not skeletonized; on the AGE
model's device, with the `seg-default` weights loaded once and kept for later
runs) and adds the visible layer `<movie> — AGE on membrane`: the grey membrane
(contrast percentiles 1.0/99.8 over every frame of the loaded movie) with the AGE
colour in viridis at up to 32 % opacity, scaled by confidence, only on valid
membrane pixels — the picture of the supplementary movies S7, S8 and S10,
computed by the same function (`branch.age.visualization.compose_age_membrane_rgb`).
The numeric layer `<movie> — AGE age map` (viridis, 0–63) and the labels layer
`<movie> — AGE membrane mask` are added hidden. The mask step takes one
`seg-default` pass per AGE plane after AGE inference, and Run stays disabled
until it ends; Cancel during it discards the whole run. If `seg-default` is
missing from the cache or the mask step fails, the AGE result is kept and saved
as before, the error panel names the cause and the install route, no picture is
shown and the numeric layer is added hidden.

**Age is in frames, zero-based, and 0 is ambiguous.** The age map holds
`0.0`–`63.0`; class 63 means "63 frames or older" and is right-censored, so read
`capped` alongside it. Values are exactly `0` wherever validity is false, which
is why **Show numeric ages only on valid membrane pixels (NaN elsewhere)** is on
by default — it renders the numeric layer as NaN outside the valid membrane
pixels (outside validity when there is no mask) so background does not read as
newborn structure; unchecked shows the raw values everywhere. It never changes
the AGE on membrane picture. For the same reason a run's summary gives no share
of valid pixels (with `age-default`, which has no support head, nearly every
pixel of the frame is valid) but the mean age on the membrane, as in TOT: "Done
— 66 age planes (frames 63 to 128); mean age <x> frames along the membrane.",
over the valid pixels of the membrane mask, pooled over every plane; class 63
counts as 63, so it is a lower bound where ages are capped. Without a membrane
mask the summary names only the planes.

**Save and export.** A saved AGE run keeps its AGE files unchanged and adds
`membrane_display/` with `membrane_mask.tif` (0/1 per plane) and
`display_manifest.json` (`seg-default` identity, threshold, contrast, colour map
and hashes), from which the picture is recomputed exactly. **Export overlay for
the current plane** writes the AGE on membrane picture of the plane shown as an
RGB TIFF, `<movie>__age_on_membrane_frame_<source frame>.tif`; it is refused when
there is no membrane mask.

**Plane 0 is source frame 63.** The age stack is translated 63 frames later than
the movie and the viewer steps there after a run. Reverse survival does *not*
carry that offset: it starts at the first processed frame and measures survival
to the end of the processed range, not age. Over a frame range both gain the
range's start, so plane 0 of `10-100` is source frame 73.

## Relation to training data

SEG, BUD and AGE have one box under **Advanced configuration**, below the model
provenance rows (SEG and BUD) or directly below the model actions (AGE), and
one alert line in the default view directly under the **Model** line. The box
is captioned **Relation to training data** in SEG and BUD; AGE's has no caption
(owner request, 2026-10-30: in the napari theme it overlapped the verdict
line), only the tooltip. The alert appears only for a warning verdict (inside
the training data, inside the model-selection data, or unknown); an "Outside"
verdict is reported in the box alone, so the default view warns and otherwise
says nothing. **BUD is the exception for `Unknown`** (owner request,
2026-10-30): an unreadable splits record or an unmatched filename is stated in
the Advanced box only, and the default view alerts for the two inside verdicts
alone. BUD and AGE use their recorded split/corpus
evidence. SEG's requested UI is warning-only: the box and the alert appear only
when the selected path is inside the catalogued `membrane_training` root and
otherwise stay hidden. Hidden does not assert independence; the promoted
release has no complete historical training-membership manifest. TOT follows
the SEG pattern for the whole run: it alerts only when the movie is clearly in
a training set, which with the canonical models means the catalogued SEG
training dataset while SEG runs, and shows nothing otherwise, in the default
view or under Advanced configuration (see
[BRANCH.TOT](#branchtot--overall-dynamics)).

Four verdicts, deliberately distinct:

| verdict | meaning |
|---|---|
| Outside the training and selection data | records show this movie was not used |
| INSIDE the training data | metrics on this movie are not held out |
| INSIDE the model-selection data | this movie helped choose this model |
| Unknown | this cannot be verified from the selected model |

**`Unknown` is never folded into `Outside`.** "No record says this movie was used"
and "records show it was not" look the same in a summary and mean opposite things
when reading a metric off the screen.

The evidence line below the verdict is module-specific, because the three record
provenance differently. **SEG** warns `INSIDE the training data` only for a
positive catalog-root path match; it never labels another path `Outside` or
`Unknown` in the widget. **BUD** reads
`training_provenance.splits` and matches the movie's acquisition group, so it
genuinely distinguishes inside from outside. **AGE** is `Outside` by construction —
its checkpoints were selected on synthetic groups no real acquisition can match —
so restating that argument in the box added nothing, and the evidence line carries
the model's **measured performance** instead.

### Which AGE metric is shown

Three `age_category_mae` values exist in this repository and **they are not
interchangeable**:

| value | what it is |
|---:|---|
| **12.028** | this checkpoint on the campaign's **locked synthetic test**, evaluated once *after* selection |
| 10.252 | this checkpoint's **validation** score, which *selected* it, so it is optimistically biased |
| 8.206 | the **packaged legacy artifact's** score on the real ten-movie corpus — a *different model* |

The box shows **12.028**, the only held-out number for this checkpoint, read from
`<campaign>/selection/locked_synthetic_test.json` by the same layout rule the split
manifest uses. It falls back to the checkpoint's own validation metric, explicitly
labelled as such, when the campaign directory has been moved or pruned.

**8.206 must never be attached to this checkpoint.** It is the most flattering
number and it is measured on exactly the ten movies this widget offers, which is
what makes the misattribution easy; the campaign numbers are not comparable to
the 8.206.

**The age colormap is viridis**, dark purple at newborn and yellow at the
censored end (owner decisions D65 and D66: viridis only, no selector). The
numeric layers use napari's stock `viridis`; the AGE on membrane picture uses the
same table rounded to uint8 (nearest of 256 entries), so the two differ by at
most about 1.8/255 per channel. `branch.age.visualization.create_age_overlay`
keeps the former blue-green-red ramp and is no longer used by the dock.

**A checkpoint you pick yourself is provisional.** The canonical artifact is
promoted (above) and loads without a dialog; any `.pth` you pick requires
explicit provisional consent first. The AGE dock shows no provenance rows
(owner request, 2026-10-30): the one **Model** line is all it states about the
loaded model. `age_provenance_statements` in `_core.py` still describes a
checkpoint's status, metric, support rule and calibration from the checkpoint's
own fields (pure, tested in `tests/napari/test_core.py`); the AGE dock no
longer calls it.

**The demo model has no support head.** `confidence` degenerates to the validity
mask and `capped` becomes a threshold rather than an argmax. Its age conversion
also assumes one-based storage while the target base is unresolved, which is why
every result carries
`scalar_legacy_one_based_display_conversion_is_diagnostic`.

**There is no post-hoc recompute.** No logits are retained and the scalar head's
conversion is fixed, so a different prediction needs a new run. **Stability**
needs at least 127 frames and is disabled below that instead of silently
producing an empty field.

**BUD `sequence_id` is derived, not entered.** It is the same movie identity
used by the input layer and output folder. The pipeline still receives the
required value, but there is no redundant editable sequence control.

**Large movies are refused, not attempted.** Every pipeline materializes whole
arrays: about 22.4 MB per dual-model SEG frame and 28 MB per BUD transition at
1464×956. SEG conservatively accounts for the normalized input, membrane
probability, soma probability, and postprocessed soma mask. The
preflight proceeds below 25% of available RAM, warns to 60%, and refuses above
it, naming the frame limit. TOT sums the estimates of its ticked stages and
adds the picture. Bounded-memory streaming is not implemented.

## Provenance banner

SEG and BUD show the banner under **Advanced configuration**, directly below
the model actions; its warning rows (the canonical BUD artifact's accepted gate
exception, for one) are in orange there. The default view does not point at it:
the **Model** line names the model and nothing else (owner request,
2026-10-30). SEG's banner is built from the hash-pinned promotion record and
verified artifact metadata. It states canonical-with-outliers status, the 34/34 functional gate,
the accepted non-exact historical float limitation, `/255` normalization, and
the owner-blocked remote publication state. BUD's banner remains built from
checkpoint fields and verified sidecars. Missing fields never render as a
reassuring `false`.

**AGE shows no banner and no pointer** (owner request, 2026-10-30). Its dock
states the loaded model on the one **Model** line only. The pure
`age_provenance_statements` keeps describing an AGE checkpoint in five rows,
not nine: selection scope, target base and source independence are implied by
the status line, and the architecture is wiring rather than provenance. Those
fields remain in the checkpoint payload; no dock element renders them.

## Example data

SEG and BUD automatically open
`new_branch_validation / MAX_24-03-02…_158 / movie.tif`, resolved through the
catalog, and start compatible checkpoint loading in a background worker. The
underlying independence claim is deliberately narrow:

> No overlap detected by the available filename, array-shape, hash, and
> inferred-group identifiers. Biological and specimen independence is **not**
> established.

It is also the hardest clip in the diagnostic set (28 ground-truth events, the
most of any) and the exploratory BUD checkpoint misses many of them. Treat it as
a functional demo, never as an accuracy example. It is not under the catalogued
SEG training root, so SEG shows no training warning. BUD's split relation refreshes
when either the movie or model changes; seven of the 26 packaged clips belong to
groups that selected the BUD checkpoint and threshold. See
`docs/BRANCH_NAPARI_EXAMPLE_DATA.md`.

## SEG + TRACK limitation

TRACK exposes topology and trajectories in the viewer, and the dock saves
`tip_trajectories.npz` and `basis_trajectories.npz` in the subfolder `track` of
the run, in pixels and frames, with a manifest that says so. It does not
compute calibrated length/time series, because
`pixels_per_um`, `frame_interval_s`, and `min_time_points` have no safe defaults:
those come from the TRACK command line.
SEG automatic and manual saving remain unchanged.

## Inference device

Every dock has the same choice under **Advanced configuration**: Automatic
(the default), CPU, and GPU when PyTorch sees an NVIDIA card.
`torch.cuda.is_available()` only decides whether GPU is offered. The card is
checked with a real computation (a tensor operation and a convolution), once
per napari session and on its own thread; the models wait for it. Automatic
uses the card only when the check passes and the installed PyTorch build is in
the table of measured builds (`MEASURED_BUILDS` in `_device.py`); otherwise
the processor. The sentence under the choice says which device is used and
why; it comes up in the default view, in orange, only when it is a warning,
and in red when a forced GPU cannot compute, which blocks Run. BUD, AGE and
TOT reload their models when the device changes; the device is read once when
a run starts and the choice is locked during a run or a model load. After a
run that failed on the card, **Run again on the CPU** sets the device to CPU
and starts the same run again; it is not offered when the failure is in
TRACK. **Copy diagnostics** puts versions, card, driver, the result of the
check and the device used on the clipboard, with the home folder replaced by
`~`; nothing is sent. No precision setting is changed by the plugin.

One more case has its own sentence. The PyTorch that `pip` installs on Windows
without the address of PyTorch's own site computes on the processor only and
sees no card. The check then asks the NVIDIA driver (`nvidia-smi`) whether a
card is there; when one is, the dock says so in orange and gives the way to
use it, which depends on how BRANCH was installed: the line that installs the
build for the card (`CARD_REPAIR_LINE` in `_device.py`), the README's Install
section for a checkout, or the addition to the `conda create` line. The plugin
installs nothing itself.

## BRANCH.TOT — Overall dynamics

The fourth dock runs the pipeline on one movie and shows the result the way
supplementary **Movie S9** does (repository id `S10_ClassIV_overall_dynamics`;
owner request, 2026-10-30): the grey membrane; the local branch age in viridis
on the SEG membrane mask (opacity 0.32 × confidence, 0–63 frames); the tracked
branch bases as hollow orange diamonds; the tracked tips as their white numeric
track ids on a black halo, with no tip marker; and the BUD events as magenta
outlines held for five frames, three opaque and two fading. There is no time
stamp, scale bar or legend, as in the movie. The picture is drawn by
`branch.presentation.overall_dynamics`, the supplementary-movie compositor
itself, which moved there from `tools/supplementary_movies/render.py` (the tool
re-exports it, so S10 renders are unchanged).

**Stages.** Four tick boxes choose what runs: **SEG**, **TRACK**, **BUD**,
**AGE**. TRACK and AGE need SEG (TRACK tracks its skeleton; AGE is drawn on its
membrane mask), so ticking either ticks and locks SEG, and **SEG runs once** for
all of them. Every stage runs through the same worker generator as its own dock,
on the same frames, with the canonical models only: SEG at the release-record
threshold 0.3, BUD with its release configuration, AGE on its promoted runtime
(`historical_train_bn_b1_v1`, forward age only). A missing model blocks only the
stages that need it, and the **Model** line names the missing models and the
install route.

**Frames.** The default interval is **`0-96`** (97 frames: enough for AGE's
64-frame window, which yields 34 age planes), capped to the movie; **Entire
movie** is the other choice. The frame floor follows the stages: 64 with AGE, 2
with TRACK or BUD, 1 for SEG alone. One frame base, the range's first frame,
serves every stage and the manifest, so there is no "First frame index". With
AGE the picture starts at the 64th frame of the range (plane *j* is frame
`start + 63 + j`); without AGE every frame is a plane. The RAM estimate is the
sum of the ticked stages' estimates plus the picture (TRACK has no estimate of
its own): "TOT needs about 4.74 GiB of RAM; … GiB available." for CIV06 over
`0-96`. Like every dock's RAM line, it appears only above 20% of the available
RAM.

**Saving.** **Save the results automatically** sits directly under Advanced
configuration and is ticked by default (owner requests, 2026-10-30). A save
writes the picture, the tip and basis trajectories when TRACK ran, the
new-branch events when BUD ran, and the run manifest (see **Result** below).
After a run, the line under the box summarizes it: "Done — 34 planes (frames 63
to 96); TRACK <n> tip tracks; BUD <n> events; AGE mean <x> frames along the
membrane." for `0-96` (the TRACK, BUD and AGE parts only for the stages that
ran), and the status line returns to "Ready for inference.". The AGE part
is the mean age, in frames, over the valid pixels of SEG's membrane mask, the
pixels the picture colours, pooled over every AGE plane; class 63 counts as 63,
so it is a lower bound where ages are capped. When the save is done, "Analysis
and image output automatically saved to <folder>" is the last line of the
dock, and **Export the current plane…** and **Save output copy…** are not
offered: the saved picture holds every plane. They appear when the box was
unticked at the end of the run, or when the automatic save fails. The box's tooltip
names the output folder and states what a save would write, for CIV06 over
`0-96` with all four stages:

```text
Saving writes about 23–48 MiB to disk; the picture is a losslessly compressed TIFF (122 MiB uncompressed).
```

and about 203–393 MiB for the whole movie. A line under the box appears only
when a save becomes comparable to what is left on the output disk, that is when
the upper bound exceeds 20% of the free space there, and then in orange:
"Saving writes about 23–48 MiB to disk; only 150 MiB is free on the output
disk." (or "…, more than the … free on the output disk."). The picture is a TIFF: 34 planes
for `0-96` (AGE's planes start at the 64th frame of the range), 1456 × 863
pixels, three bytes per pixel, 122 MiB uncompressed. Inside the TIFF, lossless
deflate compression (the same as a ZIP file) keeps 19–35% of that, the range
measured on four overall-dynamics TIFFs on 2026-10-30, because most of the
picture is dark background and smooth grey; every pixel is kept exactly. The
upper bound also allows for up to 1,000 tracked points per frame at 32 bytes
each and 30 new branches per frame pair at about 800 bytes each; the lower
bound counts no table. The box's tooltip gives this breakdown. The estimate
follows the range and the ticked stages and disappears with a refused range.
The box stays live during a run,
and its state when the run ends decides: unticked, a successful run writes
nothing and offers **Export the current plane…** and **Save output copy…**;
ticked, the results are saved even if the box was ticked only during the run.

**Compared with S10.** The picture is the one the movie tool draws. Measured on
CIV06 over `0-96` on CUDA (2026-10-30), it equals the archived
`S10_ClassIV_overall_dynamics_v2.tif` frames 63–96 bit for bit, and **Entire
movie** with all four stages reproduces the archived movie plane for plane.
TRACK numbers the tips from the first frame of the range.

**Measured cost** (Quadro RTX 5000, CIV06, `0-96`, all four stages,
2026-10-30): models 20 s; SEG 89 s; TRACK 66 s; BUD 275 s; AGE 100 s; the
picture 148 s; about 11 minutes in all, with a CUDA peak of 2.6 GiB. The dock's
RAM estimate for this range is 4.7 GiB (21 GiB for the whole 360-frame movie),
and the saved picture took 24.2 MiB. A SEG + TRACK + BUD run over `0-10`
(74 s) saved 7.6 MiB in all: the 11-plane picture 7.4 MiB, 849 tip and 3,685
base points 0.14 MiB, 97 new-branch events 0.07 MiB; the dock had estimated
7.6–14 MiB.

**Advanced configuration** holds **Retry canonical models**, which loads the
four artifacts again from the verified cache on the selected device; the
relation box; the **Inference device** (BUD and AGE live on the device, so
changing it reloads their models); the **Frame interval (s)** and the two
**Pixel size** fields, which set the layers' scale and are recorded in the
manifest (the interval also as the saved TIFF's `finterval`); and the automatic
output folder. There is no alternative-model picker: TOT runs the canonical
models only.

**Defaults and relation.** The default movie is the CIV06 acquisition
(`class_IV/MAX_24-03-06--ppkIII_ddaC_e1_A4_1m_10h_t1.tif`), the source of S10 v2,
which the owner prefers; the picker lists the ten real acquisitions. The
relation to the training data is an alert only when the movie is clearly in a
training set, and nothing otherwise, in the default view or under Advanced
configuration (owner request, 2026-10-30). With the canonical models the one
clear record is SEG's: a movie inside the catalogued SEG training dataset, which
counts whenever SEG runs. The canonical BUD release records no training splits
and AGE was trained on synthetic data, so neither can place a real movie in its
training set, and no Unknown or per-stage statement is shown.

**Result.** One visible RGB layer, `<movie> — TOT overall dynamics`, and under
it, hidden, the components of the stages that ran: `membrane mask`, `skeleton`,
`soma mask` (label 2), `tip trajectories` and `basis trajectories` (absolute
frames), `bud event labels` and `age map` (viridis 0–63), each translated onto
the frames it describes. **Save the results automatically** (default view,
ticked by default) publishes `data/outputs/napari/tot/<movie>/<movie>__<UTC>/`
with:

| File | When | Contents |
|---|---|---|
| `overall_dynamics.tif` | always | the picture in the supplementary-movie format: uint8 RGB `TYXS`, lossless deflate, ImageJ, `finterval` when the frame interval is typed |
| `tip_trajectories.npz`, `basis_trajectories.npz` | TRACK ran | the tip and branch-base trajectories in TRACK's own table format: one `track` array, `(N, 4)` float64 `[track_id, frame, row, column]`, readable with `branch.track.read_track_table` or `numpy.load`; frames are absolute source frames, as in the napari tracks layers |
| `events.json` | BUD ran | the new branches in BUD's own `branch.bud.events/v1` format: onset frame (absolute), centroid, bounding box and area of each, readable with `branch.bud.io.load_events` |
| `run_manifest.json` | always | the stages, the input hash, the range, the four models' verified identities, TRACK's run record, BUD's and AGE's run manifests, the render settings, and each saved file with its SHA-256 and size |

The dense stage results (probabilities, masks, the age map) are not saved
here; their own docks save them. **Export the current plane…**, offered when
the run was not saved automatically, writes one picture plane as an RGB TIFF.

**Errors and cancellation.** A failed stage is reported as "Failed at
<stage> — nothing was written." with the cause in the error panel. Cancel stops
at the next safe point of the running stage and writes nothing; the stage line
under the progress bar shows which stage is running and which are done.

## Layout

| file | contents |
|---|---|
| `_core.py` | pure: input validation, memory envelope, coordinates, provenance records, trust, manifest payload. No Qt. |
| `_movie.py` | plugin-only semantic raw-channel discovery and input-layer specifications. Generated prediction companions are ignored. No Qt or core-module changes. |
| `_examples.py` | catalog example resolution (TOT's CIV06 default included), BUD/AGE split relation, and SEG training-root warning. No Qt. |
| `_worker.py` | shared-registry SEG loading, sequential SEG→TRACK execution, the AGE run with its seg-default membrane display step, the TOT run (`tot_inference_steps`, `save_tot_run`), cancellation token, staged publication. No Qt. |
| `_qt.py` | error panel, banner, relation box and alert, run controls, frame-range selector, movie picker row, collapsible Advanced section, pickers. |
| `_seg_widget.py`, `_bud_widget.py`, `_age_widget.py`, `_tot_widget.py` | UI state and layer mutation. |
| `napari.yaml` | npe2 manifest (four widgets). |
| `branch.presentation.overall_dynamics` | the S10 compositor, shared with `tools/supplementary_movies` (numpy/scipy only). |
| `branch.shared.tiff.write_tiff_stack` | the supplementary-movie TIFF writer, shared the same way. |

## Tests

```powershell
python -m unittest discover -s tests -v
BRANCH_NAPARI_REQUIRE_EXAMPLE_DATA=1 python -m unittest tests.napari.test_example_data
```

The scientific tests in `tests/napari/` run without napari or Qt, by design:
safe canonical loading, `/255` preprocessing, CPU inference, numerical
equivalence, cancellation, coordinates, and failure-safe saving must not depend
on a GUI stack. When Qt is available, headless widget tests also assert canonical
defaults, exact missing-model instructions, warning-only training behavior,
startup data, semantic membrane/soma discovery, unchanged inference inputs,
SEG→TRACK ordering, cache compatibility/invalidation, stage failures, absolute
frame alignment, output layers, SEG saving with the fixed profile, the compact
default view (its order, the memory estimate under the range, the alert-only
relation line, the 320 px minimum) and the Advanced placement of the model
actions, provenance rows (SEG and BUD; none in AGE), relation box and automatic
saving. For TOT, `tests/napari/test_tot_worker.py` (no Qt) pins the stage order,
SEG running once, one frame base, the picture's alignment, the error and
cancellation protocol and the saved format, and `tests/napari/test_tot_widget.py`
the dock (layout, stage locking, floors, gate, run arguments, layers, a real
worker run that fails and then succeeds and saves); `tests/presentation/` pins
the compositor, including its equality with `render_s10_frames`. The
example-data checks skip in a
source-only run and become a release gate under
`BRANCH_NAPARI_REQUIRE_EXAMPLE_DATA=1`.
