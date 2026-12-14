# BRANCH.AGE

`branch.age` independently estimates the local age of dendritic structure from a
64-frame grayscale movie window. It does not import SEG, TRACK, BUD, GAN, CUT,
or Napari.

## Scientific contract

Canonical age is zero-based in frames: newborn structure has age `0` with
validity true. Background, occlusion, uncertain overlap, and unknown annotation
have validity false. Ages `0..62` are exact and class `63` means “63 frames or
older.” Output plane `i` maps to input frame `i+63`.

## Models

The canonical portable inference model is the `HistoricalResNet50Scalar`
artifact under registry alias `age-default`. Since release record V2
(2026-10-28) it runs the promoted historical runtime `historical_train_bn_b1_v1`
by default: it reproduces the stored historical outputs of the weighted model
at class R (age_category_mae 7.254728 against 7.254410 on the ten cohort
movies), not bitwise. That validation covered forward age only. Since
2026-12-10 the runtime also computes reverse survival (`--reverse`), outside
that validation (see Limits). The superseded safe eval-mode, minimal-cover
runtime `safe_eval_minimal_cover_v1` of the July record stays selectable
explicitly to reproduce earlier outputs and for stability. The retained historical synthetic reference coverage is 31/33
cases, and the target base, newborn support, and source-independent validation
remain unresolved.

The default **training architecture** remains `legacy_scalar_unet` with the
`exact_legacy_scalar` profile. It replaced the two-head capped-class model on 2026-07-26 after
the six-run selection campaign: the scalar U-Net won on all three matched seeds
(best validation `age_category_mae` 10.252) and the paired source-group bootstrap
put `two_head - scalar` at 95% CI `[+1.290, +2.704]`, entirely above zero.

`age_two_head_unet` remains implemented, selectable, and tested; set
`model.architecture` together with the matching `training.profile`.

Two properties of the scalar default matter operationally. It has no support
head, so `confidence_map` degenerates to the validity mask and `capped_mask`
becomes a threshold rather than an argmax. And its age conversion
(`stored_index = scalar x 64`, `age = stored_index - 1`) assumes the one-based
storage hypothesis while `target_base` is still `unknown`, so every scalar result
carries the warning `scalar_legacy_one_based_display_conversion_is_diagnostic`.

The current artificial target raster has no independent newborn-support plane
and its zero point is unverified. Training on it is therefore restricted to the
`ambiguity_ring_r2_provisional` adapter. Every resulting checkpoint is
`provisional: true`, `promoted: false`, and
`selection_scope: internal_validation_only`; loading requires explicit consent.
The radius-2 exclusion reduces a specific false-negative risk but neither
recovers newborn positives nor makes the data canonical.

## Commands

```powershell
python -m branch.age --help
python -m branch.age preflight --dataset age_training --hash-files
python -m branch.age evaluate --dataset age_validation_real --packaged-legacy --axes TYX
python -m branch.age infer movie.tif --checkpoint path/to/model.pth --axes TYX --allow-provisional
python -m branch.age infer movie.tif --artifact age-default --axes TYX --device cuda --output data/outputs/age/portable-example
python -m branch.age infer movie.tif --artifact age-default --axes TYX --device cuda --reverse --output data/outputs/age/reverse-example
python -m branch.age raw-maps movie.tif --artifact age-default --axes TYX --device cuda --output data/outputs/age/raw-maps-example
python -m branch.age infer movie.tif --artifact age-default --runtime safe_eval_minimal_cover_v1 --axes TYX --reverse --stability --output data/outputs/age/safe-runtime-example
python -m branch.age train --dataset age_training --allow-provisional-data --device cuda
python -m branch.age campaign --dataset age_training --device cuda --yes-seven-hours
```

Bare TIFF plane order and sampling are recorded as asserted rather than
independently verified. TIFFs declaring `QYX` or `ZYX` require an explicit
`--axes TYX` assertion. AGE performs no registration.

Normal output is written below `data/outputs/age/`; inputs and packaged fixtures
are opened read-only. CLI inference assembles result arrays in disk-backed
buffers, stages a complete result, validates hashes and shapes, and publishes it
atomically. Cancellation returns no partial result.

The `--artifact` path is an inference-only adapter for the delivered weighted
historical ResNet scalar model. It reads safetensors only, re-verifies the exact
artifact, manifest, and release record, and strict-loads the direct AGE
keyspace. Registry alias `age-default` applies the promoted lifecycle overlay of
its release record and does not require `--allow-provisional`; with no
`--runtime` it runs the runtime that record promotes, `historical_train_bn_b1_v1`
(below). `--runtime safe_eval_minimal_cover_v1` selects the superseded safe
runtime explicitly: eval mode, a 64-frame window, legacy window-maximum
normalization, minimal-cover 256 tiles with overlap 100, reflect padding, batch
size 1, and raw stored-scalar output. Explicit path/expectation loading of the
immutable conversion artifact, `--model` and `--checkpoint` still require
provisional opt-in and run the safe runtime. None of these paths changes the
training architecture, checkpoint schema, model-selection decision, target-base
status, or diagnostic display conversion. The CLI runs on the CPU unless
`--device cuda` is given; the historical runtime was validated bitwise on CUDA
only (see Limits below). See `docs/BRANCH_MODEL_REGISTRY.md`.

Training samples deterministic stratified crops. Validation, calibration, and
locked synthetic-test scoring use non-overlapping full-raster tiles so every
source pixel is scored exactly once and padded pixels are excluded. Checkpoints
record an exact AGE source/config fingerprint; resume is refused after that
fingerprint changes.

## Historical runtime historical_train_bn_b1_v1 (promoted default of age-default since 2026-10-28)

**What it runs.** The documented 2025-01 movie command
(`segmentation_run_inference.py ... -t_t1 64 -cd -ma 100 -bs 1`) with the
`age-default` weights: every BatchNorm normalizes with the statistics of its own
forward (no running statistic is read or updated), one 256-pixel tile per
forward, legacy ceil tiling with margin 100, zero padding at the bottom and right,
the historical float64 normalization `x / 255.0` then `x / (max + 1e-10)`, and
unnormalized sigmoid stitching with coefficient 5. The window (64 frames, plane
`i` describes frame `i+63`) and the raw stored-scalar output are those of the
default runtime. The locked values are `HistoricalRuntimeConfig` in `config.py`.

**Why it exists.** The validation reconciliation (AGE-HR) reproduced the stored
historical outputs of the weighted model by running these weights this way; the
default runtime does not.

**Status.** Promoted by release record V2
(`config/model_releases/mep_20260727_age_weighted_resnet50_v1_historical_runtime_20261028.json`,
owner decision of 2026-10-28) as the default runtime of `age-default`, with the
same weights. The superseded safe runtime `safe_eval_minimal_cover_v1` stays
selectable explicitly to reproduce earlier outputs and for stability; the July
record V1 stays as history. AGE-RT validated this runtime on
CUDA at class R against the stored historical outputs, bitwise identical to the
AGE-HR reconstruction.

**How to call it.** No runtime argument is needed with `age-default`:

```python
from branch.age import estimate_age_movie, load_age_artifact, predict_historical_age_scalar

predictor = load_age_artifact("age-default", device="cuda")
scalar = predict_historical_age_scalar(window, predictor=predictor)
result = estimate_age_movie(frames, predictor=predictor, metadata=metadata)
# the superseded safe runtime, selected explicitly:
safe = estimate_age_movie(frames, predictor=predictor, metadata=metadata, runtime="safe_eval_minimal_cover_v1")
```

```powershell
python -m branch.age infer movie.tif --artifact age-default --axes TYX --device cuda --output <dir>
python -m branch.age infer movie.tif --artifact age-default --runtime safe_eval_minimal_cover_v1 --axes TYX --device cuda --output <dir>
```

Every result manifest and CLI summary records `runtime_profile` and
`runtime_promoted` for both runtimes, and `python -m branch.age evaluate`
reports them in `checkpoint_status` (a result written before 2026-10-28 records
no runtime and is reported as the safe runtime with `runtime_profile_recorded`
false). Historical-runtime results also carry `historical_runtime_sha256` and a
`historical_runtime` manifest block; their `config.tiling`,
`config.preprocessing` and `runtime.memory_estimate_bytes` describe the safe
contract and were not applied. A run with the explicitly selected safe runtime
records that runtime's own checkpoint labels (`selection_scope`
`superseded_stabilized_runtime_selected_explicitly`) and the warning
`safe_runtime_superseded_by_release_default`.

**Limits.**

- The real-movie truth it was validated against is TRACK-derived, not
  independent annotation, and the A3 style-dependence hypothesis applies.
- Outputs depend on batch composition and on the tile grid: each tile is
  normalized by its own statistics (a batch of 5 changed movie outputs by about
  10 frames on average in AGE-HR), so tile size, margin and batch size are locked,
  and cropping or padding a movie differently changes its predictions everywhere.
- Not bitwise equal to the historical outputs (their platform is unknown). The
  bitwise validation of the default path ran on CUDA (`--device cuda`); CPU runs
  of this runtime are not validated bitwise (CPU against CUDA reached 0.0929
  frames on sampled planes in AGE-RT), and the CLI and the supplementary-movie
  tool run on the CPU unless `--device cuda` is given.
- Validated for forward age only. `--reverse` runs with this runtime since
  2026-12-10: reverse survival is the same inference on the time-reversed
  movie, flipped back. It lies outside the class R validation, and every such
  result carries the warning
  `historical_runtime_reverse_not_covered_by_validation`. It was checked once,
  on CUDA, on a 300-frame movie whose forward and backward maps the
  collaborator computed in 2025: the raw scalar of this runtime differs from
  those maps by 0.020 frame on average in both directions (0.010 frame on the
  skeleton pixels; largest difference on the skeleton 0.56 frame). `--stability`
  (a mean of the two directions) is still refused with this runtime: select
  `--runtime safe_eval_minimal_cover_v1` for it. An explicit
  `--runtime historical_train_bn_b1_v1` also refuses `--model`, `--checkpoint`
  and `--config`.
- One loaded model must never run two inferences at once: the BatchNorm running
  statistics are swapped out during each historical forward, so an overlapping
  run returns wrong ages with no error and leaves the model without its running
  statistics. The napari AGE dock guards against it; other callers that share
  one predictor across threads are unguarded.
- Memory per window is about `64 x bigH x bigW x 4` bytes for the zero buffer plus
  the float64 window; `estimate_memory_bytes` does not cover this runtime.
- `target_base` stays unknown; the display conversion stays diagnostic.
- The opt-in oracle tests (`BRANCH_AGE_RUN_HISTORICAL_RUNTIME_ORACLE=1`) are
  pinned to the recorded platform and to sealed run folders under `data/outputs`.
- Known limits recorded in release record V2 (independent code review, findings
  1-3), verbatim:
  - tests/age/test_historical_runtime.py test 13 asserts only exit status 2 for the refused --model, --checkpoint, --reverse, --stability and --config invocations; each would also exit 2 for another reason, so the test cannot detect the loss of those refusals (independent code review, finding 1; left as a known limit by the owner on 2026-10-28).
  - torch.func.functional_call swaps every BatchNorm running_mean and running_var of the shared model to None on entry to each historical forward and restores the values it saw on exit (src/branch/age/inference.py:300-316). Two inferences on one loaded model must never overlap: if a second historical forward starts while the first is running, it saves None; when the first exits, the loaded statistics come back while the second is still running, so the second continues with running statistics and returns a wrong output with no error, and the model is left with its running statistics removed, so later safe-runtime forwards on that predictor are wrong too; a safe-runtime forward overlapping a historical one would silently use batch statistics. The napari AGE dock guards against overlapping runs (owner decision D58: Run stays disabled while a run or its inner inference thread is alive); callers outside napari that share one loaded model across threads remain unguarded, and a library-level guard would be a separate, later change (independent code review, finding 2; known limit).
  - HistoricalRuntimeConfig.normalization records legacy_data_treatment_float64, but legacy_data_treatment follows NumPy promotion, so float32 and float16 movies are normalized in float32 and float16; only uint8 movies and the float64 synthetic window were validated (finding 3; known limit).
- Since 2026-12-10 `--reverse` is no longer among the refused invocations that
  finding 1 lists, and test 13 no longer includes it; a separate test checks
  that both passes of a reverse run use this runtime.

## Raw scalar maps for Branch.Cut

`python -m branch.age raw-maps` (Python: `write_raw_scalar_maps`) writes
`age_64_forward.tif` and `age_64_backward.tif`, the two maps `branch.cut run`
reads, with a manifest `raw_scalar_maps.json`. They hold the raw scalar of the
model for every 64-frame window, in units of the window, neither clipped nor
masked:

- forward plane `i` belongs to frame `i + 63`;
- backward plane `i` is the same 64 frames in reverse time order and belongs
  to frame `i`. It equals the forward map of the time-reversed movie, flipped
  back.

They are not the result of `infer`. An age field is clipped at 0 and is invalid
wherever the raw scalar is not positive, which suits display and loses the
order of those pixels. Branch.Cut ranks pixels, and a negative raw value is its
lowest stability, so it needs these maps. On a 300-frame movie of 1006 by 427
pixels the two maps took about 8 minutes on one GPU; they differ from the maps
the original scripts wrote for that movie by 0.020 frame on average, and
Branch.Cut then makes 2341 of the same 2347 cuts.

## Public Python API

```python
from branch.age import (
    AgeConfig,
    AgeSequenceMetadata,
    estimate_age_movie,
    load_age_artifact,
    load_age_checkpoint,
    predict_historical_age_scalar,
    write_age_result,
)

# runtime=None (the default) runs the predictor's default runtime: the one its
# release record promotes (age-default: "historical_train_bn_b1_v1"), else
# "safe_eval_minimal_cover_v1"; runtime="safe_eval_minimal_cover_v1" selects the
# superseded safe runtime explicitly in predict_historical_age_scalar,
# estimate_age_movie and estimate_age_window.
```

Forward age is always present. Reverse survival and stability are optional and
carry their own source-frame indices. Stability is the aligned forward/reverse
mean over `T-126` frames when `T>=127`; this module does not decide which field a
future CUT implementation consumes.

### Display helpers

`branch.age.visualization` also draws AGE over the membrane, display only:
`compose_age_membrane_rgb` (one plane) and `compose_age_membrane_planes` blend
the AGE colour into the grey membrane at opacity `0.32 x confidence`, only where
AGE is valid and a supplied membrane mask is on; `viridis_age_rgb` is the colour
lookup (viridis, 256 entries rounded to uint8, nearest entry, table
`VIRIDIS_RGB_U8` with SHA-256 `VIRIDIS_RGB_U8_SHA256`); `membrane_contrast_limits`
and `membrane_grey_u8` are the grey contrast rule (percentiles 1.0/99.8 over the
whole movie). The napari AGE dock and the supplementary-movie tool (S7, S8 and
S10) use them, with the promoted `seg-default` membrane mask (owner decisions
D60-D67). The module imports no torch, no `branch.seg` and no napari; the mask
comes from the caller. `create_age_overlay` and `write_age_overlay` keep the
former blue-green-red ramp and are no longer used by the dock.

## Tutorials

Use the repository-wide environment and kernel:

```powershell
conda env create --file environment.yml
conda activate branch
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
```

- `notebooks/01_age_minimal_workflows.ipynb` covers safe preflight, loading the
  promoted model `age-default`, inference on a 73-frame excerpt of a packaged
  movie with its age map and its score against the sparse labels, packaged
  prediction evaluation, a propagation baseline, and display-only training
  commands. Its age map is drawn on a membrane mask obtained from the SEG
  command line with `seg-default`; without that model the masked panel is
  left out.
- `notebooks/02_age_code_architecture.ipynb` maps contracts, data adapters,
  models, the two runtimes of `age-default`, training, inference, the raw maps
  for Branch.Cut, evaluation, and extension boundaries.
## Validation

```powershell
python -m compileall src/branch/age
python -m unittest discover -s tests/age -v
python -m unittest discover -s tests -v
```

The executable metric of record is `age_category_mae`, the unweighted mean of
per-observed-age MAE. Manuscript formula/prose interpretations are emitted only
as separately named diagnostics.

The article prints 9.3 and 25.0 frames on synthetic data, and 7.3 and 18.0 frames
on experimental data, for BRANCH.Age and for naive propagation. The experimental
pair is the score of record on the ten movies of `age_validation_real`: 7.25 for
`age-default` with its default runtime, and 18.03 for the propagation baseline on
the same pixels. The synthetic pair dates from the historical evaluation: two of
its 33 cases have no retained reference, so it cannot be computed again.
