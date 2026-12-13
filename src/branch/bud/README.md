# Branch.Bud

`branch.bud` independently detects candidate nascent lateral branches from consecutive raw microscopy frames. It does not import or require Branch.Seg, Branch.Track, Branch.Age, Branch.Cut, Branch.Gan, skeletons, or flow artifacts.

## Tutorials

Read the local notebooks in this order:

1. `notebooks/01_bud_minimal_workflows.ipynb` — environment checks, one real
   temporal pair, inference with the promoted model `bud-default` beside the
   packaged 2025 probabilities of the same pair, actual evaluation metrics with
   both historical counts asserted, and an isolated one-epoch training smoke
   test.
2. `notebooks/02_bud_code_architecture.ipynb` — the implemented contracts,
   modules, tensors, model, losses, post-processing, metrics, training,
   checkpoints, inference, and safe extension boundaries.

Use the one project-wide Conda environment defined by `environment.yml`.
The complete beginner setup is in `docs/BRANCH_ENVIRONMENT.md`:

```powershell
conda env create --file environment.yml
conda activate branch
python -c "import sys; print(sys.executable)"
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
python -m jupyter lab
```

If `branch` already exists, update it with
`conda env update --name branch --file environment.yml --prune`. Python must
resolve inside `envs\branch`, not Anaconda base. BUD and SEG tutorials both use
`Python 3 (BRANCH)`.

The notebooks derive the repository root from `branch.shared.paths` and do not
require Jupyter to start in a particular directory. Full execution needs the
cataloged local Bud datasets. Notebook 1 runs the promoted model `bud-default`
from the local model cache; when it is not installed, the notebook reports the
blocker and uses the packaged supplied probabilities alone, as an explicit
historical fallback. Notebook 2 loads no model. A `branch.bud.checkpoint/v1`
checkpoint of your own is optional and none is distributed. Tutorial writes
are isolated beneath `data/outputs/bud/tutorials/`.

## Input and temporal alignment

The Python API accepts grayscale arrays shaped `[T,Y,X]`, with `T >= 2`. The model receives overlapping two-channel pairs:

```text
channel 0 = frame t
channel 1 = frame t+1
output    = new-branch logits aligned to frame t+1
```

A sequence of `T` frames produces `T-1` probability and event-label planes. TIFF input must be unambiguous `TYX`, or the user must explicitly provide `--axes TYX` after checking the file. Multichannel, RGB, and volumetric input are not silently reduced.

Coordinates are zero-based `(frame,row,column)`. Bounding-box maxima are exclusive. Physical coordinates are null unless `pixel_size_um` is supplied.

## Python API

```python
from branch.bud import BudConfig, SequenceMetadata, detect_buds, load_bud_checkpoint

frames = ...  # NumPy [T,Y,X]
metadata = SequenceMetadata(
    sequence_id="movie-01",
    frame_indices=list(range(frames.shape[0])),
    frame_interval_s=30.0,
    pixel_size_um=(0.063, 0.063),
)
predictor = load_bud_checkpoint("data/models/new_branch_detection/model.pth", device="cpu")
result = detect_buds(frames, predictor=predictor, metadata=metadata)
```

Model inference requires a `branch.bud.checkpoint/v1` dictionary. Raw serialized modules and SEG checkpoints are rejected.

The delivered ResNet-50 BUD weights remain separate from the trainable
`BudConfig` API. Their canonical safe eval-mode inference API is
`load_historical_bud_artifact` plus
`predict_historical_bud_probabilities`. It strict-loads one fixed
safetensors profile. Registry alias `bud-default` applies the promoted
`promoted_safe_eval_runtime` lifecycle overlay; direct conversion validation
retains the immutable `legacy_compatibility_only` status. The artifact is never
selectable by `BudConfig`, `build_model`, training, or `load_bud_checkpoint`.

The owner-authorized corrected eval-mode audit executed all 26 pinned movies
with zero skips. It failed all-transition event compatibility and the frozen
biological non-inferiority criteria. The owner subsequently promoted the safe
eval-mode artifact because its frozen biological F1 is extremely similar to
the reference, explicitly accepting the failed gate and changed event
identities. It is registered as `bud-default`; Napari loads that verified
portable artifact by default while retaining an explicit trusted-checkpoint
separate checkpoint workflow.

## CLI

Inspect commands:

```powershell
python -m branch.bud --help
python -m branch.bud infer --help
python -m branch.bud legacy-infer --help
python -m branch.bud evaluate --help
python -m branch.bud train --help
```

Inference from one stack:

```powershell
python -m branch.bud infer movie.tif `
  --axes TYX `
  --sequence-id movie-01 `
  --frame-interval-s 30 `
  --model new_branch_detection
```

Pair mode:

```powershell
python -m branch.bud infer `
  --previous frame_0005.tif `
  --current frame_0006.tif `
  --frame-indices 5,6 `
  --checkpoint path/to/model.pth
```

If the checkpoint does not contain an operating threshold, add `--probability-threshold`. Architecture and normalization settings remain checkpoint-locked.

Historical compatibility inference is explicit and additive:

```powershell
python -m branch.bud legacy-infer movie.tif --axes TYX --margin 128 --output-dir OUTPUT
```

It preserves consecutive-frame shared-maximum normalization, zero padding, the
legacy arange sigmoid stitcher, and the model's own sigmoid without a second
sigmoid. Margin 100 is retained for the historical GUI profile; margin 128 is
the 26-movie release profile. It defaults to the promoted `bud-default` alias
and writes probability maps; event extraction remains an explicit downstream
step. See `docs/BRANCH_MODEL_REGISTRY.md`.

Evaluate a supplied probability map without a model checkpoint:

```powershell
python -m branch.bud evaluate `
  --annotations path/to/annotations `
  --probability path/to/probability.tif `
  --axes TYX `
  --threshold 0.5 `
  --profile canonical_v1 `
  --output path/to/metrics.json
```

The historical evaluator is isolated:

```powershell
python -m branch.bud evaluate `
  --profile legacy_2025 `
  --legacy-dataset path/to/new_branches_v2 `
  --legacy-prediction-root path/to/external/predictions `
  --output path/to/legacy_metrics.json
```

With `--legacy-prediction-root`, each prediction is read from the matching movie directory under that external root. Predictions and reports are rejected if they would resolve inside the read-only validation dataset. The output is historical characterization only.

## Outputs

Default inference output:

```text
data/outputs/bud/<dataset>/inference/<sequence>/
    probability.tif    # float32 [T-1,Y,X]
    event_labels.tif   # uint32 [T-1,Y,X]
    events.json        # branch.bud.events/v1
    run_manifest.json  # effective config, hashes, transforms, warnings
```

Existing output files are not overwritten unless `--overwrite` is explicit. Input files are never changed.

## Canonical annotations and manifests

Each annotation directory contains:

```text
events.json
event_labels.tif
 ignore_mask.tif       # optional
 valid_region.tif      # optional
```

`events.json` uses `branch.bud.annotations/v1`. Status is `confirmed`, `uncertain`, `rejected`, or `ignore`. Unreviewed transitions are not treated as negatives.

A JSON Lines manifest uses one `branch.bud.manifest-record/v1` object per sequence. Required grouping fields are `specimen_id`, `acquisition_id`, and `split_group`. A `branch.bud.splits/v1` JSON file assigns split groups, not crops, to train/validation/test.

Create a provisional, non-destructive manifest for the packaged pairs:

```powershell
python -m branch.bud migrate-training `
  --dataset new_branch_training `
  --output data/outputs/bud/new_branch_training/migration/manifest.jsonl
```

This adapter quarantines `inverted_` time-reversed pairs. It infers an acquisition/split group by removing the `inverted_` prefix and final `_<frame-number>` suffix, so reversed and forward copies remain co-grouped. The result is still provisional: filename grouping does not resolve specimen independence, biology, provenance, timing, or calibration.

Train only after reviewing the manifest and splits:

```powershell
python -m branch.bud train `
  --manifest path/to/manifest.jsonl `
  --splits path/to/splits.json `
  --config config/bud/training_v1.json `
  --model new_branch_detection `
  --device cuda
```

Add `--max-training-hours <hours>` for a cumulative limit that survives resume. Training stops at epoch boundaries and atomically refreshes best/last checkpoints, JSONL metrics, the loss CSV, effective configuration, and the actual-epoch summary after every completed epoch. Validation tiles every full reviewed transition. Best-checkpoint selection uses event F1, recall, false positives, validation loss, then earlier epoch.

## Fixed seven-hour exploratory campaign

The reviewed provisional campaign is automated and writes only beneath `data/outputs/bud/exploratory/<timestamp>/`:

```powershell
python -m branch.bud campaign --device cuda --allow-provisional-data
```

It verifies all input hashes and the fixed 198/13-quarantined/185-usable inventory, constructs the 147/38 acquisition-group split, runs the three-rate sweep and three final seeds in six training invocations, and caps scheduled trainer time at 25,200 seconds. It then selects an internal-validation operating threshold and writes isolated predictions and two diagnostic reports for the 26 historical movies. No checkpoint is copied to `data/models/`; all reports are labeled provisional.

## Evaluation

Canonical matching uses deterministic Hungarian one-to-one assignment. The default candidate tolerance is one transition and five pixels. Reports include:

- pixel PR-AUC, precision, recall, Dice, IoU, and false-positive pixels per megapixel;
- event precision, recall, F1, average precision, localization, and count error;
- confidence calibration;
- strict/lenient uncertainty bounds;
- a temporal/spatial tolerance grid.

The `legacy_2025` profile preserves strict historical threshold/component
behavior and optional skeleton/soma filtering only to reproduce the prior
result. Ground connectivity is now explicit. The plan-mandated connectivity-1
re-audit is TP 242, FP 51, FN 64, F1 `0.8080133555926544`; the shipped
source's implicit scikit-image 0.22.0 default is retained separately as the
connectivity-2 diagnostic TP 242, FP 51, FN 62, F1
`0.8107202680067002`. Neither profile is imported by normal inference or
canonical evaluation.

## Optional masks

`AuxiliaryMasks` may supply a valid region, exclusion region, prior structure, or parent labels as already aligned arrays. These are producer-neutral artifacts. Omitting them is the normal supported path.

## Remaining scientific limitations

The owner-approved historical artifact is promoted with a documented gate
exception. A future independently trained replacement and unbiased final claim
still require:

- review of historical labels 2 and 3;
- annotation provenance and persistence adjudication;
- quarantine decisions for reversed pairs;
- reliable timing, calibration, specimen, and acquisition metadata;
- a leakage-free experimental test set;
- approved event tolerances and promotion thresholds.

The packaged 26-movie data reproduce historical results but overlap source acquisitions with packaged training data. They must not be presented as an unbiased final test.

The complete eval-mode audit found 2,451 matched, 487 missed and 230 additional
events across all 260 transitions (F1 0.8723972237052856). Against the frozen
middle-frame biological masks, the candidate changed TP/FP/FN from 242/51/64
to 231/35/75, lost 22 previously detected true components, introduced 17 new
false-positive components, and changed biological interpretation in 20 of 26
cases. The authoritative private report is hash-pinned in the model-conversion
handoff. The functional gate remains failed; promotion is an explicit owner
exception and must not be described as numerical or event-set equivalence.

## Napari plugin

`src/branch_napari/` provides a dock widget that loads canonical `bud-default`
through the verified registry/cache path and runs the historical portable
inference adapter over a movie with progress, cancellation, and explicit failed-
gate provenance. A trusted legacy checkpoint can still be selected manually.
Napari is an optional extra (`pip install -e ".[tutorials,napari]"`), **never a
runtime dependency of this package** — an AST test enforces that. The plugin
calls the public library functions here and never reimplements post-processing,
and the CLI behaviour documented above is unchanged. See
`src/branch_napari/README.md`.
