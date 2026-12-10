# BRANCH-SEG

SEG is the image-segmentation stage of the BRANCH method. It turns intensity
TIFF images into neural probability maps and, when explicitly requested,
thresholded binary masks and skeletons. It also owns paired segmentation
training, checkpoint persistence, conventional segmentation metrics, and the
fixed-probe topology metrics used to assess whether a predicted skeleton
preserves connectivity.

Within the broader pipeline:
intensity TIFF -> SEG probability map -> binary mask -> skeleton

SEG stops at the skeleton boundary. Semantic skeleton labels, graph
construction, branch/junction/tip tracking, age estimation, and pruning are
outside this package.

## At a glance

SEG provides:

- strict discovery of filename-matched `image/` and `mask/` TIFF pairs;
- reference normalization, binary-label selection, aligned crop/pad handling,
  and two sampling modes;
- a four-level U-Net and a ResNet-50-encoder U-Net;
- fixed-step AdamW training with squared-denominator Dice loss;
- atomic `states_dicts.pth` checkpoints and resumable reference sampling;
- overlapping tiled inference with edge weighting;
- explicit probability, binary-mask, and skeleton outputs;
- fixed safetensors adapters for the promoted membrane/skeleton model and the
  separately promoted 2025 one-output soma model;
- checkpoint-free evaluation of supplied predictions;
- a specialized, guarded historical-parity preflight and 19-case topology
  benchmark.

The primary interface is:

```powershell
python -m branch.seg <command> [arguments]
```

No console command is declared in `pyproject.toml` or `setup.py`. In the
currently verified editable installation, the distribution has no
`console_scripts` entry points. Use `python -m branch.seg`.

## File map

| File | Responsibility |
|---|---|
| `__init__.py` | Defines the public Python API and deliberately imports image/array code before PyTorch to avoid a duplicate OpenMP runtime problem seen in the supported Windows environment. |
| `__main__.py` | Makes `python -m branch.seg` call `cli.main()`. |
| `checkpoints.py` | Saves atomic state-dict checkpoints, captures/restores Python, NumPy, PyTorch, and CUDA RNG states, reads resumable checkpoints, and loads legacy full-model or state-dict checkpoints. |
| `cli.py` | Defines and dispatches `train`, `infer`, `evaluate`, `preflight`, `verify-inputs`, and `benchmark`. It also performs path, device, and overwrite checks. |
| `data.py` | Discovers paired files, reports inconsistencies, converts arrays to channel-first form, normalizes images, prepares masks, crops/pads aligned pairs, and implements indexed and reference sampling. |
| `evaluation.py` | Matches supplied ground-truth/prediction TIFFs, computes segmentation and optional topology results, reads fixed probes, and writes JSON metrics. It does not load a model. |
| `inference.py` | Runs overlapping tiled inference, blends tile edges, restores the model's prior train/eval state, and thresholds or skeletonizes probabilities. |
| `losses.py` | Implements the squared-denominator Dice loss used by training. |
| `metrics.py` | Implements soft/threshold Dice, object TP/FP/FN and derived scores, plus fixed-probe topology metrics. |
| `models.py` | Implements the plain U-Net, the ResNet-50-encoder U-Net, and the `create_model` factory. |
| `retraining.py` | Implements the specialized historical-parity manifest, immutable-input hashes, exact 19-case benchmark, topology promotion gates, and atomic candidate promotion. |
| `training.py` | Implements one optimizer step and the seeded fixed-step training loop, rolling checkpoints, resume behavior, loss CSV, parameters, and runtime summaries. |
| `README.md` | This operator and developer guide. |

Generated `__pycache__/` files are Python runtime artifacts, not package
components.

## Installation and execution directory

All commands below assume PowerShell opened at the repository root, the
directory containing `pyproject.toml`, `config/`, `src/`, `tests/`, and
`reference/`.

Create or activate an environment with Python 3.8 or newer, then install the
checkout in editable mode:

```powershell
python -m pip install -e .
python -c "import branch, branch.seg; print(branch.__version__)"
```

Declared runtime dependencies are NumPy, SciPy, scikit-image, tifffile,
PyTorch, and torchvision. Versions are not pinned. The environment used to
verify this README had Python 3.10.20, NumPy 1.26.4, SciPy 1.11.4,
scikit-image 0.22.0, tifffile 2024.9.20, PyTorch 2.5.1+cu121, and torchvision
0.20.1+cu121. The ResNet model requires a torchvision build compatible with
PyTorch.

CPU operation is supported. `train` and `infer` default to CPU;
`benchmark` defaults to CUDA and must be given `--device cpu` on a machine
without CUDA. A requested CUDA device fails early when
`torch.cuda.is_available()` is false.

The catalog and default-output code derives the repository root from the
editable `src/branch` location rather than the current working directory.
Running from the repository root is still recommended and is required for the
`reference/data_preflight.py` examples. Catalog workflows have been verified
for an editable checkout; a standalone wheel does not package
`config/datasets.json` and is not a verified deployment layout.

On the supported Windows/Anaconda stack, preserve the import order in
`branch.seg.__init__` and `data.py`: loading image/array libraries before
PyTorch avoids a duplicate OpenMP runtime failure.

## Tutorials

Two notebooks stored without cell outputs exercise the production package
rather than a tutorial-only segmentation implementation:

1. [Minimal working workflows](../../../notebooks/01_segmentation_minimal_workflows.ipynb)
   is the beginner path for sample inspection, candidate-checkpoint inference,
   supplied-prediction evaluation, isolated smoke training, and exact resume.
2. [Code architecture and safe extension](../../../notebooks/02_segmentation_code_architecture.ipynb)
   explains module ownership, tensor contracts, checkpoints, metrics, and safe
   extension points.

Use the project-wide Conda environment from `environment.yml`. The detailed
first-time guide is `docs/BRANCH_ENVIRONMENT.md`:

```powershell
conda env create --file environment.yml
conda activate branch
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
python -m jupyter lab
```

If `branch` already exists, update it with
`conda env update --name branch --file environment.yml --prune`. Select the
`Python 3 (BRANCH)` kernel. After the editable install, the
Jupyter server and kernel may start from any directory: both notebooks derive
the repository root from `branch.shared.paths.repository_root`, and Notebook 1
runs repository-relative CLI subprocesses with that derived root as their
working directory. Both notebooks expect the ignored `membrane_training` and
`skeleton_loop` catalog datasets for their real-data cells. The minimal
workflow additionally expects the retained 1.77 GB candidate checkpoint and
writes only beneath `data/outputs/seg/tutorials/`. The candidate is not a
promoted production model. Cells tagged
`requires-local-data`, `requires-candidate-checkpoint`,
`writes-tutorial-output`, and `display-only` make those boundaries explicit.
The figure cells also fail actionably when a selected image is flat, a target
has no foreground, an inference panel contains non-finite values, or a binary
or skeleton result is visually degenerate.

## Verified quick start

This quick start exercises data resolution and the full supplied-prediction
evaluation path. It does **not** require or run a neural checkpoint.

```powershell
# Run from the repository root.
python reference/data_preflight.py --dataset skeleton_loop

$quickRoot = Join-Path ([System.IO.Path]::GetTempPath()) 'branch-seg-quickstart'
python -m branch.seg evaluate --dataset skeleton_loop --threshold 0.3 --output-root $quickRoot

Get-Content (Join-Path $quickRoot 'seg\skeleton_loop\evaluation\metrics.json')
```

Expected input:

- catalog dataset `skeleton_loop`;
- `mask/*.tif` ground truth;
- `unet_prediction/*.tif` supplied probabilities;
- `topology_metrics/probe_points.json` fixed probes.

Expected output:

```text
<quickRoot>/
└── seg/
    └── skeleton_loop/
        └── evaluation/
            └── metrics.json
```

This exact workflow was executed while preparing the README. It evaluated 19
images and reproduced the packaged topology counts of 65 rejected probes and
752,852 total disconnected pairs.

## Compact end-to-end workflow

For a new model, the normal flow is:

1. arrange matching TIFFs under `image/` and `mask/`;
2. preflight the catalog entry or inspect the explicit paths;
3. run `train` to create `states_dicts.pth` and training diagnostics;
4. run `infer` on an intensity TIFF to produce probabilities and, optionally,
   a binary mask and skeleton;
5. run `evaluate` when you already have flat, name-matched prediction and
   ground-truth directories;
6. use `benchmark` only for the specialized fixed 19-case checkpoint
   evaluation.

There is no generic batch-inference command that directly builds the flat
name-matched directory expected by `evaluate`. `infer` processes one TIFF and
writes generic filenames inside an input-specific directory. A caller that
evaluates a new collection must preserve each source case name while organizing
the prediction directory.

## Command overview

### Delivered skeleton compatibility artifact

`infer` accepts `--artifact` as a third, mutually exclusive source beside the
existing `--checkpoint` and `--model` paths:

```powershell
python -m branch.seg infer INPUT.tif --artifact mep_20260727_seg_skeleton_resnet50_v1 --output-dir OUTPUT
```

This path reads safetensors only, rechecks file and embedded-manifest digests,
accepts only the fixed one-input/one-output in-model-sigmoid profile, strict
loads all 414 state entries, and returns the verified artifact provenance. It
does not alter training or legacy checkpoint loading.

Promoted membrane artifact inference locks division by 255, crop 256, margin 40,
coefficient 5, batch size 5, and mask threshold `probability > 0.3`. Exact
historical float parity remains false at the locked tolerance, but the separate
34-case tolerance-aware functional gate passed. The canonical alias is
`seg-default`; see `docs/BRANCH_SEG_MODEL_PROMOTION.md`.

### Promoted 2025 soma artifact

The 2025 one-output soma artifact is a separate safe model with alias
`seg-soma-default`. It uses the same membrane-intensity movie as input, not an
acquired soma display channel. Its public API is:

```python
from branch.seg import (
    load_seg_artifact,
    postprocess_historical_soma_mask,
    predict_historical_soma_probabilities,
)

soma_predictor = load_seg_artifact("seg-soma-default", device="cpu")
raw_t1yx = predict_historical_soma_probabilities(movie_tyx, predictor=soma_predictor)
mask_tyx = postprocess_historical_soma_mask(raw_t1yx[:, 0])
```

The fixed movie contract is per-frame sample-maximum normalization, order-1
spatial rescale 0.33, crop 256, margin 128, coefficient 5, batch size 5, and an
order-1 resize back to the input spatial shape. Raw in-model-sigmoid probability
is retained separately. Historical postprocessing uses
`probability >= 0.25`, 8-connected components,
`remove_small_objects(min_size=largest_area-1, connectivity=2)`, and the prior
mask when a later frame is empty. An empty first frame is historically undefined
and raises rather than inventing a mask. For a true movie subrange whose first
selected frame is empty, pass the immediately preceding full-movie mask through
`previous_mask=`; the function reuses that exact boolean state. This parameter
does not alter raw probabilities or introduce a spatial heuristic.

The existing `branch.seg infer --artifact` command remains the membrane/skeleton
workflow and does not silently reinterpret a soma artifact. The SEG Napari
widget calls both explicit owner APIs and saves both artifact identities. See
`docs/BRANCH_SEG_SOMA_MODEL_PROMOTION.md` for exact provenance, the 98-case
self-reproduction audit, and the missing four-output frozen-producer risk.

Inspect the live interface before a run:

```powershell
python -m branch.seg --help
python -m branch.seg train --help
python -m branch.seg infer --help
python -m branch.seg evaluate --help
python -m branch.seg preflight --help
python -m branch.seg verify-inputs --help
python -m branch.seg benchmark --help
```

| Command | Required arguments | Main input | Main output |
|---|---|---|---|
| `train` | One dataset source and one model destination | Matched paired images/masks | Checkpoint, losses, parameters, runtime summary |
| `infer` | `input` and exactly one of `--checkpoint`/`--model`/`--artifact` | TIFF plus trained model or fixed portable artifact | Probability TIFF; optional binary and skeleton TIFFs |
| `evaluate` | Either two explicit directories or `--dataset` | Supplied predictions and ground truth | `metrics.json` |
| `preflight` | `--run-id`, `--candidate-dir`, `--artifact-dir` | Hard-coded membrane/topology fixtures and clean Git state | `run_manifest.json` |
| `verify-inputs` | `--manifest` | A preflight manifest and its recorded trees | Comparison printed as JSON; nonzero error on mismatch |
| `benchmark` | `--checkpoint`, `--output-dir` | Checkpoint and exact 19-case topology fixture | Named prediction artifacts and `metrics.json`; optional promotion |

The following sections describe the arguments, inputs, outputs, and a realistic
example for each command.

## Data locations and supported formats

Catalog keys live in `config/datasets.json`. Dataset lookup uses, in order,
`--data-root`, `VALIDATION_DATA_ROOT`, then the repository's `data/`
directory. Null catalog values mean “known but not provisioned.”

Model keys use `VALIDATION_MODEL_ROOT` when set; otherwise a null model entry
such as `membrane_segmentation` resolves to
`data/models/membrane_segmentation/`. Default generated outputs use
`--output-root`, `VALIDATION_OUTPUT_ROOT`, then `data/outputs/`.

### Paired training data

`train` requires:

```text
<dataset>/
├── image/
│   ├── case_001.tif
│   └── ...
└── mask/
    ├── case_001.tif
    └── ...
```

Names must match exactly. Strict training rejects image-only names, mask-only
names, shape mismatches, or an empty valid intersection. Discovery inspects
every file in `image/` and `mask/`, not only files ending in `.tif`, and passes
each file to tifffile. Keep these directories TIFF-only. Evaluation is
narrower: it discovers only top-level `*.tif` files; `.tiff` is not matched.

Accepted array layouts are:

| Context | Accepted layout | Interpretation |
|---|---|---|
| Training image/mask | `H,W` | One channel; converted to `1,H,W` |
| Training image/mask | `H,W,3` or `H,W,4` | Channel-last RGB/RGBA; moved to `C,H,W` |
| Training image/mask | Other 3-D shape | Assumed already `C,H,W` |
| Inference TIFF | `H,W` | One frame, one channel |
| Inference TIFF | `H,W,3` or `H,W,4` | One color frame with 3/4 channels |
| Inference TIFF | Other 3-D shape | Interpreted as `T,H,W`, with one channel per frame |

Training compares only the final spatial dimensions after channel conversion.
Set `--input-channels` and `--output-channels` to match the actual arrays; the
CLI does not infer them from the dataset.

Image preprocessing is always:

```text
float32(image) / 255
then
image / (image.max() + 1e-10)
```

This is applied regardless of the original integer or floating dtype. Masks
become `mask > 0` by default. Repeat `--interest-value` to select specific
values instead, for example `--interest-value 2 --interest-value 3`. Optional
`--skeletonize-masks` and `--dilation-radius N` operate channel by channel.

Image and mask channels are concatenated before crop/pad, so their random crop
stays aligned. Arrays smaller than the crop are zero-padded on the bottom and
right. Arrays larger than it receive a random crop.

### Evaluation data

Explicit evaluation needs two flat directories whose top-level `*.tif` names
match exactly:

```text
ground_truth/
└── case_001.tif
predictions/
└── case_001.tif
```

Optional topology evaluation additionally needs a JSON object mapping every
TIFF name to an `N x 2` list of integer `[row, column]` probe coordinates.
The key sets for ground truth, predictions, and probes must be identical.

## Models and tensor contract

`create_model` and `--architecture` support exactly:

| Choice | Architecture | Pretrained weights |
|---|---|---|
| `unet` | Four-level convolutional U-Net with bilinear upsampling | None |
| `resnet` | ResNet-50 encoder, convolutional bridge, transposed-convolution decoder, and skips | `weights=None` / `pretrained=False` |

The CLI always creates models with sigmoid output enabled. Both models accept
`N,C,H,W` float tensors and normally return a one-element list containing an
`N,C_out,H,W` probability tensor. The ResNet class can return an additional
feature map through its Python-only `with_output_feature_map=True` option, but
the CLI does not use that path.

Inference currently requires every selected model output to have the same
spatial dimensions as its input tile. The built-in models satisfy this for the
tested/default tile sizes. Choose spatial sizes compatible with the models'
down/up-sampling paths; the verified defaults use 256 x 256.

## Training: `train`

### Required arguments and inputs

Supply exactly one dataset source and exactly one model destination:

- catalog mode: `--dataset DATASET --model MODEL`;
- explicit mode: positional `dataset_path model_path`;
- an explicit dataset path may also be combined with `--model`.

The first positional argument is always `dataset_path`, so a catalog dataset
cannot be combined cleanly with only an explicit positional model path. Use
both explicit paths or both catalog options in that case.

The model destination must not already contain `model.pth` or
`states_dicts.pth` unless `--resume` is supplied. Other existing files are not
used as an overwrite guard.

Important defaults:

| Option | Default |
|---|---:|
| `--architecture` | `resnet` |
| `--input-channels` / `--output-channels` | `1` / `1` |
| `--crop-size` | `256` |
| `--batch-size` | `5` |
| `--num-steps` | `10000` |
| `--learning-rate` | `1e-4` |
| `--loss-mode` | `separated_dice` |
| `--device` | `cpu` |
| `--seed` | `20260721` |
| `--sampling` | `reference` |
| `--checkpoint-interval` | `1000` |

`reference` sampling draws indices uniformly with replacement for every batch
and takes a fresh aligned crop for every draw. `indexed` uses a shuffled
DataLoader, while each dataset index gets a deterministic crop based on
`seed + index`.

Training uses AdamW with the requested learning rate and otherwise PyTorch
defaults. cuDNN benchmarking is disabled and deterministic mode is enabled.
There is no scheduler, validation split, pretrained-weight option, automatic
mixed precision, early stopping, or augmentation beyond optional mask
skeletonization/dilation and crop/pad.

### Example

This catalog example trains the membrane model with the CLI defaults on CUDA:

```powershell
python reference/data_preflight.py --dataset membrane_training
python -m branch.seg train --dataset membrane_training --model membrane_segmentation --device cuda --run-id membrane_example
```

Expected input is the cataloged paired dataset. The model key currently has a
null catalog target, so it resolves to
`data/models/membrane_segmentation/` unless `VALIDATION_MODEL_ROOT` is set.
Choose a different explicit output directory when that production-style
location is not intended.

At successful completion the model directory contains:

```text
<model-directory>/
├── states_dicts.pth
├── loss.csv
├── param.json
└── training_summary.json
```

`states_dicts.pth` is atomically replaced at each checkpoint interval and at
the final step. `loss.csv`, `param.json`, and `training_summary.json` are
written only after the requested total step count completes. If
`--artifact-dir` is set, final `loss.csv` and `training_summary.json` are also
written there.

The loss loop rejects non-finite loss or values outside `[0, 1 + 1e-6]`.
`--num-steps` is a total target, including steps already present in a resume
checkpoint.

### Resume example

Use the same architecture, channel counts, sampling mode, output directory, and
total target:

```powershell
$modelDir = 'data/models/membrane_segmentation'
python -m branch.seg train --dataset membrane_training --model membrane_segmentation --architecture resnet --device cuda --sampling reference --num-steps 10000 --resume (Join-Path $modelDir 'states_dicts.pth')
```

Resume restores model, optimizer, completed step, stored loss history, elapsed
runtime, and available Python/NumPy/PyTorch/CUDA RNG states. The test suite
proves identical loss history and model parameters for uninterrupted versus
resumed tiny CPU training with `reference` sampling. Exact continuation of
`indexed` sampling is not established: its private DataLoader generator state
is not stored, so do not assume a resumed indexed run sees the same sample
sequence.

## Inference: `infer`

### Required arguments and inputs

Provide:

1. positional `input`: an explicit TIFF path, or a safe relative path beneath
   `--dataset`; and
2. exactly one of `--checkpoint` or `--model`.

`--checkpoint` may name a checkpoint file or a model directory.
`--model` resolves a catalog model directory. A directory must contain exactly
one of `model.pth` or `states_dicts.pth`.

Tiling defaults to patch 256, margin 40, batch 5, and sigmoid edge coefficient
5. Every margin must be at least 2 and smaller than the corresponding patch
dimension.

### Example

```powershell
$inputTiff = '<path-to-input.tif>'
$checkpoint = '<path-to-checkpoint-or-model-directory>'
$output = 'data/outputs/seg/manual/inference/example'
python -m branch.seg infer $inputTiff --checkpoint $checkpoint --output-dir $output --threshold 0.3 --skeletonize --device cuda
```

The expected input is one of the supported TIFF layouts plus a compatible
checkpoint. Replace the two angle-bracketed values before running. The command
writes:

- `probability.tif` always, as float32;
- `binary_mask.tif` only when `--threshold` is explicit;
- `skeleton.tif` only when `--skeletonize` and `--threshold` are both present.

`--skeletonize` without a threshold is an error. Thresholds must lie in
`[0,1]`. For a one-output model, the saved probability shape is `T,H,W`,
including a leading singleton frame for a single 2-D input. Multiple output
channels retain `T,C,H,W`.

Without `--output-dir`, results go to:

```text
data/outputs/seg/<dataset-label>/inference/<input-stem>/
```

The dataset label is the `--dataset` key when used, otherwise the explicit
input's parent-directory name. `--output-root` or
`VALIDATION_OUTPUT_ROOT` replaces `data/outputs`. Existing TIFFs at the
destination are overwritten without a prompt.

The inference form above was verified with a real ResNet candidate checkpoint:
all three expected TIFFs were produced. PyTorch emits a future/security warning
because checkpoint loading currently uses pickle-based `torch.load`. Load only
trusted checkpoints.

## Supplied-prediction evaluation: `evaluate`

Evaluation never loads a neural checkpoint. Supply either:

- positional `ground_truth predictions` directories; or
- `--dataset DATASET`.

Catalog mode is implemented around the packaged `skeleton_loop` layout and
always selects `mask/`, `unet_prediction/`, and
`topology_metrics/probe_points.json`. Other catalog keys are not a verified
evaluation layout.

### Example

```powershell
$outputRoot = 'data/outputs/readme-evaluation'
python -m branch.seg evaluate --dataset skeleton_loop --threshold 0.3 --output-root $outputRoot
```

This reads supplied probabilities, thresholds them at 0.3 for topology,
skeletonizes them, and writes:

```text
data/outputs/readme-evaluation/seg/skeleton_loop/evaluation/metrics.json
```

For explicit directories, add `--probe-points probes.json --threshold VALUE`
to request topology metrics. Fixed probes without an explicit topology
threshold are rejected. Without probes, `--threshold` does not change the
segmentation sweep: segmentation metrics still use the Python default
thresholds 0.1 through 0.9. Use the Python API to supply a different
segmentation threshold sequence.

## Historical-parity preflight: `preflight`

This is not a generic dataset checker. It is specialized for the documented
membrane retraining procedure. It hard-codes:

- catalog datasets `membrane_training` and `skeleton_loop`;
- exactly 147 consistent membrane pairs;
- exactly 19 mask/probe topology cases;
- a committed, unchanged SEG implementation/test/runbook set;
- no existing candidate or production `states_dicts.pth`;
- at least 10 GiB free by default.

The production directory is inferred from the expected candidate layout
`<production>/candidates/<run-id>`. Use that layout rather than an arbitrary
candidate path.

### Required arguments and example

`--run-id`, `--candidate-dir`, and `--artifact-dir` are required.

```powershell
$runId = 'resnet_parity_seed_20260721'
$candidate = "data/models/membrane_segmentation/candidates/$runId"
$artifacts = "data/outputs/seg/membrane_training/retraining/$runId"
python -m branch.seg preflight --run-id $runId --candidate-dir $candidate --artifact-dir $artifacts
```

Expected inputs are a clean committed checkout, both provisioned catalog
datasets, an empty candidate, an empty production checkpoint location, and
sufficient disk space. The command creates both requested directories and
writes:

```text
<artifact-dir>/run_manifest.json
```

The manifest records path/size/mtime/content hashes, dataset inventories, Git
revision, environment/package/CUDA details, free disk, candidate/production
locations, and the exact fixed training command. This preflight was exercised
for the repository's completed historical-parity run. It will intentionally
fail while tracked SEG files, including this README after it is added to Git,
have uncommitted changes.

For the generic “is this catalog item provisioned?” check, use
`reference/data_preflight.py` instead:

```powershell
python reference/data_preflight.py --dataset membrane_training
```

## Manifest verification: `verify-inputs`

`--manifest` is required.

```powershell
$manifest = 'data/outputs/seg/membrane_training/retraining/resnet_parity_seed_20260721/run_manifest.json'
python -m branch.seg verify-inputs --manifest $manifest
```

The command rereads every recorded dataset tree and compares file count, total
bytes, and the aggregate SHA-256. It prints per-dataset recorded/current JSON
on success and exits through an argparse error if any input changed.

## Fixed topology benchmark: `benchmark`

This command performs neural inference, unlike `evaluate`. It is specialized
for the exact 19-case `skeleton_loop` fixture and requires:

- `--checkpoint`: a compatible checkpoint file;
- `--output-dir`: the benchmark artifact directory.

`--dataset` defaults to `skeleton_loop`. The selected dataset must still have
exactly the expected 19 image/mask/probe names, so other datasets are not a
general benchmark substitute.

### Example

```powershell
$checkpoint = 'data/models/membrane_segmentation/candidates/resnet_parity_seed_20260721/states_dicts.pth'
$output = 'data/outputs/seg/membrane_training/retraining/resnet_parity_seed_20260721/benchmark'
$manifest = 'data/outputs/seg/membrane_training/retraining/resnet_parity_seed_20260721/run_manifest.json'
python -m branch.seg benchmark --checkpoint $checkpoint --output-dir $output --dataset skeleton_loop --device cuda --patch-size 256 --margin 40 --batch-size 5 --coefficient 5 --manifest $manifest
```

The topology threshold is fixed in code at 0.3 and is deliberately not a CLI
argument. Every probability is thresholded, skeletonized, and written under
its original case name:

```text
<output-dir>/
├── probability/
│   └── <case>.tif
├── binary_mask/
│   └── <case>.tif
├── skeleton/
│   └── <case>.tif
└── metrics.json
```

`metrics.json` includes case discovery and unmatched images, inference
configuration/runtime, one-threshold segmentation metrics, topology metrics,
checkpoint step/history counts, and promotion eligibility. `--manifest` adds
post-run input immutability results.

`--promote` is optional and changes model state. It atomically copies the
candidate to `states_dicts.pth` in `--production-model-dir`, or the catalog
`membrane_segmentation` directory, only when:

- rejected probes are at most 65; and
- total disconnected pairs are at most 752,852; and
- production contains neither supported checkpoint.

Without `--promote`, the command only evaluates and records “promotion not
requested.” Existing benchmark TIFF/JSON files may be overwritten. Review
`docs/BRANCH_SEG_RETRAINING_PLAN.md` before using promotion.

## Losses and metrics

### Training loss

`dice_loss` is:

```text
1 - 2 * (sum(prediction * target) + 1e-10)
        / (sum(prediction^2) + sum(target^2) + 2e-10)
```

`separated_dice` computes this independently for each target channel and
averages the channel losses. `volumetric_dice` computes one loss over the full
batch/channel tensor.

### Segmentation metrics

`segmentation_metrics` reports:

- mean soft Dice over images;
- thresholded binary Dice;
- object `TP`, `FP`, and `FN`;
- precision, recall, and F1 for every threshold.

Predicted objects are labeled and objects with area not strictly greater than
the default `min_size=8` are removed before object matching.

Two JSON field names are historical and misleading:

| JSON field | Actual value |
|---|---|
| `dice_loss` | Mean soft Dice score; higher is better |
| `area_IOU` | Mean thresholded Dice score, not IoU |

The file-oriented evaluator uses thresholds generated by
`np.arange(0.1, 1.0, 0.1)` unless called through the Python API with another
sequence.

### Topology metrics

For every fixed probe set, `topology_metrics`:

1. requires probes to lie on 2-D ground truth;
2. finds the nearest predicted skeleton pixel using Euclidean distance;
3. rejects probes farther than the default 5 pixels;
4. projects accepted probes to their nearest prediction;
5. labels ground truth and prediction with eight-neighbour connectivity;
6. counts ground-truth-connected probe pairs disconnected in prediction.

Reported fields include raw probe/pair/rejection/disconnection counts plus:

- `prop_rejected` / `p_r`;
- `prop_disconnected`, retaining the packaged artifact's legacy denominator;
- `prop_disconnected_total` / `p_ad`, where pairs containing rejected probes
  count as disconnected.

Probe generation is not implemented here. Generic topology evaluation requires
an externally supplied fixed-probe JSON.

## Checkpoints and resume compatibility

A model directory is valid for loading only when it contains exactly one of:

- `model.pth`: legacy pickle of the complete model object; or
- `states_dicts.pth`: dictionary checkpoint.

Zero supported files is “missing”; both files is “ambiguous.” Other filenames
are not accepted by `load_checkpoint`.

Current `states_dicts.pth` files include:

```text
model_choice
n_inputs
n_outputs
sigmoid
model_state_dict
optimizer_state_dict
scheduler_state_dict
train_loss_history
n_steps
checkpoint_version
completed_steps
run_id
sampling
rng_states
runtime_seconds
optional window_size
```

Saving normally writes `states_dicts.pth.tmp` and atomically replaces the
target with `os.replace`. The temporary file is cleaned after success or
failure.

Loading for inference is backward-compatible with older state-dict checkpoints
that contain the required architecture fields and model state but lack the
extended metadata. Legacy `model.pth` is also accepted for inference/loading.

Training resume is narrower:

- `--resume` must resolve to a file named `states_dicts.pth`;
- optimizer state must exist;
- loss history must be at least as long as the completed-step count;
- stored and requested sampling modes must agree when sampling metadata exists;
- older checkpoints without RNG state restart RNG streams from `--seed` rather
  than reproducing their unknown previous streams;
- `model.pth` cannot be resumed.

The training code never constructs or resumes a scheduler. Although the
checkpoint format keeps `scheduler_state_dict` for reference compatibility,
`load_checkpoint` returns no scheduler.

Because `torch.load` is pickle-based in the current implementation, treat all
checkpoint files as trusted executable inputs.

## Generated paths and files

| Workflow | Default/required destination | Files |
|---|---|---|
| Training | Model directory from positional path or `--model` | `states_dicts.pth`, `loss.csv`, `param.json`, `training_summary.json` |
| Extra training artifacts | Optional `--artifact-dir` | `loss.csv`, `training_summary.json` |
| Inference | `data/outputs/seg/<label>/inference/<stem>/` unless overridden | `probability.tif`; optional `binary_mask.tif` and `skeleton.tif` |
| Evaluation | `data/outputs/seg/<label>/evaluation/metrics.json` unless overridden | `metrics.json` |
| Historical preflight | Required `--artifact-dir` | `run_manifest.json` |
| Fixed benchmark | Required `--output-dir` | Three named TIFF directories and `metrics.json` |

Input datasets are read-only by design; normal commands do not write beside
inputs. Explicit output/model locations are caller-controlled.

## Public Python API

The intentionally exported API in `branch.seg` covers:

- data: `PairedSegmentationDataset`, `ReferenceBatchSampler`,
  `discover_pairs`, `inspect_paired_dataset`, `preprocess_pair`;
- models: `UNet`, `UNetWithResnet50Encoder`, `create_model`;
- training/checkpoints: `dice_loss`, `train_one_step`, `train`,
  `save_checkpoint`, `load_checkpoint`;
- inference: `predict_tiled`, `postprocess_probability`;
- evaluation: `probability_dice`, `segmentation_metrics`,
  `TopologyMetrics`, `topology_metrics`,
  `evaluate_supplied_predictions`.

Retraining helpers are importable from `branch.seg.retraining` but are not
re-exported by `branch.seg.__init__`; their supported operator surface is the
CLI.

## Tests and validation

From the repository root:

```powershell
python -m compileall src/branch src/branch_napari tests
python -m unittest discover -s tests -v
python -m unittest discover -s tests/seg -v
python reference/data_preflight.py --dataset membrane_training
python reference/data_preflight.py --dataset skeleton_loop
```

Relevant test files:

| Test file | Coverage |
|---|---|
| `tests/seg/test_data.py` | Normalization/label selection, strict inventory, replacement sampling, fresh aligned crops, padding, and packaged dataset inventories |
| `tests/seg/test_neural_flow.py` | U-Net/ResNet CPU forward, conditional CUDA backward, one optimizer step, tiled inference, post-processing, supplied-prediction evaluation, checkpoint errors/fields/legacy loading, and exact tiny resume |
| `tests/seg/test_metrics.py` | Hand-computed Dice/topology cases, exact packaged topology reproduction, and exact benchmark discovery/unmatched-image reporting |
| `tests/seg/test_tutorials.py` | Standard-library notebook structure, empty outputs, kernelspec, section, production-entry-point, display-only, and safe-output contracts |
| `tests/seg/test_cli_regression.py` | CLI output filenames, arrays, dtypes, and error text after the optional `should_cancel` hook was added to `predict_tiled` |
| `tests/shared/test_paths.py` | Repository-root independence, configured output paths, and traversal rejection |

The two notebooks under `notebooks/` are documented integration surfaces. The
only other production package that imports `branch.seg` is the optional
`src/branch_napari/` plugin described below, which calls the library functions
and adds no science of its own; the CLI, that plugin, and the tests are the
verified runtime integration surfaces. The older
`reference/unet_segmentation/` scripts are separate legacy workflows, not
recommended aliases for this package.

## Troubleshooting

| Symptom | Likely cause and action |
|---|---|
| `No module named branch` | Activate the intended environment and run `python -m pip install -e .` from the repository root. |
| Catalog not found or wrong data | Use the editable checkout; check `config/datasets.json` and run `reference/data_preflight.py`. `--data-root` overrides `VALIDATION_DATA_ROOT`. |
| Dataset “not provisioned” | The catalog value is null or its target is absent. Supply an explicit path or provision the catalog target. |
| Training reports image-only/mask-only/shape mismatches | Make `image/` and `mask/` names and spatial shapes identical. Strict training will not silently drop defects. |
| ResNet says torchvision is incompatible | Install matching PyTorch/torchvision builds. |
| CUDA requested but unavailable | Use `--device cpu` or install/activate a CUDA-capable PyTorch environment. Remember that `benchmark` defaults to CUDA. |
| Missing or ambiguous checkpoint | Put exactly one `model.pth` or `states_dicts.pth` in the selected directory, or pass the checkpoint file directly. |
| State-dict size mismatch | Match `--architecture`, input channels, and output channels to the checkpoint. |
| `--skeletonize requires --threshold` | Supply an explicit threshold between 0 and 1. |
| Margin error | Use margin at least 2 and strictly smaller than patch size. |
| Evaluation TIFF names do not match | Ensure both flat directories contain the same top-level `*.tif` names. |
| Topology key/bounds error | Make probe keys identical to TIFF names and ensure every `[row,column]` lies on in-bounds ground truth. |
| Preflight refuses a dirty checkout | Commit or intentionally revert changes in the required SEG/tests/runbook paths before the specialized production run. |
| Resume is not sample-identical | Use `reference` sampling and a version-2 checkpoint with RNG state. Exact indexed-resume sequencing is not implemented. |
| `torch.load` future/security warning | This is current checkpoint behavior. Load only trusted files; the warning is not an inference failure. |
| Existing outputs changed | Inference/evaluation/benchmark outputs are not generally protected from overwrite. Use a fresh output directory. |

## Developer guide

Keep changes within the owning module:

| Change | File(s) |
|---|---|
| Add or alter an architecture/factory choice | `models.py`, then CLI choices and checkpoint tests |
| Change pair discovery, array layouts, normalization, masks, crop/pad, or sampling | `data.py` |
| Change optimizer steps, sampling orchestration, stopping rules, resume, or training artifacts | `training.py` |
| Change checkpoint schema or compatibility | `checkpoints.py` |
| Change tile extraction/blending or threshold/skeleton behavior | `inference.py` |
| Change the training objective | `losses.py` and `training.py` |
| Change pixel/object/topology definitions | `metrics.py`; preserve characterization tests |
| Change file-oriented supplied-prediction evaluation | `evaluation.py` |
| Change commands, arguments, path wiring, or output selection | `cli.py` |
| Change the fixed retraining manifest, benchmark, gates, or promotion | `retraining.py` and `docs/BRANCH_SEG_RETRAINING_PLAN.md` |
| Change catalog/default roots or TIFF I/O | `src/branch/shared/paths.py` or `src/branch/shared/tiff.py` |

When changing scientific behavior, add a small hand-computed test and retain the
packaged 19-case characterization. Do not move graph conversion, tracking, age,
or pruning responsibilities into SEG.

## Known gaps and ambiguous behavior

- The package declares no console script; module execution is the only
  installed CLI.
- Tutorial dependencies are optional; use `python -m pip install -e
  ".[tutorials]"` and register the documented `branch` kernel.
- Catalog-based evaluation is verified only for `skeleton_loop`.
- Training discovery does not filter extensions, while evaluation matches only
  `*.tif`.
- A standalone wheel/catalog layout is not verified; use an editable checkout.
- `indexed` resume does not persist its DataLoader generator position.
- Legacy checkpoints without RNG metadata are load-compatible but cannot offer
  exact historical sampling continuation.
- Scheduler state is retained in the file format but not used or restored by
  current training.
- Probe generation is outside the implementation.
- There are no notebooks or downstream runtime callers demonstrating a larger
  assembled BRANCH pipeline yet.

## Further reading

- [Minimal workflow tutorial](../../../notebooks/01_segmentation_minimal_workflows.ipynb)
- [Architecture tutorial](../../../notebooks/02_segmentation_code_architecture.ipynb)
- [Historical-parity retraining runbook](../../../docs/BRANCH_SEG_RETRAINING_PLAN.md)
- [SEG implementation handoff](../../../docs/BRANCH_SEG_IMPLEMENTATION_HANDOFF.md)
- [Dataset and model catalog](../../../config/datasets.json)
- [Repository development guidelines](../../../AGENTS.md)

## Napari plugin

`src/branch_napari/` provides a dock widget that runs this module's inference over a movie with progress, cancellation, and provenance. Napari is an optional extra (`pip install -e ".[tutorials,napari]"`), **never a runtime dependency of this package** — an AST test enforces that. The plugin calls the library functions here and never reimplements them, and the CLI behaviour documented above is unchanged. See `src/branch_napari/README.md`.
