# BRANCH-SEG Implementation Handoff

Status date: 2026-07-20
Implemented stage: Stage 1 — BRANCH-SEG
Next architectural stage: BRANCH-TRACK, but only after the SEG changes are reviewed and committed and the approved TRACK readiness gates are checked.

> **Scope note added 2026-07-25.** This records SEG as it stood on 2026-07-20 and
> is still accurate for what it covers, but the CLI has grown since: `preflight`,
> `verify-inputs`, and `benchmark` arrived with historical-parity retraining
> (`1ddafdf`) and are not described below. For the current command surface read
> [`src/branch/seg/README.md`](../src/branch/seg/README.md), which is the
> maintained operator guide; for the parity run itself read
> [`BRANCH_SEG_RETRAINING_PLAN.md`](BRANCH_SEG_RETRAINING_PLAN.md). Note also
> that the resulting candidate **failed promotion** by 7 probes
> (`rejected_count` 72 against a ≤65 gate); the improvement program is
> [`NEWRETRAINOFSEG_PLAN.md`](NEWRETRAINOFSEG_PLAN.md).

## 1. Outcome and scope

The first approved BRANCH code stage is implemented as a new installable `branch` package under `src/`. The implementation covers paired TIFF discovery and validation, reference-style normalization and mask preparation, U-Net and ResNet-50/U-Net model creation, Dice training, deterministic checkpoint conventions, tiled probability inference, explicit binary-mask and skeleton post-processing, supplied-prediction evaluation, the existing segmentation metrics, and the manuscript topology metrics.

The stage is independently runnable through:

```powershell
python -m branch.seg train ...
python -m branch.seg infer ...
python -m branch.seg evaluate ...
```

No TRACK, BUD, GAN, AGE, or PRUNE implementation was started. `reference/`, `data/`, the manuscript, the approved plan, and the red-team reports were not edited. The non-module Stage 0 provenance gate remains relevant to later TRACK/PRUNE work but did not block SEG.

Important repository state: the SEG implementation, its tests, `pyproject.toml`, and `setup.py` are currently untracked and have not been committed. Pre-existing untracked manuscript files and Python caches are also present and must not be swept into a SEG commit accidentally.

## 2. Sources of truth and reference provenance

Read these in order before changing SEG:

1. `docs/session_archive/2026-07-19/BRANCH_IMPLEMENTATION_HANDOFF.md` — approved session starting point (archived 2026-07-25).
2. `docs/BRANCH_REFACTOR_PLAN.md` — authoritative architecture and acceptance criteria.
3. This file — implemented behavior, validation evidence, and remaining limitations.
4. `Development_Method_Revtex/main.tex`, especially the BRANCH.Seg dataset and metric definitions around lines 206–245.
5. `config/datasets.json`, `docs/TASK1A_PLAN.md`, and `AGENTS.md` for storage and output policy.

The implementation conservatively adapts these immutable reference sources:

| Implemented concern | Reference source | Reused behavior |
|---|---|---|
| Model factory/checkpoints | `reference/unet_segmentation/model_io/model_io.py` | `create_model`, `model.pth`/`states_dicts.pth`, state-dict fields, CPU loading |
| Plain U-Net | `reference/unet_segmentation/models/unet.py` | Four-level U-Net topology and list-wrapped output |
| ResNet U-Net | `reference/unet_segmentation/models/unet_resnet.py` | ResNet-50 encoder, bridge, skip connections, list-wrapped output |
| Paired data | `reference/unet_segmentation/generator/generator.py` | `image/` + `mask/` matching, channel-first conversion, intensity normalization, mask value selection, skeletonization, dilation, crop/pad behavior |
| Loss | `reference/unet_segmentation/loss/loss.py` | Squared-denominator Dice loss and smoothing constant |
| Inference | `reference/unet_segmentation/models/predict_functions.py` | Overlapping tiled inference and sigmoid edge weighting |
| Training | `reference/unet_segmentation/trainer/trainer.py` | AdamW, fixed-step training, separated/volumetric Dice, `states_dicts.pth`, loss history |
| Existing evaluation | `reference/unet_segmentation/tester/tester.py` | Soft Dice, threshold Dice, object TP/FP/FN, precision, recall, F1, and historical result names |
| Topology metrics | `Development_Method_Revtex/main.tex` plus packaged `skeleton_loop` artifacts | Euclidean rejection, nearest-pixel projection, connectivity testing, `p_r`, `prop_disconnected`, and `p_ad` |

No topology-metric implementation exists in `reference/`. The new implementation is therefore constrained by the manuscript definition and exact reproduction of the packaged fixed-probe artifact rather than by guessed scientific behavior.

## 3. Implemented file layout

```text
pyproject.toml
setup.py                         # compatibility shim for old editable-install tooling
src/
└── branch/
    ├── __init__.py
    ├── shared/
    │   ├── __init__.py
    │   ├── paths.py             # catalog, checkpoint, safe-child, and output resolution
    │   └── tiff.py              # minimal TIFF read/write boundary
    └── seg/
        ├── __init__.py          # public SEG API
        ├── __main__.py          # python -m branch.seg
        ├── cli.py               # train, infer, evaluate commands
        ├── checkpoints.py       # deterministic load/save conventions
        ├── data.py              # inventory, preprocessing, paired Dataset
        ├── evaluation.py        # supplied-prediction evaluation and JSON output
        ├── inference.py         # tiled inference and threshold/skeleton post-processing
        ├── losses.py            # reference Dice loss
        ├── metrics.py           # existing and topology-aware metrics
        ├── models.py            # U-Net and ResNet-50/U-Net
        └── training.py          # one-step and fixed-step training flows
tests/
├── seg/
│   ├── test_data.py
│   ├── test_metrics.py
│   └── test_neural_flow.py
└── shared/
    └── test_paths.py
```

`setup.py` exists only because the local pip version predates editable PEP 660 support. `pyproject.toml` remains the modern package declaration.

## 4. Runtime and data flow

```text
catalog or explicit path
        ↓
paired TIFF inventory → preprocessing → PairedSegmentationDataset
        ↓                                      ↓
 supplied predictions                     U-Net/ResNet
        ↓                                      ↓
    evaluation ← probability map ← tiled inference/training
        ↓                 ↓
    metrics JSON      explicit threshold
                          ↓
                  binary mask → skeleton
```

### Training flow

1. Resolve exactly one explicit dataset path or `--dataset` catalog key.
2. Resolve exactly one explicit model directory or `--model` catalog key.
3. Require `image/` and `mask/`, match by filename, and report unmatched or shape-incompatible files.
4. Reject inconsistent datasets in strict training mode rather than silently dropping defects.
5. Normalize images using the reference two-step division by 255 and then by the image maximum plus `1e-10`.
6. Convert masks to foreground or select explicit `--interest-value` labels; optionally skeletonize or dilate them.
7. Crop/pad samples, create the selected U-Net architecture, and run fixed-step AdamW training with separated or volumetric Dice.
8. Write only to the resolved model directory: `states_dicts.pth`, `loss.csv`, and `param.json`.

### Inference flow

1. Resolve exactly one explicit checkpoint/model directory or catalog `--model`.
2. Resolve an explicit input TIFF, or a safe relative TIFF beneath `--dataset`.
3. Normalize input frames and run overlapping tiled inference.
4. Always write `probability.tif` as `float32`.
5. Write `binary_mask.tif` only when `--threshold` is explicit.
6. Write `skeleton.tif` only when both `--threshold` and `--skeletonize` are present.
7. Default outputs go to `data/outputs/seg/<dataset-label>/inference/<input-stem>/`, or the configured `VALIDATION_OUTPUT_ROOT`/`--output-root`. An explicit `--output-dir` remains supported.

Inference requires exactly one checkpoint named `model.pth` or `states_dicts.pth`. Zero checkpoints and two checkpoints both fail with actionable messages.

### Evaluation flow

Evaluation intentionally does not load a neural checkpoint. It accepts either:

- explicit ground-truth and supplied-prediction directories; or
- `--dataset skeleton_loop`, which selects `mask/`, `unet_prediction/`, and `topology_metrics/probe_points.json`.

Topology evaluation requires an explicit threshold. The packaged characterization threshold is `0.3`, followed by skeletonization. Default results go to `data/outputs/seg/<dataset-label>/evaluation/metrics.json` or the configured output override.

## 5. Public Python API

The supported exports from `branch.seg` are:

| API | Purpose |
|---|---|
| `UNet`, `UNetWithResnet50Encoder`, `create_model` | Construct the two approved SEG architectures |
| `PairedSegmentationDataset`, `discover_pairs`, `inspect_paired_dataset`, `preprocess_pair` | Validate and load paired TIFF data |
| `dice_loss` | Reference training loss |
| `train_one_step`, `train` | Local CPU test step and fixed-step training |
| `save_checkpoint`, `load_checkpoint` | Reference-compatible checkpoint persistence |
| `predict_tiled`, `postprocess_probability` | Probability inference and explicit post-processing |
| `probability_dice`, `segmentation_metrics` | Existing reference evaluation behavior |
| `TopologyMetrics`, `topology_metrics` | Fixed-probe topology evaluation |
| `evaluate_supplied_predictions` | Checkpoint-free file-oriented evaluation |

Shared exports under `branch.shared` include catalog loading, repository-root discovery, dataset/model/output resolution, safe child paths, deterministic checkpoint selection, and TIFF read/write.

## 6. CLI contracts and examples

Always inspect the active interface before running a workflow:

```powershell
python -m branch.seg train --help
python -m branch.seg infer --help
python -m branch.seg evaluate --help
```

### Train with catalog keys

```powershell
python reference/data_preflight.py --dataset membrane_training
python -m branch.seg train `
  --dataset membrane_training `
  --model membrane_segmentation `
  --architecture resnet `
  --input-channels 1 `
  --output-channels 1 `
  --crop-size 256 `
  --batch-size 5 `
  --num-steps 10000
```

Because the model catalog entry is currently `null`, training resolves its writable destination to `data/models/membrane_segmentation/` or `VALIDATION_MODEL_ROOT`. Training never writes into the source dataset.

### Train with explicit legacy-style paths

The positional order in the new CLI is dataset first, model output second:

```powershell
python -m branch.seg train C:\path\to\paired_dataset C:\path\to\model_output --architecture unet
```

Catalog and explicit paths are mutually exclusive for each resource.

### Inference

```powershell
python -m branch.seg infer relative\movie.tif `
  --dataset membrane_training `
  --model membrane_segmentation `
  --threshold 0.3 `
  --skeletonize
```

Or with explicit resources:

```powershell
python -m branch.seg infer C:\path\movie.tif `
  --checkpoint C:\path\model_directory `
  --output-dir C:\path\seg_outputs `
  --threshold 0.3 `
  --skeletonize
```

No `.pth` files are currently provisioned, so real inference is expected to stop at checkpoint preflight until a model is supplied.

### Evaluate packaged supplied predictions

```powershell
python -m branch.seg evaluate --dataset skeleton_loop --threshold 0.3
```

To keep smoke-test output out of the repository and input tree:

```powershell
$segOutput = Join-Path ([System.IO.Path]::GetTempPath()) 'branch-seg-smoke'
python -m branch.seg evaluate --dataset skeleton_loop --threshold 0.3 --output-root $segOutput
```

## 7. Topology metric contract and characterization

For each packaged case, the implementation:

1. reads 1,000 fixed ground-truth probe points;
2. thresholds the probability image at `0.3` and skeletonizes it;
3. computes Euclidean distance to the nearest predicted skeleton pixel;
4. rejects points farther than 5 pixels;
5. projects accepted probes to their nearest predicted pixel;
6. uses eight-neighbour connected components for ground truth and prediction;
7. counts projected pairs that were connected in ground truth but disconnected in prediction.

The public metric names are:

- `prop_rejected`, alias `p_r`;
- `prop_disconnected`;
- `prop_disconnected_total`, alias `p_ad`.

The packaged artifact reveals a legacy compatibility detail not stated in the manuscript: `prop_disconnected` divides the accepted-pair disconnection count by all within-case pairs minus the number of rejected probes. This denominator is preserved because it exactly reproduces `topology_metrics/metrics.json`. `prop_disconnected_total` is the manuscript-facing `p_ad`; pairs involving rejected points count as disconnected.

Exact packaged BRANCH.Seg result:

| Quantity | Reproduced value |
|---|---:|
| Matched cases | 19 |
| Probes | 19,000 |
| Rejected probes | 65 |
| Disconnected accepted pairs | 694,551 |
| Total disconnected pairs | 752,852 |
| `p_r` | `0.0034210526315789475` |
| `prop_disconnected` | `0.07318431663037574` |
| `p_ad` | `0.07932690585322165` |

The stored `p_ad` differs from the manuscript’s displayed rounded value `0.078`. The packaged JSON is the regression oracle; do not tune projection, connectivity, or threshold rules to force the paper value.

## 8. Dataset characterization

The implementation confirms:

- `membrane_training`: 147 valid image/mask pairs and no detected name or shape inconsistency.
- `skeleton_loop`: 19 matched masks, predictions, and probe sets used for SEG evaluation.
- `skeletonization_training`: 131 image files and 130 mask files, yielding 105 valid pairs after identifying one image-only filename and 25 shape-mismatched pairs.

The skeletonization inconsistencies are reported and rejected in strict discovery. They are not resized, renamed, or silently normalized away.

## 9. Validation completed

The following approved checks passed:

```powershell
python reference/data_preflight.py --dataset membrane_training
python reference/data_preflight.py --dataset skeleton_loop
python -m compileall src/branch tests
python -m unittest discover -s tests -v
python -m unittest discover -s tests/seg -v
python -c "import branch; import branch.seg"
python -m branch.seg train --help
python -m branch.seg infer --help
python -m branch.seg evaluate --help
```

Final test count: 24 repository tests passed, including 13 SEG-specific tests. Coverage includes:

- hand-computed Dice and topology arithmetic;
- exact packaged topology reproduction;
- all 147 membrane pairs;
- explicit reporting of skeletonization defects;
- repository-root independence from the current working directory;
- safe output traversal rejection;
- one CPU optimizer step;
- plain U-Net construction and forward output shape;
- reference checkpoint filename and fields;
- mock tiled inference;
- threshold and skeleton post-processing;
- supplied-prediction evaluation without a checkpoint;
- actionable missing-checkpoint failure.

A real CLI evaluation of all 19 packaged cases also wrote metrics to a unique OS temporary directory and reproduced the counts above.

Input immutability was checked before and after all tests. File counts and aggregate path/size/mtime/content hashes were identical:

| Boundary | Files | Aggregate hash |
|---|---:|---|
| `membrane_training` | 588 | `7a320d76e17c61958478be03715439339728967f7ce20ae71ef2bda726285569` |
| `skeleton_loop` | 925 | `8716c981f491a16b32a30c4b952a0377300bd907c7df7d988e31f645b96a7fbd` |
| `reference/` | 808 | `e547a98d369ff97a286f8ae6372c438b848ba9b11001103202edc19b767d9c6f` |

Static scans found no imports from `reference/`, no developer-specific `C:\Users` or `Y:\` paths, and no later-module implementation references in `src/`.

## 10. Environment caveats

The local interpreter is Python 3.8.12 with pip 21.0.1 and setuptools 58.0.4. The exact modern install command:

```powershell
python -m pip install -e .
```

could not complete because this machine cannot validate the PyPI certificate, and its already-installed NumPy 1.24.3 conflicts with SciPy 1.7.1’s declared `numpy<1.23` requirement. The local editable install succeeded using the already-installed packages:

```powershell
python -m pip install -e . --no-build-isolation --no-deps
```

This workaround is environment-specific and should not replace a clean compatible environment.

`torchvision` is declared as a core dependency because the default and manuscript-relevant ResNet architecture requires it. It is absent in the current environment, so the ResNet constructor was not executed locally. It fails with an actionable compatibility message when `torchvision` cannot be imported. The plain U-Net, mock inference, and CPU optimizer step were exercised successfully.

The installed SciPy/NumPy mismatch emits a warning during imports. The old TIFF stack also prints `TiffPage ... read_bytes()` messages while inspecting some quarantined skeletonization files, although shape discovery and all assertions complete successfully. Resolve these environment versions before treating warnings as application regressions.

The Windows/Anaconda stack can load duplicate OpenMP runtimes if PyTorch is imported before scikit-image. `branch.seg.__init__` and `data.py` deliberately import image/array libraries before PyTorch. Preserve this ordering unless the environment is modernized and the issue is re-tested.

## 11. Known limitations and parity decisions

- No trained checkpoint exists, so real neural inference remains checkpoint-gated by design.
- ResNet execution is implemented but not locally exercised because `torchvision` is missing.
- The approved scope includes U-Net and ResNet only. Reference `segformer`, `mt-unet`, and `resnet100` alternatives were not ported.
- The current paired dataset implements the core SEG path: normalization, label selection, optional skeletonization/dilation, and crop/pad. Non-default legacy research augmentations such as elastic deformation, histogram deformation, synthetic noise, and tracking/temporal-specific preprocessing were not copied. Before production retraining, confirm which historical SEG training recipe was actually used and port only required SEG-specific options from the reference.
- The current training flow preserves AdamW, fixed-step Dice optimization, checkpoint fields, parameter JSON, and loss CSV, but does not yet reproduce optional OneCycle scheduling, periodic plotting, worker-prefetch behavior, or optimizer/scheduler resume. These are engineering parity items, not missing scientific algorithms; add them only if required by the selected historical training protocol.
- Evaluation preserves historical JSON names `dice_loss` and `area_IOU`, even though those stored values are Dice scores rather than a loss and IoU. Renaming them would break compatibility.
- Generic topology evaluation requires supplied fixed probes. Probe generation remains outside this stage; the packaged probes eliminate random-seed ambiguity for the approved characterization.
- Independent-neuron metadata remains unresolved; only the 19 matched evaluation cases are confirmed.

## 12. Module boundary for subsequent work

SEG owns:

- intensity images to neural probability maps;
- explicit thresholding to binary masks;
- skeletonization;
- paired segmentation training and checkpoint persistence;
- pixel/object segmentation evaluation;
- fixed-probe topology evaluation.

SEG does not own:

- semantic skeleton label encoding for graph construction;
- DendroTree graph creation;
- junction, tip, or branch tracking;
- new-bud detection from frame pairs;
- GAN simulation or image painting;
- AGE estimation or stability composition;
- cycle opening or PRUNE cut selection.

The next implementation agent must not move graph conversion into SEG. The approved `SemanticSkeleton → DendroTreeLabelArray` adapter and migration of the live legacy `to_graph()` call belong to TRACK.

## 13. Recommended next actions

1. Review the untracked SEG files and this handoff as one intentional change set.
2. Create a clean environment with mutually compatible NumPy, SciPy, PyTorch, torchvision, scikit-image, and tifffile versions.
3. Re-run the exact install command and instantiate the ResNet model on CPU.
4. Decide whether the historical production SEG recipe needs any of the listed non-default generator/scheduler options; port only verified requirements.
5. Re-run all validation, preserving the exact packaged topology result and input hashes.
6. Commit only `pyproject.toml`, `setup.py`, `src/branch/`, `tests/seg/`, `tests/shared/`, and this handoff. Exclude manuscript files, caches, datasets, outputs, and checkpoints.
7. Begin TRACK only after consulting `docs/BRANCH_REFACTOR_PLAN.md` and satisfying its DendroTree/provenance gate. Do not begin PRUNE early.
