# BRANCH-SEG Historical-Parity Retraining Runbook

Status date: 2026-07-21

## Scope

Retrain one ResNet-50/U-Net membrane model. This is **best-effort historical
parity**, not exact manuscript reproduction: the original membrane command is
unavailable, so parity means the manuscript architecture and the legacy
trainer's documented defaults. The 19-case `skeleton_loop` topology benchmark
is untouched until one final evaluation.

## Immutable recipe

- all 147 valid `membrane_training` pairs and no validation split;
- one input channel and one sigmoid output channel;
- foreground `mask > 0`;
- divide images by 255, then by their maximum plus `1e-10`;
- sample five pairs uniformly with replacement per step;
- generate a fresh aligned random 256 x 256 crop per draw, retaining legacy
  bottom/right zero padding;
- exactly 10,000 steps with seed `20260721`;
- AdamW, learning rate `1e-4`, PyTorch defaults, and no scheduler;
- separated squared-denominator Dice loss with `1e-10` smoothing;
- float32 CUDA execution;
- no pretrained weights, rotation, elastic deformation, histogram deformation,
  noise, rescaling, mask skeletonization, or dilation.

There is no validation split, metric stopping, or threshold selection.
Training stops only for a non-finite/out-of-range loss or a runtime failure.
Atomic rolling checkpoints replace `states_dicts.pth` every 1,000 completed
steps. They contain model, optimizer, completed step, full loss history, run
metadata, and Python/NumPy/PyTorch CPU/CUDA RNG states.

## Fixed locations

For `resnet_parity_seed_20260721`:

- candidate: `data/models/membrane_segmentation/candidates/resnet_parity_seed_20260721/`
- artifacts: `data/outputs/seg/membrane_training/retraining/resnet_parity_seed_20260721/`
- production: `data/models/membrane_segmentation/states_dicts.pth`

Never overwrite an existing candidate or production checkpoint.

## Review and preflight gates

Review and commit the SEG implementation, tests, packaging, handoff, and this
runbook before preflight. Exclude data, checkpoints, generated outputs, caches,
and unrelated manuscript files. Preflight enforces that these paths are tracked
and unchanged from HEAD, both datasets have the expected inventories, the
candidate and production checkpoints are absent, and at least 10 GiB is free.

```powershell
conda activate branch
$python = (Get-Command python).Source
if ((Split-Path (Split-Path $python -Parent) -Leaf) -ne 'branch') {
    throw "Activate the common 'branch' environment before preflight."
}
$runId = 'resnet_parity_seed_20260721'
$candidate = "data/models/membrane_segmentation/candidates/$runId"
$artifacts = "data/outputs/seg/membrane_training/retraining/$runId"
& $python reference/data_preflight.py --dataset membrane_training
& $python reference/data_preflight.py --dataset skeleton_loop
& $python -m branch.seg preflight --run-id $runId --candidate-dir $candidate --artifact-dir $artifacts
```

`run_manifest.json` records aggregate path/size/mtime/content hashes, Git
revision, environment versions, GPU/CUDA, disk space, dataset inventories,
paths, and the exact training command.

## Training and recovery

Run the `training_command` recorded in the manifest and append
`--manifest <artifacts>/run_manifest.json`. Its fixed parameters are:

```text
python -m branch.seg train <membrane-path> <candidate-path> --architecture resnet --input-channels 1 --output-channels 1 --crop-size 256 --batch-size 5 --num-steps 10000 --learning-rate 0.0001 --loss-mode separated_dice --seed 20260721 --sampling reference --run-id resnet_parity_seed_20260721 --checkpoint-interval 1000 --artifact-dir <artifacts> --manifest <artifacts>/run_manifest.json --device cuda
```

After interruption, rerun the same command with
`--resume <candidate>/states_dicts.pth`. The 10,000 steps remain the total
target, not an additional count.

## Final evaluation and promotion

Only after step 10,000:

```text
python -m branch.seg benchmark --checkpoint <candidate>/states_dicts.pth --dataset skeleton_loop --output-dir <artifacts>/benchmark --device cuda --patch-size 256 --margin 40 --batch-size 5 --coefficient 5 --manifest <artifacts>/run_manifest.json --promote
```

The threshold is deliberately not configurable by this command. It is fixed at
`0.3`, followed by skeletonization. The command processes exactly the 19
mask/probe cases, reports the unmatched image separately, and writes named TIFFs
under `probability/`, `binary_mask/`, and `skeleton/` plus `metrics.json`.

Promotion requires both topology counts to be no worse than the packaged
prediction baseline:

- rejected probes <= 65 (`p_r <= 0.0034210526315789475`);
- total disconnected pairs <= 752,852
  (`p_ad <= 0.07932690585322165`).

Dice, threshold Dice, precision, recall, F1, loss history, throughput, and
runtime are diagnostic only. If both gates pass and production remains empty,
the candidate is atomically installed as the production `states_dicts.pth`.
Otherwise it remains a non-promoted experiment with the reason in
`metrics.json`. Both input hashes are recomputed after evaluation and must
exactly match the manifest.

## Required verification before the full job

```powershell
& $python -m compileall src/branch tests
& $python -m unittest discover -s tests -v
& $python -m branch.seg evaluate --dataset skeleton_loop --threshold 0.3 --output-root <temporary-output-root>
```

Also run a short real-data ResNet CUDA smoke job in temporary model/output
directories. Permanent tests cover seeded replacement sampling, duplicate
indices, fresh aligned crops, legacy padding/normalization, exact resume,
atomic replacement, old checkpoint loading, CPU ResNet forward, conditional
CUDA forward/backward, exact 19-case discovery, unmatched-image reporting, and
packaged topology-metric reproduction.
