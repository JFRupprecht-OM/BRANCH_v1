# BRANCH model registry and release operations

The model registry provides strict, content-addressed resolution for portable
BRANCH inference artifacts. It is not a training-checkpoint catalog, and
inference never deserializes a legacy PyTorch pickle or downloads a model
implicitly.

## Current state

`config/model_registry.json` contains four scientifically promoted portable artifacts:
two SEG models, one BUD model, and one AGE model.
The canonical membrane/skeleton row is:

- artifact: `mep_20260727_seg_skeleton_resnet50_v1` version `1.0.0`;
- canonical alias: `seg-default`;
- format: `safetensors`;
- SHA-256:
  `2f8992ad245f9dbbc819e4ae7c45669b1e62d01ede4bcb09a901de608759b2a2`;
- embedded-manifest SHA-256:
  `a16d74ce58d844736afbe6991198472421415420aaf5ba01f7b2e6ab25bf6c43`;
- lifecycle: converted, conversion-validated, registered for local cache
  resolution, enabled, and scientifically promoted;
- publication: local-cache only. The registry URL is null because no hosting
  endpoint, credential policy, or upload authorization has been approved.

The canonical 2025 soma row is:

- artifact: `mep_20260727_seg_soma_2025_resnet50_v1` version `1.0.0`;
- canonical alias: `seg-soma-default`;
- format: `safetensors`;
- SHA-256:
  `06a3428557d8f472117f392e2e60bf8d01597b067e1ecd96785b5aa86cd76f40`;
- embedded-manifest SHA-256:
  `a0fe0c386984d080b70c26e8350abdeb83457a9f1047023688ec45b7557b092c`;
- lifecycle: converted, conversion-validated, registered for local cache
  resolution, enabled, and scientifically promoted by explicit owner decision;
- publication: local-cache only, with the same null-URL blocker.

The canonical AGE row is:

- artifact: `mep_20260727_age_weighted_resnet50_v1` version `1.0.0`;
- canonical alias: `age-default`;
- format: `safetensors`;
- SHA-256:
  `1e50ef8bc74a8acbb1029c9166ce09497c62b689c525f0a3bf7d0f85bc726e95`;
- embedded-manifest SHA-256:
  `4d02d71e9dbfe3dba2981b1a3dfc7b915a42b6124efb895e313e768987b980f7`;
- lifecycle: converted, conversion-validated, registered for local-cache
  resolution, enabled, and promoted by explicit owner decision; since release
  record V2 (2026-10-28) its default runtime is the historical runtime
  `historical_train_bn_b1_v1` (class R against the stored historical outputs,
  not bitwise; forward age only), and the July safe stabilized runtime
  `safe_eval_minimal_cover_v1` stays selectable explicitly;
- note of 2026-12-10 (owner decision): reverse survival (`--reverse`) and the
  raw scalar maps (`raw-maps`) are allowed with the historical runtime. "Forward
  age only" above states what release record V2 validated, and the record and
  its registry entry are unchanged. Reverse results carry the warning
  `historical_runtime_reverse_not_covered_by_validation`; one check against a
  2025 backward map gave a mean difference of 0.020 frame, as for forward. The
  stability field stays with the safe runtime;
- release record:
  `model_releases/mep_20260727_age_weighted_resnet50_v1_historical_runtime_20261028.json`
  (schema `branch.age-model-promotion/v2`, authorization
  `owner-age-historical-runtime-promotion-20261028-v1`, validation run
  `20261028t091339z_d34-age-rt_01`); the July record V1 stays as history;
- historical evidence: 31 valid current-epoch synthetic references out of 33,
  with no generated replacements;
- publication: local-cache only, with the same null-URL blocker.

The canonical BUD row is:

- artifact: `mep_20260727_bud_historical_resnet50_v1` version `1.0.0`;
- canonical alias: `bud-default`;
- format: `safetensors`;
- SHA-256:
  `e6cff3074fc6b27241e915a3e3927ba3ab2991824a4c4e362847363d4e0bbdd5`;
- embedded-manifest SHA-256:
  `06d3ba7493eafd5e4fdf5442edca272fc0821e8e6c628988a796df072c5472d6`;
- lifecycle: converted, conversion-validated, registered, enabled, and
  promoted by explicit owner decision as a safe eval-mode runtime despite its
  failed functional gate;
- scientific qualification: frozen biological F1 `0.8076923076923077`
  versus reference `0.8080133555926544`, with lower recall and changed event
  identities retained as accepted limitations;
- publication: local-cache only, with the same null-URL blocker.

The registry hash-pins separate membrane, soma, BUD, and AGE records under
`config/model_releases/`. They are authoritative for preprocessing, thresholds,
source provenance, conversion identity, validation evidence, accepted
limitations, and publication blockers.

## Lifecycle semantics

The lifecycle fields remain independent:

- `converted`: the quarantined one-time worker produced a portable artifact;
- `conversion_validated`: tensor readback and strict owner loading passed;
- `registered`: the exact digest may be resolved from the content-addressed
  cache; it does not imply that a remote object exists;
- `disabled`: resolution and fetching are revoked while evidence is retained;
- `scientifically_promoted`: an explicit owner decision approved canonical
  use; the hash-pinned release record states whether the scientific gate passed
  or the owner accepted a documented exception;
- `production_alias`: the stable canonical selector, present only for a
  scientifically promoted row.

A registered row may have `url: null`. Such a row supports verified local-cache
resolution but not remote fetching. A usable remote URL still requires HTTPS,
an exact redirect-host allowlist, and a separately approved publication policy.

## Cache and verification

The exact cache location is:

```text
MODEL_ROOT/registry/ARTIFACT_ID/ARTIFACT_SHA256/model.safetensors
```

`MODEL_ROOT` is selected in this order: explicit `--model-root`,
`VALIDATION_MODEL_ROOT`, `VALIDATION_DATA_ROOT/models`, then repository-local
`data/models`. Cache contents are Git-ignored.

Every resolution checks the registry lifecycle, exact byte size, artifact
SHA-256, embedded-manifest SHA-256, safetensors header bounds, manifest schema,
tensor layout, and clean-converter attestation. Owner-module loading then
checks the fixed architecture contract and strict-loads every tensor before
moving the model to CPU or CUDA. The registry alias and artifact ID resolve to
the same pinned bytes.

The cache must contain the exact promoted file. An owner with access to the
private conversion output may place it at the content-addressed path and then
run `verify`; no unverified path fallback is permitted. Never copy a legacy
`.pth` file into the cache.

## Operator CLI

Run from the repository root in the `branch` environment:

```powershell
python -m branch.models list
python -m branch.models verify seg-default
python -m branch.models verify seg-soma-default
python -m branch.models verify age-default
python -m branch.models verify bud-default
python -m branch.models where seg-default
python -m branch.models where seg-soma-default
python -m branch.models where age-default
python -m branch.models where bud-default
python -m branch.models inspect seg-default
python -m branch.models inspect seg-soma-default
python -m branch.models inspect age-default
python -m branch.models inspect bud-default
python -m branch.models fetch mep_20260727_seg_skeleton_resnet50_v1
python -m branch.models fetch mep_20260727_seg_soma_2025_resnet50_v1
python -m branch.models fetch mep_20260727_age_weighted_resnet50_v1
python -m branch.models fetch mep_20260727_bud_historical_resnet50_v1
```

`list` validates every row. `where`, `inspect`, and `verify` require an enabled,
conversion-validated registry row and the exact cached artifact. `inspect`
validates the bounded header and embedded manifest without materializing
tensors; `verify` also safely decodes all tensors.

The fetch command is stable and the release records cite it. At present it
intentionally fails before network access with an owner-blocked publication
message because the row has no approved URL; that message names the
`download-snapshot` and `import-snapshot` routes below, and so does the message
of a missing cache entry, which no longer names `fetch`. Since the
Zenodo record was published, the Napari widgets no longer show
the fetch command for a missing model: they show a **Get models...** button and
the `download-snapshot` command (`MODEL_INSTALL_INSTRUCTION` in
`src/branch_napari/_worker.py`). The one address these use is that of the
published models ZIP, pinned in the code with its size and checksums
(`MODEL_SNAPSHOT` in `src/branch/locations.py`); nothing is downloaded before
a person asks for it. Do not replace this with a fabricated URL or
silent download.

### Installing from a Zenodo model snapshot

```powershell
python -m branch.models download-snapshot
python -m branch.models import-snapshot C:\path\zenodo_branch_models_20261029_<sha8>.zip
python -m branch.models --model-root C:\path\empty-cache import-snapshot C:\path\snapshot.zip --alias age-default
```

`download-snapshot` downloads the published models ZIP (resuming an interrupted
download), checks its size, MD5 and SHA-256 against the pinned values, then
installs it as `import-snapshot` does; `--plan` only prints what it would do.

`import-snapshot` accepts the D46 snapshot built by `tools/zenodo_models` as a
ZIP or as an extracted `zenodo_branch_models_<YYYYMMDD>/` folder. It reads the
archive without extracting it, requires `SHA256SUMS.txt` to list exactly the
other files and to match them, requires each `models/<alias>/` folder to be
named by its production alias, and requires each `release_record.json` and
`model.safetensors` to match the registry-pinned SHA-256 and byte size. Every
model is then streamed through the same lock, staging, `inspect_artifact`,
clean-converter, and atomic-rename path as `fetch`; an already-installed exact
artifact is reported as `already_present`, and a conflicting cached file is
quarantined and stops the import. The runtime still comes from the
repository's release record, never from the snapshot. See
`tools/zenodo_models/README.md` for building the snapshot and moving it to and
from the private Zenodo draft.

## Canonical SEG loading

Production code loads only the portable artifact:

```python
from branch.seg import load_seg_artifact

predictor = load_seg_artifact("seg-default", device="cpu")
soma_predictor = load_seg_artifact("seg-soma-default", device="cpu")
```

The canonical contract is fixed:

- finite real grayscale `YX` or `TYX` input;
- divide input values by `255`, never by the sample maximum;
- crop size 256, margin 40, sigmoid stitching coefficient 5, batch size 5;
- float32 probability output;
- production mask threshold `probability > 0.3`;
- CPU support and CUDA when available.

The immutable artifact’s embedded manifest predates the `/255` correction and
contains the superseded preprocessing label. The owner loader accepts that
exact old label only as an identity-compatible artifact label and executes the
tracked corrected `/255` contract. The hash-pinned promotion record makes this
distinction explicit. Production code never calls `torch.load` for this model.

The canonical soma contract is independently fixed:

- use the same membrane-intensity `YX`/`TYX` movie as model input;
- normalize each frame by its positive sample maximum;
- rescale spatially by 0.33 with order-1 interpolation;
- crop size 256, margin 128, coefficient 5, batch size 5;
- resize raw sigmoid soma probability back to the original spatial shape;
- historical mask threshold `probability >= 0.25`;
- 8-connected component filtering with
  `min_size=largest_component_area-1` and previous-frame fallback;
- for a partial movie beginning on an empty selected frame, seed only that
  source-defined fallback with the nearest preceding full-movie mask; a genuine
  empty movie frame zero remains undefined and raises;
- retain raw probability separately from the postprocessed soma mask;
- CPU support and CUDA when available.

The soma artifact's immutable embedded manifest retains its conversion-era
provisional, conversion-parity-only state. The separately hash-pinned release
record records the later owner promotion without rewriting those bytes.
Production remains safetensors-only.

## Canonical BUD loading

Production code loads the portable artifact through the BUD owner adapter:

```python
from branch.bud import load_historical_bud_artifact

predictor = load_historical_bud_artifact("bud-default", device="cpu")
```

The canonical safe runtime uses eval mode, consecutive raw-frame pairs,
`legacy_pair_max_v1`, 256-pixel crops, margin 128, sigmoid stitching
coefficient 5, batch size 5, and one float32 probability plane per transition.
Normal event extraction uses probability `>= 0.5`, area `>= 12`, connectivity
2, no temporal deduplication, and no skeleton dependency.

The immutable embedded manifest retains `legacy_compatibility_only` and the
original unpromoted blockers. Those are conversion-era facts, not the current
lifecycle. The separately hash-pinned release record applies the explicit
owner-approved exception without rewriting the artifact. It also prevents the
near-equal aggregate F1 from being described as event identity or historical
numerical equivalence. Production never calls `torch.load` for this model.

The Napari BUD widget uses this same loader for its automatic default. It
passes the historical probability stack to public `branch.bud.extract_events`,
supports cancellation between frame pairs, records artifact and promotion
identity in the run manifest, and displays the failed-gate owner exception
before inference. A trusted legacy checkpoint remains a manual alternative.

## Canonical AGE loading

Production code loads the portable artifact through the AGE owner adapter:

```python
from branch.age import load_age_artifact

predictor = load_age_artifact("age-default", device="cpu")
```

With no runtime argument the predictor runs the runtime its release record
promotes. For `age-default` (release record V2, 2026-10-28) that is
`historical_train_bn_b1_v1`: per-forward BatchNorm statistics with eval flags,
64 membrane-signal input frames, the float64 `data_treatment` normalization,
legacy ceil tiling of 256-pixel tiles with margin 100, zero padding,
unnormalized sigmoid stitching with coefficient 5, batch size 1, and one float32
stored-scalar plane aligned to source frame `i+63`; forward age only; validated
bitwise on CUDA. The superseded safe stabilized contract (eval mode,
`legacy_window_max_v1`, `minimal_cover_v1`, reflect padding, overlap 100,
coefficient 5, batch size 1) stays selectable with
`runtime="safe_eval_minimal_cover_v1"`. CPU and CUDA are supported. Every
result manifest records `runtime_profile` and `runtime_promoted`. Production
never calls `torch.load` for this artifact.

The immutable embedded manifest retains the conversion-era provisional state.
The release record applies the later owner-approved canonical lifecycle overlay
without rewriting those bytes. The runtime remains explicitly qualified:
`target_base=unknown`, `support_rule=none`, source independence unverified,
31/33 retained historical synthetic reference cases, and reproduction of the
stored historical outputs at class R, not bitwise and not within the locked
tolerance.

## Scientific status

Tensor conversion is exact and strict safetensors loading passed. Exact
historical float prediction parity did not pass the unchanged tolerance
(`rtol=1e-5`, `atol=1e-6`): maximum absolute discrepancy was
`0.0017228126525878906` and mean absolute discrepancy was
`7.462984740413958e-06`. Do not claim exact historical numerical parity.

The separate tolerance-aware functional gate passed all 34 frozen cases at the
fixed threshold and fixed 10% per-case XOR/OR limit. Nineteen historical
reference cases are recorded as mixed or undocumented tiling-provenance
outliers. The canonical margin remains 40 for every case; the fixed-margin-128
diagnostic was not used for acceptance and no margin was selected case by case.

The 2025 soma self-reproduction audit covers 98 retained training-producer
outputs. At threshold 0.25, 94 postprocessed masks are exact, five pixels change
in total, aggregate Dice is `0.999965922644403`, and historical filtering
reduces off-truth components from 26 to 5. The producer and portable result each
retain class-3-overlapping soma in 80 of 82 truth-positive cases. These are not
independent validation data. The older frozen soma maps come from the absent
four-output `soma_axon_pb/1` lineage and are not reproduced by the 2025 model.

Since 2026-10-28 the AGE default runtime `historical_train_bn_b1_v1`
reproduces the stored historical outputs of the weighted model on the ten
cohort movies at class R (age_category_mae 7.254728 against 7.254410), bitwise
identical to the AGE-HR reconstruction but not bitwise equal to the stored
outputs and not within the locked tolerance; the truth is TRACK-derived, not
independent annotation. The superseded AGE safe eval/minimal-cover profile
differs materially from retained historical outputs (age_category_mae
18.676518 on the same movies). On the first valid artificial reference case,
the safe profile's maximum absolute discrepancy was `1.089104175567627` and
mean absolute discrepancy was `0.24209147691726685`; the reconstructed
historical tester mode also failed the unchanged tolerance. Two of the 33
frozen cases have no retained current-epoch reference, and no replacements
were generated. The owner explicitly accepted these limits. Do not describe
AGE as an exact historical reproduction.

## Remote publication blocker

Remote publication remains owner-blocked. The missing decisions and
infrastructure are:

1. an owner-approved HTTPS hosting endpoint and retention policy;
2. an owner-approved access and credential policy;
3. explicit authorization to upload this exact private artifact.

After those exist, update the existing row with the reviewed stable URL and
redirect hosts, upload only the exact registered bytes, fetch into an empty
cache, and verify all digests. Do not publish through Git, Git LFS, a public
model hub, or another destination without separate redistribution authority.

Private Zenodo draft (owner decision of 2026-10-29). The owner authorized the
agent to upload the D46 snapshot ZIP of the four promoted models into the
owner's private, never-published Zenodo draft, with a `deposit:write` token
the owner sets for one process, and never to publish. This is private storage,
not publication: the registry rows keep `url: null`, `fetch` stays
owner-blocked, and the snapshot is installed with `import-snapshot`. A later
publication would need per-file uploads of the four safetensors, so that a
stable unauthenticated URL serves the exact registered bytes, and a reviewed
registry change.

## Revocation and replacement

For suspected compromise or policy withdrawal, set `disabled=true` in a
reviewed change and retain the row and incident evidence. Never repoint this
artifact ID or alias to different bytes. A replacement requires a new version,
digest, conversion record, validation evidence, promotion decision, and
reviewed registry transaction.
