# Legacy model conversion operator guide

This directory is the only authorized boundary for converting the four fixed
MEP delivery checkpoints into BRANCH inference artifacts. It is not a runtime
dependency of src/branch, and it is not a general checkpoint converter.

The host command verifies the exact authorization, image lock, and explicit
one-time load-consumption ledger, atomically claims that load opportunity, and
only then launches one new no-network container. The worker performs the
authorized legacy load on CPU, maps the state twice (by explicit names and by
position), strict-loads the owning model, requires exact same-process output
equality, writes safetensors, reads it back, and publishes `completed.json` only
after every assertion succeeds.

Do not invoke worker.py directly. Do not mount a delivery directory, user
profile, credential directory, Docker socket, or repository checkout into the
worker. The orchestrator deliberately mounts only one checkpoint, individually
hashed source/config files, the three worker control files, and one new writable
run directory. The private load ledger is host-side only and is linked through
the hashed orchestrator-started record.

## Fixed candidates

| Artifact ID | Owner adapter | Legacy load policy | Current decision |
|---|---|---|---|
| mep_20260727_seg_skeleton_resnet50_v1 | branch.seg.portable | trusted serialized module, one weights_only=False CPU load | converted and promoted as `seg-default` for verified local-cache use; URL null |
| mep_20260727_bud_historical_resnet50_v1 | branch.bud.historical | trusted serialized module, one weights_only=False CPU load | converted; locked float and complete eval-mode functional gates failed; owner-promoted as `bud-default` with the failed gate and changed event identities retained as accepted exceptions; URL null |
| mep_20260727_age_weighted_resnet50_v1 | branch.age.portable | weights-only state-dict bundle with narrow safe globals | converted; exact tensors/strict same-runtime loading; owner-promoted as a new safe eval/minimal-cover stabilized runtime despite material historical non-equivalence and 31/33 reference coverage; remote publication blocked |
| mep_20260727_seg_soma_2025_resnet50_v1 | branch.seg.portable | trusted serialized module, one weights_only=False CPU load | converted and promoted as `seg-soma-default` for verified local-cache use; URL null |

Recipes under recipes/ pin exact delivery-relative paths, byte sizes, SHA-256
digests, source snapshots, source signatures, target signatures, provenance,
and allowed use. Changing a recipe creates new converter content and requires a
new clean checkpoint and approval; it is never a way to repair a failed run.

## Mandatory approvals

No delivered checkpoint may be opened until all three versioned controls are
complete and explicitly supplied:

- config/model_conversion_authorization.json must approve immutable source
  retention, exact object IDs, access control and retention period; the
  disposable platform and operator; local derived artifacts; source execution;
  and the applicable validation-fixture rights.
- container/image.lock.json must name an owner-approved Linux/amd64 image by
  immutable digest and record who approved it and when.
- A private `branch.model-conversion-load-consumption-ledger/v1` record must bind
  the exact authorization ID and SHA-256, operator, artifact ID, and checkpoint
  SHA-256. It must mark earlier completed candidates consumed with hash-matching
  repository evidence and mark at most the newly authorized candidate available.

The owner later approved the disposable Docker boundary and operator
Jean-François Rupprecht for the completed runs. All four conversions are now
complete, and all corresponding load authorizations are consumed. The tracked
authorization and image-lock files are intentionally pending templates, not the
private controls used for those historical runs. The retained historical ledger
is evidence only and must not be treated as current authority even where an old
entry says `available`.

There is no current authorization or load ledger for another checkpoint load.
Preflight therefore fails closed with `load_consumption_ledger_missing` unless a
new owner-issued ledger is supplied. Do not edit or reuse a historical ledger,
receipt, authorization, failed run, or completed run.

## Build and approve the worker image

The validated historical image is pinned by digest in the implementation
handoff. No rebuild or new checkpoint load is currently authorized. The commands
below are an operator template for a future separately approved image build;
they are not permission to run one. `DOCKER_CONFIG` relocates client
configuration only and does not constrain Docker daemon infrastructure.

    $env:DOCKER_CONFIG = (Resolve-Path data/cache/docker).Path
    docker build --file tools/legacy_model_conversion/container/Containerfile --build-arg BASE_IMAGE='python:3.10.20-slim-bookworm@sha256:<approved-digest>' --tag branch-model-converter:20260729 .
    docker image inspect branch-model-converter:20260729 --format '{{index .RepoDigests 0}}'

Record the resulting immutable image reference and digest in
container/image.lock.json; record the same digest, the existing dependency
lock SHA-256, operator, and approval in the authorization. A mutable tag alone
is insufficient. Never use pull-always during a conversion run; the
orchestrator uses pull-never and verifies the approved local image.

## Preflight

Run from a clean committed converter tree in the supported branch environment.
A dirty tree may be inspected with --allow-dirty-debug, but it cannot produce a
registrable artifact. Omitting that flag is required for a real run.

    python -m tools.legacy_model_conversion preflight mep_20260727_seg_skeleton_resnet50_v1 --authorization <new-authorization.json> --image-lock <new-image-lock.json> --load-ledger <new-load-ledger.json>

`--authorization`, `--image-lock`, and `--load-ledger` must identify the new
owner-approved controls for any real run. There is deliberately no default load
ledger. Optional explicit data paths are available through `--delivery-root`
and `--output-root`. Preflight verifies all declared source files and hashes,
the Git commit and cleanliness, Docker client and daemon, the exact local image
digest, authorization, retention, consumed-entry evidence, and that every path
stays in the repository. It does not open a checkpoint. Exit code 2 means the
JSON blockers list is nonempty.

For an `available` entry, the receipt target is deterministic:

    data/outputs/model_conversion/load_consumption/<ledger-id>/<artifact-id>/<source-sha256>.json

Any existing file at that path blocks preflight. At run time the orchestrator
re-hashes the ledger, authorization, and prior-consumption evidence, writes the
orchestrator-started record, and creates the receipt with an exclusive
no-overwrite operation before Docker is invoked. A concurrent or later run ID
therefore loses the same claim and never starts a container.

Before the first real candidate, run the planned harmless-pickle rehearsal in
the same approved image and isolation platform. Retain its successful and
failed run records. This rehearsal cannot be claimed on a host with no working
Docker daemon.

## Run one conversion

Use a new lowercase run ID. Run candidates in the plan order and allow each
worker to be disposed before the next begins.

    python -m tools.legacy_model_conversion run mep_20260727_seg_skeleton_resnet50_v1 --run-id <new-run-id> --authorization <new-authorization.json> --image-lock <new-image-lock.json> --load-ledger <new-load-ledger.json>

The fixed resource boundary is: no network, read-only root, non-root UID, all
capabilities dropped, no-new-privileges, 64 PIDs, two CPUs, 12 GiB memory, 8
GiB file-size limit, and a one-hour default wall time. The output is a unique
directory under data/outputs/model_conversion/runs/; an existing run ID is
never resumed or overwritten.

Success contains:

    <run-id>/
      orchestrator_started.json
      stdout.log
      stderr.log
      worker/
        environment.json
        model.safetensors
        parity_report.json
        validation_attestation.json
        worker_events.jsonl
        worker_completed.json
      completed.json

completed.json is written last. Verify that it records
state=conversion_validated, converter_clean=true, registrable=true, and
skipped=0, then independently run safe inspection through
branch.models.release.load_conversion_run. Conversion success is not release
validation, registration, publication, or scientific promotion.

On failure, the unique run and `failed.json` are retained. Once the receipt has
been claimed, treat the load opportunity as consumed even if container launch or
conversion later fails: the checkpoint may already have been opened. Do not
edit or delete the run, reuse its ID, copy out a partial artifact, loosen a
recipe, or remove the receipt. Another attempt requires a new explicit owner
decision plus new versioned authorization and ledger records.

## Safety invariant

The literal weights_only=False exists only in the quarantined worker helper for
trusted serialized-module recipes. Production code, fetch, cache, inspection,
release validation, and module portable adapters read safetensors only. Tests
enforce this boundary.
