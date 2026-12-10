# Supplementary movie workflow

This repository-only tool audits and renders the proposed supplementary TIFF
movies S1-S10. It is a presentation/orchestration layer: learned inference and
tracking come from the public `branch.seg`, `branch.bud`, `branch.age`, and
`branch.track` APIs.

The tracked catalog is `config/supplementary_movies.json`. The scientific audit
and candidate rationale are in `docs/SUPPLEMENTARY_MOVIES_PLAN.md`.

> **Regenerating the movies?** Follow the project skill
> `.claude/skills/supplementary-movies/SKILL.md`. It holds the owner's current
> display decisions, the staging-then-replace procedure, the AVI deliverable
> and the pitfalls.

## Safety contract

- The biological background is always the cataloged membrane-fluorescence
  time lapse.
- Every source TIFF is checked against its recorded shape, dtype, and SHA-256.
- Every learned artifact must match its promoted registry identity.
- `verified_excluded` and `pass_by_construction` satisfy the training gate.
  `owner_assumed_excluded` passes only with its doubt preserved in provenance.
  `verified_included` rejects the candidate; `unresolved` prevents inference
  until the specifically recorded SEG/BUD membership fact is settled.
- Existing TIFFs, manifests, and partial files are never overwritten.
- Generated files are Git-ignored under `output/movie/`.

The current audit passes the execution gate for 30 of 30 candidates. S7 and S8
use the seg-default membrane mask, so the skeleton-SEG gate applies to them as
to S3, S9 and S10. Skeleton-SEG membership is not verified for CI24 or CI23:
`S3_v2`, `S7_v2` and `S9_v2` pass by the owner instruction of 2026-08-21 to
treat CI24 as excluded, and `S3_v3`, `S7_v3` and `S9_v3` by the owner
instruction of 2026-10-28 (D72) to treat CI23 likewise; both preserve the
unresolved doubt, and evidence of inclusion would invalidate those outputs.
AGE passes for every experimental source
by construction because the promoted AGE model was trained on synthetic stacks.
Independent runtime, scientific, S9 cohort, calibration, and QC gates still apply.

## Commands

Run from the repository root in the `branch` Conda environment:

```powershell
conda activate branch
python -m tools.supplementary_movies audit
python -m tools.supplementary_movies gate S5 v1
python -m tools.supplementary_movies prepare-provenance
python -m tools.supplementary_movies generate S1 v1
python -m tools.supplementary_movies generate-ready --movie S1 --movie S2
python -m tools.supplementary_movies.verify
```

`audit --no-hash` is a quick header/registry inspection only. Generation and
provenance preparation always perform the full source hash audit.

`generate-ready` is resumable: it skips an existing TIFF only after its
manifest SHA-256 is rechecked. Within one batch, identical SEG/TRACK, BUD,
AGE, and seg-default membrane-mask inference for a source is reused exactly,
including by the S10 composite.

S9 additionally requires a validated cohort record:

```powershell
python -m tools.supplementary_movies generate S9 v1 `
  --s9-cohort data/outputs/supplementary_movies/validated_s9_cohort.json
```

Its exact schema is `branch.supplementary-movies.s9-cohort/v1`, with
`age_bin_edges`, `class_i_rate`, `class_iv_rate`, and `provenance` fields.
Supplying this record does not bypass model-training or calibration gates.

## AGE rendering

S7, S8 and S10 draw the AGE map with
`branch.age.visualization.compose_age_membrane_rgb`, the function the napari
AGE dock uses: viridis, at opacity 0.32 x confidence, only on the AGE-valid
pixels of the seg-default membrane mask (probability > 0.3, not skeletonized),
over the grey membrane (owner decisions D63 and D67). S7 and S8 compute that
mask for their AGE source frames (`run_membrane_mask`); S10 uses the membrane
mask of its SEG/TRACK pass. S9 keeps the former colour ramp without a mask
until its own analysis specification. Render on CUDA (`--device cuda`) when the
movies must match the dock's default device.

Since 2026-10-30 the S10 drawing (`render_s10_frames` and its building blocks:
contrast transform, base diamonds, tip-id glyphs, BUD rings) lives in
`src/branch/presentation/overall_dynamics.py`, and `write_tiff_stack` in
`src/branch/shared/tiff.py`, so the napari **BRANCH.TOT** dock draws and writes
the same pixels. `render.py` and `io.py` re-export the very same objects (tests
pin the identity), S10 renders are unchanged, and the generator-source
inventory hashes the two new modules as well.

## Optional display keys (2026-10-31)

Two optional `display` keys of the catalog change the overlay movies; absent,
every movie renders as before.

- `membrane_opacity`, in (0, 1]: the grey membrane is drawn as
  `round(grey x membrane_opacity)` before any overlay, so the AGE and branch
  colours stand out. It applies to S7, S8, S10 and to the branch-coloured S3
  and S4. The napari docks keep the full membrane.
- `track_style`, `"trails"` (the default) or `"branch_colors"`, for S3 and S4.
  With `"branch_colors"`, each tracked branch path (the TRACK `draw_tracks`
  labels, dilated by one pixel) is drawn in napari's default tracks colormap,
  `turbo`, at `frac(tip_track_id x 0.618...)`. Each id keeps one colour for the
  whole movie, and neighbouring ids get distant colours. Napari's own position
  `(id - min) / (max - min)` paints the branches alive at one time almost alike,
  so the owner chose this spread on 2026-11-01. The S10 hollow orange diamonds
  mark the branch bases. The S10 white tip ids are written only where the branch
  is painted in that frame. No trails, tip markers or skeleton reconstruction
  are drawn.

The procedure for re-rendering, checking and delivering the movies is the
project skill `.claude/skills/supplementary-movies/SKILL.md`. It covers staging
folders, the AVI deliverable, replacement on the owner's approval, timings and
pitfalls.

## Output contract

Raw S1/S2 outputs are lossless Deflate-compressed uint8 grayscale `TYX` TIFF
stacks. Overlay outputs are precomposited uint8 RGB `TYXS` stacks so the
membrane signal and annotations render consistently in Fiji/ImageJ. Outputs
larger than the conservative classic-TIFF limit use BigTIFF.

The provenance bundle contains:

- `PROVENANCE.md`
- `movie_manifest.tsv`
- `movie_sources.tsv`
- `movie_models.tsv`
- `catalog_snapshot.json`
- `audit_report.json`
- `rendering_config.json`
- `generator_sources.json`
- `generator_sources_<sha256>.json` revisions for outputs made after code changes
- `checksums.sha256`

The manifest begins with all 30 candidate rows. After a TIFF is published, its
row records the actual dimensions, axes, hash, computed stack-wide contrast
limits, command, timestamp, and QC state.
Each completed row also identifies the exact content-addressed generator-source
inventory used for that TIFF; earlier rows remain linked to their frozen revision.

## Required release checks

Automated checks do not replace visual or scientific review. Before publication:

1. Open every TIFF in Fiji and confirm frame count, channels/samples, timing,
   orientation, contrast, and BigTIFF readability.
2. Review membrane visibility, temporal alignment, Track IDs, Bud event
   identity/fade, and Age validity.
3. Review S9 event-to-parent attachment and cohort-curve provenance.
4. Record scientific and visual QC in `movie_manifest.tsv`.
5. Refresh `checksums.sha256` only through the provenance helper.
