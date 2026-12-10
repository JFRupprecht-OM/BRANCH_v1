# Napari example data — what can and cannot be claimed

Written 2026-07-25 alongside the plugin implementation. Backed by
`tests/napari/test_example_data.py`, which re-derives every claim below from the
filesystem so it cannot rot silently.

## The example

SEG and BUD open on the same clip, resolved through the catalog and never from a
hardcoded path:

```
resolve_dataset("new_branch_validation") / "MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158" / "movie.tif"
```

`(11, 1464, 956)` uint8, 15.4 MB, axes reported by tifffile as `QYX`. For BUD it
yields 10 transition planes.

## The AGE example is a different file, by necessity

**AGE cannot use the clip above.** It has 11 frames; AGE consumes a 64-frame
temporal window per output plane. This is not a tuning choice — `age/io.py:111`,
`age/contracts.py:84`, and `age/inference.py` each refuse a shorter movie
independently.

The substitute is the *same acquisition at full length*:

```
resolve_dataset("age_validation_real")
  / "class_IV/MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1"
  / "movie_dt60s_ij_sift.tif"
```

`(360, 1464, 956)` uint8, 480 MB, axes reported as `ZYX`, yielding 297 age
planes. Identical acquisition name and identical `(1464, 956)` frame footprint as
the 11-frame clip, which is a cut from it — so all three widgets stay on one
specimen and the substitution needs no new provenance argument.

The AGE widget offers **all ten** movies in `age_validation_real` (311–661
frames), with each one's frame count shown in the selector.

### What may be claimed about them

Different from the BUD wording, because the situation is different. The AGE
checkpoints were selected entirely on **synthetic** groups from the artificial
`age_training` corpus — group names like
`11_2024_06_12_13_11_56_base_state_new_branches_age` — so no real acquisition can
appear in any split. `read_age_campaign_splits` verifies that against the
campaign's `inputs/splits.json`, hash-checked against the checkpoint's
`split_manifest_sha256` (64 train / 16 validation / 20 test groups).

So this is true and checkable:

> Outside the AGE training and selection data, which is synthetic. Part of the
> real-movie evaluation set of record.

And this would be false: calling any of them an untouched holdout. They are the
established real-movie evaluation corpus. Reporting BUD's `ABSENT` label for all
ten would be literally true and would read as the false claim, which is why the
AGE picker has its own vocabulary.

**AGE checkpoints embed only a hash, not the split lists.** There is no AGE
analogue of the payload `read_checkpoint_splits` reads for BUD, so the manifest
is located by campaign layout (`<campaign>/runs/<run>/best/model.pth` beside
`<campaign>/inputs/splits.json`) and then verified. A moved or pruned campaign
yields `available=False` with a reason, never an exception, and the clip note
downgrades from "confirmed" to "asserted, not checked".

## The claim

Use this wording verbatim, in the UI and anywhere else:

> **No overlap detected by the available filename, array-shape, hash, and
> inferred-group identifiers. Biological and specimen independence is not
> established.**

The second sentence is not hedging. It is the accurate limit of what the
available metadata supports, for three reasons:

1. The BUD training records derive `specimen_id`, `acquisition_id` and
   `split_group` from **one filename rule** (`data.py:287-289`:
   `specimen_id=f"provisional:{acquisition_group}"`). Three fields from one
   source cannot establish that two acquisitions came from different animals.
   The campaign's own preflight records this: *"Filename-derived groups do not
   establish specimen independence."*
2. Crops, resizing, aliases, and related acquisitions all evade name and shape
   matching.
3. The 26-clip diagnostic set was inspected **after** the model was trained.

## SEG: evidence

The SEG candidate's training set is exactly the 147 pairs in
`membrane_train_GAN/{image,mask}/` — `param.json` records that as the sole
`dataset_path`, `docs/BRANCH_SEG_RETRAINING_PLAN.md` fixes the recipe at all 147
pairs with no validation split, and `branch.seg preflight` hard-asserts the count.

Two checks, both required, because either alone is insufficient:

| check | what it establishes |
|---|---|
| **Name matching**, normalizing non-alphanumerics (`v'ada` vs `v_ada`, `--` vs `-`) | no training stem names the example acquisition |
| **Shape matching** against the example's `(1464, 956)` footprint | no training image shares the frame size |

The shape check is the one whose absence produced a real error. **69 of the 147
training stems are anonymized `frame_<n>_<4char>` files carrying no acquisition
name at all**, so a name-only check reports them as unrelated to everything — and
an earlier revision of the plugin plan concluded, wrongly, that the training set
contained no 2023 data on exactly that basis. It does contain 2023 data: 13 of the
23 `frame_*` shapes (39 of 69 files) correspond to 2023 acquisitions.

What survives is narrower and checkable: **no 2024 acquisition appears in SEG
training.** None of the 23 `frame_*` shapes is `(1464, 956)`, `(1456, 863)` or
`(1383, 930)` — the three 2024 `clean_movies` field sizes — and the example is a
2024-03 acquisition at `(1464, 956)`.

Note also that `aggregate_sha256` in a run manifest is tamper-evidence over a
tree, **not** a per-file list: it shows the training inputs were unmodified, not
that a given file is absent from them.

## BUD: evidence

Derived from the checkpoint's own hashed splits reference rather than from
filenames. `training_provenance.splits` is a `{path, sha256}` pair, so a moved
*or modified* splits file is detectable; the test verifies the hash before using
the file, and treats absence as "unavailable", never as "clean".

The campaign splits enumerate 32 train groups and 8 validation groups, `test: []`.
`MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1` appears in **neither** list, so the
example is absent from the BUD training dataset altogether rather than merely held
out.

Verified against the provisioned checkpoint on 2026-07-25:

| relation | clips |
|---|---:|
| not in training data | 19 |
| selection (validation groups) | 7 |
| train | **0** |

No training acquisition appears in the diagnostic set at all — the split was
deliberately arranged so the three acquisitions shared between the training and
diagnostic bundles all landed in validation. That is careful work, and it converts
the leakage worry in `docs/BRANCH_BUD_IMPLEMENTATION_PLAN.md:134` from
train-contamination into selection-contamination for 7 of 26 clips.

## Why the picker labels every clip

Those 7 selection clips are the reason the widget labels **all 26**, not just the
default. They belong to groups that selected both the checkpoint and its operating
threshold, so an operator browsing away from the default can otherwise land on
selection data with nothing on screen to say so.

## The default clip is the hardest one

It carries **28 ground-truth events, more than any of the other 25**. At the legacy
operating point the exploratory checkpoint recovers 13 (13 TP / 3 FP / 15 FN,
F1 0.591) where the packaged legacy predictions recover 20 (20/3/8, F1 0.784).

Visible misses on the default example are expected. It is a **functional demo and
a known diagnostic case, never an unbiased accuracy example**, and the UI says so.

## What a promotable example would need

- A promoted `branch.bud.checkpoint/v1`. The available checkpoints are
  exploratory: `promoted: false`, `provisional: true`,
  `selection_scope: "internal validation only"`, empty `calibration`.
- Genuine `specimen_id` / `acquisition_id` rather than filename-inferred ones.
  Until then every record is provisional and training requires
  `--allow-provisional-data`.
- A test set used for neither model selection nor UI tuning.

`src/branch/bud/README.md:220` already warns that the packaged 26-clip set must
not be presented as an unbiased final test.

## Running the check

```powershell
python -m unittest tests.napari.test_example_data                       # skips without data
BRANCH_NAPARI_REQUIRE_EXAMPLE_DATA=1 python -m unittest tests.napari.test_example_data
```

The second form turns every skip into a failure and is the release gate for the
environment that builds the plugin. A skipped check must never let a release go
green with no independence evidence.
