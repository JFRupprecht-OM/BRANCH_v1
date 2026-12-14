# Retraining-data bundles for Zenodo

Builds the minimal data needed to retrain the four promoted models as three
reproducible ZIPs (`seg`, `bud`, `age`) for the private Zenodo draft that also
holds the model snapshot (`tools/zenodo_models`). `spec.py` lists every source,
why it is included, and how many files it must contain.

Owner decisions of 2026-10-29: include the union of the data each promoted
checkpoint was trained on (where it still exists) and what the repository's own
commands read; licence CC BY-NC 4.0; build outside the repository, keeping at
least 70 GB free.

```powershell
python -m tools.zenodo_data --data-root <BRANCH data root> inventory seg --output-dir <out>\data_inventory
python -m tools.zenodo_data --data-root <BRANCH data root> build <out>\data_inventory\inventory_seg.json --output-dir <out> --date YYYYMMDD
```

`inventory` hashes every selected file (read only) and cross-checks the hashes
against the repository's own per-file manifests (BUD `manifest.jsonl`, AGE
`dataset_manifest.json`). It also checks that the delivered skeleton
`first_round/` and `second_round/` folders are byte copies of the top-level set,
so they can be replaced by a list. `build` streams every file into the ZIP and
re-hashes it, stops if any byte differs from the inventory or if free space
would fall under 70 GiB, and writes a `.zip.json` sidecar with SHA-256 and MD5.
Upload the ZIPs with `tools/zenodo_models/zenodo_upload.ps1`.

The `track` bundle (owner decisions 2026-10-29) packs the TRACK benchmark
`t1-20250921` from three sealed validation runs: the ten simulated `tip_id.tif`
movies, the BRANCH and u-track results, the vendored u-track code (kept under its
GPL v3 licence) and the run records. It is the only deflated bundle, because the
sparse label movies shrink about 400-fold. Its inventory checks every file
against the runs' own `checksums.sha256`, `working_copies.jsonl` and u-track
`MANIFEST.sha256`. It is the data set behind the TRACK table of the article;
the ZIP uploaded on 2026-10-29 still carries the earlier sentence that says
the contrary, written before the article adopted this benchmark.

The `cut` bundle (owner decision 2026-12-11) packs the loop-opening benchmark
of BRANCH.Cut on the 19 annotated frames of `skeleton_loop`: the reference
masks, the structures cut by `branch.cut` on raw maps of the released AGE
model, the structures of 2024, the TREES skeletons, and the record of the run
that cut the first. It holds label images only and is deflated. Its inventory
checks that every method has one file per reference frame, that the structures
equal the run's own checksums, and that `branch.cut` computes the published
errors again from the selected files; the build stops if one value differs.

None of the four promoted models was trained by repository code. `bud-default`
cannot be retrained at all, because its training set and its parent checkpoint
were not delivered. Each bundle's README states what can and cannot be retrained.
