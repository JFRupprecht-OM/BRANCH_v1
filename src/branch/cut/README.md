# BRANCH-CUT

Opens the loops of a dendritic skeleton at their least stable points, so that
the skeleton of every frame becomes a tree, and scores the result.

This is a conservative port of the collaborator's loop-opening code (its
version of 2025-06-04) and of the evaluation script behind the published
numbers. It reproduces that code and does not improve on it: where the two
could differ, the original wins and the difference is written down.

> **Three points to know before quoting this module.** Stability is the
> *minimum* of forward age and persistence, a second pass cuts what the first
> leaves, and the WMAE gives every distance bin the same weight. The article
> describes the same procedure: see
> [Agreement with the article](#agreement-with-the-article).

---

## At a glance

| | |
|---|---|
| Input | a skeleton **label** stack `(time, row, column)`: `1` skeleton, `2` soma; and two age maps, forward and persistence, each with 63 planes fewer than the movie |
| Output | `neuron_structure.tif`, `uint8`: `1` skeleton, `2` cut pixel, `3` soma node; plus `cuts.json` and `manifest.json` |
| Model | **none.** Cut is algorithmic: no checkpoint, no training |
| Entry point | `python -m branch.cut {run,compare,evaluate}` |
| Heavy imports | `networkx` and `skan`, loaded lazily: `import branch.cut` pulls in neither |
| Agreement | identical to the original code, bit for bit, on two whole movies (458 and 300 frames, 4147 cuts) and on every test frame; the WMAE reproduces the packaged `metrics.json` exactly |

Cut reads arrays. It does **not** segment and it does not estimate ages:
nothing here imports `branch.seg`, `branch.age`, `branch.track` or
`branch.bud`, and a boundary test enforces it.

---

## File map

| File | Owns |
|---|---|
| `__init__.py` | The lazy public Python API |
| `contracts.py` | Label constants for the two label maps, `CutPoint`, `CutFrameResult`, `CutMovieResult`, `CutError`. numpy only |
| `config.py` | `CutConfig`: the original parameter table, locked by a test |
| `graph.py` | Skeleton to graph, tip-to-tip path counts, painting an edge value on an image |
| `cycles.py` | Soma nodes, minimum cycle basis, the choice of the pixel to cut, the cut loop |
| `stability.py` | Stability as the minimum of the two age maps, and their 63-frame alignment |
| `pipeline.py` | `prepare_frame`, `cut_frame`, `cut_movie` |
| `io.py` | Reading stacks, writing the three result files with their provenance |
| `metrics.py` | The loop-opening WMAE: probes, projection, path lengths, weighting |
| `evaluation.py` | File-oriented, model-free: comparing two structure stacks, scoring folders |
| `cli.py`, `__main__.py` | The three subcommands |

---

## Quick start

Run from the repository root with the `branch` environment active.

```powershell
# Write the two raw age maps of a movie (needs the AGE model; a GPU is advised)
python -m branch.age raw-maps movie.tif --artifact age-default --axes TYX --device cuda --output data/outputs/age/my_movie_raw

# Open the loops of a movie
python -m branch.cut run --labels skel_stack.tif --forward age_64_forward.tif --persistence age_64_backward.tif --output-dir data/outputs/cut/local/my_movie

# Compare the result with another structure stack, frame by frame (exit status 1 if they differ)
python -m branch.cut compare --result data/outputs/cut/local/my_movie/neuron_structure.tif --reference other/neuron_structure.tif

# Score opened skeletons against the reference of the benchmark
python -m branch.cut evaluate --dataset skeleton_loop --ground-truth mask --structure age_default=neuron_structure_age_default --structure maps_2024=neuron_structure_age --skeleton trees=trees --output data/outputs/cut/skeleton_loop/wmae.json
```

The last command scores the benchmark of 19 frames (under a minute, no model)
and writes, among other fields:

| Method | Folder | WMAE, pairs up to 50 px (default) | WMAE, whole range (`--max-distance none`) |
|---|---|---|---|
| Branch.Cut with the released AGE model | `neuron_structure_age_default` | 4.62 px | 48.23 px |
| Branch.Cut, structures of 2024 | `neuron_structure_age` | 3.98 px | 50.70 px |
| TREES | `trees` | 11.44 px | 72.00 px |

[The benchmark](#the-benchmark) says what the three folders are and where to
get them.

`run` was executed on a 458-frame movie of 1007 by 461 pixels in 2 min 9 s,
with 1800 cuts.

Without `--output-dir`, `run` writes to
`data/outputs/cut/<dataset or local>/<stack name>/`. An existing result is never
replaced unless `--overwrite` is given.

---

## The algorithm

For each frame, independently:

1. **Clean the skeleton.** Thin labels 1 and 2 together, fill holes of up to
   10 pixels, remove objects of fewer than 200 pixels, and thin again.
2. **Build the soma region.** Dilate label 2 by a disk of radius 5. Clear the
   skeleton inside the soma (the dilated soma eroded back by the same disk).
3. **Build the graph.** Paths of the skeleton become edges between their end
   pixels. Graph nodes inside the soma region, kept at least 3.5 pixels apart,
   become soma nodes and are each joined by a zero-length edge to the soma
   centroid. The soma nodes and the centroid are written as label 3.
4. **Three stability passes.** Take the minimum cycle basis of the graph,
   weighted by edge length. In every cycle find the pixel of lowest stability,
   leaving out the graph nodes and the edges between two soma nodes. Cut the
   lowest of these pixels, recompute the basis, and repeat until no cycle is
   left to cut. A cycle whose pixels all carry the same value is not cut in
   these passes: its lowest pixel would be arbitrary. After each pass the graph
   is rebuilt from the image, which can reveal a cycle the previous pass did
   not see.
5. **One tip-to-tip pass.** For every edge, count the shortest paths between
   two tips that run through it, and paint that count on the image. Run the
   same cut loop on this image, now also on flat cycles. Without this pass the
   result is not guaranteed to be a tree.

A cut search stops after 1000 iterations. The original code does so silently;
here `cuts.json` and `manifest.json` list the frames where it happened
(`frames_at_iteration_cap`).

### Stability

Stability is `min(forward age, persistence)`, pixel by pixel. A value of
exactly 0 means "no value" and is replaced by +infinity before the minimum.

Each age map has 63 planes fewer than the movie:

- forward plane `i` belongs to frame `i + 63`;
- persistence plane `i` belongs to frame `i`.

So the first 63 frames are cut on persistence alone, the last 63 on forward age
alone, and a movie shorter than 126 frames has frames with no value at all,
which only the tip-to-tip pass can open.

The maps are the raw output of the age network, unmasked. They hold negative
values and, in practice, no exact zero. A negative value is a low stability,
not a missing one.

---

## Result files

| File | Content |
|---|---|
| `neuron_structure.tif` | `uint8` `(time, row, column)`: `0` background, `1` skeleton, `2` cut pixel, `3` soma node |
| `cuts.json` | every cut in the order it was made: `frame`, `order`, `pass_index` (0 to 2 for the stability passes, 3 for the tip-to-tip pass), `pass_kind`, `row`, `column`, `value`; plus the empty frames, the soma-node pixels and `frames_at_iteration_cap` |
| `manifest.json` | the configuration and whether it is the original one, SHA-256 of the inputs and outputs, library versions, SHA-256 of this package's sources and of the original files it was ported from. Written last: its presence marks a complete run |

`value` is the stability of the cut pixel in a stability pass and the
tip-to-tip path count in the last pass. A value that is not finite is written
as the text `"inf"`, `"-inf"` or `"nan"`.

To open a loop downstream, drop label 2: the pixels of labels 1 and 3 form the
opened skeleton.

---

## The WMAE

`evaluate` measures how well loops were opened. It loads no model.

1. **Ground truth.** One label image per frame: `1` skeleton, `2` root region,
   `3` contact point. Labels 1 and 2 are thinned; dropping the contact points
   opens the loops of the ground truth.
2. **Probes.** 1000 pixels per frame are drawn without replacement on the
   ground-truth skeleton, among those of label 1, from one random stream seeded
   with 12345 and consumed frame after frame, in sorted file order.
3. **Predictions.** For a Branch.Cut output (`--structure`), the root pixels
   (label 3) are joined to their centroid, the image is thinned, and the cut
   pixels (label 2) are dropped. For another method (`--skeleton`), the image
   is thinned and labels 1 and 3 are kept.
4. **Matching.** Each probe goes to the nearest predicted pixel and is rejected
   beyond 5 pixels.
5. **Pairs.** For every pair of probes of a frame, the path length along the
   ground truth is compared with the path length along the prediction. Pairs
   with a rejected probe, or without a path, are left out. **Each method is
   therefore scored on its own set of pairs.** Path lengths are measured on the
   pixel graph of `skan` (`skan.csr.skeleton_to_csgraph`): neighboring pixels,
   diagonals included, are linked by steps of 1 or √2.
6. **Weighting.** The kept pairs are sorted by ground-truth distance into 50
   equal-width bins. Each pair weighs `1 / n_bin`, so a bin counts the same
   whatever its number of pairs. The WMAE is the weighted mean of the absolute
   differences, in pixels.

### The benchmark

The benchmark is the dataset `skeleton_loop`: 19 frames from seven recordings,
each with a reference in which the contacts between branches are annotated.
Its files are in the CUT ZIP of the Zenodo record,
`zenodo_branch_data_cut_20261211_e114bcce.zip` (0.7 MB): move the content of
its `data` folder into the `data` folder of the checkout, or give that folder
with `--data-root`.

| Folder | Content |
|---|---|
| `mask` | the reference: `1` skeleton, `2` root region, `3` contact point |
| `neuron_structure_age_default` | the frames cut by this package on raw maps of the released AGE model (`age-default`) |
| `neuron_structure_age` | the frames cut in 2024 by the original code, on the maps of an earlier AGE model |
| `trees` | the skeletons rebuilt as trees with the TREES toolbox |

With the defaults, the error is 4.62 px for Branch.Cut with the released AGE
model, 3.98 px for the structures of 2024 and 11.44 px for TREES. The first two
differ by the AGE model only: both were cut on the skeletons of 2024, and the
two sets of age maps differ by 6 to 12 frames on the skeleton. When the pooled
error is split by frame, with the weights of the pooled error, the released
model gives the lower value in 7 of the 19 frames and the higher in 12, and it
is lower than TREES in 18. No error is defined for a single frame.

216 probes of 19,000 are rejected for both Branch.Cut sets and 986 for TREES.
For the structures of 2024 and for TREES, 8,846,453 and 8,133,023 pairs of
9,490,500 are kept; up to 50 px, 341,177 pairs are scored for the released
model, 341,028 for the structures of 2024 and 314,474 for TREES.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--max-distance` | `50` | Pairs with a larger ground-truth distance are left out before the bins are computed. `none` scores the whole range, as the original script does |
| `--weighting` | `equal_per_distance` | `inverse_frequency` weights the per-distance means by `1/n` again, so that a pair weighs `1/n²`. It needs `--binning integer` |
| `--binning` | `histogram` | `integer` uses one bin per rounded distance; `--max-distance` then applies to the rounded value |
| `--bins` | `50` | Number of histogram bins |
| `--match-distance` | `5` | Rejection distance of a probe, in pixels |
| `--n-probe-points`, `--seed` | `1000`, `12345` | Probe sampling |
| `--probes`, `--write-probes` | | Read the probe points from a JSON file, or save the ones drawn |

Values on the benchmark for other settings, with the structures of 2024:

| Setting | Branch.Cut, 2024 | TREES |
|---|---|---|
| Default: up to 50 px, 50 bins, equal weight per bin | 3.98 | 11.44 |
| Integer distances up to 50 px, equal weight per distance | 3.97 | 11.45 |
| Integer distances up to 50 px, `inverse_frequency` | 3.74 | 10.49 |
| Up to 25 px | 2.95 | 6.55 |
| Up to 100 px | 5.23 | 17.55 |
| Up to 200 px | 6.49 | 23.45 |
| Whole range | 50.70 | 72.00 |

The report also carries, under `delivered_metrics`, the twelve fields of the
original script on the whole range, whatever the options: this is the block
that reproduces the packaged `metrics.json`.

### Two behaviors of the original script that are kept

They are kept on purpose: the values of the original script are reproduced
exactly only with them.

1. **The root mask of a `--skeleton` prediction is always empty.** The original
   script means to mark the root region on such a prediction, but builds the
   mask from a boolean image compared with 2, which is never true. Nothing is
   marked.
2. **Pairs at the largest distance get weight 0.** A pair belongs to a bin when
   `left <= distance < right`, also in the last bin. The last bin therefore
   weighs a little less than the others.

`prop_disconnected` divides the pairs without a path by the number of pairs
minus the number of rejected *probes*, as the original script does.

### The pixel graph has no diagonal shortcut at a junction

To reimplement the metric, one more step must be known. After linking every
pair of neighboring pixels, `skan` (version 0.13.1) keeps only a minimum
spanning tree among the pixels that have three neighbors or more. A junction
made of several touching pixels then offers no diagonal shortcut. The original
script uses the same function, so the published values include this step. On
the packaged dataset a plain 8-connected pixel graph gives 3.91 in place of
3.98 for Branch.Cut and 11.42 in place of 11.44 for TREES.

---

## Agreement with the article

The article and its supplement describe what the code does, here and in the
original:

| Topic | The article and the code |
|---|---|
| Stability | the minimum of forward age and persistence; an exact 0 is a missing value |
| Passes | three stability passes, then one pass on the number of tip-to-tip shortest paths through an edge |
| WMAE pairs | 1000 probes per frame; pairs with a rejected probe or without a path are left out |
| WMAE distances | pairs with a reference distance of at most 50 px, in 50 equal-width bins |
| WMAE weights | each pair weighs `1/n_bin`: every occupied bin counts the same |
| Values | 4.62 px for Branch.Cut with the released AGE model and 11.44 px for TREES |

One detail differs. The supplement puts the pairs at the largest distance in
the last bin, while the code gives them weight 0 (the second behavior above).
On the benchmark this concerns 13 pairs in each set and changes each value by
less than 0.001 px:

| Set | Code | Largest distance inside the last bin |
|---|---|---|
| Branch.Cut, released AGE model | 4.620239 | 4.620173 |
| Branch.Cut, structures of 2024 | 3.980615 | 3.981608 |
| TREES | 11.437681 | 11.438031 |

Earlier drafts of the article described the stability as an average and the
weights as inverse-frequency weights applied to the per-distance means. The
option `--weighting inverse_frequency` computes that earlier formula.

---

## Agreement with the original code

- **Whole movies.** On two movies processed by the collaborator in 2025
  (458 and 300 frames), the stored output, the original code run in the
  `branch` environment, and this package give the same stack, bit for bit:
  1800 and 2347 cuts, in the same order.
- **Packaged frames.** The 19 frames of `skeleton_loop/neuron_structure_age`
  came from an earlier version of the code, of 2024, which is not available.
  Run on the real inputs of those frames, the 2025 code and this package
  reproduce 18 of the 19 exactly; in the nineteenth, one cut of 38 is placed
  elsewhere.
- **Tests.** `tests/cut/test_legacy_equivalence.py` runs the original code
  unmodified in a subprocess and compares the final image, the graph at every
  step and every cut sequence, on synthetic frames and on the 19 packaged
  skeletons. `tests/cut/test_metrics_equivalence.py` does the same for the
  evaluation script, and `tests/cut/test_wmae_regression.py` checks the
  packaged `metrics.json` field by field. These tests need the original code
  or the dataset and skip when they are absent: read the skips before claiming
  coverage.

Three deliberate differences, none of which changes a result:

- where the original code stops in a debugger, this package raises `CutError`;
- painting an edge value raises `CutError` for a missing value or a pixel
  outside the image, where the original code skips the edge silently;
- stability is built one frame at a time, and path lengths are computed from
  the probe pixels only, where the original code holds whole stacks and whole
  distance matrices in memory.

The cut order depends on the order in which `skan` and `networkx` enumerate
paths, nodes and cycles. Both are pinned exactly in `pyproject.toml`, and
`manifest.json` records their versions.

---

## Limits

- **Age maps are the raw maps, as TIFF files.** Write them with
  `python -m branch.age raw-maps`. The result of `branch.age infer` must not be
  used in their place: it clips ages at 0 and marks as invalid the pixels whose
  raw output is not positive, while this algorithm reads a negative raw value
  as the lowest stability. On two movies, 10 to 26% of the stability cuts sit
  on such pixels.
- **Maps made today are not bit-identical to maps made in 2025.** The age
  runtime depends on the platform. On one 300-frame movie, maps written by
  `branch.age raw-maps` differ from the collaborator's by 0.01 frame on the
  skeleton, and the cuts by 6 of 2347 (295 of 300 frames identical).
- **Stability is not AGE's `stability` field.** That field is a mean of the two
  directions; this module uses the minimum of the two maps.
- **The soma centroid is truncated to integer coordinates** before it is
  written as label 3, so one label-3 pixel per frame can lie off the skeleton.
  The packaged frames show the same.
- **A structure smaller than 200 pixels is removed entirely**, and its frame
  comes out empty.
- **A loop that leaves the soma and returns to it is not opened.** An edge
  between two soma nodes is never cut. Of 777 frames examined (the 19 of the
  benchmark, and two movies of 458 and 300 frames), 776 come out without any
  closed loop, and one keeps a loop of that kind.
- **The evaluation can close small loops inside the soma.** To score a
  structure it joins the root pixels to their centroid by straight lines. In
  the 19 benchmark frames these lines close 6 loops of 10 pixels or more in the
  scored skeleton, although the structures themselves hold none. The reference
  of the benchmark keeps 26 loops of that size once its contact points are
  dropped, so it is not a tree either.
- **No ground truth of the cut positions is used by `run`.** The WMAE measures
  path lengths, not whether a cut sits on an annotated contact point.
- **Each method is scored on its own pairs** (see above), so two WMAE values
  are not computed on the same set of distances.
- The order morphometrics of the original code (Strahler order, subtree
  length) and its movie scripts are not ported.

---

## Python API

```python
from branch.cut import CutConfig, cut_movie, write_cut_result
from branch.shared.tiff import read_tiff

labels = read_tiff("skel_stack.tif")              # (T, Y, X): 1 skeleton, 2 soma
forward = read_tiff("age_64_forward.tif")         # (T - 63, Y, X)
persistence = read_tiff("age_64_backward.tif")    # (T - 63, Y, X)

result = cut_movie(labels, forward, persistence)  # CutConfig() by default
result.labels                                     # uint8 (T, Y, X)
result.cuts                                       # CutPoint tuples, in order
write_cut_result("data/outputs/cut/local/my_movie", result)
```

```python
from branch.cut.evaluation import evaluate_open_cycles
from branch.cut.metrics import WmaeOptions

report = evaluate_open_cycles(
    "mask", {"cut": ("neuron_structure_age", "structure"), "trees": ("trees", "skeleton")},
    WmaeOptions())                                # up to 50 px, equal weight per bin
report["methods"]["cut"]["wmae"]
```

`CutConfig` holds the original parameters (`age_window=64`,
`stability_passes=3`, `soma_disk=5`, `hole_area=10`, `min_object_size=200`,
`soma_node_spacing=3.5`, `max_iterations=1000`, `tip_pass=True`). Changing one
leaves the reproduced behavior; the manifest records `config_is_legacy`.
