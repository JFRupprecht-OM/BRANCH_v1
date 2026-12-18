# BRANCH reference

This page holds the details that the [README](../README.md) leaves out of its
step-by-step path:

- [Check a fresh installation](#check-a-fresh-installation): commands that
  need neither data nor models;
- [Dependencies](#dependencies): what `environment.yml` pins, and why;
- [PyTorch build and graphics card](#pytorch-build-and-graphics-card): the two
  builds, the graphics cards they drive, and how closely their results agree;
- [Data, pretrained models, and outputs](#data-pretrained-models-and-outputs):
  where BRANCH looks for files, the catalogued example data, the CUT benchmark
  data, and the model cache;
- [Napari widgets](#napari-widgets): what each widget needs and where it saves
  its results.

The module guides listed under [API](../README.md#api) remain the reference for
the inputs, outputs, metrics and caveats of each module, and
[`BRANCH_ENVIRONMENT.md`](BRANCH_ENVIRONMENT.md) goes through the installation
step by step.

## Check a fresh installation

After activating the `branch` environment, the following commands exercise the
interfaces without requiring datasets or cached models:

```powershell
conda activate branch
python -c "import branch; print(branch.__version__)"
python -m branch.models list
python -m branch.seg --help
python -m branch.track --help
python -m branch.bud --help
python -m branch.age --help
python -m branch.cut --help
python -m branch.models --help
```

Each module has its own command, `python -m branch.<module>`.

## Dependencies

`environment.yml` pins Python 3.10 and installs the checkout in editable mode,
with the `tutorials` and `napari` extras.
Its Conda part takes Python and pip from the `conda-forge` channel only, so it
behaves the same with Anaconda, Miniconda and Miniforge.
`numpy`, `scipy`, `scikit-image` and `tifffile` are pinned exactly to the
versions the packaged results were validated with (1.26.4, 1.11.4, 0.22.0 and
2024.9.20), and `environment.yml` pins `torch==2.5.1` and
`torchvision==0.20.1`.
`scipy==1.11.4` is pinned because `scipy.ndimage.distance_transform_edt`
produces the packaged regression-oracle values. `networkx` and `skan` are
pinned exactly because the tracker's tie-breaking depends on the solver version
(see the comments in [`pyproject.toml`](../pyproject.toml)); `numba` and
`llvmlite`, which compile the path code of `skan`, are pinned with them to the
validated versions.
The plugin is verified with napari 0.6.6. The `napari` extra holds `napari`
below 0.8, the last series that installs on Python 3.10, and the `scipy` pin
keeps it at 0.6.6, because napari 0.7 needs scipy 1.14 or newer.

## PyTorch build and graphics card

CPU is the default device of the inference CLIs; TRACK itself is model-free.
Full-size SEG, BUD, and AGE movies are best run on a compatible GPU.
`environment.yml` installs PyTorch 2.5.1 from PyPI, which on Windows is a CPU
build. The CUDA build to install over it depends on the graphics card:

| NVIDIA graphics card | Build to install | How |
| --- | --- | --- |
| CUDA compute capability 5.0 to 9.0, that is up to the RTX 40 series; validated on the Quadro RTX 5000 of the reference environment only | `torch 2.5.1+cu121`, `torchvision 0.20.1+cu121`: the reference build | the fifth line of the command block of [Install](../README.md#install) (Windows; for Linux, see the cases listed above that block) |
| RTX 50 series and other Blackwell cards (compute capability 12.0) | `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`: the newer build | the Blackwell replacement given under that block, in place of its fifth line |

**The reference build.** Every packaged result was produced with it, with CUDA
on a Quadro RTX 5000, and AGE's bitwise validation covers that build on that
card only.

**Blackwell cards.** The reference build contains no code for them: with it,
`torch.cuda.is_available()` still prints `True`, and the first computation
stops with `CUDA error: no kernel image is available for execution on the
device` (measured on an RTX PRO 6000 Blackwell under Linux). The newer build
runs on that card. Type its command as written, without `--force-reinstall
--no-deps`: the dependencies of PyTorch must follow its version. The command
was run on Windows, where it changed `torch`, `torchvision` and `sympy` and no
other package. Its CUDA 13 libraries need an
NVIDIA driver of the 580 series or later. PyTorch 2.14.1 is the last release
that installs on Python 3.10.

**Agreement of the newer build with the reference.** The newer build was
compared with the outputs of the reference build on the Quadro RTX 5000, on the
examples of the [CLI](../README.md#cli) section: SEG, BUD and AGE with `--device cuda`
(AGE on the first 73 frames of its movie), and TRACK:

| Card | SEG and BUD probabilities | AGE | Segmentation masks, skeletons, TRACK tables |
| --- | --- | --- | --- |
| Quadro RTX 5000 (Windows) | within 4e-7 | about 3e-6 frame on average, 1e-4 frame at most | identical |
| RTX PRO 6000 Blackwell (Linux), with `NVIDIA_TF32_OVERRIDE=0` | within 4e-6 | within 2e-5 frame on average | identical |
| RTX PRO 6000 Blackwell (Linux), PyTorch's default precision | within 1.7e-3 for SEG and 1.0e-3 for BUD | 0.012 frame on average, within 0.108 frame for 99% of the pixels | the mask differs in 30 pixels of 15,395,424 and the skeleton in 50; TRACK tables identical |

The outputs are close to the reference ones but not bitwise equal. On the
Quadro RTX 5000 the test suite gave the same result with both builds.

**Reduced precision (TF32).** On cards from the RTX 30 series on, PyTorch
computes convolutions in a reduced-precision mode by default; BRANCH does not
change that setting. The Blackwell comparison above was run with the
environment variable `NVIDIA_TF32_OVERRIDE` set to `0` before starting Python
(`$env:NVIDIA_TF32_OVERRIDE = '0'` in PowerShell), which is NVIDIA's switch to
disable the mode. The last row of the table gives the effect of the mode on
that card, measured on 14 December 2026 with the newer build. Differences of
that size are accepted, and neither the command line nor the napari widgets
set the switch: set it yourself to obtain the agreement of the row above.
RTX 30 and 40 cards were not tested. The Quadro RTX 5000 has no such mode.

For any other case, pick a build with the official
[PyTorch Start Locally selector](https://pytorch.org/get-started/locally/);
no other build has been compared with the reference on Windows.
[Verify the installation](../README.md#verify-the-installation) checks that
the installed build can compute on the card.

## Data, pretrained models, and outputs

> Datasets and pretrained models come from the [Zenodo record](../README.md#zenodo-record)
> and live in the Git-ignored `data/` folder; the source checkout is code only.
> TRACK needs no model, only a semantic skeleton label stack.

### Path configuration

Logical dataset keys are declared in [`config/datasets.json`](../config/datasets.json)
and resolved by `branch.shared.paths`. The supported resolution order is:

| Resource | Resolution priority |
| --- | --- |
| Datasets | Explicit `--data-root`, then `VALIDATION_DATA_ROOT`, then repository-local `data/` |
| Registered model cache | Explicit `--model-root`, then `VALIDATION_MODEL_ROOT`, then `VALIDATION_DATA_ROOT/models`, then repository-local `data/models/` |
| Normal outputs | Explicit output flags, then `VALIDATION_OUTPUT_ROOT`, then repository-local `data/outputs/` |

An installation without a checkout (`branch-method` installed with pip) has
no repository-local `data/`. Its default data root is the folder `BRANCH` of
the home folder: models in `BRANCH/models`, results in `BRANCH/outputs`, and
the content of the `data` folder of each data ZIP directly in `BRANCH`, for
example `BRANCH/transfer_13144390_files_f3836b6e`. The flags and variables of
the table take precedence there too.

Normal resolved outputs belong below
`data/outputs/<workflow>/<dataset-key>/` or the configured equivalent, never in
an input dataset. These PowerShell assignments affect only the current shell
session; replace the example paths with absolute paths on the local system:

```powershell
$env:VALIDATION_DATA_ROOT = 'C:\absolute\path\to\branch-data'
$env:VALIDATION_MODEL_ROOT = 'C:\absolute\path\to\branch-models'
$env:VALIDATION_OUTPUT_ROOT = 'C:\absolute\path\to\branch-outputs'
```

The `seg`, `bud`, `age` and `age_real` ZIPs of the
[Zenodo record](../README.md#zenodo-record) mirror the catalog's relative
paths under `<top folder>/data/`, so an extracted bundle is a data root: point
`--data-root` or `VALIDATION_DATA_ROOT` at that `data/` folder, and merge the
`data/` folders of several bundles into one to serve several modules. Each
ZIP's `README.md` says what it contains, how to verify it and what it can
retrain.

With `VALIDATION_DATA_ROOT` set and no model root given, the models are looked
for in the folder `models` of that data root, as the table says, and no longer
in the checkout. If they were installed in the checkout, also set
`VALIDATION_MODEL_ROOT` to its folder `data\models`.

### Representative local data

The current catalog identifies locally provisioned examples used by the module
and Napari guides:

| Use | Dataset key | Relative path |
| --- | --- | --- |
| SEG and BUD diagnostic movie | `new_branch_validation` | `MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158/movie.tif` |
| TRACK semantic skeleton | `new_branch_validation` | `23.11.24 221NG overnight 30s Roper_movie-2_515/skeleton/skel_stack.tif` |
| AGE full-length movie | `age_validation_real` | `class_I/23.11.23 221NG overnight 30s Roper_movie-1/movie_dt60s_ij_sift.tif` |

`new_branch_validation` provides the 11-frame diagnostic movie and the TRACK
example. AGE needs at least 64 frames, so its widget offers the ten full-length
movies in `age_validation_real`. See
[Napari example data](BRANCH_NAPARI_EXAMPLE_DATA.md) for the provenance
and selection of these catalogued files.

### CUT benchmark data

The loop-opening benchmark of CUT is scored on 19 frames. They are archived in
the [Zenodo record](../README.md#zenodo-record) as
`zenodo_branch_data_cut_20261211_e114bcce.zip` (0.7 MB). Unzip it and move the
content of its `data` folder into the `data` folder of the checkout, as for
the other data ZIPs. This command then scores the three sets of opened
skeletons the ZIP holds against its ground truth. It loads no model and takes
under a minute:

```powershell
python -m branch.cut evaluate --dataset skeleton_loop --ground-truth mask `
  --structure age_default=neuron_structure_age_default `
  --structure maps_2024=neuron_structure_age --skeleton trees=trees
```

To leave the ZIP where it was extracted, add `--data-root` with the path of
its `data` folder. The section
[The WMAE](../src/branch/cut/README.md#the-wmae) of the CUT guide says what the
three sets are, what the score measures, and gives the values.

### Pretrained models

BRANCH uses stable aliases for registry-pinned safetensors artifacts:

| Alias | Use |
| --- | --- |
| `seg-default` | Membrane/skeleton SEG inference |
| `seg-soma-default` | Separate 2025 soma inference through the public soma API and integrated Napari widget |
| `bud-default` | Historical-profile BUD inference |
| `age-default` | AGE inference with the promoted historical runtime |

The four models come as the one snapshot ZIP of the
[Zenodo record](../README.md#zenodo-record).
Install them from the downloaded ZIP, without extracting it:

```powershell
python -m branch.models import-snapshot C:\downloads\zenodo_branch_models_20261029_838a9345.zip
python -m branch.models verify seg-default
python -m branch.models verify seg-soma-default
python -m branch.models verify bud-default
python -m branch.models verify age-default
```

`import-snapshot` checks every file of the ZIP against its `SHA256SUMS.txt`
and every model against the registry pinned in
[`config/model_registry.json`](../config/model_registry.json), then installs each
model into the content-addressed cache through the same staging and
verification path as a download would use. A model that is already installed
is reported as `already_present`; a cached file that disagrees with the
registry is quarantined and the import stops. Use `--model-root` or
`VALIDATION_MODEL_ROOT` to fill a cache elsewhere, and `--alias` to install a
subset. See the
[model registry guide](BRANCH_MODEL_REGISTRY.md#installing-from-a-zenodo-model-snapshot).

`branch.models` also manages the local model cache:

```powershell
python -m branch.models list
python -m branch.models where seg-default
python -m branch.models verify seg-default
python -m branch.models inspect seg-default
```

When a model is missing, SEG, BUD, AGE and the Napari widgets say how to
install it: `python -m branch.models download-snapshot`, which downloads the
models ZIP of the Zenodo record, checks it against its published checksums
and installs the four models, or the **Get models...** button of the widgets,
which does the same. An interrupted download is kept and resumed. A ZIP
downloaded by hand is installed with `import-snapshot`. The command
`python -m branch.models fetch` stops before
any download, since the registry carries no download URL. Every model is verified
against the registry's hashes before use. Loading a legacy `.pth` checkpoint
executes pickled code, so load only checkpoints from a trusted source.

The SEG command of the README's [CLI](../README.md#cli) section selects
`seg-default`; `seg-soma-default` is a separate
public soma model. BUD and AGE select `bud-default` and `age-default` with
`--artifact`. Napari selects all applicable canonical aliases by default.

## Napari widgets

In Napari, open `Plugins` and choose one of the exact registered widgets:

- `BRANCH.SEG + TRACK — Inference`
- `BRANCH.BUD — Inference`
- `BRANCH.AGE — Inference`
- `BRANCH.TOT — Overall dynamics`

Select or load a movie, check its model status, choose a frame range, and run.
The plugin downloads nothing by itself: its **Get models...** button, shown
when a model is missing, downloads and installs the models when pressed. The
first three widgets run one module each;
BRANCH.TOT
runs the ticked stages (SEG, TRACK, BUD, AGE) on one movie and shows them
together as the picture of supplementary Movie S9: the membrane in grey, local
branch age in viridis, branch bases as orange diamonds, tip track ids, and new
branches as magenta outlines.

The optional plugin is a thin integration layer over the public SEG, TRACK,
BUD, and AGE APIs and, for the TOT picture, over `branch.presentation`, the
compositor shared with the supplementary-movie tool; every result comes from
the same code as the CLIs. CUT has no widget: it runs from the command line.

| Widget | Minimum input | Required model aliases |
| --- | --- | --- |
| SEG + TRACK | Membrane grayscale `TYX` movie with at least 2 frames | `seg-default` and `seg-soma-default`; TRACK has no model |
| BUD | Membrane grayscale `TYX` movie with at least 2 frames | `bud-default` |
| AGE | Membrane grayscale `TYX` movie with at least 64 frames | `age-default` |
| TOT | Membrane grayscale `TYX` movie with at least 64 frames when AGE is ticked, else 2 | the canonical aliases of the ticked stages |

The widgets provide frame-range selection, progress, cancellation, provenance,
and staged automatic outputs below
`data/outputs/napari/<seg|bud|age|tot>/<movie-layer-name>/<movie-layer-name>__<UTC-run>/`
or the configured
`VALIDATION_OUTPUT_ROOT` equivalent. Startup examples are the catalogued local
files of [Representative local data](#representative-local-data).

Each widget has an **Inference device** choice under Advanced configuration:
Automatic (the default), CPU, or GPU when PyTorch sees an NVIDIA card. The
card is first checked with a real computation, once per napari session.
Automatic uses the card only when that check passes and the installed PyTorch
build is one of those compared with the reference (2.5.1+cu121, 2.14.1+cu130,
and the conda-forge build 2.13.0 for CUDA 13.0); otherwise it uses the
processor and the widget says why, in orange. GPU forces the card whenever it
computes. After a run that failed on the card, the widget offers **Run again
on the CPU**. When a card is present and the installed PyTorch computes on the
processor only, the widget says so and gives the way to install a build for
the card. **Copy diagnostics** puts a description of the installation on
the clipboard, for a bug report.

The SEG + TRACK widget displays topology and trajectories, and saves the tip
and basis trajectories, in pixels and frames, in the subfolder `track` of its
run; the calibrated
branch-dynamics series come from the TRACK CLI, which takes each movie's frame
interval, spatial calibration, and minimum persistence.
The TOT widget saves its results by default: the picture
as a TIFF in the supplementary-movie format, the tip and basis trajectories in
TRACK's table format, the new-branch events in BUD's event format, and a run
manifest. The tick box sits in its default view, under the Advanced
configuration section; a disk-space alert appears under it, in orange, only
when a save nears the free space on the output disk. Every widget shows its
RAM estimate only when a run needs more than a fifth of the available RAM. The
dense stage results are saved by their own widgets. See the
[Napari operator guide](../src/branch_napari/README.md) for details.
