<h1 align="center"><img src="BRANCH_logo_081226_v23.svg" alt="BRANCH" width="600"></h1>

*Branch Reconstruction, Association, Nascence, Chronology and Hierarchy — an analysis pipeline for 2D time-lapse images of branching networks*

![BRANCH.TOT in napari: the overall-dynamics dock on a time-lapse movie of a Drosophila dendritic arbor](BRANCH_Tot_quickintro.gif)

[![standard-readme compliant](https://img.shields.io/badge/readme%20style-standard-brightgreen.svg?style=flat-square)](https://github.com/RichardLitt/standard-readme)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab?style=flat-square&logo=python&logoColor=white)](https://docs.python.org/3.10/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![napari plugin](https://img.shields.io/badge/napari-plugin-blueviolet?style=flat-square)](https://napari.org)
[![scikit-image](https://img.shields.io/badge/scikit--image-image%20analysis-5c8dbc?style=flat-square)](https://scikit-image.org)
[![Conda environment](https://img.shields.io/badge/Conda-environment-44a833?style=flat-square&logo=anaconda&logoColor=white)](https://docs.conda.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

Segment, track, detect new branches, estimate local age and open loops in 2D time-lapse images of branching networks.

**BRANCH** is a method for analysing 2D time-lapse images of branching
networks. It was developed for Drosophila dendritic-arbor data and
provides separate workflows for segmentation, topology-aware tracking,
nascent-branch detection, local-age estimation, and loop opening. The Python
distribution is named `branch-method` and the import package `branch`.

The repository packages BRANCH version `1.0.0`: the five scientific modules
SEG, TRACK, BUD, AGE and CUT, and a napari plugin that runs the first four.
The pretrained models of SEG, BUD and AGE, their training and validation data,
the TRACK benchmark and the supplementary movies are archived in the
[Zenodo record](#zenodo-record).

## Table of Contents

- [Install](#install)
  - [Updating an existing installation](#updating-an-existing-installation)
  - [Dependencies](#dependencies)
  - [PyTorch build and graphics card](#pytorch-build-and-graphics-card)
  - [Data, pretrained models, and outputs](#data-pretrained-models-and-outputs)
- [Usage](#usage)
  - [Check a fresh installation](#check-a-fresh-installation)
  - [CLI](#cli)
  - [Napari](#napari)
  - [Python](#python)
  - [Tutorials](#tutorials)
- [Repository map](#repository-map)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Citation](#citation)
- [API](#api)
- [Maintainers](#maintainers)
- [Contributing](#contributing)
- [License](#license)

## Install

This section installs BRANCH and its napari plugin on a computer that has
neither. It was written and tested on Windows 11 with Anaconda, on Python 3.10
(the environment pins it; the reference environment runs 3.10.20).

It requires:

- [Git](https://git-scm.com/downloads), to download the code;
- a [Conda installation](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html),
  to create the Python environment: Anaconda, Miniconda or
  [Miniforge](https://github.com/conda-forge/miniforge);
- about 6 GB of free disk space for the environment (2.4 GB without a
  graphics-card build of PyTorch, 4 to 6 GB with one).

You may also want:

- an NVIDIA graphics card. BRANCH runs without one, on the processor, but
  full-size SEG, BUD and AGE movies are best run on a graphics card;
- the pretrained models (2.4 GB) and the datasets of the
  [Zenodo record](#zenodo-record) (about 49 GB in all). Neither is needed to
  install BRANCH or to open the plugin; the models are needed to run SEG, BUD
  and AGE.

> **New to Conda or to the command line?** A Conda *environment* is a folder
> that holds the Python and the packages of one project, apart from the rest of
> the computer. [`docs/BRANCH_ENVIRONMENT.md`](docs/BRANCH_ENVIRONMENT.md) goes
> through the same installation more slowly, with what each command should
> print and what to do when it does not.

**Step 1. Open a terminal in which Conda works.** On Windows, open **Anaconda
PowerShell Prompt** from the Start menu; it comes with Anaconda and Miniconda.
Any other terminal in which the `conda` command works will do for this
installation. Check that Conda answers:

```powershell
conda --version
```

It prints a version number, for example `conda 4.12.0`.

**Step 2. Download the code.**

```powershell
git clone --recurse-submodules https://github.com/JFRupprecht-OM/BRANCH.git
cd BRANCH/BRANCH_v1
```

This creates a folder `BRANCH` inside the current folder. The code is in
`BRANCH/BRANCH_v1`, and every command below is typed from there.

**Step 3. Create the environment.**

```powershell
conda env create --file environment.yml
```

This creates a Conda environment named `branch` and installs in it Python 3.10,
BRANCH, and everything BRANCH uses, napari included: 2.4 GB in all. It took
about twelve minutes on the reference computer. Conda ends by printing how to
activate the environment. If it answers instead that `branch` already exists, see
[Updating an existing installation](#updating-an-existing-installation).

**Step 4. Activate the environment.**

```powershell
conda activate branch
```

The prompt now starts with `(branch)`. BRANCH exists only inside this
environment: type this command again in every new terminal before using BRANCH.

**Step 5. With an NVIDIA graphics card, install the PyTorch build for it.**
Skip this step on a computer without one. PyTorch is the library that runs the
neural networks of SEG, BUD and AGE, and it comes in one build per generation
of graphics cards. The command `nvidia-smi` prints the name of the card and the
version of its driver. Each build is a download of 2 to 2.5 GB.

For a card up to the RTX 40 series, install the reference build:

```powershell
python -m pip install --force-reinstall --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

For an RTX 50-series or other Blackwell card, which the reference build cannot
drive, install this build instead:

```powershell
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
```

[PyTorch build and graphics card](#pytorch-build-and-graphics-card) says how
the two builds differ and how closely their results agree.

**Step 6. Check that it worked.**

```powershell
python -c "import branch; print(branch.__version__)"
napari
```

The first command prints `1.0.0`. The second opens a napari window, whose
`Plugins` menu lists the four BRANCH entries described under
[Napari](#napari). Close the window to return to the terminal.

With a graphics card, also check that PyTorch can compute on it:

```powershell
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.cuda.is_available())"
python -c "import torch; print((torch.zeros(1, device='cuda') + 1).item())"
```

The first line prints the versions and whether PyTorch sees a CUDA card;
`False` means that BRANCH will compute on the processor. `True` does not prove
that the installed build can drive the card, so run the second line when the
first prints `True`: it does one computation on the card and prints `1.0`. A
CUDA error at this point means that the installed build does not support the
card.

**Step 7. For the tutorials only, register the Jupyter kernel.**

```powershell
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
```

The notebooks listed under [Tutorials](#tutorials) run on this kernel.

**Next steps.** BRANCH is now installed, without models or data.
[Data, pretrained models, and outputs](#data-pretrained-models-and-outputs)
says how to get them from the Zenodo record.
[Check a fresh installation](#check-a-fresh-installation) lists commands that
work before that, and [CLI](#cli) gives one example per module.

### Updating an existing installation

After a change of `environment.yml` or `pyproject.toml`, for example after
`git pull`, update the environment in place:

```powershell
conda env update --name branch --file environment.yml --prune
conda activate branch
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
```

The installation-contract test confirms the environment; it ends with `OK`:

```powershell
python -m unittest tests.shared.test_environment -v
```

### Dependencies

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
(see the comments in [`pyproject.toml`](pyproject.toml)); `numba` and
`llvmlite`, which compile the path code of `skan`, are pinned with them to the
validated versions.
The plugin is verified with napari 0.6.6. The `napari` extra holds `napari`
below 0.8, the last series that installs on Python 3.10, and the `scipy` pin
keeps it at 0.6.6, because napari 0.7 needs scipy 1.14 or newer.

### PyTorch build and graphics card

CPU is the default device of the inference CLIs; TRACK itself is model-free.
Full-size SEG, BUD, and AGE movies are best run on a compatible GPU.
`environment.yml` installs PyTorch 2.5.1 from PyPI, which on Windows is a CPU
build. The CUDA build to install over it depends on the graphics card:

| NVIDIA graphics card | Build to install | How |
| --- | --- | --- |
| CUDA compute capability 5.0 to 9.0, that is up to the RTX 40 series; validated on the Quadro RTX 5000 of the reference environment only | `torch 2.5.1+cu121`, `torchvision 0.20.1+cu121`: the reference build | the first command of step 5 of [Install](#install) |
| RTX 50 series and other Blackwell cards (compute capability 12.0) | `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`: the newer build | the second command of step 5, in place of the first |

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
examples of the [CLI](#cli) section: SEG, BUD and AGE with `--device cuda`
(AGE on the first 73 frames of its movie), and TRACK:

| Card | SEG and BUD probabilities | AGE | Segmentation masks, skeletons, TRACK tables |
| --- | --- | --- | --- |
| Quadro RTX 5000 (Windows) | within 4e-7 | about 3e-6 frame on average, 1e-4 frame at most | identical |
| RTX PRO 6000 Blackwell (Linux), with `NVIDIA_TF32_OVERRIDE=0` | within 4e-6 | within 2e-5 frame on average | identical |

The outputs are close to the reference ones but not bitwise equal. On the
Quadro RTX 5000 the test suite gave the same result with both builds.

**Reduced precision (TF32).** On cards from the RTX 30 series on, PyTorch
computes convolutions in a reduced-precision mode by default; BRANCH does not
change that setting. The Blackwell comparison above was run with the
environment variable `NVIDIA_TF32_OVERRIDE` set to `0` before starting Python
(`$env:NVIDIA_TF32_OVERRIDE = '0'` in PowerShell), which is NVIDIA's switch to
disable the mode. Neither the effect of the mode on BRANCH outputs nor that of
the switch has been measured, with either build. The Quadro RTX 5000 has no
such mode.

For any other case, pick a build with the official
[PyTorch Start Locally selector](https://pytorch.org/get-started/locally/);
no other build has been compared with the reference on Windows. Step 6 of
[Install](#install) checks that the installed build can compute on the card.

### Data, pretrained models, and outputs

> Datasets and pretrained models come from the [Zenodo record](#zenodo-record)
> and live in the Git-ignored `data/` folder; the source checkout is code only.
> TRACK needs no model, only a semantic skeleton label stack.

#### Path configuration

Logical dataset keys are declared in [`config/datasets.json`](config/datasets.json)
and resolved by `branch.shared.paths`. The supported resolution order is:

| Resource | Resolution priority |
| --- | --- |
| Datasets | Explicit `--data-root`, then `VALIDATION_DATA_ROOT`, then repository-local `data/` |
| Registered model cache | Explicit `--model-root`, then `VALIDATION_MODEL_ROOT`, then `VALIDATION_DATA_ROOT/models`, then repository-local `data/models/` |
| Normal outputs | Explicit output flags, then `VALIDATION_OUTPUT_ROOT`, then repository-local `data/outputs/` |

Normal resolved outputs belong below
`data/outputs/<workflow>/<dataset-key>/` or the configured equivalent, never in
an input dataset. These PowerShell assignments affect only the current shell
session; replace the example paths with absolute paths on the local system:

```powershell
$env:VALIDATION_DATA_ROOT = 'C:\absolute\path\to\branch-data'
$env:VALIDATION_MODEL_ROOT = 'C:\absolute\path\to\branch-models'
$env:VALIDATION_OUTPUT_ROOT = 'C:\absolute\path\to\branch-outputs'
```

#### Representative local data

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
[Napari example data](docs/BRANCH_NAPARI_EXAMPLE_DATA.md) for the provenance
and selection of these catalogued files.

#### Zenodo record

The four models, the retraining data, the TRACK benchmark, the real AGE
validation set and the supplementary movies are archived in one Zenodo record,
DOI [10.5281/zenodo.23762033](https://doi.org/10.5281/zenodo.23762033),
licensed CC BY-NC 4.0 (the u-track code inside the TRACK bundle keeps its GPL
v3 licence). The record is in preparation; the DOI resolves once it is
published. The record holds eight ZIP files, about
49 GB in all. Every ZIP unpacks to one top-level folder with `README.md`,
`LICENSE` and a `SHA256SUMS.txt` that lists every other file.

| File | Size | Contents | Use |
| --- | --- | --- | --- |
| `zenodo_branch_models_20261029_838a9345.zip` | 2.4 GB | the four promoted models `seg-default`, `seg-soma-default`, `bud-default` and `age-default`: safetensors, release record, runtime specification and model card each | `python -m branch.models import-snapshot` (next section) |
| `zenodo_branch_data_seg_20261029_1b87051e.zip` | 0.4 GB | SEG data: `membrane_training`, `skeletonization_training`, the `skeleton_loop` topology fixture, the delivered skeleton and soma training sets and the legacy scripts | data root |
| `zenodo_branch_data_bud_20261029_5c422c3a.zip` | 0.9 GB | BUD data: `new_branch_training` (198 pairs), the `new_branch_validation` files read by `branch.bud campaign`, and the 2026-07-24 campaign manifest and splits | data root |
| `zenodo_branch_data_age_20261029_527ce180.zip` | 26.4 GB | AGE data: `age_training` (132 train and 33 test pairs) with the legacy run's parameters, loss curve and commands | data root |
| `zenodo_branch_data_age_real_20261029_92fe688f.zip` | 12.3 GB | `age_validation_real`: ten real movies (five class I, five class IV), their sparse ground-truth age and the packaged legacy predictions | data root |
| `zenodo_branch_data_track_20261029_0f630beb.zip` | 0.1 GB | TRACK benchmark t1-20250921: ten simulated movies, BRANCH and u-track results and metrics, the vendored u-track, and the sealed run records | benchmark of record |
| `zenodo_branch_supplementary_movies_20261112_5fc58036.zip` | 6.1 GB | the 24 supplementary movies, S1 to S9 in publication numbering, as TIFF stacks with their provenance records | view in Fiji or napari |
| `zenodo_branch_supplementary_movies_avi_20261112_acc3762b.zip` | 0.2 GB | the nine supplementary movies S1 to S9 as playable AVI files (H.264), each joining the two recordings of its kind, with time stamp, scale bar and, for S7 to S9, the age colour scale | play in a video player |

A large download occasionally arrives incomplete. The models ZIP is checked
automatically when you install it (next section). To check any other ZIP, run
this command in PowerShell, with the path of your downloaded file:

```powershell
Get-FileHash C:\downloads\zenodo_branch_data_seg_20261029_1b87051e.zip -Algorithm MD5
```

Compare the code it prints with the one shown next to the file name on the
Zenodo record page, after `md5:`. If the two are the same (upper or lower case
does not matter), the download is complete; if they differ, download the file
again.

The `seg`, `bud`, `age` and `age_real` ZIPs mirror the catalog's relative
paths under `<top folder>/data/`, so an extracted bundle is a data root: point
`--data-root` or `VALIDATION_DATA_ROOT` at that `data/` folder, and merge the
`data/` folders of several bundles into one to serve several modules. Each
ZIP's `README.md` says what it contains, how to verify it and what it can
retrain.

#### Pretrained models

BRANCH uses stable aliases for registry-pinned safetensors artifacts:

| Alias | Use |
| --- | --- |
| `seg-default` | Membrane/skeleton SEG inference |
| `seg-soma-default` | Separate 2025 soma inference through the public soma API and integrated Napari widget |
| `bud-default` | Historical-profile BUD inference |
| `age-default` | AGE inference with the promoted historical runtime |

The four models come as the one snapshot ZIP of the Zenodo record above.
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
[`config/model_registry.json`](config/model_registry.json), then installs each
model into the content-addressed cache through the same staging and
verification path as a download would use. A model that is already installed
is reported as `already_present`; a cached file that disagrees with the
registry is quarantined and the import stops. Use `--model-root` or
`VALIDATION_MODEL_ROOT` to fill a cache elsewhere, and `--alias` to install a
subset. See the
[model registry guide](docs/BRANCH_MODEL_REGISTRY.md#installing-from-a-zenodo-model-snapshot).

`branch.models` also manages the local model cache:

```powershell
python -m branch.models list
python -m branch.models where seg-default
python -m branch.models verify seg-default
python -m branch.models inspect seg-default
```

When a model is missing, SEG, BUD, AGE, and the Napari widgets name the
`python -m branch.models fetch ...` command; run `import-snapshot` in its
place, since the registry carries no download URL. Every model is verified
against the registry's hashes before use. Loading a legacy `.pth` checkpoint
executes pickled code, so load only checkpoints from a trusted source.

The SEG command below selects `seg-default`; `seg-soma-default` is a separate
public soma model. BUD and AGE select `bud-default` and `age-default` with
`--artifact`. Napari selects all applicable canonical aliases by default.

## Usage

### Check a fresh installation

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

### CLI

These examples run once the catalogued data and the models are installed. They
use the CPU; add `--device cuda` on a machine with a CUDA build of PyTorch.

SEG on the catalogued 11-frame diagnostic movie:

```powershell
$segBudMovie = 'MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158/movie.tif'
python -m branch.seg infer $segBudMovie `
  --dataset new_branch_validation --artifact seg-default `
  --threshold 0.3 --skeletonize --device cpu `
  --output-dir data/outputs/seg/readme-example
```

BUD on the same movie:

```powershell
$segBudMovie = 'MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158/movie.tif'
python -m branch.bud legacy-infer $segBudMovie `
  --dataset new_branch_validation --artifact bud-default --axes TYX `
  --margin 128 --device cpu `
  --output-dir data/outputs/bud/readme-example
```

`legacy-infer` writes the probability output; event extraction is a separate
downstream step. `--axes TYX` states the movie's axis order.

AGE on a locally provisioned movie long enough for its 64-frame window:

```powershell
$ageMovie = 'class_I/23.11.23 221NG overnight 30s Roper_movie-1/movie_dt60s_ij_sift.tif'
python -m branch.age infer $ageMovie `
  --dataset age_validation_real --artifact age-default --axes TYX `
  --device cpu --output data/outputs/age/readme-example
```

TRACK on the verified semantic-label-stack example:

```powershell
$trackStack = '23.11.24 221NG overnight 30s Roper_movie-2_515/skeleton/skel_stack.tif'
python -m branch.track track $trackStack `
  --dataset new_branch_validation --label-profile soma_marked_v1 `
  --frame-interval-s 30 --pixels-per-um 16 --min-time-points 3 `
  --output-dir data/outputs/track/readme-example
```

The TRACK values `30`, `16`, and `3` are this example's acquisition interval,
spatial calibration, and persistence threshold; set them for each movie. TRACK
expects semantic labels in `{0, 1, 2, 3}`; TRACK
[`preflight`](src/branch/track/README.md#verified-quick-start) and the
[`semantic_skeleton` input contract](src/branch/track/README.md#inputs) show
how to connect SEG output to TRACK.

CUT opens the loops of a skeleton at its least stable points. It reads a
skeleton label stack (`1` skeleton, `2` soma) and the two raw age maps that AGE
writes for it:

```powershell
python -m branch.age raw-maps movie.tif --artifact age-default --axes TYX `
  --device cuda --output data/outputs/age/readme-raw-maps
python -m branch.cut run --labels skel_stack.tif `
  --forward data/outputs/age/readme-raw-maps/age_64_forward.tif `
  --persistence data/outputs/age/readme-raw-maps/age_64_backward.tif `
  --output-dir data/outputs/cut/readme-example
```

The loop-opening score on the packaged `skeleton_loop` frames needs no model:

```powershell
python -m branch.cut evaluate --dataset skeleton_loop --ground-truth mask `
  --structure neuron_structure_age=neuron_structure_age --skeleton trees=trees
```

Use a new output directory for each run.

### Napari

The canonical environment includes the optional plugin dependencies:

```powershell
napari
```

In Napari, open `Plugins` and choose one of the exact registered widgets:

- `BRANCH.SEG + TRACK — Inference`
- `BRANCH.BUD — Inference`
- `BRANCH.AGE — Inference`
- `BRANCH.TOT — Overall dynamics`

Select or load a movie, check its model status, choose a frame range, and run;
the plugin performs no downloads. The first three widgets run one module each;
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
files above.

The SEG + TRACK widget displays topology and trajectories; the calibrated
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
[Napari operator guide](src/branch_napari/README.md) for details.

### Python

Import public functions from each package facade rather than internal modules or
CLI `main()` functions:

```python
from branch.seg import load_seg_artifact
from branch.track import track_sequence
from branch.bud import load_historical_bud_artifact
from branch.age import load_age_artifact
from branch.cut import cut_movie
```

### Tutorials

The active tutorial notebooks are:

1. [SEG minimal workflows](notebooks/01_segmentation_minimal_workflows.ipynb)
2. [BUD minimal workflows](notebooks/01_bud_minimal_workflows.ipynb)
3. [AGE minimal workflows](notebooks/01_age_minimal_workflows.ipynb)
4. [SEG code architecture](notebooks/02_segmentation_code_architecture.ipynb)
5. [BUD code architecture](notebooks/02_bud_code_architecture.ipynb)
6. [AGE code architecture](notebooks/02_age_code_architecture.ipynb)

All six run on the `Python 3 (BRANCH)` kernel and use the installed data and
models.

## Repository map

| Directory | Role |
| --- | --- |
| `src/branch/` | Canonical scientific packages |
| `src/branch_napari/` | Optional GUI integration |
| `config/` | Dataset, workflow, and model-registry configuration |
| `tools/` | Operator tools: supplementary-movie rendering, the Zenodo model snapshot and data bundles |
| `notebooks/` | Active tutorials |
| `tests/` | Executable scientific and interface contracts |
| `docs/` | Active operator and implementation guidance |
| `data/` | Local, Git-ignored inputs, models, and outputs |

## Testing and reproducibility

Run validation from the repository root in the activated `branch` environment:

```powershell
python -m unittest tests.shared.test_environment -v
python -m unittest discover -s tests -v
```

Tests that need local data, models, a GPU, the BUD oracle, the Napari examples,
or the TRACK corpus skip when those are absent; the module guides say which
datasets each needs.

Registry-pinned safetensors are hash-verified on every load. Scientific inputs
are treated as read-only, normal outputs use dedicated run directories, and
module result manifests record configuration, provenance, shapes, and hashes as
applicable.

## Citation

Please cite the BRANCH bioRxiv preprint. The bracketed fields are filled in
once the preprint is posted.

> Marc-Eric Perrin, Yan Plotze, Claire Bertet, Maximilien Courgeon, Thomas
> Lecuit, and Jean-François Rupprecht. *Inference of Dendrite Dynamics: the
> BRANCH suite.* bioRxiv. [BIORXIV VERSION OR POSTING DATE]. [BIORXIV DOI].
> [BIORXIV URL].

```bibtex
@article{PerrinBRANCHbioRxiv,
  author = {Perrin, Marc-Eric and Plotze, Yan and Bertet, Claire and Courgeon, Maximilien and Lecuit, Thomas and Rupprecht, Jean-François},
  title = {Inference of Dendrite Dynamics: the {BRANCH} suite},
  journal = {bioRxiv},
  year = {[BIORXIV POSTING YEAR]},
  doi = {[BIORXIV DOI]},
  url = {[BIORXIV URL]},
  note = {[BIORXIV VERSION OR POSTING DATE]}
}
```

## API

The public API is the five package facades shown under [Python](#python). The
package guides are authoritative for module-specific inputs, schemas, metrics,
and APIs:

- [Project environment](docs/BRANCH_ENVIRONMENT.md)
- [Model registry and local cache](docs/BRANCH_MODEL_REGISTRY.md)
- [Napari example-data provenance](docs/BRANCH_NAPARI_EXAMPLE_DATA.md)
- [SEG guide](src/branch/seg/README.md)
- [TRACK guide](src/branch/track/README.md)
- [BUD guide](src/branch/bud/README.md)
- [AGE guide](src/branch/age/README.md)
- [CUT guide](src/branch/cut/README.md)
- [Napari operator guide](src/branch_napari/README.md)

## Maintainers

- [@JFRupprecht-OM](https://github.com/JFRupprecht-OM)
- [@MarcEricP](https://github.com/MarcEricP)

## Contributing

Questions and bug reports are welcome through this repository's issue tracker.
Pull requests are not accepted.

## License

BRANCH uses the [MIT License](LICENSE).

The u-track code distributed in the TRACK data bundle on Zenodo is GPL-3.0,
under its own license file.
