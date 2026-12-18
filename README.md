<p align="center"><img src="BRANCH_logo_081226_v23.svg" alt="BRANCH" width="67.4%"></p>

<p align="center"><img src="BRANCH_Tot_quickintro.gif" alt="BRANCH.TOT in napari: the overall-dynamics dock on a time-lapse movie of a Drosophila dendritic arbor" width="100%"></p>

[![standard-readme compliant](https://img.shields.io/badge/readme%20style-standard-brightgreen.svg?style=flat-square)](https://github.com/RichardLitt/standard-readme)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab?style=flat-square&logo=python&logoColor=white)](https://docs.python.org/3.10/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![napari plugin](https://img.shields.io/badge/napari-plugin-blueviolet?style=flat-square)](https://napari.org)
[![scikit-image](https://img.shields.io/badge/scikit--image-image%20analysis-5c8dbc?style=flat-square)](https://scikit-image.org)
[![Conda environment](https://img.shields.io/badge/Conda-environment-44a833?style=flat-square&logo=anaconda&logoColor=white)](https://docs.conda.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

**BRANCH** (Branch Reconstruction, Association, Nascence, Chronology and
Hierarchy) is an analysis pipeline for 2D time-lapse images of branching
networks, developed for Drosophila dendritic-arbor data. Its five modules
segment the network (SEG), track its branch tips (TRACK), detect new branches
(BUD), estimate local age (AGE) and open the loops of the skeleton (CUT).
[More information on the BRANCH data workflow](#more-information-on-the-branch-data-workflow) says what each
module reads and writes.

The repository packages BRANCH version `1.0.0`, with a napari plugin.
Pretrained models, experimental data and benchmarks are archived in the
[Zenodo record](#zenodo-record); see also the
[preprint](https://doi.org/10.64898/2026.12.11.773244).

This page goes from an empty computer to a first result: [Install](#install),
then [Usage](#usage). What it leaves out is one link away, in the
[reference](docs/BRANCH_REFERENCE.md) and in the guide of each module, listed
under [API](#api).

## Table of Contents

- [Install](#install)
  - [Install from PyPI](#install-with-pip)
  - [Reference installation from GitHub](#reference-installation)
    - [Verify the installation](#verify-the-installation)
    - [Updating an existing installation](#updating-an-existing-installation)
    - [Dependencies](#dependencies)
- [Usage](#usage)
  - [Default: download all pretrained models and data](#get-the-pretrained-models)
  - [Advanced option](#targeted-downloads)
  - [First run in napari](#first-run-in-napari)
  - [CLI](#cli)
  - [Your own movie](#your-own-movie)
  - [Tutorials](#tutorials)
- [More information on the BRANCH data workflow](#more-information-on-the-branch-data-workflow)
- [Repository map](#repository-map)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Citation](#citation)
- [API](#api)
- [Maintainers](#maintainers)
- [Contributing](#contributing)
- [License](#license)

## Install

BRANCH installs in two ways; open the one you need.

<details open>
<summary><h3><a id="install-with-pip"></a>Install from PyPI</h3></summary>

Recommended to analyse your own movies in napari; it takes a few minutes.
BRANCH is on [PyPI](https://pypi.org/project/branch-method/) under the name
`branch-method`. It needs Python 3.10 and a current `pip`; the two blocks
below start from a
[Conda installation](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html).
Paste the one for your computer, Windows or Linux.

<details open>
<summary><b>NVIDIA GPU</b> (recommended for faster analysis)</summary>

```powershell
conda create --yes --name branch-env python=3.10
conda activate branch-env
python -m pip install --upgrade pip
python -m pip install "branch-method[napari]" --extra-index-url https://download.pytorch.org/whl/cu130
```

The end of the last line makes `pip` also look on PyTorch's own site, the
only place that holds the Windows build of PyTorch for NVIDIA cards. The card
needs an NVIDIA driver of the 580 series or later. Tested on Windows 11 with a
Quadro RTX 5000 and on Linux with an RTX PRO 6000 Blackwell. The installation
takes 4 GB of disk space on Windows and 6.4 GB on Linux.

</details>

<details>
<summary><b>CPU</b> (without an NVIDIA graphics card)</summary>

```powershell
conda create --yes --name branch-env python=3.10
conda activate branch-env
python -m pip install --upgrade pip
python -m pip install "branch-method[napari]"
```

BRANCH then computes on the processor, more slowly. The installation takes
1.6 GB of disk space on Windows. On Linux it takes 6.4 GB: this line installs
the build for cards there too.

</details>

Then type `napari`. In its `Plugins` menu, open a BRANCH widget, press
**Get models...**, open your movie with **Browse…** and press **Run**;
[First run in napari](#first-run-in-napari) describes the four widgets.
The pretrained models take 2.4 GB of disk space, and twice that while they
are being installed. Models and results are kept in the folder `BRANCH` of
your home folder. In every new terminal, type `conda activate branch-env`
first.

A conda-forge package is planned.

</details>

<details>
<summary><h3><a id="reference-installation"></a>Reference installation from GitHub</h3></summary>

For scientific reproducibility, the tutorials and development: the published
results were produced with this installation, and the rest of this page is
written for it (example movies, command-line examples, tutorials, tests).

You need [Git](https://git-scm.com/downloads), a
[Conda installation](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html)
(Anaconda, Miniconda or [Miniforge](https://github.com/conda-forge/miniforge))
and about 6 GB of free disk space (8 GB on Linux with the Blackwell build).
If the `branch` environment already exists, see
[Updating an existing installation](#updating-an-existing-installation).

<a id="pytorch-build-and-graphics-card"></a>An NVIDIA graphics card is
strongly recommended for SEG, BUD and AGE; `nvidia-smi` names yours and its
driver version. The block below installs the reference PyTorch build, for
cards up to the RTX 40 series (validated on a Quadro RTX 5000 only). Change
its fifth line in three cases:

- **RTX 50-series and other Blackwell cards**, which the reference build
  cannot drive: use the Blackwell replacement below. It needs an NVIDIA
  driver of the 580 series or later.
- **No NVIDIA card**: leave the line out; BRANCH computes on the processor.
- **Linux, card up to the RTX 40 series**: leave the line out; no such card
  was tested under Linux. `environment.yml` already installs a CUDA 12.4
  build of PyTorch 2.5.1 there, not compared with the reference. The
  reference line installs over it but leaves five mismatched CUDA libraries,
  which `python -m pip check` reports.

Paste the block into **Anaconda PowerShell Prompt** on Windows 11, where
these commands were tested, or into a Linux terminal in which Conda works. A
failed line does not stop the next ones, and the two `python` lines change
whichever Python is active: when in doubt, paste the first four lines, check
that the prompt starts with `(branch)`, then paste the last two.

```powershell
git clone --recurse-submodules https://github.com/JFRupprecht-OM/BRANCH.git
cd BRANCH/BRANCH_v1
conda env create --file environment.yml
conda activate branch
python -m pip install --force-reinstall --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
```

**Blackwell replacement.** Type it in place of the fifth line, as written:
without `--no-deps`, so that its dependencies follow its version.

```powershell
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
```

The block downloads the code into the folder `BRANCH\BRANCH_v1`, the
**checkout**, creates the Conda environment `branch` (Python 3.10, BRANCH,
napari) and registers the Jupyter kernel of the [Tutorials](#tutorials):
about twelve minutes on the reference computer, then a PyTorch download of 2
to 2.5 GB on Windows. In every new terminal, type `conda activate branch` first;
[Usage](#usage) then gets the models and data.

Every packaged result was produced with the reference build. On the Quadro
RTX 5000, the Blackwell build gave identical segmentation masks, skeletons
and TRACK tables, and SEG, BUD and AGE outputs close to the reference ones
but not bitwise equal. On an RTX PRO 6000 Blackwell it gave the same
agreement with `NVIDIA_TF32_OVERRIDE` set to `0`, which disables a
reduced-precision mode that PyTorch uses by default from the RTX 30 series
on. With that default mode, which BRANCH leaves on, the segmentation mask
differed in 30 pixels of 15.4 million and the skeleton in 50, AGE differed
by 0.012 frame on average, and the TRACK tables stayed identical. The
[reference](docs/BRANCH_REFERENCE.md#pytorch-build-and-graphics-card) gives
the numbers, their conditions and what to do with any other card.

#### Verify the installation

No models or data are needed. Type these lines with the `branch` environment
active:

```powershell
python -c "import branch, torch, torchvision; print(branch.__version__); print(torch.__version__, torchvision.__version__); print(torch.cuda.is_available())"
python -c "import torch; print((torch.zeros(1, device='cuda') + 1).item()) if torch.cuda.is_available() else print('CUDA check skipped')"
napari
```

The first line prints `1.0.0`, the PyTorch and torchvision versions (ending
in `+cu121` for the reference build, `+cu130` for the Blackwell one), then
whether PyTorch sees a card. `True` does not prove that the build can drive
it, so the second line computes on the card and prints `1.0`. Without a card,
expect `False` and `CUDA check skipped`. With a card, those two answers or a
CUDA error mean a wrong build or driver: see the
[reference](docs/BRANCH_REFERENCE.md#pytorch-build-and-graphics-card).
`napari` opens a window whose `Plugins` menu lists the
[four BRANCH entries](#first-run-in-napari); close it to return to the
terminal. Other failures:
[troubleshooting](docs/BRANCH_ENVIRONMENT.md#troubleshooting).

#### Updating an existing installation

After a change of `environment.yml` or `pyproject.toml`, for example after
`git pull`, type from `BRANCH/BRANCH_v1`:

```powershell
conda env update --name branch --file environment.yml --prune
conda activate branch
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
```

`environment.yml` pins `torch==2.5.1` and `torchvision==0.20.1`, so the update
replaces the Blackwell build: type the Blackwell line again. Then
[verify the installation](#verify-the-installation); if it no longer reports
your build, type your PyTorch line again.

The installation-contract test checks the other pinned libraries, not the
PyTorch build; it ends with `OK`:

```powershell
python -m unittest tests.shared.test_environment -v
```

#### Dependencies

Nothing is installed by hand except the PyTorch line of [Install](#install):
`environment.yml` installs everything else into the one environment `branch`.
The array, image and graph libraries are pinned to the exact versions the
packaged results were validated with, so change the environment only through
`environment.yml`. The [reference](docs/BRANCH_REFERENCE.md#dependencies)
lists each pin and its reason.

</details>

## Usage

This section takes a fresh installation to a first result. It gets the
pretrained models and an example movie, runs BRANCH on that movie in napari and
from the command line, and then says what changes for your own movie.

Type every command in a terminal in which the BRANCH environment is active:
`conda activate branch`, or `conda activate branch-env` after an
[installation from PyPI](#install-with-pip). The download block below works
from any folder; type the other commands from the folder `BRANCH\BRANCH_v1`.

<details open>
<summary><h3><a id="get-the-pretrained-models"></a><a id="get-an-example-movie"></a>Default: download all pretrained models and data</h3></summary>

One block gets everything this page uses from the
[Zenodo record](#zenodo-record): the four pretrained models, 26 short example
movies for SEG, BUD and TRACK, and ten full-length movies for AGE and the
napari widgets AGE and TOT.

**Space needed: 15.6 GB to download, 35 GB of free disk space.** Once the
block has finished, the two ZIP files it leaves in the data folder can be
deleted: 21 GB then stay in use.

Paste the block in PowerShell, on Windows 10 or 11, from any folder:

```powershell
python -m branch.models download-snapshot --remove-archive
$d = python -c "import json; from branch.locations import default_data_root as r; print(json.dumps(str(r())))" | ConvertFrom-Json; if ($d) { $z = "zenodo_branch_data_bud_20261029"; $f = "$d\${z}_5c422c3a.zip"; if ((Get-Item -LiteralPath $f -ErrorAction SilentlyContinue).Length -ne 884488642) { curl.exe -L --fail --create-dirs -C - -o $f "https://zenodo.org/records/23762033/files/${z}_5c422c3a.zip?download=1" }; if ((Get-FileHash -LiteralPath $f -Algorithm MD5 -ErrorAction SilentlyContinue).Hash -eq "6a1e3abc41615a11eaf76c5eb2a9d707") { & "$env:SystemRoot\System32\tar.exe" -xf $f -C $d --strip-components 2 "$z/data" }; Test-Path -LiteralPath "$d\transfer_13144390_files_f3836b6e\new_branches_v2_validation\new_branches_v2\MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158\movie.tif" }
$d = python -c "import json; from branch.locations import default_data_root as r; print(json.dumps(str(r())))" | ConvertFrom-Json; if ($d) { $z = "zenodo_branch_data_age_real_20261029"; $f = "$d\${z}_92fe688f.zip"; if ((Get-Item -LiteralPath $f -ErrorAction SilentlyContinue).Length -ne 12295732358) { curl.exe -L --fail --create-dirs -C - -o $f "https://zenodo.org/records/23762033/files/${z}_92fe688f.zip?download=1" }; if ((Get-FileHash -LiteralPath $f -Algorithm MD5 -ErrorAction SilentlyContinue).Hash -eq "2054b6050e4f2a7a5bf039924042de5d") { & "$env:SystemRoot\System32\tar.exe" -xf $f -C $d --strip-components 2 "$z/data" }; Test-Path -LiteralPath "$d\transfer_13144390_files_f3836b6e\clean_movies_1_min_age_article\clean_movies_1_min_age_article\class_I\23.11.23 221NG overnight 30s Roper_movie-1\movie_dt60s_ij_sift.tif" }
```

Each line works by itself, so their order does not matter. Each puts what it
gets where BRANCH looks for it: the folder `data` of the checkout for the
reference installation, the folder `BRANCH` of your home folder for an
installation from PyPI. The first line downloads the models, checks them and
installs them. The other two each download one data ZIP into that folder,
check it against its published MD5 code, unpack its data there and print
`True`. If a download stops before the end, paste its line again: it resumes
where it stopped, and a ZIP that is already complete is not downloaded again.
If a line prints `False` although its download ended, the ZIP is damaged:
delete it from that folder and paste the line again.

On Linux or macOS, or to download only a part of this, open **Advanced
option**.

</details>

<details>
<summary><h3><a id="targeted-downloads"></a>Advanced option</h3></summary>

The same downloads one at a time, each with its integrity check: the models
alone, or a single data ZIP.

#### The pretrained models only

SEG, BUD and AGE each run a neural network. A **model** is the file that holds
a trained network, and BRANCH knows its four models by an alias: `seg-default`
and `seg-soma-default` for SEG (the arbor and the soma), `bud-default` for BUD
and `age-default` for AGE. TRACK and CUT need no model.

**Step 1. Download and install the models.** One ZIP file of the
[Zenodo record](#zenodo-record) holds the four models (2.4 GB). This command
downloads it, checks it, installs the four models in the folder `data\models`
of the checkout (`BRANCH\models` of your home folder after an installation
from PyPI), then deletes the ZIP:

```powershell
python -m branch.models download-snapshot --remove-archive
```

It shows its progress while it runs, then prints one entry per model, each
with `"status": "installed"`; a model that is already installed is reported
as `already_present`. The download took three and a half minutes on the
reference laptop's connection, and the installation 25 seconds. If the
download stops before the end, type the command again: it resumes where it
stopped.

The file, `zenodo_branch_models_20261029_838a9345.zip`, can also be downloaded
from the page of the record, in a browser. Do not unzip it; install it with
`python -m branch.models import-snapshot` followed by its path.

**Step 2. Check that it worked.**

```powershell
python -m branch.models verify seg-default
```

It reads the installed model again and prints a short report, in which
`"integrity_verified"` is `true`. The same command checks the three other
aliases.

More: the [reference](docs/BRANCH_REFERENCE.md#pretrained-models) says how the
models are checked and how to list, locate or move them.

#### The example data, one ZIP at a time

The examples of this page run on movies of the [Zenodo record](#zenodo-record).
Download the data ZIP of what you want to try:

| To try | Download | Size |
| --- | --- | --- |
| SEG, BUD and TRACK | `zenodo_branch_data_bud_20261029_5c422c3a.zip` | 0.9 GB |
| AGE, and the napari widgets AGE and TOT | `zenodo_branch_data_age_real_20261029_92fe688f.zip` | 12.3 GB |

The examples of the first are 26 short movies of 11 frames, each with its
skeleton. The second holds ten full-length movies: AGE reads 64 frames at a
time, so 11 frames are too few for it. CUT has no packaged example: it needs
the skeleton and the movie of one full-length recording.

**Step 1. Download the ZIP.** This command downloads the first ZIP into the
current folder; for the second, write its name in the two places:

```powershell
curl.exe -L --fail -o zenodo_branch_data_bud_20261029_5c422c3a.zip "https://zenodo.org/records/23762033/files/zenodo_branch_data_bud_20261029_5c422c3a.zip?download=1"
```

It shows its progress while it runs. `curl.exe` comes with Windows 10 and 11;
on Linux or macOS, write `curl`. If the download stops before the end, type
the command again with `-C -` after `curl.exe`: it resumes where it stopped.
The file can also be downloaded from the page of the record, in a browser.

**Step 2. Check the download.** A large download occasionally arrives
incomplete. Run this command in PowerShell, with the path of your downloaded
file:

```powershell
Get-FileHash zenodo_branch_data_bud_20261029_5c422c3a.zip -Algorithm MD5
```

Compare the code it prints with the one shown next to the file name on the
Zenodo record page, after `md5:`. If the two are the same (upper or lower case
does not matter), the download is complete; if they differ, download the file
again. The models need no such check: their command checks its download.

**Step 3. Unzip it, and move its data where BRANCH looks for them.** The ZIP
unpacks to one folder, `zenodo_branch_data_bud_20261029`, which holds a
folder `data`. Move the content of that `data` folder into
`BRANCH\BRANCH_v1\data` for the reference installation, or into the folder
`BRANCH` of your home folder after an installation from PyPI. The `data`
folders of several ZIPs merge there.

**Step 4. Check that it worked.** From `BRANCH\BRANCH_v1`:

```powershell
Test-Path "data\transfer_13144390_files_f3836b6e\new_branches_v2_validation\new_branches_v2\MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158\movie.tif"
```

After an installation from PyPI, write `$HOME\BRANCH` in place of `data` at
the start of the path. It prints `True`: the example movie is where BRANCH
expects it.

> **Data on another disk?** BRANCH can read its data and models, and write its
> results, elsewhere than in the checkout, through an option of each command
> or a variable set in the terminal. The models are then looked for beside the
> data, unless you say otherwise:
> [Path configuration](docs/BRANCH_REFERENCE.md#path-configuration) gives the
> rules. The data lines of the default block do not follow that variable: for
> data elsewhere, use the steps above.

The other ZIP files of the [Zenodo record](#zenodo-record) (retraining data,
the TRACK and CUT benchmarks, the supplementary movies) download and check in
the same way; the
[reference](docs/BRANCH_REFERENCE.md#data-pretrained-models-and-outputs) and
the guide of each module say where their content goes.

</details>

### First run in napari

napari is an image viewer, and the BRANCH plugin adds four widgets to it. This
first run segments the example movie and tracks its branch tips, without
typing a command.

**Step 1. Open napari:**

```powershell
napari
```

**Step 2. Open a BRANCH widget.** In the `Plugins` menu, choose
`BRANCH.SEG + TRACK — Inference`. The widget opens with the 11-frame example
movie already loaded, and loads its two models by itself. Above the **Run**
button, a line reads "Ready for inference." If the **Model** line says that
the models are not installed, press **Get models...** in the widget: it does
what the first line of the [default block](#get-the-pretrained-models) does.

**Step 3. Press Run.** The **Frame range** is already `0-10`, the eleven
frames of the example. A progress bar follows the run, and **Cancel** stops it.
The widget computes on the graphics card when a test computation on it
succeeds and the installed PyTorch build is one BRANCH was compared with;
otherwise it computes on the processor and says why, in orange. **Advanced
configuration** holds the choice (Automatic, CPU or GPU).

**Step 4. Look at the result.** The results are added to the viewer as new
layers over the movie; the time slider under the image goes through the
frames. They are also saved, in a new folder for each run, below
`data\outputs\napari\seg\`.

The three other widgets work the same way:

- `BRANCH.BUD — Inference` detects new branches, on the same example movie;
- `BRANCH.AGE — Inference` estimates the local age. It needs a movie of at
  least 64 frames, and offers the ten full-length movies of the second data
  ZIP;
- `BRANCH.TOT — Overall dynamics` runs the ticked stages (SEG, TRACK, BUD,
  AGE) on one movie and shows them together: the membrane in grey, local
  branch age in viridis, branch bases as orange diamonds, tip track ids, and
  new branches as magenta outlines.

The plugin downloads nothing by itself: only **Get models...** does, when you
press it. Every result comes from the same code as the command line. CUT has
no widget: it runs from the command line.

More: the [Napari operator guide](src/branch_napari/README.md), and the
[reference](docs/BRANCH_REFERENCE.md#napari-widgets) for what each widget
needs and where it saves.

### CLI

Each module has its own command, `python -m branch.<module>`; followed by
`--help`, it lists what the module can do. The examples below run on the
example movies. They use the processor (`--device cpu`); on a computer with
a graphics-card build of PyTorch (see [Install](#install)), write
`--device cuda` instead. In every example, `--dataset` names the example data
in which the file is looked up, and `--output-dir` or `--output` names the
folder that receives the results. Use a new output directory for each run.

**SEG: where is the arbor?** On the 11-frame example movie:

```powershell
$segBudMovie = 'MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158/movie.tif'
python -m branch.seg infer $segBudMovie `
  --dataset new_branch_validation --artifact seg-default `
  --threshold 0.3 --skeletonize --device cpu `
  --output-dir data/outputs/seg/readme-example
```

`--artifact seg-default` chooses the model, `--threshold 0.3` turns its
probability map into a mask, and `--skeletonize` thins the mask into a
skeleton. The command ends with `SEG outputs written to ...` and writes three
TIFF files, each with one image per frame: `probability.tif`,
`binary_mask.tif` and `skeleton.tif`. Open them in napari, by dragging them
onto its window, or in Fiji. On the reference laptop the eleven frames took
about two and a half minutes on the processor, and 18 seconds on its graphics
card. More: the [SEG guide](src/branch/seg/README.md).

**BUD: where does a new branch appear?** On the same movie:

```powershell
$segBudMovie = 'MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158/movie.tif'
python -m branch.bud legacy-infer $segBudMovie `
  --dataset new_branch_validation --artifact bud-default --axes TYX `
  --margin 128 --device cpu `
  --output-dir data/outputs/bud/readme-example
```

`--axes TYX` states the movie's axis order. The command writes
`probability.tif`, with one image per pair of consecutive frames (ten for
this movie), and `run_manifest.json`, the record of the run. `legacy-infer`
writes the probability output; event extraction is a separate downstream
step. It took about six and a half minutes on the processor, and 27 seconds
on the graphics card. More: the [BUD guide](src/branch/bud/README.md).

**AGE: how old is each piece of branch?** On a full-length movie of the second
data ZIP:

```powershell
$ageMovie = 'class_I/23.11.23 221NG overnight 30s Roper_movie-1/movie_dt60s_ij_sift.tif'
python -m branch.age infer $ageMovie `
  --dataset age_validation_real --artifact age-default --axes TYX `
  --device cpu --output data/outputs/age/readme-example
```

AGE reads 64 frames at a time, so its result has 63 images fewer than the
movie: 395 for the 458 frames of this one, the first for frame 63. The command
writes `age_frames.tif`, the local age in frames, `validity_mask.tif`, which
says where that age is valid, three other stacks and the record of the run:
about 2.6 GB for this movie. The summary it prints ends with a list of
`warnings`: they recall the known limits of the model and what BRANCH could
not check in the file, and are not errors. It took 8 minutes on the graphics
card of the reference laptop. It was not timed on the processor, where SEG and
BUD are 8 to 14 times slower: write `--device cuda` when you can. More: the
[AGE guide](src/branch/age/README.md).

**TRACK: how does each tip move?** TRACK reads a skeleton, not a movie; the
example data hold one for each movie:

```powershell
$trackStack = '23.11.24 221NG overnight 30s Roper_movie-2_515/skeleton/skel_stack.tif'
python -m branch.track track $trackStack `
  --dataset new_branch_validation --label-profile soma_marked_v1 `
  --frame-interval-s 30 --pixels-per-um 16 --min-time-points 3 `
  --output-dir data/outputs/track/readme-example
```

The TRACK values `30`, `16`, and `3` are this example's acquisition interval,
spatial calibration, and persistence threshold; set them for each movie. In
about ten seconds, the command prints a summary (here 158 tip tracks, 297
branch-base tracks and 51 branches) and writes the track tables `tips.npz`
and `junctions.npz`, three label stacks to lay over the movie (`tips.tif`,
`roots.tif` and `tracked_trajectories.tif`), and one folder per branch with
its `length_over_time.csv`. TRACK expects semantic labels in `{0, 1, 2, 3}`;
TRACK [`preflight`](src/branch/track/README.md#verified-quick-start) and the
[`semantic_skeleton` input contract](src/branch/track/README.md#inputs) show
how to connect SEG output to TRACK. More: the
[TRACK guide](src/branch/track/README.md).

**CUT: where should a loop be opened?** CUT opens the loops of a skeleton at
its least stable points. It reads a skeleton label stack (`1` skeleton, `2`
soma) and the two raw age maps that AGE writes for the movie of the same
recording. With your own `movie.tif` and `skel_stack.tif`:

```powershell
python -m branch.age raw-maps movie.tif --artifact age-default --axes TYX `
  --device cuda --output data/outputs/age/readme-raw-maps
python -m branch.cut run --labels skel_stack.tif `
  --forward data/outputs/age/readme-raw-maps/age_64_forward.tif `
  --persistence data/outputs/age/readme-raw-maps/age_64_backward.tif `
  --output-dir data/outputs/cut/readme-example
```

The first command writes the two maps. The second writes
`neuron_structure.tif`, in which a pixel is `1` on the skeleton, `2` where a
loop was cut and `3` on a soma node, with the list of the cuts in `cuts.json`
and the record of the run in `manifest.json`. More: the
[CUT guide](src/branch/cut/README.md), which also gives the score that
compares loop-opening methods.

### Your own movie

BRANCH reads a movie that is a TIFF file of one grayscale channel, the
membrane signal, with time as its first axis (`TYX`): at least 2 frames for
SEG and BUD, at least 64 for AGE.

**From the command line**, give the path of your file in place of the example
path, and leave out `--dataset`:

```powershell
python -m branch.seg infer C:\movies\my_movie.tif `
  --artifact seg-default --threshold 0.3 --skeletonize --device cpu `
  --output-dir data/outputs/seg/my_movie
```

BUD and AGE ask you to state the axis order with `--axes TYX`: check it in
your file first, since a TIFF does not always say which axis is time. TRACK
needs the three values of its example for your movie: the acquisition
interval, the spatial calibration, and the persistence threshold.

**In napari**, the **Browse…** button of a widget's **Movie** row opens any
other TIFF.

BRANCH was developed for Drosophila dendritic-arbor data. The guide of each
module says what its model was validated on, and its known limits: read it
before measuring anything on another kind of image.

### Tutorials

The active tutorial notebooks are:

1. [SEG minimal workflows](notebooks/01_segmentation_minimal_workflows.ipynb)
2. [TRACK minimal workflows](notebooks/01_track_minimal_workflows.ipynb)
3. [BUD minimal workflows](notebooks/01_bud_minimal_workflows.ipynb)
4. [AGE minimal workflows](notebooks/01_age_minimal_workflows.ipynb)
5. [SEG code architecture](notebooks/02_segmentation_code_architecture.ipynb)
6. [BUD code architecture](notebooks/02_bud_code_architecture.ipynb)
7. [AGE code architecture](notebooks/02_age_code_architecture.ipynb)

All seven run on the `Python 3 (BRANCH)` kernel and use the installed data
and models. The *kernel* of a notebook is the Python that runs its code:
here, the Python of the `branch` environment. The last line of the command
block of [Install](#install) tells Jupyter where to find it, under that name.

The *minimal workflows* notebooks are the beginner path: they inspect the
data, run the module and evaluate its output, one cell at a time. The *code
architecture* notebooks explain how the code of a module is organised and
where it can be extended.

## More information on the BRANCH data workflow

BRANCH reads a **movie**: a 2D time-lapse recording stored as a grayscale TIFF
file, with one image, or **frame**, per time point. The movies it was developed
on show the membrane of a Drosophila dendritic arbor, the branched tree that a
neuron extends from its cell body, the **soma**.

Each module answers one question about the movie:

| Module | Question | Reads | Writes | Pretrained model |
| --- | --- | --- | --- | --- |
| SEG | Where is the arbor in each frame? | the movie | a probability map, the binary mask obtained by thresholding it, and the **skeleton**: the mask thinned to lines one pixel wide | `seg-default`, and `seg-soma-default` for the soma |
| TRACK | Which branch **tip** is which from one frame to the next, and how does the length of each branch change? | a skeleton in which the soma is marked | the trajectory of every tip and of every branch base, and the length of each branch over time | none |
| BUD | Where and when does a new branch appear? | the movie, two consecutive frames at a time | a probability map of new branches | `bud-default` |
| AGE | How long has each piece of branch been there? | the movie, 64 consecutive frames at a time | a map of the local age, in frames | `age-default` |
| CUT | A skeleton can close into loops, for instance where two branches touch. Where should each loop be opened? | a skeleton in which the soma is marked, and two maps written by AGE | the skeleton with its loops opened | none |

The modules are separate, and only some of them depend on another:

- **TRACK and CUT read a skeleton**, so SEG comes before them.
- **BUD and AGE read the movie itself** and need no other module.
- **CUT also needs AGE**: it opens each loop at its least stable point, which
  it reads from the two maps written by `python -m branch.age raw-maps`.

SEG, BUD and AGE each run a neural network, and need its **pretrained model**,
named in the last column: a file downloaded once, by the
[default block](#get-the-pretrained-models) of Usage. TRACK and CUT are
algorithms and need none.

A few words used in this page:

- **`TYX`**: the order of the axes in a movie file: time, then row, then
  column. BRANCH reads `TYX` movies.
- **Label stack**: a movie whose pixel values are names and not intensities,
  for example `1` on the skeleton and `2` on the soma.
- **Checkout**: the folder `BRANCH\BRANCH_v1` that [Install](#install)
  downloads. Its folder `data` is where BRANCH looks for data and models and
  writes its results, unless you choose another place.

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

Please cite the BRANCH bioRxiv preprint:

> Marc-Eric Perrin, Yan Plotze, Claire Bertet, Maximilien Courgeon, Thomas
> Lecuit, and Jean-François Rupprecht. *Inference of Dendrite Dynamics: the
> BRANCH suite.* bioRxiv 2026.12.11.773244, version 1, posted 13 December
> 2026. <https://doi.org/10.64898/2026.12.11.773244>

```bibtex
@article{PerrinBRANCHbioRxiv,
  author = {Perrin, Marc-Eric and Plotze, Yan and Bertet, Claire and Courgeon, Maximilien and Lecuit, Thomas and Rupprecht, Jean-François},
  title = {Inference of Dendrite Dynamics: the {BRANCH} suite},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.12.11.773244},
  url = {https://www.biorxiv.org/content/10.64898/2026.12.11.773244v1},
  note = {Version 1, posted 13 December 2026}
}
```

<a id="zenodo-record"></a>The four models, the retraining data, the TRACK and
CUT benchmarks, the real AGE validation set and the supplementary movies are
archived in one Zenodo record, DOI
[10.5281/zenodo.23762033](https://doi.org/10.5281/zenodo.23762033).

## API

To use BRANCH from your own Python code, import from the module itself, for
example `from branch.seg import load_seg_artifact`. The guide of each module
lists its functions, and is the reference for its inputs, file formats and
metrics:

- [Project environment](docs/BRANCH_ENVIRONMENT.md)
- [Reference: dependencies, PyTorch builds, paths, model cache, napari widgets](docs/BRANCH_REFERENCE.md)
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
