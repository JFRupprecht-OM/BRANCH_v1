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
networks. It was developed for Drosophila dendritic-arbor data, and it answers
five questions about a movie of such a network, each with its own module:
where the network is (SEG), how each branch tip moves (TRACK), where a new
branch appears (BUD), how old each piece of branch is (AGE), and where the
loops of the skeleton must be opened (CUT). [Background](#background) says
what each module reads and writes.

The repository packages BRANCH version `1.0.0`: the five scientific modules
SEG, TRACK, BUD, AGE and CUT, and a napari plugin that runs the first four.
The pretrained models of SEG, BUD and AGE, their training and validation data,
the TRACK and CUT benchmarks and the supplementary movies are archived in the
[Zenodo record](#zenodo-record). The Python distribution is named
`branch-method` and the import package `branch`.

This page goes from an empty computer to a first result: [Install](#install),
then [Usage](#usage). What it leaves out is one link away, in the
[reference](docs/BRANCH_REFERENCE.md) and in the guide of each module, listed
under [API](#api).

## Table of Contents

- [Background](#background)
- [Install](#install)
  - [Updating an existing installation](#updating-an-existing-installation)
  - [Dependencies](#dependencies)
  - [PyTorch build and graphics card](#pytorch-build-and-graphics-card)
- [Usage](#usage)
  - [Get the pretrained models](#get-the-pretrained-models)
  - [Get an example movie](#get-an-example-movie)
  - [First run in napari](#first-run-in-napari)
  - [CLI](#cli)
  - [Your own movie](#your-own-movie)
  - [Python](#python)
  - [Tutorials](#tutorials)
- [Zenodo record](#zenodo-record)
- [Repository map](#repository-map)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Citation](#citation)
- [API](#api)
- [Maintainers](#maintainers)
- [Contributing](#contributing)
- [License](#license)

## Background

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
named in the last column: a file downloaded once, under
[Get the pretrained models](#get-the-pretrained-models). TRACK and CUT are
algorithms and need none.

A few words used in this page:

- **`TYX`**: the order of the axes in a movie file: time, then row, then
  column. BRANCH reads `TYX` movies.
- **Label stack**: a movie whose pixel values are names and not intensities,
  for example `1` on the skeleton and `2` on the soma.
- **Checkout**: the folder `BRANCH\BRANCH_v1` that step 2 of
  [Install](#install) downloads. Its folder `data` is where BRANCH looks for
  data and models and writes its results, unless you choose another place.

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
[First run in napari](#first-run-in-napari). Close the window to return to the
terminal.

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
[Usage](#usage) gets them from the Zenodo record, then runs BRANCH on an
example movie, in napari and from the command line.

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

Nothing is installed by hand except the PyTorch build of step 5:
`environment.yml` installs everything else into the one environment `branch`.
The array, image and graph libraries are pinned to the exact versions the
packaged results were validated with, so change the environment only through
`environment.yml`. The [reference](docs/BRANCH_REFERENCE.md#dependencies)
lists each pin and its reason.

### PyTorch build and graphics card

`environment.yml` installs PyTorch 2.5.1 from PyPI, which on Windows is a CPU
build: BRANCH then computes on the processor. Step 5 installs over it the
build for your graphics card:

| NVIDIA graphics card | Command of step 5 | Build |
| --- | --- | --- |
| Up to the RTX 40 series (validated on the Quadro RTX 5000 only) | the first | `torch 2.5.1+cu121`, `torchvision 0.20.1+cu121`: the reference build |
| RTX 50 series and other Blackwell cards | the second, in place of the first | `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`: the newer build |

Every packaged result was produced with the reference build, on a Quadro RTX
5000. The newer build was compared with it on two cards: its outputs are close
to the reference ones but not bitwise equal, and segmentation masks, skeletons
and TRACK tables are identical. On the Blackwell card the comparison was run
with the environment variable `NVIDIA_TF32_OVERRIDE` set to `0`. Step 6 checks
that the installed build can compute on your card. The
[reference](docs/BRANCH_REFERENCE.md#pytorch-build-and-graphics-card) gives
the numbers and their conditions, what that variable does, and what to do with
any other card.

## Usage

This section takes a fresh installation to a first result. It gets the
pretrained models and an example movie, runs BRANCH on that movie in napari and
from the command line, and then says what changes for your own movie.

Type every command in a terminal in which the `branch` environment is active
(step 4 of [Install](#install)), from the folder `BRANCH\BRANCH_v1`.

### Get the pretrained models

SEG, BUD and AGE each run a neural network. A **model** is the file that holds
a trained network, and BRANCH knows its four models by an alias: `seg-default`
and `seg-soma-default` for SEG (the arbor and the soma), `bud-default` for BUD
and `age-default` for AGE. TRACK and CUT need no model.

**Step 1. Download the models.** One ZIP file of the
[Zenodo record](#zenodo-record) holds the four models (2.4 GB). This command
downloads it into the current folder:

```powershell
curl.exe -L --fail -o zenodo_branch_models_20261029_838a9345.zip "https://zenodo.org/records/23762033/files/zenodo_branch_models_20261029_838a9345.zip?download=1"
```

It shows its progress while it runs. `curl.exe` comes with Windows 10 and 11;
on Linux or macOS, write `curl`. The download took three and a half minutes on
the reference laptop's connection. If it stops before the end, type the
command again with `-C -` after `curl.exe`: it resumes where it stopped. The
file can also be downloaded from the page of the record, in a browser. Do not
unzip it.

**Step 2. Install them.** Give the path of the downloaded file:

```powershell
python -m branch.models import-snapshot zenodo_branch_models_20261029_838a9345.zip
```

This checks every file of the ZIP, then installs the four models in the
folder `data\models` of the checkout. It prints one entry per model, each
with `"status": "installed"`; a model that is already installed is reported
as `already_present`. It took 25 seconds on the reference laptop. The ZIP is
no longer needed after that: you can delete it.

**Step 3. Check that it worked.**

```powershell
python -m branch.models verify seg-default
```

It reads the installed model again and prints a short report, in which
`"integrity_verified"` is `true`. The same command checks the three other
aliases.

> **A message about `fetch`?** When a model is missing, SEG, BUD, AGE and the
> napari widgets name a command `python -m branch.models fetch ...`. Run
> `import-snapshot` in its place: the models are distributed only as the ZIP
> of step 1.

More: the [reference](docs/BRANCH_REFERENCE.md#pretrained-models) says how the
models are checked and how to list, locate or move them.

### Get an example movie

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

**Step 1. Download the ZIP.** The command is that of the models, with the name
of the file in its two places. For the first ZIP:

```powershell
curl.exe -L --fail -o zenodo_branch_data_bud_20261029_5c422c3a.zip "https://zenodo.org/records/23762033/files/zenodo_branch_data_bud_20261029_5c422c3a.zip?download=1"
```

**Step 2. Check the download.** A large download occasionally arrives
incomplete. Run this command in PowerShell, with the path of your downloaded
file:

```powershell
Get-FileHash zenodo_branch_data_bud_20261029_5c422c3a.zip -Algorithm MD5
```

Compare the code it prints with the one shown next to the file name on the
Zenodo record page, after `md5:`. If the two are the same (upper or lower case
does not matter), the download is complete; if they differ, download the file
again. The models ZIP needs no such check: `import-snapshot` checks it.

**Step 3. Unzip it, and move its data into the checkout.** The ZIP unpacks to
one folder, `zenodo_branch_data_bud_20261029`, which holds a folder `data`.
Move the content of that `data` folder into `BRANCH\BRANCH_v1\data`, where
BRANCH looks for its example movies. The `data` folders of several ZIPs merge
there.

**Step 4. Check that it worked.**

```powershell
Test-Path "data\transfer_13144390_files_f3836b6e\new_branches_v2_validation\new_branches_v2\MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1_158\movie.tif"
```

It prints `True`: the example movie is where BRANCH expects it.

> **Data on another disk?** BRANCH can read its data and models, and write its
> results, elsewhere than in the checkout, through an option of each command
> or a variable set in the terminal. The models are then looked for beside the
> data, unless you say otherwise:
> [Path configuration](docs/BRANCH_REFERENCE.md#path-configuration) gives the
> rules.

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
button, a line reads "Ready for inference." If the **Model** line shows a
`fetch` command instead, the models are not installed: go back to
[Get the pretrained models](#get-the-pretrained-models).

**Step 3. Press Run.** The **Frame range** is already `0-10`, the eleven
frames of the example. A progress bar follows the run, and **Cancel** stops it.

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

The plugin performs no downloads, and every result comes from the same code as
the command line. CUT has no widget: it runs from the command line.

More: the [Napari operator guide](src/branch_napari/README.md), and the
[reference](docs/BRANCH_REFERENCE.md#napari-widgets) for what each widget
needs and where it saves.

### CLI

Each module has its own command, `python -m branch.<module>`; followed by
`--help`, it lists what the module can do. The examples below run on the
example movies. They use the processor (`--device cpu`); on a computer with
the graphics-card build of step 5 of [Install](#install), write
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

The *minimal workflows* notebooks are the beginner path: they inspect the
data, run a model and evaluate its output, one cell at a time. The *code
architecture* notebooks explain how the code of a module is organised and
where it can be extended. Step 7 of [Install](#install) registers the kernel.

## Zenodo record

The four models, the retraining data, the TRACK and CUT benchmarks, the real
AGE validation set and the supplementary movies are archived in one Zenodo
record, DOI [10.5281/zenodo.23762033](https://doi.org/10.5281/zenodo.23762033),
licensed CC BY-NC 4.0 (the u-track code inside the TRACK bundle keeps its GPL
v3 licence).

The record holds nine ZIP files, about 49 GB in all. To run BRANCH you need
one of them, the models (2.4 GB:
[Get the pretrained models](#get-the-pretrained-models)); the examples of this
page need one or two more (0.9 GB and 12.3 GB:
[Get an example movie](#get-an-example-movie)). The others hold the data the
networks were trained on, the TRACK and CUT benchmarks and the supplementary
movies.

Every ZIP unpacks to one top-level folder with `README.md`, `LICENSE` and a
`SHA256SUMS.txt` that lists every other file. Each ZIP's `README.md` says what
it contains, how to verify it and what it can retrain.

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
