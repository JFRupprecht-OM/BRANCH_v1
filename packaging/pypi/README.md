# BRANCH

**BRANCH** (Branch Reconstruction, Association, Nascence, Chronology and
Hierarchy) is an analysis pipeline for 2D time-lapse images of branching
networks, developed for Drosophila dendritic-arbor data. Its five modules
segment the network (SEG), track its branch tips (TRACK), detect new branches
(BUD), estimate local age (AGE) and open the loops of the skeleton (CUT).

This package is BRANCH version 1.0.0 with its napari plugin. The method is
described in the [preprint](https://doi.org/10.64898/2026.12.11.773244); the
code, its documentation and the tutorials are in the
[BRANCH repository](https://github.com/JFRupprecht-OM/BRANCH_v1).

## Install

BRANCH needs Python 3.10 and a current `pip`. In a new environment, on a
computer with an NVIDIA graphics card, Windows or Linux:

```
python -m pip install --upgrade pip
python -m pip install "branch-method[napari]" --extra-index-url https://download.pytorch.org/whl/cu130
```

The end of the second line makes `pip` also look on PyTorch's own site, the
only place that holds the Windows build of PyTorch for NVIDIA cards. The card
needs an NVIDIA driver of the 580 series or later. Tested on Windows 11 with a
Quadro RTX 5000 and on Linux with an RTX PRO 6000 Blackwell.

Without an NVIDIA card, the second line is shorter, and BRANCH computes on the
processor, more slowly:

```
python -m pip install "branch-method[napari]"
```

The scientific libraries are installed at the exact versions the published
results were produced with, so use an environment made for BRANCH. Allow
about 2 GB of disk space without the build for a card, 4 to 7 GB with it, and
5 GB more for the pretrained models.

A conda-forge package is planned.

## First analysis

Type `napari`. The **Plugins** menu lists four BRANCH entries:

- **BRANCH.SEG + TRACK — Inference**: segmentation, then tip tracking;
- **BRANCH.BUD — Inference**: detection of new branches;
- **BRANCH.AGE — Inference**: local age of the branches;
- **BRANCH.TOT — Overall dynamics**: the stages above on one movie, in one picture.

In any of them:

1. **Get models...** downloads the four pretrained models (2.4 GB, once) from
   the [Zenodo record](https://doi.org/10.5281/zenodo.23762033) and checks
   them. They are distributed under
   [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
2. **Browse…** opens your movie, a grayscale time-lapse TIFF.
3. **Run** starts the analysis. The results appear as layers and are saved
   under `BRANCH/outputs` in your home folder; **Open results folder** shows
   them.

Under **Advanced configuration**, the inference device is Automatic: the
graphics card when it passes a test computation with a PyTorch build BRANCH
was measured with, the processor otherwise. The dock says which is used and
why; if a card is present and the installed PyTorch cannot use it, it gives
the line that installs one that can.

## Command line

Each module also runs from a terminal:

```
python -m branch.seg --help
python -m branch.bud --help
python -m branch.age --help
python -m branch.track --help
python -m branch.cut --help
```

The guide of each module is linked from the
[repository's front page](https://github.com/JFRupprecht-OM/BRANCH_v1#api).

## Reproducing the published results

The published results were produced with a reference environment, built from
a checkout of the repository. Its installation, the comparison of other
PyTorch builds and graphics cards with it, and the tests are described in the
[repository](https://github.com/JFRupprecht-OM/BRANCH_v1#install) and in its
[reference](https://github.com/JFRupprecht-OM/BRANCH_v1/blob/main/docs/BRANCH_REFERENCE.md).
Training and the release checks need that checkout.

## Citation

Please cite the BRANCH bioRxiv preprint:

> Marc-Eric Perrin, Yan Plotze, Claire Bertet, Maximilien Courgeon, Thomas
> Lecuit, and Jean-François Rupprecht. *Inference of Dendrite Dynamics: the
> BRANCH suite.* bioRxiv 2026.12.11.773244, version 1, posted 13 December
> 2026. <https://doi.org/10.64898/2026.12.11.773244>

The four models, the retraining data, the TRACK and CUT benchmarks, the real
AGE validation set and the supplementary movies are archived in one Zenodo
record, DOI [10.5281/zenodo.23762033](https://doi.org/10.5281/zenodo.23762033).

## License

The code of BRANCH is under the
[MIT License](https://github.com/JFRupprecht-OM/BRANCH_v1/blob/main/LICENSE).
The pretrained models are under CC BY-NC 4.0.

Questions and bug reports are welcome through the
[issue tracker](https://github.com/JFRupprecht-OM/BRANCH_v1/issues).
