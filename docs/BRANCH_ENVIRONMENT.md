# BRANCH project environment

The repository uses one Conda environment for every implemented BRANCH module,
test suite, command-line workflow, and notebook:

- Conda environment: `branch`
- Jupyter kernel: `branch`
- Jupyter display name: `Python 3 (BRANCH)`
- Definition: `environment.yml` at the repository root

Do not install project dependencies into Anaconda `base`, system Python, or
module-specific environments such as `branch-seg` or `branch-bud`.

## First-time setup on Windows

### 1. Open a Conda-enabled PowerShell

For a first project, open **Anaconda PowerShell Prompt** from the Windows Start
menu. Confirm that Conda is available:

```powershell
conda --version
```

If ordinary PowerShell cannot find `conda`, use Anaconda PowerShell Prompt. Do
not use base pip as a workaround.

### 2. Move to the repository root

Replace the example path with the location of the clone:

```powershell
cd C:\path\to\BRANCH\BRANCH_v1
Get-Location
Test-Path .\environment.yml
Test-Path .\pyproject.toml
```

Both `Test-Path` commands must print `True`.

### 3. Create the common environment

Run this once:

```powershell
conda env create --file environment.yml
```

This creates `branch` and installs the repository plus its tutorial
dependencies in editable mode. Nothing is installed into Anaconda base.

If Conda says that `branch` already exists, update it:

```powershell
conda env update --name branch --file environment.yml --prune
```

### 4. Activate and verify it

```powershell
conda activate branch
conda env list
python -c "import sys; print(sys.executable)"
python -m pip --version
```

The prompt should begin with `(branch)`. The `branch` row in `conda env list`
should contain `*`. Python and pip must point inside `envs\branch`, not `base`.

Verify the project and optional GPU support:

```powershell
python -c "import branch, torch; print(branch.__file__); print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

CUDA may be `False` on a CPU-only machine; lightweight BUD and SEG workflows
still support CPU execution. `True` does not prove that the installed PyTorch
build can drive the card: the README gives a check that computes on the card
under [Verify the installation](../README.md#verify-the-installation), and
the build to install for RTX 50-series and other Blackwell cards under
[Install](../README.md#install).

### 4b. What `environment.yml` installs

The Conda part takes Python and pip from the `conda-forge` channel only. The
entry `nodefaults` stops Conda from also querying the default channels of an
Anaconda or Miniconda installation, so the file behaves the same with Anaconda,
Miniconda and Miniforge. Everything else comes from PyPI through pip.

The pip section installs the checkout as `-e .[tutorials,napari]`, so a fresh
environment gets the notebook stack **and** the optional Napari plugin
(`src/branch_napari/`). `tests/shared/test_environment.py` asserts that exact
string, so it cannot drift silently.

The `napari` extra deliberately pins its resolve: `napari>=0.5,<0.8` because
releases from 0.8 need a Python newer than the 3.10 this project fixes, and
`scipy==1.11.4` because `scipy.ndimage.distance_transform_edt` produces the
packaged regression oracles and an unconstrained resolve moves it to 1.15.3.
Verified on 2026-07-25: napari 0.6.6, qtpy 2.4.3, PyQt5 5.15.11, with scipy
still 1.11.4 and torch still 2.5.1+cu121. The scipy pin also keeps napari at
0.6.6: napari 0.7 needs scipy 1.14 or newer.

The array and image libraries are pinned exactly as well: `numpy==1.26.4`,
`scipy==1.11.4`, `scikit-image==0.22.0` and `tifffile==2024.9.20` in
`pyproject.toml`, and `torch==2.5.1` with `torchvision==0.20.1` in
`environment.yml`. These are the versions the packaged results were validated
with. Without the pins, a fresh environment created in December 2026 received
scikit-image 0.25.2, tifffile 2025.5.10 and a newer PyTorch. `numba==0.66.0`
and `llvmlite==0.48.0` are pinned with `skan`, whose path code they compile.
`tests/shared/test_environment.py` checks the pins and the installed versions.

Napari is never a runtime dependency of `branch.seg` or `branch.bud`; a test
enforces that. If you want the smaller environment, install `-e .[tutorials]`
by hand and skip the plugin — but then `environment.yml` no longer describes
your environment.

### 5. Register the one Jupyter kernel

```powershell
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
```

`--user` creates a small Jupyter kernelspec in the user profile. It does not
install scientific packages into base. The kernelspec launches Python from the
active `branch` environment.

### 6. Start Jupyter

```powershell
python -m jupyter lab
```

Open a notebook and select **Kernel > Change Kernel > Python 3 (BRANCH)**. All
SEG and BUD notebooks use this kernel.

## Every later session

Do not recreate or reinstall the environment:

```powershell
cd C:\path\to\BRANCH\BRANCH_v1
conda activate branch
python -m jupyter lab
```

When finished, stop Jupyter with `Ctrl+C`, then run:

```powershell
conda deactivate
```

Deactivation does not delete the environment.

## Updating after dependency changes

When `environment.yml` or `pyproject.toml` changes:

```powershell
cd C:\path\to\BRANCH\BRANCH_v1
conda activate branch
conda env update --name branch --file environment.yml --prune
python -m ipykernel install --user --name branch --display-name "Python 3 (BRANCH)"
```

## Troubleshooting

- **`conda` is not recognized:** use Anaconda PowerShell Prompt.
- **The prompt says `(base)`:** run `conda activate branch` before Python, pip,
  tests, or Jupyter.
- **The notebook reports the wrong environment:** select `Python 3 (BRANCH)`
  and restart the kernel.
- **A package is missing:** update from `environment.yml`; do not install it
  manually into base.
- **The repository moved:** activate `branch`, run
  `python -m pip install -e ".[tutorials,napari]"`, and re-register the kernel.
  Use both extras — `".[tutorials]"` alone silently drops the Napari plugin.

The older `branch-seg` environment may remain as a rollback copy, but it is no
longer the documented or tested project environment.
