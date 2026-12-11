'''Compatibility shim for editable installs with pre-PEP-660 pip.

Kept in step with pyproject.toml on purpose: a stale duplicate here can produce
different metadata under older pip, and in particular can silently omit the
Napari extra, entry point, and package data, leaving the plugin undiscoverable
in a built distribution.
'''

from setuptools import find_packages, setup


setup(
    name='branch-method',
    version='1.0.0',
    description='Conservative, modular implementation of the BRANCH method',
    package_dir={'': 'src'},
    packages=find_packages('src'),
    package_data={'branch_napari': ['napari.yaml']},
    include_package_data=True,
    python_requires='>=3.10',
    # networkx and skan are pinned exactly, not bounded: branch.track's cost
    # truncation manufactures ties and the network simplex picks an arbitrary
    # optimum among them, so the tracks depend on both versions. See
    # pyproject.toml and docs/BRANCH_TRACK_IMPLEMENTATION_PLAN.md sections 0.5, C.10.
    # numpy, scipy, scikit-image and tifffile are pinned to the validated
    # versions; torch is pinned in environment.yml only. See pyproject.toml.
    install_requires=[
        'numpy==1.26.4',
        'scipy==1.11.4',
        'scikit-image==0.22.0',
        'tifffile==2024.9.20',
        'torch',
        'torchvision',
        'safetensors==0.8.0',
        'networkx==3.4.2',
        'skan==0.13.1',
        'numba==0.66.0',
        'llvmlite==0.48.0',
    ],
    extras_require={
        'tutorials': ['ipykernel', 'jupyterlab', 'matplotlib', 'nbclient', 'nbformat'],
        # See pyproject.toml for why scipy is pinned and napari capped below 0.8.
        'napari': [
            'napari>=0.5,<0.8',
            'npe2>=0.7',
            'qtpy>=2.3',
            'PyQt5>=5.15',
            'scipy==1.11.4',
        ],
    },
    entry_points={'napari.manifest': ['branch-method = branch_napari:napari.yaml']},
)
