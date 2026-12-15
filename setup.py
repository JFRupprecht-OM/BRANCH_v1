'''Compatibility shim for editable installs with pre-PEP-660 pip.

Kept in step with pyproject.toml on purpose: a stale duplicate here can produce
different metadata under older pip, and in particular can silently omit the
Napari extra, entry point, and package data, leaving the plugin undiscoverable
in a built distribution.
'''

import os
import shutil

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py as _build_py

HERE = os.path.dirname(os.path.abspath(__file__))

# The page shown by the package index; see pyproject.toml.
with open(os.path.join(HERE, 'packaging', 'pypi', 'README.md'), encoding='utf-8') as _handle:
    LONG_DESCRIPTION = _handle.read()

# The files an installed package needs at run time. config/ stays their single
# source; the build copies them into the wheel as branch/_resources/ and
# MANIFEST.in puts them in the source archive. The same list is in
# src/branch/locations.py (RUNTIME_RESOURCES); tests/shared/test_resources.py
# checks that the lists agree.
RUNTIME_RESOURCES = (
    'datasets.json',
    'datasets.schema.json',
    'model_registry.json',
    'model_releases/mep_20260727_age_weighted_resnet50_v1.json',
    'model_releases/mep_20260727_age_weighted_resnet50_v1_historical_runtime_20261028.json',
    'model_releases/mep_20260727_bud_historical_resnet50_v1.json',
    'model_releases/mep_20260727_seg_skeleton_resnet50_v1.json',
    'model_releases/mep_20260727_seg_soma_2025_resnet50_v1.json',
)


class build_py(_build_py):
    '''Copy the runtime resources from config/ into the built package, byte for byte.

    An editable install is left alone: there the checkout's config/ is read
    directly (see branch.locations).
    '''

    def _resource_pairs(self):
        target = os.path.join(self.build_lib, 'branch', '_resources')
        return [
            (os.path.join(HERE, 'config', *name.split('/')), os.path.join(target, *name.split('/')))
            for name in RUNTIME_RESOURCES
        ]

    def run(self):
        super().run()
        if getattr(self, 'editable_mode', False):
            return
        for source, destination in self._resource_pairs():
            if not os.path.isfile(source):
                raise FileNotFoundError(
                    'runtime resource missing from the source tree: ' + source
                )
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copyfile(source, destination)

    def get_outputs(self, *args, **kwargs):
        outputs = list(super().get_outputs(*args, **kwargs))
        if not getattr(self, 'editable_mode', False):
            outputs.extend(destination for _, destination in self._resource_pairs())
        return outputs


setup(
    name='branch-method',
    version='1.0.0',
    description='Conservative, modular implementation of the BRANCH method',
    license='MIT',
    author='The BRANCH authors',
    long_description=LONG_DESCRIPTION,
    long_description_content_type='text/markdown',
    project_urls={
        'Repository': 'https://github.com/JFRupprecht-OM/BRANCH_v1',
        'Issues': 'https://github.com/JFRupprecht-OM/BRANCH_v1/issues',
        'Preprint': 'https://doi.org/10.64898/2026.12.11.773244',
        'Models and data': 'https://doi.org/10.5281/zenodo.23762033',
    },
    package_dir={'': 'src'},
    packages=find_packages('src'),
    package_data={'branch_napari': ['napari.yaml']},
    include_package_data=True,
    cmdclass={'build_py': build_py},
    python_requires='>=3.10,<3.11',
    # networkx and skan are pinned exactly, not bounded: branch.track's cost
    # truncation manufactures ties and the network simplex picks an arbitrary
    # optimum among them, so the tracks depend on both versions. See
    # pyproject.toml and docs/BRANCH_TRACK_IMPLEMENTATION_PLAN.md sections 0.5, C.10.
    # numpy, scipy, scikit-image and tifffile are pinned to the validated
    # versions; torch is bounded to the versions BRANCH was run with and pinned
    # in environment.yml. See pyproject.toml.
    install_requires=[
        'numpy==1.26.4',
        'scipy==1.11.4',
        'scikit-image==0.22.0',
        'tifffile==2024.9.20',
        'torch>=2.5.1,<2.15',
        'torchvision>=0.20.1,<=0.29.1',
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
