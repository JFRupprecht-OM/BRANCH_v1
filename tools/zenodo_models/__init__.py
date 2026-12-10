"""Zenodo snapshot of the promoted BRANCH models (decisions D33, D37, D44, D46).

``build`` writes the D46 folder as one reproducible ZIP from the verified
registry cache.  The PowerShell scripts beside this package move that ZIP to
and from a private, never-published Zenodo draft.  Installing a downloaded
snapshot is ``python -m branch.models import-snapshot``.
"""

from .build import PROMOTED_ALIASES, SnapshotBuildError, build_snapshot

__all__ = ["PROMOTED_ALIASES", "SnapshotBuildError", "build_snapshot"]
