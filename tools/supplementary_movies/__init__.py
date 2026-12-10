"""Audited, presentation-only supplementary-movie generation.

This package orchestrates public BRANCH APIs and renders their outputs over
membrane fluorescence.  It owns no scientific inference or tracking logic.
"""

from .catalog import (
    CatalogError,
    TrainingExclusionError,
    audit_catalog,
    load_catalog,
)

__all__ = [
    "CatalogError", "TrainingExclusionError", "audit_catalog", "load_catalog"
]
