"""Quarantined one-model conversion orchestration.

This package is operational tooling, not an inference dependency or a security
boundary.  Unsafe legacy deserialization is confined to :mod:`worker`, which
must be invoked inside the approved disposable runner assembled by
:mod:`orchestrator`.
"""

from .mapping import MappingError, derive_mapping, map_legacy_key, map_state_dict
from .records import (
    AUTHORIZATION_SCHEMA,
    IMAGE_LOCK_SCHEMA,
    LOAD_CONSUMPTION_LEDGER_SCHEMA,
    LOAD_CONSUMPTION_RECEIPT_SCHEMA,
    RECIPE_SCHEMA,
    RecordError,
    load_authorization,
    load_consumption_ledger,
    load_consumption_receipt,
    load_image_lock,
    load_recipe,
)

__all__ = [
    "AUTHORIZATION_SCHEMA",
    "IMAGE_LOCK_SCHEMA",
    "LOAD_CONSUMPTION_LEDGER_SCHEMA",
    "LOAD_CONSUMPTION_RECEIPT_SCHEMA",
    "MappingError",
    "RECIPE_SCHEMA",
    "RecordError",
    "derive_mapping",
    "load_authorization",
    "load_consumption_ledger",
    "load_consumption_receipt",
    "load_image_lock",
    "load_recipe",
    "map_legacy_key",
    "map_state_dict",
]
