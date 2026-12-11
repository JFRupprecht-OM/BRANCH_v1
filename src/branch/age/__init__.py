"""Independent local-age estimation for evolving dendritic structures."""

from importlib import import_module

__all__ = [
    "AgeConfig",
    "AgeInferenceCancelled",
    "AgeResult",
    "AgeSequenceMetadata",
    "estimate_age_movie",
    "estimate_age_window",
    "load_age_checkpoint",
    "load_age_artifact",
    "predict_historical_age_scalar",
    "write_age_result",
    "write_raw_scalar_maps",
]

_EXPORTS = {
    "AgeConfig": ("branch.age.config", "AgeConfig"),
    "AgeInferenceCancelled": ("branch.age.inference", "AgeInferenceCancelled"),
    "AgeResult": ("branch.age.contracts", "AgeResult"),
    "AgeSequenceMetadata": ("branch.age.contracts", "AgeSequenceMetadata"),
    "estimate_age_movie": ("branch.age.inference", "estimate_age_movie"),
    "estimate_age_window": ("branch.age.inference", "estimate_age_window"),
    "load_age_checkpoint": ("branch.age.checkpoints", "load_age_checkpoint"),
    "load_age_artifact": ("branch.age.portable", "load_age_artifact"),
    "predict_historical_age_scalar": ("branch.age.portable", "predict_historical_age_scalar"),
    "write_age_result": ("branch.age.io", "write_age_result"),
    "write_raw_scalar_maps": ("branch.age.raw_maps", "write_raw_scalar_maps"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'branch.age' has no attribute {name!r}")
    module_name, attribute_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
