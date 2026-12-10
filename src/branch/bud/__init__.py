"""Independent detection of nascent lateral dendritic branches."""

from importlib import import_module

__all__ = [
    "AuxiliaryMasks",
    "BudConfig",
    "BudInferenceCancelled",
    "BudEvent",
    "BudPredictor",
    "BudResult",
    "SequenceMetadata",
    "detect_buds",
    "tile_unit_count",
    "evaluate_events",
    "extract_events",
    "HistoricalBudPredictor",
    "HistoricalResNet50Bud",
    "load_historical_bud_artifact",
    "predict_historical_bud_probabilities",
    "load_bud_checkpoint",
]

_EXPORTS = {
    "AuxiliaryMasks": ("branch.bud.contracts", "AuxiliaryMasks"),
    "BudConfig": ("branch.bud.config", "BudConfig"),
    "BudInferenceCancelled": ("branch.bud.inference", "BudInferenceCancelled"),
    "BudEvent": ("branch.bud.contracts", "BudEvent"),
    "BudPredictor": ("branch.bud.checkpoints", "BudPredictor"),
    "BudResult": ("branch.bud.contracts", "BudResult"),
    "SequenceMetadata": ("branch.bud.contracts", "SequenceMetadata"),
    "detect_buds": ("branch.bud.inference", "detect_buds"),
    "tile_unit_count": ("branch.bud.inference", "tile_unit_count"),
    "evaluate_events": ("branch.bud.evaluation", "evaluate_events"),
    "extract_events": ("branch.bud.postprocessing", "extract_events"),
    "HistoricalBudPredictor": ("branch.bud.historical", "HistoricalBudPredictor"),
    "HistoricalResNet50Bud": ("branch.bud.historical", "HistoricalResNet50Bud"),
    "load_historical_bud_artifact": ("branch.bud.historical", "load_historical_bud_artifact"),
    "predict_historical_bud_probabilities": ("branch.bud.historical", "predict_historical_bud_probabilities"),
    "load_bud_checkpoint": ("branch.bud.checkpoints", "load_bud_checkpoint"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'branch.bud' has no attribute {name!r}")
    module_name, attribute_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
