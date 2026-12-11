"""Loop opening of dendritic skeletons at their least stable points.

Branch.Cut consumes a skeleton label stack and two age maps, and produces a
structure stack in which every cycle has been opened. It also scores opened
skeletons against a ground truth (the loop-opening WMAE). It does **not** segment
and it does not estimate ages: it imports neither ``branch.seg`` nor
``branch.age``, and the boundary with both is an array.

Exports are resolved lazily, so ``import branch.cut`` stays cheap and pulls in
neither networkx nor skan until a graph is built.
"""

from importlib import import_module

__all__ = [
    "CutConfig",
    "CutConfigError",
    "CutError",
    "CutFrameResult",
    "CutIOError",
    "CutMetricError",
    "CutMovieResult",
    "CutPoint",
    "CutSearch",
    "LegacyStability",
    "WmaeOptions",
    "compare_structures",
    "cut_frame",
    "cut_movie",
    "evaluate_open_cycles",
    "get_cut_points",
    "legacy_stability",
    "make_graph",
    "prepare_frame",
    "tip2tip_score",
    "to_graph",
    "write_cut_result",
]

_EXPORTS = {
    "CutConfig": ("branch.cut.config", "CutConfig"),
    "CutConfigError": ("branch.cut.config", "CutConfigError"),
    "CutError": ("branch.cut.contracts", "CutError"),
    "CutFrameResult": ("branch.cut.contracts", "CutFrameResult"),
    "CutIOError": ("branch.cut.io", "CutIOError"),
    "CutMetricError": ("branch.cut.metrics", "CutMetricError"),
    "CutMovieResult": ("branch.cut.contracts", "CutMovieResult"),
    "CutPoint": ("branch.cut.contracts", "CutPoint"),
    "CutSearch": ("branch.cut.cycles", "CutSearch"),
    "LegacyStability": ("branch.cut.stability", "LegacyStability"),
    "WmaeOptions": ("branch.cut.metrics", "WmaeOptions"),
    "compare_structures": ("branch.cut.evaluation", "compare_structures"),
    "cut_frame": ("branch.cut.pipeline", "cut_frame"),
    "cut_movie": ("branch.cut.pipeline", "cut_movie"),
    "evaluate_open_cycles": ("branch.cut.evaluation", "evaluate_open_cycles"),
    "get_cut_points": ("branch.cut.cycles", "get_cut_points"),
    "legacy_stability": ("branch.cut.stability", "legacy_stability"),
    "make_graph": ("branch.cut.cycles", "make_graph"),
    "prepare_frame": ("branch.cut.pipeline", "prepare_frame"),
    "tip2tip_score": ("branch.cut.graph", "tip2tip_score"),
    "to_graph": ("branch.cut.graph", "to_graph"),
    "write_cut_result": ("branch.cut.io", "write_cut_result"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'branch.cut' has no attribute {name!r}")
    module_name, attribute_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
