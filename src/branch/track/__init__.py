"""Structure-aware tracking of dendritic branch tips and junctions.

Branch.Track consumes skeleton label stacks and produces tip and junction
trajectories. It does **not** segment, and it does not import ``branch.seg``:
``labels.semantic_skeleton`` converts a binary skeleton plus masks into the
labelled array this package expects, as a pure array function.

Exports are resolved lazily so ``import branch.track`` stays cheap and pulls in
neither networkx nor skan until a graph is actually built.
"""

from importlib import import_module

__all__ = [
    "BRANCH_SORT_KINDS",
    "BranchError",
    "Detection",
    "EvaluationError",
    "ExportError",
    "GRAPH_BUILDERS",
    "LabelError",
    "LabelProfile",
    "Link",
    "Observation",
    "PROVENANCE_UNKNOWN",
    "SequenceMetadata",
    "TrackConfig",
    "TrackCancelled",
    "TrackConfigError",
    "TrackIOError",
    "TrackOutputs",
    "TrackResult",
    "TrackedBranch",
    "Trajectory",
    "adapt_frame",
    "aggregate_track_metrics",
    "branch_length_series",
    "build_graph",
    "build_graphs",
    "complete_track_score",
    "draw_roots",
    "draw_tracks",
    "evaluate_tracks",
    "extract_detections",
    "flow_match",
    "generate_ground_truth_tracks",
    "link_score",
    "track_fraction_score",
    "track_id_mask",
    "link_bases",
    "link_tips",
    "render_artifacts",
    "track_movie",
    "read_track_result",
    "read_track_table",
    "reconstruct_branches",
    "select_branches",
    "semantic_skeleton",
    "sparse_age_from_branches",
    "sparse_age_stack",
    "track_graphs",
    "track_sequence",
    "validate_labels",
    "write_track_result",
    "write_track_table",
]

_EXPORTS = {
    "BRANCH_SORT_KINDS": ("branch.track.config", "BRANCH_SORT_KINDS"),
    "BranchError": ("branch.track.analysis.branches", "BranchError"),
    "Detection": ("branch.track.contracts", "Detection"),
    "EvaluationError": ("branch.track.reporting.evaluation", "EvaluationError"),
    "ExportError": ("branch.track.artifacts.export", "ExportError"),
    "GRAPH_BUILDERS": ("branch.track.config", "GRAPH_BUILDERS"),
    "LabelError": ("branch.track.labels", "LabelError"),
    "LabelProfile": ("branch.track.contracts", "LabelProfile"),
    "Link": ("branch.track.contracts", "Link"),
    "Observation": ("branch.track.contracts", "Observation"),
    "PROVENANCE_UNKNOWN": ("branch.track.config", "PROVENANCE_UNKNOWN"),
    "SequenceMetadata": ("branch.track.contracts", "SequenceMetadata"),
    "TrackConfig": ("branch.track.config", "TrackConfig"),
    "TrackCancelled": ("branch.track.pipeline", "TrackCancelled"),
    "TrackConfigError": ("branch.track.config", "TrackConfigError"),
    "TrackIOError": ("branch.track.artifacts.serialization", "TrackIOError"),
    "TrackOutputs": ("branch.track.pipeline", "TrackOutputs"),
    "TrackResult": ("branch.track.contracts", "TrackResult"),
    "TrackedBranch": ("branch.track.contracts", "TrackedBranch"),
    "Trajectory": ("branch.track.contracts", "Trajectory"),
    "adapt_frame": ("branch.track.labels", "adapt_frame"),
    "aggregate_track_metrics": ("branch.track.reporting.evaluation", "aggregate_track_metrics"),
    "branch_length_series": ("branch.track.analysis.dynamics", "branch_length_series"),
    "build_graph": ("branch.track.graph.construction", "build_graph"),
    "build_graphs": ("branch.track.graph.construction", "build_graphs"),
    "complete_track_score": ("branch.track.reporting.evaluation", "complete_track_score"),
    "draw_roots": ("branch.track.reporting.visualization", "draw_roots"),
    "draw_tracks": ("branch.track.reporting.visualization", "draw_tracks"),
    "evaluate_tracks": ("branch.track.reporting.evaluation", "evaluate_tracks"),
    "extract_detections": ("branch.track.graph.detection", "extract_detections"),
    "flow_match": ("branch.track.matching.assignment", "flow_match"),
    "generate_ground_truth_tracks": ("branch.track.reporting.evaluation",
                                     "generate_ground_truth_tracks"),
    "link_score": ("branch.track.reporting.evaluation", "link_score"),
    "track_fraction_score": ("branch.track.reporting.evaluation", "track_fraction_score"),
    "track_id_mask": ("branch.track.labels", "track_id_mask"),
    "link_bases": ("branch.track.matching.linking", "link_bases"),
    "link_tips": ("branch.track.matching.linking", "link_tips"),
    "render_artifacts": ("branch.track.reporting.visualization", "render_artifacts"),
    "track_movie": ("branch.track.pipeline", "track_movie"),
    "read_track_result": ("branch.track.artifacts.serialization", "read_track_result"),
    "read_track_table": ("branch.track.artifacts.serialization", "read_track_table"),
    "reconstruct_branches": ("branch.track.analysis.branches", "reconstruct_branches"),
    "select_branches": ("branch.track.analysis.branches", "select_branches"),
    "semantic_skeleton": ("branch.track.labels", "semantic_skeleton"),
    "sparse_age_from_branches": ("branch.track.artifacts.export", "sparse_age_from_branches"),
    "sparse_age_stack": ("branch.track.artifacts.export", "sparse_age_stack"),
    "track_graphs": ("branch.track.pipeline", "track_graphs"),
    "track_sequence": ("branch.track.pipeline", "track_sequence"),
    "validate_labels": ("branch.track.labels", "validate_labels"),
    "write_track_result": ("branch.track.artifacts.serialization", "write_track_result"),
    "write_track_table": ("branch.track.artifacts.serialization", "write_track_table"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'branch.track' has no attribute {name!r}")
    module_name, attribute_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
