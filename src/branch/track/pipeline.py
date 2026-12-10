"""The end-to-end tracking run.

Graphs, then detections, then basis linking, then the basis mapping that anchors
the tip stage, then tip linking, then trajectories. Every stage lives in its own
module; this file only sequences them and records what it did.

``progress`` and ``should_cancel`` are threaded from the start, following
``branch.age``. SEG and BUD had to be retrofitted with those hooks when the
napari plugin arrived, which was avoidable; here a future widget is a
plugin-only change.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .analysis.branches import reconstruct_branches
from .config import TrackConfig
from .contracts import SequenceMetadata, TrackResult
from .graph.detection import basis_edges, basis_positions, extract_detections, of_kind
from .graph.paths import all_pairs_paths, coordinate_index
from .graph.construction import build_graph
from .matching.linking import basis_mapping, link_bases, link_tips
from .analysis.trajectories import build_trajectories, chain_matchings

#: Stage labels reported through ``progress``. Named so a caller can show them.
STAGES = ("graphs", "detections", "basis_linking", "tip_linking", "trajectories",
          "branches", "dynamics", "render")


class TrackCancelled(RuntimeError):
    """Raised when ``should_cancel`` returns True.

    Deliberately not ``TrackInferenceCancelled``, which is the house pattern for
    SEG, BUD and AGE. Branch.Track performs no inference -- it has no models and
    no checkpoints -- so that name would assert a boundary that does not exist.
    """


def _tick(progress: Optional[Callable], stage: str, done: int, total: int) -> None:
    if progress is not None:
        progress({"stage": stage, "completed": int(done), "total": int(total)})


def _check(should_cancel: Optional[Callable], stage: str) -> None:
    if should_cancel is not None and should_cancel():
        raise TrackCancelled(f"cancelled during {stage}; no output was written")


def track_graphs(
    graphs: Sequence,
    config: Optional[TrackConfig] = None,
    metadata: Optional[SequenceMetadata] = None,
    *,
    with_branches: bool = True,
    with_links: bool = True,
    progress: Optional[Callable] = None,
    should_cancel: Optional[Callable] = None,
) -> TrackResult:
    """Track a prepared sequence of graphs.

    This is ``branchtrack-copy``'s own entry contract -- graphs in, tracks out --
    preserved so a caller who already has graphs need not round-trip through an
    image.

    ``with_branches=False`` is the reference's ``--do_not_do_branch``: it stops
    after the trajectories, which is what a caller wanting only ``tips.npz`` and
    ``junctions.npz`` needs, and it is markedly cheaper.

    ``with_links=False`` drops the per-link diagnostics. They are read off the
    solved matrices and never fed back, so turning them off must leave every
    assignment identical -- which is exactly what
    ``test_ambiguity.py`` proves rather than assumes.
    """
    configuration = config or TrackConfig()
    frames = len(graphs)
    if frames == 0:
        raise ValueError("a movie needs at least one frame")

    sequence = metadata or SequenceMetadata(sequence_id="unnamed",
                                            frame_indices=list(range(frames)))

    detections, paths, indices = [], [], []
    for t, graph in enumerate(graphs):
        _check(should_cancel, "detections")
        detections.append(extract_detections(graph, t, configuration))
        paths.append(all_pairs_paths(graph))
        indices.append(coordinate_index(graph))
        _tick(progress, "detections", t + 1, frames)

    positions = [basis_positions(d) for d in detections]
    edges = [basis_edges(d) for d in detections]
    tips = [[d.node for d in of_kind(d_list, "tip")] for d_list in detections]

    if frames < 2:
        raise ValueError(
            f"tracking needs at least two frames to link between; got {frames}. "
            "Use `detect` if you only want the detections of a single frame.")

    _check(should_cancel, "basis_linking")
    basis_result = link_bases(positions, configuration, record_links=with_links)
    _tick(progress, "basis_linking", 1, 1)

    basis_ids = chain_matchings(basis_result.backward, [p.shape[0] for p in positions])
    basis_trajectories = build_trajectories(
        basis_ids, [of_kind(d, "basis") for d in detections], "basis")

    mappings = basis_mapping(basis_result.forward, edges)

    _check(should_cancel, "tip_linking")
    tip_result = link_tips(tips, mappings, paths, indices, graphs, configuration,
                           record_links=with_links)
    _tick(progress, "tip_linking", 1, 1)

    tip_ids = chain_matchings(tip_result.backward, [len(t) for t in tips])
    tip_trajectories = build_trajectories(
        tip_ids, [of_kind(d, "tip") for d in detections], "tip")
    _tick(progress, "trajectories", 1, 1)

    trajectories = basis_trajectories + tip_trajectories
    branches: List = []
    if with_branches:
        _check(should_cancel, "branches")
        branches = reconstruct_branches(trajectories, detections, paths, indices,
                                        configuration)
        _tick(progress, "branches", 1, 1)

    flat = [d for frame_detections in detections for d in frame_detections]
    result = TrackResult(
        metadata=sequence,
        detections=flat,
        links=basis_result.links + tip_result.links,
        trajectories=trajectories,
        branches=branches,
        run=_run_record(configuration, sequence, basis_result, tip_result, mappings,
                        detections, branches, with_branches),
    )
    return result


def track_sequence(
    stack: np.ndarray,
    config: Optional[TrackConfig] = None,
    metadata: Optional[SequenceMetadata] = None,
    *,
    frame_range: Optional[Sequence[int]] = None,
    with_branches: bool = True,
    with_links: bool = True,
    progress: Optional[Callable] = None,
    should_cancel: Optional[Callable] = None,
) -> TrackResult:
    """Track a ``(time, row, column)`` skeleton label stack.

    ``frame_range`` is an inclusive ``(first, last)`` pair. It is recorded in the
    run record because it **changes the answer**: the cost rescale takes its
    range over every frame pair in the movie, so a shorter range rescales
    differently and can link differently. Two runs over different ranges of the
    same movie are not comparable.

    Returns trajectories and branch *topology*. The length series and the
    rendered stacks need the raw labels and the resolved ``dx``/``dt``, so they
    come from :func:`track_movie`.
    """
    selected, graphs = prepare_sequence(stack, config, frame_range=frame_range,
                                        progress=progress, should_cancel=should_cancel)
    first = 0 if frame_range is None else int(frame_range[0])
    return _track_prepared(selected, graphs, stack.shape[0], first, config, metadata,
                           with_branches=with_branches, with_links=with_links,
                           progress=progress, should_cancel=should_cancel)


def prepare_sequence(
    stack: np.ndarray,
    config: Optional[TrackConfig] = None,
    *,
    frame_range: Optional[Sequence[int]] = None,
    progress: Optional[Callable] = None,
    should_cancel: Optional[Callable] = None,
):
    """Validate, slice and build one graph per frame.

    Returns ``(selected, graphs)`` where ``selected`` is the **raw, unadapted**
    slice the graphs were built from -- which is what the length series must be
    measured against, because ``is_contact`` tests the original label ``2``.
    Exposed so a caller needing both the tracks and the rasters builds the
    graphs once; they are 26 % of the runtime.
    """
    from .labels import validate_labels

    configuration = config or TrackConfig()
    array = validate_labels(stack)
    first, last = (0, array.shape[0] - 1) if frame_range is None else frame_range
    if not (0 <= first <= last < array.shape[0]):
        raise ValueError(
            f"frame_range {(first, last)} is outside the movie's {array.shape[0]} frames")
    selected = array[first:last + 1]

    graphs = []
    for t in range(selected.shape[0]):
        _check(should_cancel, "graphs")
        graphs.append(build_graph(selected[t], configuration))
        _tick(progress, "graphs", t + 1, selected.shape[0])
    return selected, graphs


def _track_prepared(selected, graphs, frames_available, first, config, metadata, *,
                    with_branches, progress, should_cancel,
                    with_links=True) -> TrackResult:
    sequence = metadata or SequenceMetadata(
        sequence_id="unnamed",
        frame_indices=list(range(first, first + selected.shape[0])))
    result = track_graphs(graphs, config, sequence, with_branches=with_branches,
                          with_links=with_links, progress=progress,
                          should_cancel=should_cancel)
    result.run["frame_range"] = [int(first), int(first + selected.shape[0] - 1)]
    result.run["frames_available"] = int(frames_available)
    return result


@dataclass
class TrackOutputs:
    """A tracked movie, measured and rendered.

    Kept separate from :class:`TrackResult` on purpose: the result is a
    JSON-serialisable record, and the rasters are whole-movie arrays that have
    no business inside it. ``series`` is keyed by ``branch_index``, the same
    label the ``branches/<i>/`` directories carry.
    """

    result: TrackResult
    renders: Optional[Any] = None
    series: Dict[int, Any] = field(default_factory=dict)


def track_movie(
    stack: np.ndarray,
    config: Optional[TrackConfig] = None,
    metadata: Optional[SequenceMetadata] = None,
    *,
    frame_range: Optional[Sequence[int]] = None,
    with_branches: bool = True,
    with_links: bool = True,
    gate_trajectories: bool = True,
    progress: Optional[Callable] = None,
    should_cancel: Optional[Callable] = None,
) -> TrackOutputs:
    """Everything one run produces: tracks, length series and rendered stacks.

    This is what the ``track`` subcommand calls. It needs ``pixels_per_um``,
    ``frame_interval_s`` and ``min_time_points`` resolved, because the length
    series is in microns and minutes and the trajectory mask is gated -- so a
    configuration that has not been given them fails here, by name, rather than
    producing a series in unknown units.
    """
    from .analysis.dynamics import attach_length_series
    from .graph.paths import coordinate_index
    from .reporting.visualization import render_artifacts

    configuration = config or TrackConfig()
    selected, graphs = prepare_sequence(stack, configuration, frame_range=frame_range,
                                        progress=progress, should_cancel=should_cancel)
    first = 0 if frame_range is None else int(frame_range[0])
    result = _track_prepared(selected, graphs, stack.shape[0], first, configuration,
                             metadata, with_branches=with_branches,
                             with_links=with_links, progress=progress,
                             should_cancel=should_cancel)
    if not with_branches:
        return TrackOutputs(result=result)

    _check(should_cancel, "dynamics")
    indices = [coordinate_index(graph) for graph in graphs]
    measured = attach_length_series(result.branches, indices, selected, configuration)
    series = {branch.branch_index: entry
              for branch, entry in zip(result.branches, measured)}
    _tick(progress, "dynamics", 1, 1)

    _check(should_cancel, "render")
    renders = render_artifacts(result, indices, selected.shape, configuration,
                               gate_trajectories=gate_trajectories)
    result.run["length_series"] = True
    result.run["min_time_points"] = configuration.require_min_time_points()
    result.run["pixels_per_um"] = configuration.require_pixels_per_um()
    result.run["frame_interval_s"] = configuration.require_frame_interval_s()
    result.run["trajectory_mask_gated"] = bool(gate_trajectories)
    _tick(progress, "render", 1, 1)
    return TrackOutputs(result=result, renders=renders, series=series)


def _run_record(config, metadata, basis_result, tip_result, mappings,
                detections, branches, with_branches) -> Dict[str, Any]:
    """The reproducibility contract of plan section C.10.

    Records the pinned library versions and both rescale pairs, because the
    identity of the result depends on them: the solver returns an arbitrary
    optimum among ties, and skan's path enumeration fixes the detection order.

    Deliberately carries **no timing**. A manifest that asserts two runs are
    byte-identical cannot also embed a stopwatch reading; wall time belongs in a
    benchmark, measured by whoever wants it.
    """
    import networkx
    import skan

    from branch import __version__ as branch_version

    counts = [{"frame": t,
               "tip": sum(1 for d in frame if d.kind == "tip"),
               "junction": sum(1 for d in frame if d.kind == "junction"),
               "basis": sum(1 for d in frame if d.kind == "basis")}
              for t, frame in enumerate(detections)]

    return {
        "config": config.to_dict(),
        "label_profile": config.label_profile.value,
        "contact_semantics": config.label_profile.contact_semantics,
        "graph_builder": config.graph_builder,
        "mask2nx_cycle_removal": config.mask2nx_cycle_removal,
        "detection_order": config.detection_order,
        "branch_sort_kind": config.branch_sort_kind,
        "dt_source": config.dt_source,
        "sequence_id": metadata.sequence_id,
        "frame_indices": list(metadata.frame_indices),
        "has_contact": config.label_profile.builder_flags[0],
        # The input hash belongs here, not only in result.json's sequence block:
        # a manifest that hashes every output but not its input cannot tell that
        # the input changed underneath it.
        "inputs": ([] if metadata.source_uri is None else
                   [{"path": metadata.source_uri, "sha256": metadata.input_sha256}]),
        "detection_counts": counts,
        "mapped_bases_per_pair": [len(m) for m in mappings],
        # `branch_count` is the number that survived the persistence drop, and
        # `branch_index_max` the largest label. They differ whenever a dropped
        # branch left a hole in the numbering, which is a property worth being
        # able to see without reopening the branches.
        "branches_reconstructed": bool(with_branches),
        "link_diagnostics": len(basis_result.links) + len(tip_result.links),
        "branch_count": len(branches),
        "branch_index_max": max((b.branch_index for b in branches), default=None),
        # False here, and `track_movie` overwrites it. Recorded either way so a
        # reader can tell "measured in microns" from "topology only" without
        # inferring it from which fields happen to be absent.
        "length_series": False,
        "cost_rescale": {"basis": basis_result.rescale.to_dict(),
                         "tip": tip_result.rescale.to_dict()},
        "tied_decisions": {"basis": list(basis_result.tied), "tip": list(tip_result.tied)},
        "versions": {"branch": branch_version, "numpy": np.__version__,
                     "networkx": networkx.__version__, "skan": skan.__version__,
                     "python": platform.python_version()},
    }
