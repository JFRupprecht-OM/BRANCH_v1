"""Frame and movie drivers of Branch.Cut.

A port of the body of the delivered run script,
``neuron_structure_run_script.py:53-159`` (2025-06-04 version):

1. clean the skeleton and build the soma region (:func:`prepare_frame`);
2. run the stability passes, then the tip-to-tip pass (:func:`cut_frame`);
3. do so for every frame of a movie (:func:`cut_movie`).

The delivered script prepares every frame before it cuts any. Frames are
independent, so here each frame is prepared and cut in turn, with the same
result and one frame of memory.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from skimage import morphology

from .config import CutConfig
from .contracts import (
    INPUT_SKELETON,
    INPUT_SOMA,
    OUTPUT_CUT,
    OUTPUT_SKELETON,
    OUTPUT_SOMA_NODE,
    PASS_STABILITY,
    PASS_TIP2TIP,
    CutError,
    CutFrameResult,
    CutMovieResult,
    CutPoint,
)
from .cycles import get_cut_points, make_graph
from .graph import draw, tip2tip_score
from .stability import LegacyStability

Progress = Callable[[int, int], None]


def prepare_frame(labels: np.ndarray, config: Optional[CutConfig] = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Clean one input frame.

    ``labels`` is ``[Y, X]`` with 1 on the skeleton and 2 on the soma region.
    Returns ``(skeleton, soma)``: the integer 0/1 skeleton, and the boolean
    soma region dilated by a disk. The skeleton is re-thinned, small holes are
    filled and small objects removed, and it is cleared inside the soma (the
    dilated soma eroded back by the same disk).
    """
    config = config or CutConfig()
    if getattr(labels, "ndim", None) != 2:
        raise CutError(f"a frame must have shape [Y, X], got {getattr(labels, 'shape', None)}")

    skeleton_frame = morphology.skeletonize((labels == INPUT_SKELETON) + (labels == INPUT_SOMA))
    skeleton_frame = morphology.remove_small_holes(skeleton_frame,
                                                   area_threshold=config.hole_area)
    skeleton_frame = morphology.remove_small_objects(skeleton_frame,
                                                     min_size=config.min_object_size,
                                                     connectivity=2)

    soma_dilation = morphology.binary_dilation(labels == INPUT_SOMA,
                                               footprint=morphology.disk(config.soma_disk))

    skeleton_frame = morphology.skeletonize(skeleton_frame)
    skeleton_frame[morphology.binary_erosion(soma_dilation,
                                             footprint=morphology.disk(config.soma_disk))] = 0
    skeleton_frame = skeleton_frame.astype(int)
    return skeleton_frame, soma_dilation


def cut_frame(skeleton: np.ndarray, soma: np.ndarray, stability: np.ndarray,
              config: Optional[CutConfig] = None, frame: int = 0) -> CutFrameResult:
    """Open the cycles of one prepared frame.

    ``skeleton`` and ``soma`` come from :func:`prepare_frame`; ``stability`` is
    the float ``[Y, X]`` map of the same frame. The result holds the ``uint8``
    structure (1 skeleton, 2 cut, 3 soma node) and the cuts in the order they
    were made.
    """
    config = config or CutConfig()
    if skeleton.shape != soma.shape or skeleton.shape != stability.shape:
        raise CutError(
            "skeleton, soma and stability must have the same shape, got "
            f"{skeleton.shape}, {soma.shape} and {stability.shape}")

    if not np.any(skeleton > 0):
        return CutFrameResult(frame=int(frame),
                              labels=np.zeros(skeleton.shape, dtype=np.uint8),
                              cuts=(), soma_node_pixels=(), empty=True,
                              iteration_cap_reached=False)

    contact_skeleton = np.zeros(skeleton.shape, dtype=np.uint8)
    contact_skeleton[skeleton > 0] = OUTPUT_SKELETON

    graph, soma_nodes = make_graph(skeleton, soma, config.soma_node_spacing)

    soma_node_pixels = []
    for n in soma_nodes:
        # The centroid is a float node: int() truncates it, so the pixel
        # written here can lie off the skeleton.
        contact_skeleton[int(n[0]), int(n[1])] = OUTPUT_SOMA_NODE
        soma_node_pixels.append((int(n[0]), int(n[1])))

    cuts: List[CutPoint] = []
    capped = False

    def record(search, pass_index: int, pass_kind: str) -> None:
        nonlocal capped
        capped = capped or search.capped
        cut_points = np.round(search.points).astype(int)
        if cut_points.shape[0] > 0:
            contact_skeleton[cut_points[:, 0], cut_points[:, 1]] = OUTPUT_CUT
            for point, value in zip(cut_points, search.values):
                cuts.append(CutPoint(frame=int(frame), order=len(cuts),
                                     pass_index=pass_index, pass_kind=pass_kind,
                                     row=int(point[0]), column=int(point[1]),
                                     value=float(value)))

    # first passes with stability
    for i in range(config.stability_passes):
        temp_skel = morphology.skeletonize(
            np.isin(contact_skeleton, [OUTPUT_SKELETON, OUTPUT_SOMA_NODE]))
        graph, soma_nodes = make_graph(temp_skel, soma, config.soma_node_spacing)

        search = get_cut_points(stability, graph, soma_nodes, true_minimum_only=True,
                                avoid_intersection=True,
                                max_iterations=config.max_iterations)
        record(search, i, PASS_STABILITY)

    # second pass with tip2tip score
    if config.tip_pass:
        temp_skel = morphology.skeletonize(
            np.isin(contact_skeleton, [OUTPUT_SKELETON, OUTPUT_SOMA_NODE]))
        graph, soma_nodes = make_graph(temp_skel, soma, config.soma_node_spacing)
        graph = tip2tip_score(graph)
        tip2tip = draw(graph, mode='tip2tip', shape=contact_skeleton.shape)

        search = get_cut_points(tip2tip, graph, soma_nodes, true_minimum_only=False,
                                avoid_intersection=True,
                                max_iterations=config.max_iterations)
        record(search, config.stability_passes, PASS_TIP2TIP)

    return CutFrameResult(frame=int(frame), labels=contact_skeleton, cuts=tuple(cuts),
                          soma_node_pixels=tuple(soma_node_pixels), empty=False,
                          iteration_cap_reached=capped)


def cut_movie(labels: np.ndarray, forward: np.ndarray, persistence: np.ndarray,
              config: Optional[CutConfig] = None,
              progress: Optional[Progress] = None) -> CutMovieResult:
    """Open the cycles of every frame of a movie.

    ``labels`` is the ``[T, Y, X]`` input stack (1 skeleton, 2 soma).
    ``forward`` and ``persistence`` are the two age maps, each with
    ``age_window - 1`` planes fewer than the movie they come from (see
    :mod:`branch.cut.stability`). ``progress(done, total)`` is called after
    each frame.
    """
    config = config or CutConfig()
    if getattr(labels, "ndim", None) != 3:
        raise CutError(
            f"the label stack must have shape [T, Y, X], got {getattr(labels, 'shape', None)}")
    stability = LegacyStability(forward, persistence, config.age_window)
    if tuple(labels.shape[1:]) != stability.frame_shape:
        raise CutError(
            f"the label frames {tuple(labels.shape[1:])} and the age maps "
            f"{stability.frame_shape} do not have the same shape")
    if labels.shape[0] > stability.frame_count:
        raise CutError(
            f"the label stack has {labels.shape[0]} frames but the age maps cover only "
            f"{stability.frame_count} ({forward.shape[0]} planes + {config.age_window - 1})")

    frames = []
    total = int(labels.shape[0])
    for t in range(total):
        skeleton, soma = prepare_frame(labels[t], config)
        frames.append(cut_frame(skeleton, soma, stability.frame(t), config, frame=t))
        if progress is not None:
            progress(t + 1, total)

    stack = np.array([frame.labels for frame in frames]).astype(np.uint8)
    return CutMovieResult(labels=stack, frames=tuple(frames), config=config.to_dict())
