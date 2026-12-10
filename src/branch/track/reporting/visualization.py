"""Label stacks: tracked roots, tracked tips, and the branch trajectory mask.

Four rasters, and they do **not** all come from the same code path, which is the
thing to keep straight:

* ``tips.tif`` and ``roots.tif`` come from ``junction_tracking.draw_roots`` --
  a short stub of each tracked edge, painted with ``track_id + 1``. **int32**.
* ``tracked_trajectories.tif`` comes from ``extract_branches``: whole branch
  paths painted with ``branch_index + 1``, and **gated on
  ``min_time_points``**. **uint16**.
* ``draw_tracks`` is the same picture *without* that gate
  (``drawtracks.draw_tracks``). It backs the ``render`` subcommand only and is
  never the artifact, because using it there would silently include branches the
  packaged run excluded.
* ``branches/<i>/skel_mask.tif`` is a per-branch crop, ``1`` path, ``2`` root,
  ``3`` tip. **uint16**.

The two dtypes are not cosmetic. The reference wrote ``np.zeros(shape,
dtype=int)`` for the first pair -- ``int32`` on the Windows machine that made
the artifacts -- and ``dtype=np.uint16`` for the second, and the packaged files
carry exactly that. A single dtype for all four would fail bit-exactness on one
pair or the other.

Under a frame range every index here is **local** to the tracked range, so the
caller passes the selected slice's shape, not the whole movie's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import TrackConfig
from ..contracts import Detection, TrackedBranch, TrackResult
from ..graph.paths import path_coordinates

Node = Tuple[int, int]

#: ``tips.tif`` / ``roots.tif``: what ``np.zeros(shape, dtype=int)`` meant on the
#: machine that wrote the artifacts.
STUB_DTYPE = np.int32
#: ``tracked_trajectories.tif`` / ``skel_mask.tif``: written ``uint16`` outright.
MASK_DTYPE = np.uint16

#: ``skel_mask.tif`` labels.
MASK_PATH, MASK_ROOT, MASK_TIP = 1, 2, 3


class VisualizationError(ValueError):
    """Raised when a raster cannot be produced from this input."""


@dataclass
class RenderedArtifacts:
    """Every raster one run produces, keyed as the files are named."""

    tips: np.ndarray
    roots: np.ndarray
    tracked_trajectories: np.ndarray
    branch_masks: Dict[int, np.ndarray] = field(default_factory=dict)
    crop_boxes: Dict[int, Tuple[int, int, int, int, int, int]] = field(default_factory=dict)

    def stacks(self) -> Dict[str, np.ndarray]:
        """The three whole-movie stacks, under their artifact names."""
        return {"tips": self.tips, "roots": self.roots,
                "tracked_trajectories": self.tracked_trajectories}


def detections_by_frame(result: TrackResult) -> List[List[Detection]]:
    """Regroup a result's flat detection list by frame."""
    frames = max((d.frame for d in result.detections), default=-1) + 1
    grouped: List[List[Detection]] = [[] for _ in range(frames)]
    for detection in result.detections:
        grouped[detection.frame].append(detection)
    return grouped


def with_first_neighbour(
    tracked_tips: Sequence[Sequence[Tuple[int, Node]]],
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
) -> List[List[Tuple[int, Node, Node]]]:
    """Give each tracked tip the edge ``draw_roots`` paints.

    A tip has exactly one neighbour, and the reference takes it as
    ``[a for a in graph[u]][0]`` -- the graph's own first, which the coordinate
    index preserves.
    """
    rows = []
    for frame, tips in enumerate(tracked_tips):
        frame_rows = []
        for track_id, node in tips:
            neighbours = indices[frame].get(node, {})
            if not neighbours:
                raise VisualizationError(
                    f"tip {node} in frame {frame} has no incident edge, so there is "
                    "nothing to paint. A tip is a node with exactly one neighbour, so "
                    "the coordinate index does not describe this graph.")
            frame_rows.append((track_id, node, next(iter(neighbours))))
        rows.append(frame_rows)
    return rows


def draw_roots(
    tracked: Sequence[Sequence[Tuple[int, Node, Node]]],
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    shape: Sequence[int],
    draw_length: int = 10,
) -> np.ndarray:
    """Paint a stub of each tracked edge with ``track_id + 1``.

    The stub is the first ``min(draw_length, len(edge) // 2)`` pixels from the
    tracked node outward -- half the edge at most, so two bases on the same edge
    cannot paint over one another entirely.

    Rows are painted in detection order, so where stubs overlap the later
    detection wins. That is the reference's order and therefore the artifact's.
    """
    stack = np.zeros(tuple(int(x) for x in shape), dtype=STUB_DTYPE)
    for frame, rows in enumerate(tracked):
        for track_id, node, target in rows:
            coordinates = _edge_coordinates(indices[frame], node, target, frame)
            take = min(int(draw_length), coordinates.shape[0] // 2)
            coordinates = coordinates[:take]
            if coordinates.shape[0] == 0:
                continue
            stack[frame,
                  coordinates[:, 0].astype(int),
                  coordinates[:, 1].astype(int)] = int(track_id) + 1
    return stack


def _edge_coordinates(index, node, target, frame) -> np.ndarray:
    """The stored pixel path of one edge, oriented away from ``node``."""
    try:
        coordinates = index[node][target]
    except KeyError:
        try:
            coordinates = index[target][node]
        except KeyError:
            raise VisualizationError(
                f"no edge between {node} and {target} in frame {frame}; the coordinate "
                "index does not describe the graph these detections came from") from None
    if np.all(coordinates[0] == np.asarray(target)):
        coordinates = coordinates[::-1]
    return coordinates


def branch_coordinates(
    branch: TrackedBranch,
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
) -> List[np.ndarray]:
    """The branch's pixel path in each of its frames."""
    return [np.asarray(path_coordinates(indices[frame], path))
            for frame, path in zip(branch.frames, branch.path_nodes)]


def crop_box(
    branch: TrackedBranch,
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    shape: Sequence[int],
    margin: int = 20,
) -> Tuple[int, int, int, int, int, int]:
    """``(t0, t1, row0, row1, column0, column1)``, half-open, clipped to the movie.

    Computed for every surviving branch regardless of ``min_time_points``, which
    is what the reference does -- the gate applies to writing the crop, not to
    measuring it.
    """
    _, height, width = (int(x) for x in shape)
    coordinates = branch_coordinates(branch, indices)
    rows = np.concatenate([c[:, 0] for c in coordinates]).astype(int)
    columns = np.concatenate([c[:, 1] for c in coordinates]).astype(int)
    return (int(branch.frames[0]), int(branch.frames[-1]) + 1,
            int(max(rows.min() - margin, 0)), int(min(rows.max() + 1 + margin, height)),
            int(max(columns.min() - margin, 0)),
            int(min(columns.max() + 1 + margin, width)))


def branch_mask(
    branch: TrackedBranch,
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    box: Sequence[int],
) -> np.ndarray:
    """One branch cropped to ``box``: ``1`` path, ``2`` root, ``3`` tip.

    Root and tip are painted after the path, so a one-pixel branch reads as a
    tip. That ordering is the reference's and it decides the label wherever the
    three coincide.
    """
    t0, t1, r0, r1, c0, c1 = (int(x) for x in box)
    mask = np.zeros((t1 - t0, r1 - r0, c1 - c0), dtype=MASK_DTYPE)
    for frame, coordinates in zip(branch.frames, branch_coordinates(branch, indices)):
        rows = coordinates[:, 0].astype(int) - r0
        columns = coordinates[:, 1].astype(int) - c0
        mask[frame - t0, rows, columns] = MASK_PATH
        mask[frame - t0, rows[0], columns[0]] = MASK_ROOT
        mask[frame - t0, rows[-1], columns[-1]] = MASK_TIP
    return mask


def _paint_branches(branches, indices, shape, keep) -> np.ndarray:
    # Validated before sorting: `None` is not orderable against itself, so two
    # unlabelled branches would raise TypeError out of `sorted` instead of the
    # error that explains the problem.
    for branch in branches:
        if branch.branch_index is None:
            raise VisualizationError(
                f"branch for tip track {branch.tip_track_id} has no branch_index, so "
                "there is no label to paint it with. Branch labels are assigned by "
                "select_branches; this branch did not come from it.")

    stack = np.zeros(tuple(int(x) for x in shape), dtype=MASK_DTYPE)
    for branch in sorted(branches, key=lambda b: b.branch_index):
        if not keep(branch):
            continue
        for frame, coordinates in zip(branch.frames,
                                      branch_coordinates(branch, indices)):
            stack[frame,
                  coordinates[:, 0].astype(int),
                  coordinates[:, 1].astype(int)] = branch.branch_index + 1
    return stack


def trajectory_mask(
    branches: Sequence[TrackedBranch],
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    shape: Sequence[int],
    min_time_points: int,
) -> np.ndarray:
    """``tracked_trajectories.tif``: branch paths labelled ``branch_index + 1``.

    **Gated on ``min_time_points``**, because the packaged artifact is: a branch
    present in fewer frames contributes nothing to the mask even though it kept
    its label and its ``branches/<i>/`` directory. Painted in ascending label
    order, so where two branches overlap the higher label wins.
    """
    threshold = int(min_time_points)
    return _paint_branches(branches, indices, shape,
                           lambda branch: len(branch.frames) >= threshold)


def draw_tracks(
    branches: Sequence[TrackedBranch],
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    shape: Sequence[int],
) -> np.ndarray:
    """The same picture with **no ``min_time_points`` gate** -- for ``render`` only.

    ``drawtracks.draw_tracks`` has no such gate, so using it for the artifact
    would quietly include branches the packaged run left out. It is kept because
    it is the more useful picture to look at, and kept out of the artifact path
    for the same reason it is useful: it shows more.
    """
    return _paint_branches(branches, indices, shape, lambda branch: True)


def render_artifacts(
    result: TrackResult,
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    shape: Sequence[int],
    config: Optional[TrackConfig] = None,
    *,
    gate_trajectories: bool = True,
) -> RenderedArtifacts:
    """Every raster for one run, on the tracked range's grid.

    ``gate_trajectories=False`` swaps the gated trajectory mask for
    :func:`draw_tracks`; the ``render`` subcommand uses it, the artifact path
    never does.
    """
    from ..analysis.branches import tracked_by_frame

    configuration = config or TrackConfig()
    grouped = detections_by_frame(result)
    if len(grouped) != len(indices):
        raise VisualizationError(
            f"the result covers {len(grouped)} frames and {len(indices)} coordinate "
            "indices were supplied; they must describe the same tracked range")

    bases = tracked_by_frame(result.trajectories, grouped, "basis")
    tips = tracked_by_frame(result.trajectories, grouped, "tip")

    roots = draw_roots(bases, indices, shape, configuration.draw_length)
    tip_stack = draw_roots(with_first_neighbour(tips, indices), indices, shape,
                           configuration.draw_length)

    if gate_trajectories:
        threshold = configuration.require_min_time_points()
        trajectories = trajectory_mask(result.branches, indices, shape, threshold)
        kept = [b for b in result.branches if len(b.frames) >= threshold]
    else:
        trajectories = draw_tracks(result.branches, indices, shape)
        kept = list(result.branches)

    boxes, masks = {}, {}
    for branch in kept:
        box = crop_box(branch, indices, shape, configuration.crop_margin)
        boxes[branch.branch_index] = box
        masks[branch.branch_index] = branch_mask(branch, indices, box)

    return RenderedArtifacts(tips=tip_stack, roots=roots,
                             tracked_trajectories=trajectories,
                             branch_masks=masks, crop_boxes=boxes)
