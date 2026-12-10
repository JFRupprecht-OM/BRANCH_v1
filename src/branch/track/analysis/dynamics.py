"""Length over time for a reconstructed branch, and what it is measured against.

Port of the length half of ``extract_branches.crop_branches_from_path``. Four
series per branch, all indexed by frame offset from the branch's first frame:

* ``length`` -- the pixel path from basis to tip, in microns, plus a cumulative
  correction for every basis change so a switch does not appear as a jump;
* ``angle`` -- the chord over the last ``angle_measurement_pixels`` of the path;
* ``surrounding`` -- how far ahead of the tip the next piece of skeleton is,
  found by casting a ray; ``inf`` when nothing is in the way;
* ``is_contact`` -- whether a raw label ``2`` lies within two pixels of the tip.

Three things here are easy to get wrong and are stated once:

**The time axis is in minutes and the packaged one is wrong.** ``dt/60 *
(arange + min_t)``, where ``min_t`` is the branch's first frame *in the tracked
range*. The packaged CSVs were written with ``dt = 1 s`` for movies acquired at
30 s and 60 s, so every published velocity derived from them is out by 30x or
60x. Set ``legacy_replay`` to reproduce that axis deliberately; otherwise supply
the real interval.

**``is_contact`` is computed against the unadapted stack.** Under
``soma_marked_v1`` a ``True`` therefore marks proximity to the *soma*, not a
contact event -- 471 rows of 20,497 on the corpus. The column is ported
verbatim and its meaning recorded in ``run.json`` as ``contact_semantics``,
rather than the column being changed.

**The reference's correction indexing is rank-based, the length rows
frame-based.** They agree only when the branch's frames are contiguous, and
:func:`branch_length_series` refuses a gapped branch rather than reproducing the
mis-corrected rows -- see its docstring for why that is the decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import TrackConfig
from ..contracts import TrackedBranch
from ..graph.paths import path_coordinates, path_length

Node = Tuple[int, int]

#: Column order of the legacy ``length`` array and of ``length_over_time.csv``.
#: Historical and load-bearing: the CSV is declared column-compatible.
LENGTH_COLUMNS = ("time", "length")
CSV_COLUMNS = ("time", "length", "angle", "surrounding", "is_contact")


class DynamicsError(ValueError):
    """Raised when a length series cannot be computed from this branch."""


@dataclass
class BranchSeries:
    """The per-frame series of one branch, parallel to ``frames``.

    ``correction_um`` is exposed alongside ``length_um`` because the correction
    is the least obvious part of the number: without it a basis change reads as
    a step, and with it the absolute value is only defined up to the offset that
    makes the minimum zero.
    """

    frames: List[int]
    time_min: np.ndarray
    length_um: np.ndarray
    angle_rad: np.ndarray
    surrounding_um: np.ndarray
    is_contact: np.ndarray
    correction_um: np.ndarray
    displacement_px: np.ndarray
    velocity_um_per_min: np.ndarray

    @property
    def length_table(self) -> np.ndarray:
        """The legacy ``(n, 2)`` ``length`` array: ``[time, corrected length]``."""
        return np.stack([self.time_min, self.length_um], axis=1)

    def to_arrays(self) -> dict:
        """The four arrays ``length_over_time.npz`` holds, under their own names."""
        return {"length": self.length_table, "angle": self.angle_rad,
                "surrounding": self.surrounding_um, "is_contact": self.is_contact}


def _coordinates(indices, frames, paths, what: str) -> List[np.ndarray]:
    coordinates = []
    for frame, path in zip(frames, paths):
        array = np.asarray(path_coordinates(indices[frame], path))
        if array.size and array.dtype.kind not in "ui":
            raise DynamicsError(
                f"the {what} at frame {frame} has {array.dtype} pixel coordinates. The "
                "length series rasterises the surrounding ray with skimage.draw.line, "
                "which takes integers only, and measures distances between pixel "
                "centres; a builder emitting subpixel coordinates needs that decision "
                "made explicitly rather than rounded here.")
        coordinates.append(array)
    return coordinates


def branch_length_series(
    branch: TrackedBranch,
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    skeleton: np.ndarray,
    config: Optional[TrackConfig] = None,
) -> BranchSeries:
    """Measure one branch through time against the **raw** label stack.

    ``skeleton`` must be the unadapted stack, on the same frame grid as
    ``branch.frames``: under a frame range those are local indices, so the
    caller passes the selected slice, not the whole movie.

    **A gapped branch is refused.** The reference builds ``correction`` by
    position in ``sorted(frames)`` and then adds it to ``length`` rows indexed
    by ``frame - min_frame`` (``extract_branches.py:90-98`` against ``:103``),
    so every row after a hole is corrected with its neighbour's value. There is
    no artifact to reproduce -- M1 proved the corpus contains no branch-path
    gap, and :func:`analysis.branches.get_branches` cannot emit one, because every frame
    a segment covers was checked reachable before the segment was chosen. So
    the choice is between silently wrong microns and an error, and this raises.
    """
    from skimage import draw as skdraw

    configuration = config or TrackConfig()
    dx = configuration.require_pixels_per_um()
    dt = configuration.require_frame_interval_s()

    if branch.has_gap:
        raise DynamicsError(
            f"branch {branch.branch_index} (tip track {branch.tip_track_id}) covers "
            f"frames {branch.frames}, which have a hole. The reference indexes the "
            "basis-change correction by rank and the length rows by frame, so every "
            "row after the hole would be corrected with the wrong value -- silently, "
            "in microns. No packaged artifact exercises this: the corpus has no "
            "branch-path gap and branch reconstruction cannot produce one.")
    if not branch.frames:
        raise DynamicsError("a branch with no frames has no length series")

    stack = np.asarray(skeleton)
    if stack.ndim != 3:
        raise DynamicsError(
            f"skeleton must be (time, row, column); got shape {stack.shape}")
    if branch.frames[-1] >= stack.shape[0]:
        raise DynamicsError(
            f"branch reaches frame {branch.frames[-1]} but the skeleton has "
            f"{stack.shape[0]} frames. Branch frames are local to the tracked range, "
            "so pass the same slice the graphs were built from.")

    frames = list(branch.frames)
    paths = _coordinates(indices, frames, branch.path_nodes, "branch path")
    links = _coordinates(indices, frames, branch.link_path_nodes, "basis-change path")

    min_t = frames[0]
    count = frames[-1] - min_t + 1
    height, width = stack.shape[1], stack.shape[2]

    time_min = dt / 60.0 * (np.arange(count) + min_t)
    length = np.nan * np.ones(count)
    angle = np.nan * np.ones(count)
    surrounding = np.inf * np.ones(count)
    is_contact = np.zeros(count, dtype=bool)

    # The cumulative cost of every basis change so far. Negative when the new
    # basis lies further out along the branch -- the old basis is on the new
    # path, so the path shortened without the branch having retracted.
    correction = np.zeros(count)
    for position, frame in enumerate(frames[1:]):
        step = 0.0
        link = links[position + 1]
        if link.shape[0] > 0:
            step = path_length(link) / dx
            if branch.link_path_nodes[position + 1][0] in branch.path_nodes[position + 1]:
                step *= -1
        correction[position + 1] = correction[position] + step
    correction = correction - np.min(correction)

    for position, frame in enumerate(frames):
        coordinates = paths[position]
        row = frame - min_t
        length[row] = path_length(coordinates) / dx

        tip = coordinates[-1]
        base = coordinates[max(coordinates.shape[0] - 1
                               - int(configuration.angle_measurement_pixels), 0)]
        vector = tip - base
        angle[row] = float(np.angle(complex(vector[0], vector[1])))

        norm = float(np.linalg.norm(vector))
        if norm > 0:
            r0, c0 = int(tip[0]), int(tip[1])
            far = (tip + configuration.dist_scan_surrounding * (vector / norm)).astype(int)
            rr, cc = skdraw.line(r0, c0, int(far[0]), int(far[1]))
            inside = (rr >= 0) * (rr < height) * (cc >= 0) * (cc < width)
            # The first pixel is the tip itself, so the ray starts one step out.
            rr, cc = rr[inside][1:], cc[inside][1:]
            hit = np.nonzero(stack[frame][rr, cc])[0]
            if hit.shape[0] > 0:
                surrounding[row] = np.sqrt((rr[hit[0]] - r0) ** 2
                                           + (cc[hit[0]] - c0) ** 2) / dx

        disk_rows, disk_columns = skdraw.disk((int(tip[0]), int(tip[1])), 2,
                                              shape=stack.shape[1:])
        if np.any(stack[frame][disk_rows, disk_columns] == 2):
            is_contact[row] = True

    length = length + correction

    # Newly proposed, and emitted in branches/v1 only -- never in
    # length_over_time.csv, which stays column-compatible with the artifacts.
    displacement = np.nan * np.ones(count)
    velocity = np.nan * np.ones(count)
    for position in range(1, len(frames)):
        row = frames[position] - min_t
        previous = frames[position - 1] - min_t
        step = paths[position][-1].astype(float) - paths[position - 1][-1].astype(float)
        displacement[row] = float(np.linalg.norm(step))
        span = time_min[row] - time_min[previous]
        if span > 0:
            velocity[row] = (length[row] - length[previous]) / span

    return BranchSeries(
        frames=frames, time_min=time_min, length_um=length, angle_rad=angle,
        surrounding_um=surrounding, is_contact=is_contact, correction_um=correction,
        displacement_px=displacement, velocity_um_per_min=velocity)


def attach_length_series(
    branches: Sequence[TrackedBranch],
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    skeleton: np.ndarray,
    config: Optional[TrackConfig] = None,
) -> List[BranchSeries]:
    """Measure every branch and write the results back onto it.

    The series are stored on the :class:`TrackedBranch` as plain lists so they
    survive the JSON round trip, and returned as :class:`BranchSeries` so the
    writers get the arrays without rebuilding them.
    """
    configuration = config or TrackConfig()
    series = []
    for branch in branches:
        measured = branch_length_series(branch, indices, skeleton, configuration)
        branch.length_um = [float(value) for value in measured.length_um]
        branch.angle_rad = [float(value) for value in measured.angle_rad]
        branch.surrounding_um = [float(value) for value in measured.surrounding_um]
        branch.is_contact = [bool(value) for value in measured.is_contact]
        branch.displacement_px = [float(value) for value in measured.displacement_px]
        branch.velocity_um_per_min = [float(value)
                                      for value in measured.velocity_um_per_min]
        series.append(measured)
    return series
