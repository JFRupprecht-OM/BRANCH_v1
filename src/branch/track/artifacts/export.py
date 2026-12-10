"""Optional adapters out of Branch.Track. Nothing else imports this module.

Today that means one exporter: ``sparse_age_stack``, a port of
``flow_matching/generate_sparse_age_stack_from_tracks.py``. It turns
reconstructed branch paths into ``sparse_age.tif``, which is how the manuscript
(line 454) says the **real-image** AGE ground truth was made -- the simulated
one comes from GAN output and needs none of this.

**The direction is one-way and deliberate.** ``branch.age`` is already
implemented against packaged annotations and must not grow a dependency on
``branch.track``; plan section A.9 makes this an exporter Track *offers*, not an
interface Age *consumes*. There is no Bud adapter at all, because
``BRANCH_REFACTOR_PLAN.md:110`` puts any Seg+Track comparison in benchmark code.

What the numbers mean, because "age" here is narrower than it sounds:

* age counts **frames since a piece of skeleton first appeared**, so it is only
  defined for material that grew *during* the movie;
* material present in a branch's first frame is **unknown**, not zero, and
  stays unknown for the whole movie -- the interpolation carries the NaN
  forward. In a ``uint8`` raster that unknown is indistinguishable from
  background, which is a property of the artifact and not of this port;
* a basis change shifts the arc-length origin, so the previous frame's ages are
  re-sampled at a **corrected** distance before being compared.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

#: What ``res_age[...] = age`` writes where ``age`` is NaN. The reference lets
#: numpy cast NaN into a ``uint8`` array, which is undefined behaviour that
#: happens to produce 0 on the platforms in use. Written explicitly here so the
#: value is a decision rather than an accident -- and 0 is right on the merits:
#: it already means "nothing known here" in this raster.
UNKNOWN_AGE = 0

Coordinates = Tuple[np.ndarray, np.ndarray]


class ExportError(ValueError):
    """Raised when an export cannot be produced from this input."""


def _arc_length(coordinates: np.ndarray) -> np.ndarray:
    """Cumulative distance along a pixel path, starting at 0."""
    array = np.asarray(coordinates, dtype=float)
    if array.shape[0] == 0:
        return np.zeros(0)
    steps = np.linalg.norm(array[1:] - array[:-1], axis=-1)
    return np.cumsum(np.concatenate([[0.0], steps]))


def branch_path_coordinates(
    branches: Sequence,
    indices: Sequence[Mapping],
) -> Dict[int, Dict[int, Coordinates]]:
    """``{branch_index: {frame: (path pixels, basis-change pixels)}}``.

    The shape ``sparse_age_stack`` consumes, and the same shape the reference's
    ``path_coordinates.pickle`` holds -- which is why the exporter takes this
    rather than a list of :class:`TrackedBranch`: it can then be checked
    against a packaged artifact by feeding it the packaged pickle.
    """
    from ..graph.paths import path_coordinates

    out: Dict[int, Dict[int, Coordinates]] = {}
    for branch in branches:
        if branch.branch_index is None:
            raise ExportError(
                f"branch for tip track {branch.tip_track_id} has no branch_index; "
                "the export is keyed by the published branch label")
        frames: Dict[int, Coordinates] = {}
        for position, frame in enumerate(branch.frames):
            frames[int(frame)] = (
                np.asarray(path_coordinates(indices[frame],
                                            branch.path_nodes[position])),
                np.asarray(path_coordinates(indices[frame],
                                            branch.link_path_nodes[position])),
            )
        out[int(branch.branch_index)] = frames
    return out


def sparse_age_stack(
    paths_by_branch: Mapping[int, Mapping[int, Coordinates]],
    shape: Sequence[int],
    *,
    dtype: np.dtype = np.uint8,
) -> np.ndarray:
    """Paint each branch's pixels with how many frames old they are.

    For every branch, each frame's ages are the previous frame's ages
    re-sampled at the same arc length from the base, plus one. Material beyond
    where the branch previously reached falls off the right of the
    interpolation and starts at age 1 -- it is new. Material that existed in the
    branch's first frame interpolates a NaN and stays unknown forever, which is
    the honest answer: the movie never saw it grow.

    Branches are painted in ascending index order, so where two overlap the
    higher index wins -- the same convention as the trajectory mask.
    """
    canvas = np.zeros(tuple(int(x) for x in shape), dtype=dtype)
    limit = int(np.iinfo(canvas.dtype).max)

    for branch_index in sorted(paths_by_branch):
        frames = paths_by_branch[branch_index]
        previous_distances: Optional[np.ndarray] = None
        previous_age: Optional[np.ndarray] = None

        for position, frame in enumerate(sorted(frames)):
            coordinates, link = (np.asarray(a) for a in frames[frame])
            if coordinates.shape[0] == 0:
                raise ExportError(
                    f"branch {branch_index} has no pixels at frame {frame}; the "
                    "branch selection drops empty paths, so these coordinates did "
                    "not come from it")
            distances = _arc_length(coordinates)

            if position == 0:
                age = np.nan * np.ones_like(distances)
            else:
                # A basis change moves where arc length is measured from. The
                # link path is added when it starts at the new path's own start
                # -- the branch was measured from further out and is now
                # measured from further in -- and subtracted otherwise.
                modifier = 0.0
                if link.shape[0] > 0:
                    shift = float(np.sum(np.linalg.norm(link[1:] - link[:-1], axis=-1)))
                    same_origin = np.linalg.norm(
                        np.asarray(link[0], dtype=float)
                        - np.asarray(coordinates[0], dtype=float)) == 0
                    modifier = shift if same_origin else -shift
                age = np.interp(distances + modifier, previous_distances,
                                previous_age, right=0) + 1

            previous_distances, previous_age = distances, age

            painted = np.where(np.isnan(age), UNKNOWN_AGE, age)
            highest = float(np.nanmax(painted)) if painted.size else 0.0
            if highest > limit:
                raise ExportError(
                    f"branch {branch_index} reaches age {highest:.0f} at frame {frame}, "
                    f"which does not fit in {np.dtype(dtype).name} (max {limit}). Ages "
                    "count frames, so a movie longer than that needs a wider dtype "
                    "rather than a silent wrap.")
            canvas[frame,
                   coordinates[:, 0].astype(int),
                   coordinates[:, 1].astype(int)] = painted.astype(dtype)
    return canvas


def sparse_age_from_branches(
    branches: Sequence,
    indices: Sequence[Mapping],
    shape: Sequence[int],
    *,
    dtype: np.dtype = np.uint8,
) -> np.ndarray:
    """:func:`sparse_age_stack` straight from a run's reconstructed branches."""
    return sparse_age_stack(branch_path_coordinates(branches, indices), shape,
                            dtype=dtype)
