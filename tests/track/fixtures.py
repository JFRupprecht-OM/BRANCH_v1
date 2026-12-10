"""Synthetic skeleton stacks for Branch.Track tests.

Every fixture is generated in code. Nothing here reads a file, so the whole
Branch.Track regression path runs in a clean clone with no ``data/``
provisioning -- see ``docs/BRANCH_TRACK_IMPLEMENTATION_PLAN.md`` sections 0.6
and E.4. The 19-frame TIFF under ``reference/branchtrack-copy/examples/data/``
is gitignored and deliberately not used.

Label alphabet (``DendroTreeLabelArray``, plan section A.4):

``0`` background, ``1`` ordinary skeleton, ``2`` contact *or* soma depending on
the profile, ``3`` root. Which meaning ``2`` carries is a property of the
profile, never of the filename.

Each builder returns a fresh ``(T, Y, X)`` ``uint8`` array. Fresh matters: the
legacy ``to_graph`` mutates the array it is handed, so a shared module-level
constant would be corrupted by the first caller.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "FIXTURES",
    "binary_y",
    "soma_marked_y",
    "root_ring",
    "contact_closed_loop",
    "two_bases_one_junction",
    "dropped_middle_frame",
    "empty_frame",
    "single_frame",
    "degenerate_rescale",
    "noisy_edges",
    "spurious_spur",
    "close_tips",
    "abrupt_motion",
    "two_frame_tip",
    "full_retraction",
    "boundary_tips",
    "topology_change",
    "isolated_loop",
    "junctionless_frame",
    "equal_lifetime_branches",
    "build",
]


def _blank(frames: int, size: int = 48) -> np.ndarray:
    return np.zeros((frames, size, size), dtype=np.uint8)


def _line(frame: np.ndarray, r0: int, c0: int, r1: int, c1: int, value: int = 1) -> None:
    """Draw an 8-connected line. Bresenham, written out so the fixtures do not
    depend on skimage.draw and stay reproducible across its versions."""
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        frame[r, c] = value
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc


def binary_y(frames: int = 4) -> np.ndarray:
    """A Y whose two upper arms lengthen by one pixel per frame.

    Three tips and one junction throughout, so trajectories are unambiguous and
    every tip should survive from the first frame to the last. This is the
    fixture for linking and assignment, not for graph construction: it exercises
    no root, contact or soma handling.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 40, 24, 24, 24)          # stem
        _line(f, 24, 24, 14 - t, 14 - t)  # left arm, grows
        _line(f, 24, 24, 14 - t, 34 + t)  # right arm, grows
    return stack


def soma_marked_y(frames: int = 4) -> np.ndarray:
    """``binary_y`` with a soma blob at the stem base, labelled ``2``.

    Under ``soma_marked_v1`` the adapter promotes the dilated rim of the blob to
    ``3`` and erases the blob, which is the profile that produced the packaged
    26-movie artifacts.
    """
    stack = binary_y(frames)
    for t in range(frames):
        stack[t, 40:44, 22:27] = 2
    return stack


def root_ring() -> np.ndarray:
    """A soma wide enough that its dilation yields several label-3 pixels.

    This is the fixture that separates the two graph builders (plan section
    D.3): ``to_graph`` keeps only ``root[0][0]`` and punches a radius-3 disk,
    while ``mask2nx`` promotes every label-3 pixel and joins the survivors to a
    centroid super-node. On a single root pixel they agree; here they must not.
    """
    stack = _blank(3, size=56)
    for t in range(3):
        f = stack[t]
        for col in (18, 28, 38):                  # three stems into one soma
            _line(f, 40, col, 20 - t, col)
        f[41:46, 16:41] = 2                       # wide soma bar
    return stack


def contact_closed_loop() -> np.ndarray:
    """A cycle closed by two ``2`` pixels, plus a free tip.

    Under ``contact_marked_v1`` (``has_contact=True``) both builders delete
    pixels outside {1,3}, which opens the loop; ``mask2nx`` additionally removes
    one edge per ``nx.cycle_basis`` element when ``has_root`` is also set. This
    fixture is what makes that branch observable (plan section C.3, finding M-2).
    """
    stack = _blank(3, size=48)
    for t in range(3):
        f = stack[t]
        _line(f, 30, 12, 14, 12)      # left side
        _line(f, 30, 32, 14, 32)      # right side
        _line(f, 14, 12, 14, 32)      # top bar closes the loop
        _line(f, 30, 12, 40, 12)      # tail below the loop
        _line(f, 30, 22, 40, 30)      # free branch off the bottom
        _line(f, 30, 12, 30, 32)      # bottom bar
        f[30, 21] = 2                 # contact pixels on the bottom bar
        f[30, 23] = 2
    return stack


def two_bases_one_junction() -> np.ndarray:
    """A degree-4 junction: four bases sharing one ``(row, column)``.

    A basis is recorded at its junction coordinate plus an angle
    (``branchtrack.py:41-46``), so sorting detections on position alone is not a
    total order. Measured on the real corpus: 219 bases at 84 distinct positions
    on one frame. This is the minimal reproduction (plan section 0.5.7, finding
    B-4).
    """
    stack = _blank(3, size=48)
    for t in range(3):
        f = stack[t]
        _line(f, 24, 24, 24, 8)       # west
        _line(f, 24, 24, 24, 40)      # east
        _line(f, 24, 24, 8, 24)       # north
        _line(f, 24, 24, 40, 24)      # south
    return stack


def dropped_middle_frame() -> np.ndarray:
    """One side branch vanishes at frame 1 while the rest of the tree persists.

    The persistent branch keeps a junction, and therefore bases, in every frame,
    so basis tracking still has anchors across both frame pairs; only the second
    tip disappears and returns. Without that the frame would have no bases at
    all and the fixture would be testing something else.

    The corpus contains no branch-path gaps at all -- proven in M1 by the
    never-interpolated ``angle`` column having zero NaN across 20,497 rows -- so
    the correction-indexing hazard of plan section D.6 #5 cannot be
    characterized from data. Only a constructed gap exercises it.
    """
    stack = _blank(3, size=48)
    for t in range(3):
        f = stack[t]
        _line(f, 42, 24, 10, 24)      # trunk, always present
        _line(f, 32, 24, 22, 40)      # persistent side branch -> stable basis
        if t != 1:
            _line(f, 20, 24, 12, 8)   # transient side branch, gone at t == 1
    return stack


def empty_frame() -> np.ndarray:
    """Frame 1 is entirely background.

    ``to_graph`` on an empty frame yields an empty graph, so the frame pair has
    no admissible links and every detection must die and be reborn.
    """
    stack = binary_y(3)
    stack[1] = 0
    return stack


def single_frame() -> np.ndarray:
    """One frame. There is no frame pair, so the tracker has nothing to link."""
    return binary_y(1)


def degenerate_rescale() -> np.ndarray:
    """Two identical frames carrying exactly one branch basis between them.

    A basis needs an incident edge longer than four coordinate pixels, so the
    two three-pixel stubs at the top of the T produce none and only the stem
    does. With a single admissible pair in the whole movie the movie-wide
    rescale gets ``max == min``.

    Measured behaviour, and it is worse than a crash. The basis stage does
    **not** raise: ``1000 / (max - min)`` evaluates to ``inf``, ``(m - min) *
    inf`` is ``nan``, and ``flow_match`` tests ``nan < inf`` -- which is False --
    so no candidate edge is ever added. Two bases at an *identical* position
    with an *identical* angle are therefore scored as a death plus a birth and
    end up in two different tracks. The perfect-match case yields the worst
    possible answer, silently. The tip stage then raises separately
    (``structure_based_point_tracking.py:101``) because no tip has an admissible
    cost. The port must guard the rescale explicitly; plan section C.7.
    """
    stack = _blank(2, size=48)
    for t in range(2):
        f = stack[t]
        _line(f, 40, 24, 20, 24)      # stem: the only edge long enough to base
        _line(f, 20, 24, 20, 21)      # 3-pixel stub, too short for a basis
        _line(f, 20, 24, 20, 27)      # 3-pixel stub, too short for a basis
    return stack


def noisy_edges(frames: int = 4) -> np.ndarray:
    """``binary_y`` whose left arm wobbles instead of running straight.

    Plan section E.3, "noise on skeleton edges". The topology is unchanged --
    same three tips, same junction -- but the pixel path is longer and its
    coordinates move, which is what the structural tip cost is computed from.
    A real skeleton never runs straight, so this is the shape of the input the
    tracker actually sees.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 40, 24, 24, 24)                       # stem, straight
        _line(f, 24, 24, 14 - t, 34 + t)               # right arm, straight
        # Left arm: straight segments of changing slope, so the path wanders
        # around the diagonal without ever doubling back on itself. A per-pixel
        # staircase looks like more noise but is not a skeleton -- its corners
        # are two pixels wide, and skan splits them into extra nodes and
        # self-loops, which is a different fixture entirely.
        waypoints = [(24, 24), (21, 22), (18, 19), (15, 17), (12 - t, 14 - t)]
        for (r0, c0), (r1, c1) in zip(waypoints, waypoints[1:]):
            _line(f, r0, c0, r1, c1)
    return stack


def spurious_spur(frames: int = 4) -> np.ndarray:
    """A three-pixel spur off the stem, which produces **no basis**.

    ``branchtrack.py:41-46`` keeps an incident edge only when its stored path
    has more than four coordinate pixels, so a short skeletonization artefact
    is absorbed into the junction rather than becoming a branch. It still adds
    a junction and a tip, which is the part that surprises: the spur is
    invisible to the basis stage and visible to the tip stage.
    """
    stack = binary_y(frames)
    for t in range(frames):
        _line(stack[t], 33, 24, 33, 21)                # three pixels, no basis
    return stack


def close_tips(frames: int = 4) -> np.ndarray:
    """Two tips four pixels apart -- inside ``pixel_dist_accepted``.

    The structural cost calls two paths the same when every point of one lies
    within five pixels of the other, so a pair this close scores ``1 - jaccard
    = 0`` **both** ways round: the cost cannot tell the right pairing from the
    crossed one, and only the assignment separates them.

    A third branch, far away, is what keeps the movie trackable at all. Without
    it every admissible tip cost is exactly zero, the movie-wide rescale has no
    range, and the run is refused -- which is correct but tests the guard rather
    than the close pair.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 40, 24, 20, 24)                       # stem
        # The prongs separate at once and then run parallel, so the skeleton
        # stays one pixel wide: two lines drawn from the same point at a narrow
        # angle would touch for several pixels and stop being a skeleton at all.
        _line(f, 20, 24, 18, 22)
        _line(f, 18, 22, 10 - t, 22)                   # left prong
        _line(f, 20, 24, 18, 26)
        _line(f, 18, 26, 10 - t, 26)                   # right prong, 4 px away
        _line(f, 32, 24, 36, 38 + t)                   # a branch the cost can see
    return stack


def abrupt_motion(frames: int = 6) -> np.ndarray:
    """The whole tree jumps 60 pixels between frames 2 and 3.

    ``tip_max_dist`` is 48, so the gate rejects every pair across the jump and
    no tip can be the same track on both sides. Two trajectories is the correct
    answer, not a failure -- the tracker is being asked to *refuse* a link.
    Six frames, so each half spans three and survives the branch persistence
    drop; the split is then visible in the branches as well as the tracks.
    """
    stack = _blank(frames, size=128)
    for t in range(frames):
        f = stack[t]
        offset = 0 if t < 3 else 60
        _line(f, 100, 30 + offset, 60, 30 + offset)            # stem
        _line(f, 60, 30 + offset, 40 - t, 12 + offset)         # left arm
        _line(f, 60, 30 + offset, 40 - t, 48 + offset)         # right arm
    return stack


def two_frame_tip(frames: int = 4) -> np.ndarray:
    """A side branch present in exactly two frames.

    Long enough to be tracked, short enough that the persistence drop removes
    it: ``select_branches`` keeps only branches spanning three frames or more,
    so this one has a trajectory and no ``branches/<i>/`` directory.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 42, 24, 10, 24)                       # trunk
        _line(f, 32, 24, 22, 40)                       # persistent side branch
        if t in (1, 2):
            _line(f, 20, 24, 12, 8)                    # present in two frames only
    return stack


def full_retraction(frames: int = 4) -> np.ndarray:
    """A branch that shrinks to nothing and is gone by the last frame.

    Retraction to zero is a real biological event, and the interesting part is
    the frame the branch vanishes: its tip has no successor, so the trajectory
    must end rather than jumping to some other tip.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 42, 24, 10, 24)                       # trunk
        _line(f, 32, 24, 22, 40)                       # persistent side branch
        reach = 16 - 6 * t                             # 16, 10, 4, gone
        if reach > 4:
            _line(f, 20, 24, 20, 24 - reach)
    return stack


def boundary_tips(frames: int = 4) -> np.ndarray:
    """Tips on the first row and the last column of the frame.

    Everything downstream clips: the surrounding ray is masked to the movie,
    the contact disk is shape-limited, and the crop box is clamped. A tip
    sitting on the border is where an off-by-one in any of those shows up.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 24, 24, 0, 24)                        # tip on row 0
        _line(f, 24, 24, 24, 47)                       # tip on the last column
        _line(f, 24, 24, 40 - t, 10)                   # an interior arm, growing
    return stack


def topology_change(frames: int = 4) -> np.ndarray:
    """One junction becomes two as a branch slides along the stem.

    The detection set changes shape rather than position, which is the case
    where "the same branch" stops being a question about coordinates. Basis
    identity is the ``(node, edge_target)`` pair, so a slide creates and
    destroys bases even where the tips barely move.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 42, 24, 10, 24)                       # trunk
        _line(f, 26, 24, 16, 38)                       # right branch, fixed
        _line(f, 26 - 4 * t, 24, 16 - 4 * t, 10)       # left branch, sliding up
    return stack


def isolated_loop(frames: int = 4) -> np.ndarray:
    """A free-floating closed ring beside a Y.

    ``skan`` emits a closed path as an edge from a node to **itself**, and
    networkx counts a self-loop twice in ``degree`` while the reference counts
    *neighbours*. The ring's node therefore has one neighbour and degree two,
    so ``degree`` would call it a junction where the reference calls it a tip.
    No other fixture contains a self-loop, and using ``degree`` once cost two
    tip tracks on real data while every unit test passed.
    """
    stack = binary_y(frames)
    for t in range(frames):
        f = stack[t]
        # A diamond, not a square: diagonal sides stay one pixel wide, where a
        # square's corners double up and skan splits the ring into several
        # paths instead of the single closed one this case is about.
        _line(f, 38, 41, 41, 44)
        _line(f, 41, 44, 44, 41)
        _line(f, 44, 41, 41, 38)
        _line(f, 41, 38, 38, 41)
    return stack


def junctionless_frame(frames: int = 5) -> np.ndarray:
    """Frame 1 is a bare line: two tips and no junction anywhere.

    With no junction there is no basis, so that frame pair has no anchor and
    every tip cost is ``inf``. The movie-wide rescale skips the pair -- it holds
    no finite cost -- and the remaining pairs still scale, so the run succeeds
    and the tips simply cannot link across the gap. A movie where *no* frame has
    a junction is refused instead, by ``rescale_costs``.

    Five frames, so the three after the gap still form a branch: the case shows
    both halves, what the gap severs and what survives it.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 40, 24, 14, 24)                       # stem, always present
        if t != 1:
            _line(f, 24, 24, 14 - t, 34 + t)           # the only junction-maker
    return stack


def equal_lifetime_branches(frames: int = 4) -> np.ndarray:
    """Two mirror-image branches, so their sort keys tie exactly.

    ``np.argsort`` defaults to an unstable quicksort and 93 % of branches share
    a key on the real corpus, so the index-to-label mapping is undefined for
    almost all of them. Symmetry here makes that tie deliberate rather than
    incidental, and the test asserts the numbering is at least *stable across
    runs* -- which is what reproducibility needs, and is weaker than being
    defined.
    """
    stack = _blank(frames)
    for t in range(frames):
        f = stack[t]
        _line(f, 40, 24, 20, 24)                       # stem
        _line(f, 20, 24, 12 - t, 18 - t)               # left arm
        _line(f, 20, 24, 12 - t, 30 + t)               # right arm, mirrored
    return stack


#: Name -> builder. Keep the order stable: golden files are keyed by name and a
#: reordering would silently repoint them. Append; never insert.
FIXTURES = {
    "binary_y": binary_y,
    "soma_marked_y": soma_marked_y,
    "root_ring": root_ring,
    "contact_closed_loop": contact_closed_loop,
    "two_bases_one_junction": two_bases_one_junction,
    "dropped_middle_frame": dropped_middle_frame,
    "empty_frame": empty_frame,
    "single_frame": single_frame,
    "degenerate_rescale": degenerate_rescale,
    # The plan's section E.3 difficult cases, added in M9.
    "noisy_edges": noisy_edges,
    "spurious_spur": spurious_spur,
    "close_tips": close_tips,
    "abrupt_motion": abrupt_motion,
    "two_frame_tip": two_frame_tip,
    "full_retraction": full_retraction,
    "boundary_tips": boundary_tips,
    "topology_change": topology_change,
    "isolated_loop": isolated_loop,
    "junctionless_frame": junctionless_frame,
    "equal_lifetime_branches": equal_lifetime_branches,
}


def build(name: str) -> np.ndarray:
    """Return a fresh stack for ``name``; raise with the valid names if unknown."""
    try:
        builder = FIXTURES[name]
    except KeyError:
        raise KeyError(f"unknown fixture {name!r}; expected one of {sorted(FIXTURES)}") from None
    return builder()
