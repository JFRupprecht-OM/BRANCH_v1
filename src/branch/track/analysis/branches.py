"""Branch reconstruction: which basis roots each tip, frame by frame.

A tip trajectory says *where* a tip was. A branch says *what it hangs off* --
the pixel path from a rooting basis to the tip, followed through time, switching
basis whenever the old one stops explaining the shape. That path is what the
length series measures, so this module decides the number a biologist reads.

Port of ``track_branch.get_branches``, ported literally and then guarded. The
reference is fragile in five distinct ways here (plan section D.6 plus one this
port found), and every guard below is an addition that raises where the
reference would have raised, hung, or mis-indexed -- never on an input the
reference handled.

Two properties of the emitted list surprise every reader, so they are stated
once:

* **Boundary frames are emitted twice.** The segment loop appends over
  ``range(current_t, next_max_t + 1)`` and then sets ``current_t = next_max_t``,
  so the frame that ends one segment also starts the next. Emitted-tuple counts
  therefore reach 14 on an 11-frame movie. This is not a defect to fix: the
  count is the sort key the packaged ``branches/<i>/`` numbering was built from,
  so "correcting" it would renumber every published branch.
* **The per-frame data is the *last* tuple emitted for that frame.**
  ``crop_branches_from_path`` collects into a dict keyed by frame, so the second
  emission of a boundary frame overwrites the first. :func:`select_branches`
  reproduces that, which is why :class:`TrackedBranch` can require strictly
  increasing frames while the emitted list has duplicates.

No networkx and no skan: this module works on the precomputed shortest-path and
coordinate dictionaries, exactly as ``branchtrack-copy``'s own copy of
``get_branches`` does.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import TrackConfig
from ..contracts import Detection, TrackedBranch, Trajectory
from ..matching.costs import jaccard, rooting_bases
from ..graph.paths import path_coordinates

Node = Tuple[int, int]
Basis = Tuple[Node, Node]

#: ``(frame, path_nodes, link_path_nodes)`` -- one tuple as ``get_branches``
#: emits it, duplicates included.
Emitted = Tuple[int, List[Node], List[Node]]

#: ``tracked_bases[t][i]`` is ``(track_id, node, edge_target)``; the reference
#: spells the same thing ``(track_id, u, (u, v))``, which carries ``u`` twice.
TrackedBasis = Tuple[int, Node, Node]
TrackedTip = Tuple[int, Node]


class BranchError(ValueError):
    """Raised when branch reconstruction cannot proceed on this input.

    Every use replaces a reference failure that was silent, unactionable or
    non-terminating. None of them fires on an input the reference completed.
    """


def _entry_at(entries: Sequence[Tuple[int, ...]], frame: int, what: str, track_id: int):
    """``entries[frame - entries[0][0]]``, with contiguity checked.

    The reference indexes trajectory samples by ``t - first_t``
    (``track_branch.py:66, 78, 88, 92, 135``), which is correct only while
    trajectories have no gaps. They have none today -- there is no gap closing,
    and :class:`Trajectory` asserts it -- but the assumption is invisible at the
    call site and would mis-index *silently* rather than fail if gap closing
    were ever added. Plan section D.6 #2.
    """
    offset = frame - entries[0][0]
    if 0 <= offset < len(entries) and entries[offset][0] == frame:
        return entries[offset]
    raise BranchError(
        f"{what} track {track_id} has no sample at frame {frame} where positional "
        f"indexing expects one (it spans frames {[e[0] for e in entries]}). Branch "
        "reconstruction indexes trajectory samples by 't - first_frame', which "
        "requires contiguous frames; v1 has no gap closing, so this means a "
        "trajectory was built with a hole in it."
    )


def _reachable_path(
    frame_paths: Mapping[Node, Mapping[Node, Sequence[Node]]],
    source: Node,
    target: Node,
    frame: int,
    tip_track_id: int,
) -> Sequence[Node]:
    """``frame_paths[source][target]``, with the missing case explained.

    The reference indexes this dictionary unchecked in two places
    (``track_branch.py:79`` and ``:89``). Neither can fail on a dictionary built
    by an undirected all-pairs search -- the rooting test already found a path
    between the same two nodes in the other direction -- so the only way here is
    a caller supplying an asymmetric dictionary, and saying so is more useful
    than a bare ``KeyError`` on a coordinate tuple.
    """
    outgoing = frame_paths.get(source, {})
    if target in outgoing:
        return outgoing[target]
    raise BranchError(
        f"tip track {tip_track_id}: no path from {source} to {target} at frame {frame}, "
        "although the rooting test found one in the opposite direction. The "
        "shortest-path dictionary is asymmetric -- it was not built by an undirected "
        "all-pairs search.")


def get_branches(
    tracked_bases: Sequence[Sequence[TrackedBasis]],
    tracked_tips: Sequence[Sequence[TrackedTip]],
    shortest_paths: Sequence[Mapping[Node, Mapping[Node, Sequence[Node]]]],
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    config: Optional[TrackConfig] = None,
) -> Dict[int, List[Emitted]]:
    """Walk each tip trajectory forward, choosing the basis that explains it longest.

    For every frame the candidate bases are those that root the tip -- the
    shortest path between them passes through no other basis -- and that outlive
    the current frame. Each candidate's lifetime is then *corrected* by how long
    its path to the tip stays Jaccard-stable, and the longest-surviving
    admissible candidate wins. Candidates whose path relates to the previous
    segment's path (either contains the previous basis, or is contained by it)
    are preferred, which is what keeps a branch's identity across a basis switch.

    Returns ``{tip_track_id: [(frame, path, link_path), ...]}`` in the
    reference's key order -- first appearance scanning frames ascending -- which
    is the order the branch numbering is derived from.
    """
    configuration = config or TrackConfig()
    min_jaccard = float(configuration.min_jaccard)
    tolerance = float(configuration.pixel_tolerance)

    if len(tracked_bases) != len(tracked_tips):
        raise BranchError(
            f"tracked_bases covers {len(tracked_bases)} frames and tracked_tips "
            f"{len(tracked_tips)}; both describe the same movie and must agree")

    tracked_branch: Dict[int, List[Tuple[int, Node]]] = {}
    tracked_base: Dict[int, List[TrackedBasis]] = {}
    base_to_track: Dict[Tuple[int, Node, Node], int] = {}

    for frame in range(len(tracked_tips)):
        for track_id, node, target in tracked_bases[frame]:
            tracked_base.setdefault(int(track_id), []).append((frame, node, target))
            base_to_track[(frame, node, target)] = int(track_id)
        for track_id, node in tracked_tips[frame]:
            tracked_branch.setdefault(int(track_id), []).append((frame, node))

    last_frame_of: Dict[int, int] = {
        track_id: max(entry[0] for entry in entries)
        for track_id, entries in tracked_base.items()
    }

    branch_paths: Dict[int, List[Emitted]] = {}
    for tip_track_id, tip_entries in tracked_branch.items():
        times = [entry[0] for entry in tip_entries]
        t_min, t_max = min(times), max(times)
        emitted: List[Emitted] = []
        current_t = t_min

        while current_t < t_max:
            current_node = _entry_at(tip_entries, current_t, "tip", tip_track_id)[1]

            candidates: List[Basis] = [
                (node, target)
                for track_id, node, target in tracked_bases[current_t]
                if last_frame_of[int(track_id)] > current_t
            ]
            rooting = rooting_bases([current_node], candidates,
                                    shortest_paths[current_t])[0][current_node]
            candidate_tracks = np.array(
                [base_to_track[(current_t, node, target)] for node, target in rooting],
                dtype=np.int64)

            if candidate_tracks.size == 0:
                # Plan section D.6 #3. The reference reduces over a zero-size
                # array at track_branch.py:114 and dies with a message naming
                # neither the tip nor the frame.
                raise BranchError(
                    f"tip track {tip_track_id} has no basis rooting it at frame "
                    f"{current_t} that survives past the frame, so there is nothing to "
                    "root the branch on. This is reachable when a tip's component "
                    "carries no branch basis -- check the label profile and "
                    "basis_min_edge_pixels before widening anything.")

            candidate_last = np.array([last_frame_of[int(i)] for i in candidate_tracks],
                                      dtype=np.int64)

            # Prefer bases whose path to the tip relates to the previous
            # segment's path: it either lies on it, or starts from the old
            # basis. That is what carries a branch's identity across a switch.
            if current_t > t_min:
                previous_path = emitted[-1][1]
                admissible = []
                for track_id in candidate_tracks:
                    node_now = _entry_at(tracked_base[int(track_id)], current_t,
                                         "basis", int(track_id))[1]
                    if node_now in previous_path:
                        admissible.append(True)
                        continue
                    # Short-circuited in the reference too: `previous_path[0]`
                    # is only reached when the containment test above fails.
                    if not previous_path:
                        raise BranchError(_EMPTY_PREVIOUS_PATH.format(
                            tip=tip_track_id, frame=current_t, line=79))
                    to_tip = _reachable_path(shortest_paths[current_t], node_now,
                                             current_node, current_t, tip_track_id)
                    admissible.append(previous_path[0] in to_tip)
                admissible_basis = np.array(admissible, dtype=bool)
            else:
                admissible_basis = np.ones_like(candidate_tracks, dtype=bool)

            corrected_last: List[int] = []
            stalled_flags: List[bool] = []
            for track_id, last in zip(candidate_tracks, candidate_last):
                stalled = False
                basis_entries = tracked_base[int(track_id)]
                node_now = _entry_at(basis_entries, current_t, "basis", int(track_id))[1]
                candidate_path = _reachable_path(shortest_paths[current_t], node_now,
                                                 current_node, current_t, tip_track_id)
                corrected = current_t
                for frame in range(current_t + 1, min(int(last) + 1, t_max + 1)):
                    node_then = _entry_at(basis_entries, frame, "basis", int(track_id))[1]
                    tip_then = _entry_at(tip_entries, frame, "tip", tip_track_id)[1]
                    if tip_then not in shortest_paths[frame][node_then]:
                        stalled = True
                        break
                    next_path = shortest_paths[frame][node_then][tip_then]
                    # `candidate_path` always belongs to the previous frame:
                    # either it was built at `current_t == frame - 1`, or the
                    # previous iteration advanced it. Hence indices[frame - 1].
                    before = path_coordinates(indices[frame - 1], candidate_path)
                    after = path_coordinates(indices[frame], next_path)
                    size = min(before.shape[0], after.shape[0])
                    # Neither slice is empty: a basis is a junction and a tip has
                    # one neighbour, so they are never the same node and every
                    # path here has at least two nodes. `matching.costs.jaccard` returns
                    # 0.0 on empty input where the reference raises; that
                    # divergence stays unreachable from here.
                    if jaccard(before[:size], after[:size], tolerance) < min_jaccard:
                        break
                    corrected = frame
                    candidate_path = next_path
                stalled_flags.append(stalled)
                corrected_last.append(corrected)

            stalled_array = np.array(stalled_flags, dtype=bool)
            corrected_array = np.array(corrected_last, dtype=np.int64)

            # Nothing improved on staying put, so give every candidate that did
            # not stall one more frame of credit and re-decide.
            if corrected_array.max() == current_t:
                corrected_array[~stalled_array] = corrected_array[~stalled_array] + 1

            if corrected_array.max() <= current_t:
                # Newly found, beyond plan section D.6: when *every* candidate
                # stalls, the reference leaves `next_max_t == current_t`, sets
                # `current_t = next_max_t`, and loops forever while appending a
                # tuple each pass. A hang with unbounded memory growth, not an
                # exception, so no input that reaches this ever produced an
                # artifact to reproduce.
                raise BranchError(
                    f"tip track {tip_track_id} cannot advance past frame {current_t}: "
                    f"all {corrected_array.size} rooting bases lose sight of the tip at "
                    "the next frame. The reference does not terminate on this input.")

            admissible_time = corrected_array > current_t
            all_criteria = admissible_basis * admissible_time
            if np.any(all_criteria):
                choice = int(np.argmax(corrected_array[all_criteria]))
                next_max_t = int(corrected_array[all_criteria][choice])
                next_basis_track = int(candidate_tracks[all_criteria][choice])
            else:
                choice = int(np.argmax(corrected_array))
                next_max_t = int(corrected_array[choice])
                next_basis_track = int(candidate_tracks[choice])

            basis_entries = tracked_base[next_basis_track]
            for frame in range(current_t, min(next_max_t + 1, t_max + 1)):
                node_then = _entry_at(basis_entries, frame, "basis", next_basis_track)[1]
                if frame > current_t or frame == t_min:
                    link_path: List[Node] = []
                else:
                    previous_path = emitted[-1][1]
                    if not previous_path:
                        raise BranchError(_EMPTY_PREVIOUS_PATH.format(
                            tip=tip_track_id, frame=frame, line=135))
                    reachable = shortest_paths[frame][previous_path[0]]
                    if node_then not in reachable:
                        raise BranchError(
                            f"tip track {tip_track_id} switches basis at frame {frame}, but "
                            f"the new basis {node_then} is unreachable from the old one "
                            f"{previous_path[0]}: the skeleton is disconnected between "
                            "them, so there is no path to charge the basis change to.")
                    link_path = list(reachable[node_then])

                tip_then = _entry_at(tip_entries, frame, "tip", tip_track_id)[1]
                reachable = shortest_paths[frame][node_then]
                next_path = list(reachable[tip_then]) if tip_then in reachable else []
                emitted.append((frame, next_path, link_path))
            current_t = next_max_t

        branch_paths[tip_track_id] = emitted

    return branch_paths


_EMPTY_PREVIOUS_PATH = (
    "tip track {tip} has an empty path in the frame before {frame}, so there is no "
    "basis to measure the switch from (the reference raises IndexError at "
    "track_branch.py:{line}). An empty path means the tip was unreachable from its "
    "chosen basis -- the skeleton broke between them."
)


def select_branches(
    branch_paths: Mapping[int, Sequence[Emitted]],
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    config: Optional[TrackConfig] = None,
) -> List[TrackedBranch]:
    """Sort, drop and number the branches exactly as ``extract_branches`` does.

    Three steps, and the order matters because each feeds the next:

    1. sort by **descending emitted-tuple count** -- ``np.argsort(counts)[::-1]``;
    2. keep only frames whose path has pixel coordinates, collapsing a
       twice-emitted boundary frame onto its *last* emission;
    3. drop branches present in fewer than ``min_branch_frames`` frames, and
       label the survivors with their position in the sorted order.

    Step 3 assigns the label **before** the drop, so removing a branch does not
    renumber the ones after it and the numbering can carry holes. On input from
    :func:`get_branches` it never does, and the reason is worth stating because
    it is not obvious: a branch spanning three or more frames needs at least two
    segments, hence at least three emitted tuples, while a branch that the drop
    removes spans at most two frames and so emitted at most two tuples.
    Descending order therefore puts every dropped branch after every kept one.
    Measured: all 26 packaged movies number their branches ``0..n-1`` with no
    gaps. A hole is reachable only from hand-built input.

    ``np.argsort`` defaults to an unstable quicksort and 93.3 % of branches share
    their key on the real corpus, so ``config.branch_sort_kind`` selects the kind
    and ``run.json`` records it. Reversing a *stable* ascending sort is not a
    stable descending sort -- ties come out in reverse insertion order -- which
    is why both kinds are reproduced through ``[::-1]`` rather than by sorting
    descending directly.
    """
    configuration = config or TrackConfig()
    if not branch_paths:
        return []

    keys = np.array(list(branch_paths.keys()), dtype=np.int64)
    counts = np.array([len(branch_paths[int(key)]) for key in keys], dtype=np.int64)
    order = np.argsort(counts, kind=configuration.branch_sort_kind)[::-1]

    selected: List[TrackedBranch] = []
    for label, key in enumerate(keys[order]):
        emitted = branch_paths[int(key)]
        frames: Dict[int, Tuple[List[Node], List[Node]]] = {}
        for frame, path, link_path in emitted:
            if path_coordinates(indices[frame], path).shape[0] > 0:
                frames[int(frame)] = (list(path), list(link_path))
        if len(frames) < int(configuration.min_branch_frames):
            continue
        ordered = sorted(frames)
        selected.append(TrackedBranch(
            tip_track_id=int(key),
            frames=ordered,
            path_nodes=[frames[frame][0] for frame in ordered],
            link_path_nodes=[frames[frame][1] for frame in ordered],
            branch_index=int(label),
            emitted_count=int(len(emitted)),
        ))
    return selected


def tracked_by_frame(
    trajectories: Sequence[Trajectory],
    detections_by_frame: Sequence[Sequence[Detection]],
    kind: str,
) -> List[List[Tuple]]:
    """Rebuild the reference's per-frame ``(track_id, node[, edge_target])`` lists.

    A :class:`Trajectory` records a detection index, not a basis edge, so the
    ``(node, edge_target)`` pair that gives a basis its identity is recovered by
    joining back onto the frame's detections. Rows come out in detection order
    within each frame, which is the order the packaged artifacts encode.
    """
    track_of: Dict[Tuple[int, int], int] = {}
    for trajectory in trajectories:
        if trajectory.kind != kind:
            continue
        for observation in trajectory.observations:
            track_of[(int(observation.frame), int(observation.detection_index))] = \
                int(trajectory.track_id)

    by_frame: List[List[Tuple]] = []
    for frame, detections in enumerate(detections_by_frame):
        rows: List[Tuple] = []
        for detection in sorted((d for d in detections if d.kind == kind),
                                key=lambda d: d.index):
            try:
                track_id = track_of[(frame, int(detection.index))]
            except KeyError:
                raise BranchError(
                    f"{kind} detection {detection.index} in frame {frame} belongs to no "
                    "trajectory. Every detection is assigned a track id when the "
                    "matchings are chained, so the trajectories and the detections come "
                    "from different runs.") from None
            rows.append((track_id, detection.node, detection.edge_target)
                        if kind == "basis" else (track_id, detection.node))
        by_frame.append(rows)
    return by_frame


def reconstruct_branches(
    trajectories: Sequence[Trajectory],
    detections_by_frame: Sequence[Sequence[Detection]],
    shortest_paths: Sequence[Mapping[Node, Mapping[Node, Sequence[Node]]]],
    indices: Sequence[Mapping[Node, Mapping[Node, np.ndarray]]],
    config: Optional[TrackConfig] = None,
) -> List[TrackedBranch]:
    """Tip and basis trajectories in, numbered branches out.

    The one-call entry point: it rebuilds the reference's per-frame views,
    reconstructs the branch paths, then sorts, drops and numbers them.
    """
    configuration = config or TrackConfig()
    branch_paths = get_branches(
        tracked_by_frame(trajectories, detections_by_frame, "basis"),
        tracked_by_frame(trajectories, detections_by_frame, "tip"),
        shortest_paths, indices, configuration)
    return select_branches(branch_paths, indices, configuration)
