"""Chaining per-frame matchings into trajectories with stable identifiers.

Track ids follow the reference's assignment order exactly, because the packaged
artifacts encode it: every detection in frame 0 gets an id first, in detection
order, and then each birth takes the next id as the frames are walked forward.
Renumbering afterwards -- by lifetime, by position, by anything -- would change
every stored table.

There is **no gap closing**. A detection that fails to match ends its trajectory,
and a detection with no predecessor starts a new one; a tip that disappears for a
frame and returns becomes two trajectories, not one. That is the reference's
behaviour and the validated baseline, and it is what makes trajectory frames
contiguous by construction -- which ``Trajectory`` asserts and the branch stage
relies on.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts import Detection, Observation, Trajectory


def chain_matchings(
    backward: Sequence[np.ndarray],
    counts: Sequence[int],
) -> List[List[int]]:
    """Assign a track id to every detection, frame by frame.

    ``backward[t][j]`` is the source index in frame ``t`` matched to detection
    ``j`` in frame ``t + 1``, or ``-1`` for a birth. ``counts[t]`` is how many
    detections frame ``t`` holds -- passed in rather than inferred, because a
    frame with no detections produces no matching row and would otherwise vanish.

    Returns ``ids[t][i]``: the track id of detection ``i`` in frame ``t``.
    """
    if not counts:
        return []
    ids: List[List[int]] = [[-1] * count for count in counts]
    next_id = 0
    for i in range(counts[0]):
        ids[0][i] = next_id
        next_id += 1
    for t, matching in enumerate(backward):
        if t + 1 >= len(counts):
            break
        for j in range(counts[t + 1]):
            source = int(matching[j]) if j < len(matching) else -1
            if source == -1:
                ids[t + 1][j] = next_id
                next_id += 1
            else:
                ids[t + 1][j] = ids[t][source]
    return ids


def build_trajectories(
    ids: Sequence[Sequence[int]],
    detections_by_frame: Sequence[Sequence[Detection]],
    kind: str,
) -> List[Trajectory]:
    """Group detections by track id into :class:`Trajectory` objects.

    Sorted by track id so the output order is the reference's emission order and
    the exported tables are byte-comparable.
    """
    grouped: Dict[int, List[Tuple[int, Detection]]] = {}
    for t, frame_ids in enumerate(ids):
        for i, track_id in enumerate(frame_ids):
            if track_id < 0:
                continue
            grouped.setdefault(int(track_id), []).append((t, detections_by_frame[t][i]))

    trajectories = []
    for track_id in sorted(grouped):
        samples = sorted(grouped[track_id], key=lambda pair: pair[0])
        observations = [
            Observation(frame=t, detection_index=detection.index,
                        row=float(detection.node[0]), column=float(detection.node[1]),
                        angle=detection.angle)
            for t, detection in samples
        ]
        trajectories.append(Trajectory(track_id=track_id, kind=kind,
                                       observations=observations))
    return trajectories


def track_table(trajectories: Sequence[Trajectory]) -> np.ndarray:
    """``(N, 4)`` float64 ``[track_id, frame, row, column]``.

    Rows are emitted frame by frame and, within a frame, in detection order --
    the order the reference concatenated them in, which is what the packaged
    ``.npz`` files hold.
    """
    rows = []
    by_frame: Dict[int, List[Tuple[int, Observation]]] = {}
    for trajectory in trajectories:
        for observation in trajectory.observations:
            by_frame.setdefault(observation.frame, []).append(
                (trajectory.track_id, observation))
    for frame in sorted(by_frame):
        for track_id, observation in sorted(by_frame[frame],
                                            key=lambda pair: pair[1].detection_index):
            rows.append([float(track_id), float(frame),
                         float(observation.row), float(observation.column)])
    if not rows:
        return np.zeros((0, 4), dtype=np.float64)
    return np.array(rows, dtype=np.float64)


def identity_partition(table: np.ndarray) -> set:
    """Trajectories as sets of ``(frame, row, column)``, ignoring the ids.

    Two runs can disagree on every id and still have found the same
    trajectories, which is what M6's structural gate compares. Comparing tables
    byte for byte cannot tell "the same answer, numbered differently" from "a
    different answer", and those need different responses.
    """
    groups: Dict[int, set] = {}
    for track_id, frame, row, column in np.asarray(table, dtype=float):
        groups.setdefault(int(track_id), set()).add((int(frame), int(row), int(column)))
    return {frozenset(members) for members in groups.values()}
