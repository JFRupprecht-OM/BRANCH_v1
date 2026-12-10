"""Tracking metrics: link P/R/F1, complete tracks (CT), and track fraction (TF).

Port of ``flow_matching/validation_tracking.py``. File-oriented and model-free,
matching ``branch/bud/evaluation.py``: it loads tables, scores them, and writes
a report. No checkpoint is loaded because Branch.Track has no model.

All three metrics compare **exact coordinates**. A predicted point counts as the
same detection as a ground-truth point only when ``(frame, row, column)`` match
to the bit -- the reference tests ``np.linalg.norm(...) == 0``. That is a strong
convention and it is deliberate: these datasets are simulated, so the ground
truth is on the same pixel grid as the prediction and a tolerance would let a
tracker score for finding a *different* tip.

Three conventions that look like bugs and are not:

* **CT filters with ``>=`` on both sides; TF filters with ``>`` on the ground
  truth only** (``validation_tracking.py:97-98`` against ``:127-128``, where the
  prediction-side filter is commented out). Both published numbers depend on
  which one they used, so both are preserved verbatim (plan section D.4a).
* **A corpus number is not a mean of per-movie numbers.** ``TP``/``FP``/``FN``
  and ``Trc``/``Tgt``/``Tpred`` are summed and the ratios *recomputed*; track
  fractions are concatenated and averaged over all tracks. Averaging per-movie
  ratios instead gives a different, plausible-looking answer (plan section E.5).
* **TF's flow graph keeps the reference's string node names and insertion
  order**, for the same reason ``matching.assignment.flow_match`` does: ``min_cost_flow``
  returns *an* optimum and the build order picks which.

Imports networkx, because ``track_fraction_score`` solves a min-cost flow of its
own, and ``graph.construction``, because the ground truth is built from a label stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import TrackConfig
from ..contracts import LabelProfile

#: The fixed-point scale ``track_fraction_score`` rounds benefits onto before
#: handing them to an integer min-cost flow (``validation_tracking.py:130``).
TF_FACTOR = 100000

#: Column order of every track table this module consumes.
TRACK_COLUMNS = ("track_id", "frame", "row", "column")


class EvaluationError(ValueError):
    """Raised when tracks cannot be scored as given."""


def _table(array: np.ndarray, name: str) -> np.ndarray:
    """Validate a ``(N, 4)`` track table and return it as float64.

    Non-finite values are refused. The reference compares coordinates with
    ``norm(a - b) == 0``, and ``nan`` is never equal to itself, so a ``nan``
    coordinate would silently never match anything -- and the dictionary
    lookup this port uses instead *would* match it to itself. Refusing keeps
    the two equivalent.
    """
    table = np.asarray(array, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != len(TRACK_COLUMNS):
        raise EvaluationError(
            f"{name} must be (N, 4) [{', '.join(TRACK_COLUMNS)}]; got shape {table.shape}")
    if table.size and not np.all(np.isfinite(table)):
        raise EvaluationError(
            f"{name} carries non-finite values. Coordinates are compared for exact "
            "equality, and NaN equals nothing -- including itself -- so such a row "
            "could never be matched and would be counted as a miss without saying so.")
    return table


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    """``numerator / denominator``, or ``None`` when it is undefined.

    ``None`` rather than ``0.0``: an empty prediction has *no* precision, and
    calling that zero asserts every prediction was wrong when none was made.
    The reference raises ``ZeroDivisionError`` here (plan section D.6 #6), which
    is a recorded divergence -- the counts beside the ratio say why it is
    absent. ``None`` also serialises as JSON ``null``, where ``nan`` does not.
    """
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


@dataclass
class LinkScore:
    """Per-link agreement. ``precision``/``recall``/``f1`` may be ``None``."""

    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> Optional[float]:
        return _ratio(self.true_positives, self.true_positives + self.false_positives)

    @property
    def recall(self) -> Optional[float]:
        return _ratio(self.true_positives, self.true_positives + self.false_negatives)

    @property
    def f1(self) -> Optional[float]:
        precision, recall = self.precision, self.recall
        if precision is None or recall is None:
            return None
        return _ratio(2 * precision * recall, precision + recall)

    def to_dict(self) -> Dict[str, Any]:
        return {"TP": int(self.true_positives), "FP": int(self.false_positives),
                "FN": int(self.false_negatives), "precision": self.precision,
                "recall": self.recall, "f1": self.f1}


@dataclass
class CompleteTrackScore:
    """How many ground-truth tracks were reproduced end to end."""

    reconstructed: int
    ground_truth: int
    predicted: int
    min_track_length: int = 0

    @property
    def ct(self) -> Optional[float]:
        return _ratio(2 * self.reconstructed, self.ground_truth + self.predicted)

    def to_dict(self) -> Dict[str, Any]:
        return {"Trc": int(self.reconstructed), "Tgt": int(self.ground_truth),
                "Tpred": int(self.predicted), "CT": self.ct,
                "min_track_length": int(self.min_track_length)}


@dataclass
class TrackFractionScore:
    """One fraction per *matched* ground-truth track.

    Unmatched ground-truth tracks contribute **nothing**, not a zero: the
    reference's ``list_fraction.append(0)`` is commented out
    (``validation_tracking.py:206-207``). So ``mean`` is an average over matched
    tracks only, and ``matched`` beside it is what makes that readable.
    """

    fractions: List[float] = field(default_factory=list)
    ground_truth: int = 0
    min_track_length: int = 0

    @property
    def matched(self) -> int:
        return len(self.fractions)

    @property
    def mean(self) -> Optional[float]:
        if not self.fractions:
            return None
        return float(np.mean(self.fractions))

    def to_dict(self) -> Dict[str, Any]:
        return {"TF": self.mean, "matched": self.matched,
                "Tgt": int(self.ground_truth),
                "min_track_length": int(self.min_track_length)}


@dataclass
class TrackMetrics:
    """Every metric for one prediction against one ground truth, on one movie."""

    link: LinkScore
    complete_track: CompleteTrackScore
    complete_track_min: CompleteTrackScore
    fraction: TrackFractionScore
    fraction_min: TrackFractionScore
    min_track_length: int = 20
    label: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "min_track_length": int(self.min_track_length),
                "link": self.link.to_dict(),
                "complete_track": self.complete_track.to_dict(),
                "complete_track_min": self.complete_track_min.to_dict(),
                "fraction": self.fraction.to_dict(),
                "fraction_min": self.fraction_min.to_dict()}


# --- ground truth ---------------------------------------------------------


def generate_ground_truth_tracks(
    tip_id_stack: np.ndarray,
    config: Optional[TrackConfig] = None,
) -> np.ndarray:
    """``tip_id.tif`` -> a ``(N, 4)`` track table.

    Each tip pixel of the stack carries its own track id. The geometry comes
    from the graph -- tips are nodes with one neighbour, exactly as in tracking
    -- and the identity is then read back out of the **original** stack at that
    coordinate. So the binarisation loses nothing: it only stops the ids from
    being mistaken for skeleton labels.

    The builder is forced to ``binary_v1``: the stack has no soma, no root and
    no contact, and ``has_root=True`` would punch a disk out of it. A caller's
    ``graph_builder`` choice is honoured, because that is the one thing about
    the ground truth that can legitimately differ.
    """
    from ..graph.detection import split_nodes
    from ..graph.construction import build_graph
    from ..labels import track_id_mask

    configuration = config or TrackConfig()
    if configuration.label_profile is not LabelProfile.BINARY:
        configuration = TrackConfig.from_dict({**configuration.to_dict(),
                                               "label_profile": LabelProfile.BINARY.value})
    stack = np.asarray(tip_id_stack)
    mask = track_id_mask(stack)

    rows = []
    for frame in range(stack.shape[0]):
        graph = build_graph(mask[frame], configuration)
        # A frame with no tips contributes no rows. The reference indexes
        # `tips[:, 0]` on an empty array and dies with an IndexError; there is
        # nothing to reproduce in that, and a simulated movie can legitimately
        # start or end empty.
        tips, _ = split_nodes(graph)
        for node in tips:
            track_id = stack[frame, int(node[0]), int(node[1])]
            rows.append([float(track_id), float(frame), float(node[0]), float(node[1])])
    if not rows:
        return np.zeros((0, 4), dtype=np.float64)
    return np.array(rows, dtype=np.float64)


# --- metrics --------------------------------------------------------------


def _by_track(table: np.ndarray) -> Dict[float, np.ndarray]:
    """Split a table into per-track arrays ordered by frame.

    Track ids come out ascending (``np.unique``) and rows within a track are
    ordered by ``np.argsort`` on the frame column, both as the reference does.
    """
    grouped: Dict[float, np.ndarray] = {}
    for track_id in np.unique(table[:, 0]):
        track = table[table[:, 0] == track_id]
        grouped[float(track_id)] = track[np.argsort(track[:, 1])]
    return grouped


def _first_index_by_point(table: np.ndarray) -> Dict[Tuple[float, float, float], int]:
    """``(frame, row, column) -> the first row index carrying it``.

    Replaces the reference's ``np.nonzero(norm(...) == 0)[0][0]`` scan over the
    whole table, which is quadratic inside a loop. Identical by construction:
    exact float equality is exact dictionary-key equality once ``_table`` has
    excluded ``nan``, and "first wins" reproduces ``[0]`` on the index array.
    """
    index: Dict[Tuple[float, float, float], int] = {}
    for position in range(table.shape[0]):
        key = (table[position, 1], table[position, 2], table[position, 3])
        if key not in index:
            index[key] = position
    return index


def link_score(tracks_gt: np.ndarray, tracks_pred: np.ndarray) -> LinkScore:
    """Per-link true/false positives and negatives.

    A *link* is a consecutive pair within one track. A ground-truth link is a
    true positive when both of its endpoints exist in the prediction **and** the
    prediction puts them in the same track; anything else is a false negative.
    The prediction side is then walked symmetrically for false positives, with
    the agreeing case skipped because it was already counted.
    """
    gt = _table(tracks_gt, "tracks_gt")
    pred = _table(tracks_pred, "tracks_pred")

    def _walk(source: np.ndarray, other: np.ndarray) -> Tuple[int, int]:
        """``(links the other side agrees with, links it does not)``."""
        points = _first_index_by_point(other)
        agree = disagree = 0
        for track in _by_track(source).values():
            for i in range(track.shape[0] - 1):
                first = points.get((track[i, 1], track[i, 2], track[i, 3]))
                second = points.get((track[i + 1, 1], track[i + 1, 2], track[i + 1, 3]))
                if first is not None and second is not None \
                        and other[first, 0] == other[second, 0]:
                    agree += 1
                else:
                    disagree += 1
        return agree, disagree

    true_positives, false_negatives = _walk(gt, pred)
    # The agreeing half of the reverse walk is the same set of links seen from
    # the other side, so it is discarded rather than double-counted -- exactly
    # what the reference's `0 #TP += 1 already counted` says.
    _, false_positives = _walk(pred, gt)
    return LinkScore(true_positives=true_positives, false_positives=false_positives,
                     false_negatives=false_negatives)


def complete_track_score(
    tracks_gt: np.ndarray,
    tracks_pred: np.ndarray,
    min_track_length: int = 0,
) -> CompleteTrackScore:
    """Ground-truth tracks reproduced exactly, end to end.

    A track counts when some prediction has the **same length** and the same
    ``(frame, row, column)`` at every position. Predictions are not consumed, so
    one prediction can satisfy several ground-truth tracks -- that is the
    reference's behaviour and it is what ``Trc`` counts.

    **Both sides are filtered with ``>=``.** ``track_fraction_score`` filters
    with ``>`` and only on the ground truth; see the module docstring.
    """
    gt = _table(tracks_gt, "tracks_gt")
    pred = _table(tracks_pred, "tracks_pred")
    threshold = int(min_track_length)

    gt_tracks = [t for t in _by_track(gt).values() if t.shape[0] >= threshold]
    pred_tracks = [t for t in _by_track(pred).values() if t.shape[0] >= threshold]

    reconstructed = 0
    for track in gt_tracks:
        for other in pred_tracks:
            if track.shape[0] == other.shape[0] \
                    and np.linalg.norm(track[:, 1:] - other[:, 1:]) == 0:
                reconstructed += 1
                break
    return CompleteTrackScore(reconstructed=reconstructed, ground_truth=len(gt_tracks),
                              predicted=len(pred_tracks), min_track_length=threshold)


def track_fraction_score(
    tracks_gt: np.ndarray,
    tracks_pred: np.ndarray,
    min_track_length: int = 0,
) -> TrackFractionScore:
    """How much of each ground-truth track its best prediction covers.

    Every ground-truth point is attributed to whichever predicted track holds
    the same coordinate; the resulting counts, normalised by ground-truth track
    length, form a benefit matrix. A min-cost flow then assigns at most one
    prediction to each ground-truth track, and the fractions of the assignments
    it chose are returned.

    **Only the ground truth is filtered, with ``>``.** The prediction-side
    filter exists in the reference but is commented out, so a short prediction
    can still claim a long ground-truth track. Preserved: the published TF_min20
    depends on it.
    """
    import networkx as nx

    gt = _table(tracks_gt, "tracks_gt")
    pred = _table(tracks_pred, "tracks_pred")
    threshold = int(min_track_length)

    gt_tracks = {k: v for k, v in _by_track(gt).items() if v.shape[0] > threshold}
    pred_tracks = _by_track(pred)
    gt_ids, pred_ids = list(gt_tracks), list(pred_tracks)
    if not gt_ids or not pred_ids:
        # `np.max` over an empty benefit matrix raises inside the reference with
        # a message about a zero-size reduction. Nothing was matched, which is
        # exactly what an empty result means.
        return TrackFractionScore(fractions=[], ground_truth=len(gt_ids),
                                  min_track_length=threshold)

    gt_position = {track_id: i for i, track_id in enumerate(gt_ids)}
    pred_position = {track_id: j for j, track_id in enumerate(pred_ids)}
    pred_points = _first_index_by_point(pred)

    benefit = np.zeros((len(gt_ids), len(pred_ids)))
    for position in range(gt.shape[0]):
        track_id = float(gt[position, 0])
        if track_id not in gt_tracks:
            continue
        match = pred_points.get((gt[position, 1], gt[position, 2], gt[position, 3]))
        if match is not None:
            benefit[gt_position[track_id], pred_position[float(pred[match, 0])]] += 1

    for i, track_id in enumerate(gt_ids):
        # np.round is banker's rounding; keeping it matters because the result
        # is an integer edge weight and .5 lands on real data.
        benefit[i, :] = np.round(benefit[i, :] / gt_tracks[track_id].shape[0] * TF_FACTOR)

    rows, columns = benefit.shape
    highest = float(np.max(benefit))
    cost = highest - benefit
    # Entries equal to the maximum are exactly those with zero benefit: no
    # shared point, so no admissible assignment.
    cost[cost == highest] = np.inf

    graph = nx.DiGraph()
    graph.add_node("source", demand=-rows)
    graph.add_node("sink", demand=rows)
    for i in range(rows):
        graph.add_edge("source", "t_" + str(i), capacity_a=1, weight_a=0)
        graph.add_edge("death_" + str(i), "sink", capacity_a=1, weight_a=0)
        graph.add_edge("t_" + str(i), "death_" + str(i), capacity_a=1, weight_a=highest)
    for j in range(columns):
        graph.add_edge("t1_" + str(j), "sink", capacity_a=1, weight_a=0)
        graph.add_edge("source", "birth_" + str(j), capacity_a=1, weight_a=0)
        graph.add_edge("birth_" + str(j), "t1_" + str(j), capacity_a=1, weight_a=highest)

    admissible_rows, admissible_columns = np.nonzero(cost < np.inf)
    for i, j in zip(admissible_rows, admissible_columns):
        graph.add_edge("t_" + str(i), "t1_" + str(j), capacity_a=1,
                       weight_a=int(cost[i, j]))

    flow = nx.min_cost_flow(graph, demand="demand", capacity="capacity_a",
                            weight="weight_a")
    fractions = []
    for tail in flow:
        if tail.split("_")[0] != "t":
            continue
        i = int(tail.split("_")[1])
        for head, amount in flow[tail].items():
            if head.split("_")[0] == "t1" and amount == 1:
                fractions.append(float(benefit[i, int(head.split("_")[1])] / TF_FACTOR))
    return TrackFractionScore(fractions=fractions, ground_truth=len(gt_ids),
                              min_track_length=threshold)


# --- one movie, N predictions ---------------------------------------------


def evaluate_tracks(
    tracks_gt: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    min_track_length: int = 20,
) -> Dict[str, TrackMetrics]:
    """Score every prediction against one ground truth.

    ``predictions`` maps a label to a track table. Several are supported from
    the start because the reference discovers *three* files per movie -- one
    ground truth and two predictions -- and an interface built for one cannot
    express that comparison without a signature change across this module, the
    CLI and every test.

    Each label is scored with and without the length restriction, because the
    published table reports both.
    """
    if not predictions:
        raise EvaluationError(
            "no predictions to score. Pass at least one --prediction LABEL=PATH; "
            "comparing a ground truth against nothing has no metric.")
    gt = _table(tracks_gt, "tracks_gt")
    threshold = int(min_track_length)

    results = {}
    for label, table in predictions.items():
        pred = _table(table, f"prediction {label!r}")
        results[label] = TrackMetrics(
            link=link_score(gt, pred),
            complete_track=complete_track_score(gt, pred),
            complete_track_min=complete_track_score(gt, pred, threshold),
            fraction=track_fraction_score(gt, pred),
            fraction_min=track_fraction_score(gt, pred, threshold),
            min_track_length=threshold, label=label)
    return results


def aggregate_track_metrics(per_movie: Sequence[TrackMetrics]) -> Dict[str, Any]:
    """Combine per-movie metrics the way the published table was produced.

    **Sum, then recompute.** ``TP``/``FP``/``FN`` and ``Trc``/``Tgt``/``Tpred``
    are added across movies and the ratios derived from the sums; track
    fractions are concatenated across movies and averaged over all tracks. A
    mean of per-movie ratios is a different number whenever movies contribute
    unequal numbers of links or tracks, which they always do -- and it is close
    enough to look like a porting tolerance rather than a category error
    (plan section E.5).
    """
    if not per_movie:
        raise EvaluationError("nothing to aggregate: no per-movie metrics were given")
    lengths = {int(m.min_track_length) for m in per_movie}
    if len(lengths) > 1:
        raise EvaluationError(
            f"per-movie metrics use different min_track_length values {sorted(lengths)}; "
            "aggregating them would sum counts filtered by different rules")

    link = LinkScore(
        true_positives=sum(m.link.true_positives for m in per_movie),
        false_positives=sum(m.link.false_positives for m in per_movie),
        false_negatives=sum(m.link.false_negatives for m in per_movie))

    def _sum_ct(attribute: str) -> CompleteTrackScore:
        scores = [getattr(m, attribute) for m in per_movie]
        return CompleteTrackScore(
            reconstructed=sum(s.reconstructed for s in scores),
            ground_truth=sum(s.ground_truth for s in scores),
            predicted=sum(s.predicted for s in scores),
            min_track_length=scores[0].min_track_length)

    def _pool_tf(attribute: str) -> TrackFractionScore:
        scores = [getattr(m, attribute) for m in per_movie]
        pooled: List[float] = []
        for score in scores:
            pooled.extend(score.fractions)
        return TrackFractionScore(fractions=pooled,
                                  ground_truth=sum(s.ground_truth for s in scores),
                                  min_track_length=scores[0].min_track_length)

    return {
        "movies": len(per_movie),
        "min_track_length": lengths.pop(),
        "link": link.to_dict(),
        "complete_track": _sum_ct("complete_track").to_dict(),
        "complete_track_min": _sum_ct("complete_track_min").to_dict(),
        "fraction": _pool_tf("fraction").to_dict(),
        "fraction_min": _pool_tf("fraction_min").to_dict(),
    }
