"""Loop-opening metric of Branch.Cut: the weighted mean absolute error (WMAE).

A port of the "open cycles" path of the delivered evaluation script,
``topology_metrics.py`` (``global_run_comparison(..., open_cycles=True)``,
``compute_dataset_metric``, ``get_pairwise_distance``, ``compute_metrics``) and
of the two helpers it takes from its ``graph_handling.py``. Evaluation loads
no model.

**What is measured.** Probe points are drawn on the ground-truth skeleton. For
every pair of probes of a frame, the path length along the ground-truth
skeleton is compared with the path length along a predicted skeleton whose
loops have been opened. A wrong cut sends a path the long way round, so the
error grows where loops are opened in the wrong place.

**The delivered procedure, kept as it is:**

* 1000 probes per frame, drawn without replacement among the ground-truth
  skeleton pixels of label 1, from one random stream seeded once (12345) and
  consumed frame after frame; all pairs among a frame's probes, pooled over
  the frames;
* each probe goes to the nearest predicted pixel (first index on ties) and is
  rejected beyond 5 px;
* a pair is kept when both lengths are finite: pairs with a rejected probe or
  without a path are left out, so each method is scored on its own pair set;
* 50 equal-width bins over the kept ground-truth distances; each pair weighs
  ``1 / n_bin``, so every bin counts equally whatever its number of pairs
  (but for the last bin, see quirk 2).

**Two quirks of the delivered code are kept**, by the owner's decision, because
the delivered values are reproduced exactly only with them:

1. the step that should mark the root region on a prediction that is not a
   Branch.Cut output uses a mask that is always empty, so it marks nothing
   (:func:`legacy_soma_mask`);
2. a pair belongs to a bin when ``left <= d < right``, also in the last bin,
   so the pairs at the largest distance get weight 0.

**Options added here** (the delivered script has none):

* ``max_distance``: pairs with a ground-truth distance above it are left out
  before the bins are computed. Default 50 px, which gives the published
  values; ``None`` gives the whole range, as in the packaged ``metrics.json``.
* ``weighting``: ``equal_per_distance`` (the delivered weights, default) or
  ``inverse_frequency`` (the formula of earlier drafts of the article's
  supplement: the per-distance means ``e_a`` are themselves weighted by
  ``1 / n_a``, so a pair weighs ``1 / n_a**2``). The article now prints the
  equal weights.
* ``binning``: ``histogram`` (the delivered 50 bins) or ``integer`` (one bin
  per rounded distance; ``max_distance`` then applies to the rounded value).
  ``inverse_frequency`` is defined on integer distances only.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import skan
from scipy.sparse import csgraph
from skimage import draw, morphology

from .contracts import CutError

WEIGHTINGS = ("equal_per_distance", "inverse_frequency")
BINNINGS = ("histogram", "integer")

#: Kinds of prediction, by label map.
#: ``structure``: a Branch.Cut output (1 skeleton, 2 cut, 3 root pixels).
#: ``skeleton``: another method's labelled skeleton (1 skeleton, 3 root).
PREDICTION_KINDS = ("structure", "skeleton")

#: Ground-truth label map (``mask/``): 1 skeleton, 2 root region, 3 contact point.
GT_SKELETON = 1
GT_ROOT = 2
GT_CONTACT = 3

METRICS_SCHEMA = "branch.cut.metrics/v1"


class CutMetricError(CutError):
    """An input the metric cannot score, or an invalid option."""


@dataclass(frozen=True)
class WmaeOptions:
    """Options of the WMAE. Defaults give the published values."""

    weighting: str = "equal_per_distance"
    max_distance: Optional[float] = 50.0
    binning: str = "histogram"
    bins: int = 50
    match_distance: float = 5.0
    n_probe_points: int = 1000
    seed: int = 12345

    def __post_init__(self) -> None:
        if self.weighting not in WEIGHTINGS:
            raise CutMetricError(f"weighting must be one of {WEIGHTINGS}, got {self.weighting!r}")
        if self.binning not in BINNINGS:
            raise CutMetricError(f"binning must be one of {BINNINGS}, got {self.binning!r}")
        if self.weighting == "inverse_frequency" and self.binning != "integer":
            raise CutMetricError(
                "inverse_frequency is written for integer distances: "
                "use binning='integer' with it")
        if self.max_distance is not None:
            if isinstance(self.max_distance, bool) or not isinstance(
                    self.max_distance, (int, float)) or not self.max_distance > 0:
                raise CutMetricError("max_distance must be a positive number or None")
        for name in ("bins", "n_probe_points", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise CutMetricError(f"{name} must be an integer, got {value!r}")
        if self.bins < 1 or self.n_probe_points < 2 or self.seed < 0:
            raise CutMetricError("bins >= 1, n_probe_points >= 2 and seed >= 0 are required")
        if isinstance(self.match_distance, bool) or not isinstance(
                self.match_distance, (int, float)) or not self.match_distance >= 0:
            raise CutMetricError("match_distance must be a number that is not negative")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def is_delivered_scheme(self) -> bool:
        """The delivered script's own setting: its weights, its bins, no cutoff."""
        return (self.weighting == "equal_per_distance" and self.binning == "histogram"
                and self.max_distance is None and self.bins == 50
                and self.match_distance == 5 and self.n_probe_points == 1000
                and self.seed == 12345)


# --------------------------------------------------------------------------
# Pixel graph and distances (graph_handling.to_cs_graph, project_on_cs_graph)
# --------------------------------------------------------------------------


def pixel_graph(skeleton_img: np.ndarray):
    """The pixel graph of a skeleton image and its ``(n, 2)`` pixel coordinates.

    Steps between neighboring pixels weigh 1 or sqrt(2). This is the graph of
    ``skan.csr.skeleton_to_csgraph``, as in the delivered script. After linking
    every pair of 8-neighbors, skan keeps only a minimum spanning tree among
    the pixels that have three neighbors or more: a junction made of several
    touching pixels offers no diagonal shortcut. The published values include
    this step. On the packaged dataset a plain 8-connected graph gives 3.91
    and 11.42 px in place of 3.98 and 11.44.
    """
    if not np.any(skeleton_img):
        raise CutMetricError("a skeleton image without any pixel cannot be scored")
    graph, coordinates = skan.csr.skeleton_to_csgraph(skeleton_img)
    coordinates = np.stack(coordinates, axis=1)
    return graph, coordinates


def distances_between(graph, indices: np.ndarray) -> np.ndarray:
    """Shortest-path lengths among the pixels ``indices``: an ``(n, n)`` matrix.

    The delivered code computes the whole all-pairs matrix (about 1.5 GB for a
    large frame) and then selects ``distance[np.ix_(indices, indices)]``. Here
    Dijkstra starts from the needed pixels only. Each source is solved on its
    own, so the selected values are the same.
    """
    indices = np.asarray(indices)
    unique, inverse = np.unique(indices, return_inverse=True)
    rows = csgraph.shortest_path(graph, indices=unique)
    return rows[np.ix_(inverse, indices)]


def project_on_cs_graph(points: np.ndarray, coordinates: np.ndarray):
    """Nearest pixel of ``coordinates`` for each point: ``(index, distance)``.

    Euclidean distance; ``argmin`` takes the first index on ties.
    """
    dist = np.linalg.norm(np.expand_dims(points, axis=1) - np.expand_dims(coordinates, axis=0),
                          axis=-1)
    idx = np.argmin(dist, axis=1)
    return idx, np.min(dist, axis=1)


# --------------------------------------------------------------------------
# Ground truth and predictions (global_run_comparison, open_cycles=True)
# --------------------------------------------------------------------------


def ground_truth_skeleton(mask: np.ndarray) -> np.ndarray:
    """The boolean ground-truth skeleton: labels 1 and 2 thinned, contact points dropped.

    Dropping the contact points (label 3) is what opens the loops of the
    ground truth.
    """
    return morphology.skeletonize(np.isin(mask, [GT_SKELETON, GT_ROOT]))


def sample_probes(mask: np.ndarray, coordinates: np.ndarray, rng: np.random.RandomState,
                  n_probe_points: int) -> np.ndarray:
    """Indices, into ``coordinates``, of the probes of one frame.

    Drawn without replacement among the skeleton pixels whose ground-truth
    label is 1. ``rng`` must be the one stream of the whole dataset: the
    delivered code seeds NumPy once and draws frame after frame.
    """
    skel_color = mask[coordinates[:, 0], coordinates[:, 1]]
    idx_sample_color = np.nonzero(skel_color == GT_SKELETON)[0]
    if idx_sample_color.shape[0] < n_probe_points:
        raise CutMetricError(
            f"the ground-truth skeleton has {idx_sample_color.shape[0]} pixels of label 1, "
            f"fewer than the {n_probe_points} probes asked for")
    return rng.choice(idx_sample_color, replace=False, size=n_probe_points)


def locate_probes(probe_points: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Indices, into ``coordinates``, of probe points given as ``(row, column)``."""
    probe_points = np.asarray(probe_points)
    if probe_points.ndim != 2 or probe_points.shape[1] != 2:
        raise CutMetricError(f"probe points must have shape (n, 2), got {probe_points.shape}")
    lookup = {(int(r), int(c)): index for index, (r, c) in enumerate(coordinates)}
    try:
        return np.array([lookup[(int(r), int(c))] for r, c in probe_points])
    except KeyError as exc:
        raise CutMetricError(
            f"probe point {exc.args[0]} is not on the ground-truth skeleton") from exc


def legacy_soma_mask(gt_skeleton: np.ndarray) -> np.ndarray:
    """Quirk 1 of the delivered code: the root mask it applies to a prediction.

    The delivered line is ``soma = binary_dilation(img_gt == 2)``, where
    ``img_gt`` is the *boolean* skeleton. A boolean never equals 2, so the mask
    is empty and the step that follows marks nothing. Kept, by decision.
    """
    return morphology.binary_dilation(gt_skeleton == 2)


def prepare_prediction(prediction: np.ndarray, kind: str, gt_skeleton: np.ndarray) -> np.ndarray:
    """The boolean predicted skeleton, loops opened.

    ``structure`` (a Branch.Cut output): every root pixel (label 3) is first
    joined by a straight line to the truncated centroid of the root pixels, so
    that they form one connected root. ``skeleton`` (another method): the
    delivered root step is applied, which marks nothing (quirk 1). Then, for
    both: thin everything that is not background, give each kept pixel its
    label back, and keep labels 1 and 3 only. A cut pixel (label 2) is
    dropped, which is what opens the loop.

    The prediction array is not modified.
    """
    if kind not in PREDICTION_KINDS:
        raise CutMetricError(f"kind must be one of {PREDICTION_KINDS}, got {kind!r}")
    if prediction.shape != gt_skeleton.shape:
        raise CutMetricError(
            f"prediction {prediction.shape} and ground truth {gt_skeleton.shape} "
            "do not have the same shape")
    pred = prediction.copy()
    if kind == "structure":
        xx, yy = np.nonzero(pred == 3)
        if xx.shape[0] == 0:
            raise CutMetricError("a Branch.Cut structure without any root pixel (label 3)")
        centroid = np.mean(xx), np.mean(yy)
        r0, c0 = centroid
        r0 = int(r0)
        c0 = int(c0)
        for j in range(xx.shape[0]):
            r1, c1 = int(xx[j]), int(yy[j])
            rr, cc = draw.line(r0, c0, r1, c1)
            pred[rr, cc] = 3
    else:
        pred[legacy_soma_mask(gt_skeleton)] = 3

    pred_skel = morphology.skeletonize(pred > 0).astype(int)
    pred_skel[pred_skel > 0] = pred[pred_skel > 0]
    return np.isin(pred_skel, [1, 3])


def get_pairwise_distance(probe_points: np.ndarray, graph_pred, coords_pred: np.ndarray,
                          projection_tolerance_pixel: float):
    """Predicted path lengths between all pairs of probes, flattened.

    Returns ``(distances, rejected)``. ``distances`` follows
    ``np.triu_indices(n, k=1)``: ``inf`` for a pair without a path, ``nan``
    for a pair with a rejected probe. ``rejected`` flags the probes whose
    nearest predicted pixel is further than the tolerance.
    """
    proj_idx, proj_distance = project_on_cs_graph(probe_points, coords_pred)

    # the ones that are close enough are accepted
    idx_rejected = proj_distance > projection_tolerance_pixel

    res_distance = distances_between(graph_pred, proj_idx)
    xx = np.nonzero(idx_rejected)[0]
    res_distance[xx, :] = np.nan
    res_distance[:, xx] = np.nan

    res_distance = res_distance[np.triu_indices(res_distance.shape[0], k=1)]
    return res_distance, idx_rejected


# --------------------------------------------------------------------------
# The metric (compute_metrics)
# --------------------------------------------------------------------------


def _histogram_scheme(flatt_dist_gt: np.ndarray, error: np.ndarray, nbins: int):
    """The delivered weighting on pairs already filtered.

    Returns ``(bin_edges, hist, mean_error, std_error, total, total_std)``.
    An empty bin has a NaN mean and no weight; the pairs at the right edge of
    the last bin get weight 0 (quirk 2).
    """
    if flatt_dist_gt.shape[0] == 0:
        raise CutMetricError("no pair is left to score")
    hist, bin_edges = np.histogram(flatt_dist_gt, bins=nbins)
    weights = np.zeros_like(error)
    mean_error = []
    std_error = []
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        # An empty bin: the mean of nothing is NaN and 1/0 is assigned to no pair.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i in range(bin_edges.shape[0] - 1):
            idx_bin = (flatt_dist_gt >= bin_edges[i]) * (flatt_dist_gt < bin_edges[i + 1])
            mean_error.append(np.mean(error[idx_bin]))
            std_error.append(np.std(error[idx_bin]))
            weights[idx_bin] = 1 / hist[i]

    weights /= np.sum(weights)
    mean_error = np.array(mean_error)
    std_error = np.array(std_error)

    total_weighted_mean_error = np.average(error, weights=weights)
    total_weighted_std = np.sqrt(np.average((error - total_weighted_mean_error) ** 2,
                                            weights=weights))
    return bin_edges, hist, mean_error, std_error, total_weighted_mean_error, total_weighted_std


def delivered_metrics(flatt_dist_gt: np.ndarray, flatt_dist_pred: np.ndarray,
                      idx_rejected: np.ndarray, nbins: int = 50) -> Dict[str, Any]:
    """``compute_metrics`` of the delivered script, with its twelve fields.

    This is the function behind the packaged ``metrics.json``: no cutoff, the
    delivered weights, absolute and relative errors. ``prop_disconnected``
    divides by the number of pairs minus the number of rejected *probes*, as
    the delivered code does.
    """
    prop_rejected = np.sum(idx_rejected) / idx_rejected.shape[0]
    idx_wrongly_disconnected = (flatt_dist_pred == np.inf) * (flatt_dist_gt < np.inf)
    prop_disconnected = np.sum(idx_wrongly_disconnected) / (
        idx_wrongly_disconnected.shape[0] - np.sum(idx_rejected))
    idx_disconnected_total = ((flatt_dist_pred == np.inf) + np.isnan(flatt_dist_pred)) * (
        flatt_dist_gt < np.inf)
    prop_disconnected_total = np.sum(idx_disconnected_total) / idx_disconnected_total.shape[0]

    idx_keep = np.isfinite(flatt_dist_gt) * np.isfinite(flatt_dist_pred)

    flatt_dist_gt = flatt_dist_gt[idx_keep]
    flatt_dist_pred = flatt_dist_pred[idx_keep]
    abs_error = np.abs(flatt_dist_gt - flatt_dist_pred)
    relative_error = np.abs(flatt_dist_gt - flatt_dist_pred) / flatt_dist_gt

    bin_edges, _, mean_error, std_error, total, total_std = _histogram_scheme(
        flatt_dist_gt, abs_error, nbins)
    _, _, rel_mean_error, rel_std_error, rel_total, rel_total_std = _histogram_scheme(
        flatt_dist_gt, relative_error, nbins)
    return {
        "prop_rejected": prop_rejected,
        "prop_disconnected": prop_disconnected,
        "prop_disconnected_total": prop_disconnected_total,  # includes the rejected probes
        "total_weighted_mean_error": total,
        "total_weighted_std": total_std,
        "rel_total_weighted_mean_error": rel_total,
        "rel_total_weighted_std": rel_total_std,
        "bin_edges": bin_edges,
        "mean_error": mean_error,
        "std_error": std_error,
        "rel_mean_error": rel_mean_error,
        "rel_std_error": rel_std_error,
    }


def weighted_mean_absolute_error(flatt_dist_gt: np.ndarray, flatt_dist_pred: np.ndarray,
                                 options: Optional[WmaeOptions] = None) -> Dict[str, Any]:
    """The WMAE of one method, with the options applied.

    ``flatt_dist_gt`` and ``flatt_dist_pred`` are the pooled pair distances
    (``inf`` without a path, ``nan`` with a rejected probe). Returns the total,
    its weighted standard deviation, the pair counts and the per-bin table.
    """
    options = options or WmaeOptions()
    idx_keep = np.isfinite(flatt_dist_gt) * np.isfinite(flatt_dist_pred)
    gt = flatt_dist_gt[idx_keep]
    error = np.abs(gt - flatt_dist_pred[idx_keep])
    kept_pairs = int(gt.shape[0])

    if options.binning == "histogram":
        if options.max_distance is not None:
            local = gt <= options.max_distance
            gt, error = gt[local], error[local]
        bin_edges, hist, mean_error, std_error, total, total_std = _histogram_scheme(
            gt, error, options.bins)
        inside = gt < bin_edges[-1]
        table = [{"left": float(bin_edges[i]), "right": float(bin_edges[i + 1]),
                  "pairs": int(hist[i]), "mean_error": _number(mean_error[i]),
                  "std_error": _number(std_error[i])} for i in range(options.bins)]
        return {"wmae": float(total), "weighted_std": float(total_std),
                "kept_pairs": kept_pairs, "scored_pairs": int(gt.shape[0]),
                "pairs_with_zero_weight": int(np.count_nonzero(~inside)),
                "bins_with_pairs": int(np.count_nonzero(hist > 0)), "bins": table}

    rounded = np.rint(gt).astype(int)
    largest = int(rounded.max()) if rounded.shape[0] else 0
    limit = largest if options.max_distance is None else int(np.floor(options.max_distance))
    local = (rounded >= 1) & (rounded <= limit)
    rounded, error = rounded[local], error[local]
    if rounded.shape[0] == 0:
        raise CutMetricError("no pair is left to score")
    counts = np.bincount(rounded, minlength=limit + 1).astype(float)
    sums = np.bincount(rounded, weights=error, minlength=limit + 1)
    squares = np.bincount(rounded, weights=error ** 2, minlength=limit + 1)
    has = counts > 0
    has[0] = False
    distances = np.nonzero(has)[0]
    means = sums[has] / counts[has]
    stds = np.sqrt(np.maximum(squares[has] / counts[has] - means ** 2, 0.0))
    exponent = 1 if options.weighting == "equal_per_distance" else 2
    weights = 1.0 / counts[rounded] ** exponent
    weights /= np.sum(weights)
    total = np.average(error, weights=weights)
    total_std = np.sqrt(np.average((error - total) ** 2, weights=weights))
    table = [{"distance": int(a), "pairs": int(counts[a]), "mean_error": float(m),
              "std_error": float(s)} for a, m, s in zip(distances, means, stds)]
    return {"wmae": float(total), "weighted_std": float(total_std),
            "kept_pairs": kept_pairs, "scored_pairs": int(rounded.shape[0]),
            "pairs_with_zero_weight": 0, "bins_with_pairs": int(distances.shape[0]),
            "bins": table}


def _number(value) -> Any:
    value = float(value)
    return value if np.isfinite(value) else None


# --------------------------------------------------------------------------
# A dataset: frames pooled (compute_dataset_metric)
# --------------------------------------------------------------------------


@dataclass
class FrameProbes:
    """The probes of one ground-truth frame and the distances among them."""

    name: str
    skeleton: np.ndarray
    coordinates: np.ndarray
    distances: np.ndarray


def probe_ground_truth(names: Sequence[str], masks: Sequence[np.ndarray],
                       options: Optional[WmaeOptions] = None,
                       probe_points: Optional[Mapping[str, np.ndarray]] = None
                       ) -> List[FrameProbes]:
    """Draw (or take) the probes of every ground-truth frame, in the given order.

    The order matters: the random stream is seeded once and consumed frame
    after frame. With ``probe_points`` (name to ``(n, 2)`` coordinates) nothing
    is drawn.
    """
    options = options or WmaeOptions()
    rng = np.random.RandomState(options.seed)
    frames = []
    for name, mask in zip(names, masks):
        skeleton = ground_truth_skeleton(mask)
        graph, coordinates = pixel_graph(skeleton)
        if probe_points is None:
            indices = sample_probes(mask, coordinates, rng, options.n_probe_points)
        else:
            if name not in probe_points:
                raise CutMetricError(f"no probe points were given for {name!r}")
            indices = locate_probes(probe_points[name], coordinates)
        distance = distances_between(graph, indices)
        distance = distance[np.triu_indices(distance.shape[0], k=1)]
        frames.append(FrameProbes(name, skeleton, coordinates[indices], distance))
    return frames


def pooled_prediction_distances(frames: Sequence[FrameProbes],
                                predictions: Sequence[np.ndarray], kind: str,
                                options: Optional[WmaeOptions] = None
                                ) -> Tuple[np.ndarray, np.ndarray]:
    """Predicted pair distances and rejected probes, pooled over the frames."""
    options = options or WmaeOptions()
    if len(predictions) != len(frames):
        raise CutMetricError(
            f"{len(predictions)} predictions for {len(frames)} ground-truth frames")
    list_res_distance = []
    list_idx_rejected = []
    for frame, prediction in zip(frames, predictions):
        prepared = prepare_prediction(prediction, kind, frame.skeleton)
        graph, coords_pred = pixel_graph(prepared > 0)
        res_distance, idx_rejected = get_pairwise_distance(
            frame.coordinates, graph, coords_pred, options.match_distance)
        list_res_distance.append(res_distance)
        list_idx_rejected.append(idx_rejected)
    return np.concatenate(list_res_distance), np.concatenate(list_idx_rejected)


def score_method(frames: Sequence[FrameProbes], predictions: Sequence[np.ndarray],
                 kind: str, options: Optional[WmaeOptions] = None) -> Dict[str, Any]:
    """Every number of one method: the WMAE with the options, and the delivered fields."""
    options = options or WmaeOptions()
    flatt_dist_gt = np.concatenate([frame.distances for frame in frames])
    flatt_dist_pred, idx_rejected = pooled_prediction_distances(frames, predictions, kind,
                                                                options)
    delivered = delivered_metrics(flatt_dist_gt, flatt_dist_pred, idx_rejected, options.bins)
    result = weighted_mean_absolute_error(flatt_dist_gt, flatt_dist_pred, options)
    result.update({
        "kind": kind,
        "probes": int(idx_rejected.shape[0]),
        "rejected_probes": int(np.sum(idx_rejected)),
        "pairs": int(flatt_dist_gt.shape[0]),
        "prop_rejected": float(delivered["prop_rejected"]),
        "prop_disconnected": float(delivered["prop_disconnected"]),
        "prop_disconnected_total": float(delivered["prop_disconnected_total"]),
        "delivered_metrics": delivered,
    })
    return result
