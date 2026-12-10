"""Tracking metrics: hand cases, the two filter conventions, and the reference.

The hand cases are small enough to check by eye -- three points, two links --
because the reference sweep can only say the port agrees with the reference, not
that either is right. The sweep is what catches a subtle divergence; the hand
cases are what say what the numbers mean.

Two conventions get their own tests because both published numbers depend on
them: CT filters ``>=`` on both sides, TF filters ``>`` on the ground truth and
does not filter predictions at all.
"""

import unittest

import numpy as np

from branch.track.reporting.evaluation import (
    CompleteTrackScore,
    EvaluationError,
    LinkScore,
    TrackFractionScore,
    TrackMetrics,
    aggregate_track_metrics,
    complete_track_score,
    evaluate_tracks,
    generate_ground_truth_tracks,
    link_score,
    track_fraction_score,
)
from branch.track.labels import LabelError, track_id_mask


def table(rows):
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


def walk(track_id, frames, row=10, column=10):
    """A track stepping one column per frame: ``[track_id, frame, row, column]``."""
    return [[float(track_id), float(t), float(row), float(column + t)] for t in frames]


# One ground-truth track over three frames, so exactly two links.
GT = table(walk(1, range(3)))


class LinkScoreTests(unittest.TestCase):
    def test_a_perfect_prediction_scores_one(self) -> None:
        """Track ids need not agree -- only the *grouping* does."""
        score = link_score(GT, table(walk(5, range(3))))
        self.assertEqual((score.true_positives, score.false_positives,
                          score.false_negatives), (2, 0, 0))
        self.assertEqual((score.precision, score.recall, score.f1), (1.0, 1.0, 1.0))

    def test_an_identity_switch_costs_one_link(self) -> None:
        """The second link's endpoints are both found, but in different
        predicted tracks, so it is a false negative and not a false positive --
        the prediction did make the link, it just cut it."""
        pred = table(walk(5, [0, 1]) + walk(6, [2]))
        score = link_score(GT, pred)
        self.assertEqual((score.true_positives, score.false_positives,
                          score.false_negatives), (1, 0, 1))
        self.assertEqual(score.precision, 1.0)
        self.assertEqual(score.recall, 0.5)
        self.assertAlmostEqual(score.f1, 2 / 3, places=15)

    def test_a_spurious_link_is_a_false_positive(self) -> None:
        """The prediction joins two points the ground truth puts in different
        tracks."""
        ground_truth = table(walk(1, [0, 1]) + walk(2, [2], column=10))
        pred = table(walk(5, range(3)))
        score = link_score(ground_truth, pred)
        self.assertEqual(score.false_positives, 1)

    def test_a_missed_detection_breaks_both_of_its_links(self) -> None:
        pred = table(walk(5, [0]) + walk(5, [2]))
        score = link_score(GT, pred)
        self.assertEqual((score.true_positives, score.false_negatives), (0, 2))

    def test_a_prediction_with_no_links_leaves_precision_undefined(self) -> None:
        """``None``, not zero: no prediction was made, so calling precision zero
        would assert every prediction was wrong. The reference raises
        ZeroDivisionError here."""
        score = link_score(GT, table(walk(5, [0])))
        self.assertEqual(score.true_positives + score.false_positives, 0)
        self.assertIsNone(score.precision)
        self.assertIsNone(score.f1)
        self.assertEqual(score.recall, 0.0)

    def test_an_empty_ground_truth_leaves_recall_undefined(self) -> None:
        score = link_score(table([]), table(walk(5, range(3))))
        self.assertIsNone(score.recall)
        self.assertIsNone(score.f1)

    def test_coordinates_must_match_exactly(self) -> None:
        """A one-pixel offset is a different detection, not a near miss. These
        are simulated data on one pixel grid, so a tolerance would let a tracker
        score for finding the wrong tip."""
        shifted = table([[5.0, t, 10.0, 10.0 + t + 1] for t in range(3)])
        self.assertEqual(link_score(GT, shifted).true_positives, 0)

    def test_a_non_finite_table_is_refused(self) -> None:
        with self.assertRaises(EvaluationError) as caught:
            link_score(GT, table([[5.0, 0.0, np.nan, 1.0]]))
        self.assertIn("NaN equals nothing", str(caught.exception))

    def test_a_wrong_shape_is_refused(self) -> None:
        with self.assertRaisesRegex(EvaluationError, r"\(N, 4\)"):
            link_score(GT, np.zeros((3, 3)))


class CompleteTrackTests(unittest.TestCase):
    def test_an_exactly_reproduced_track_counts(self) -> None:
        score = complete_track_score(GT, table(walk(5, range(3))))
        self.assertEqual((score.reconstructed, score.ground_truth, score.predicted),
                         (1, 1, 1))
        self.assertEqual(score.ct, 1.0)

    def test_a_spare_prediction_dilutes_the_score(self) -> None:
        pred = table(walk(5, range(3)) + walk(6, range(3), row=30))
        score = complete_track_score(GT, pred)
        self.assertEqual((score.reconstructed, score.ground_truth, score.predicted),
                         (1, 1, 2))
        self.assertAlmostEqual(score.ct, 2 / 3, places=15)

    def test_a_track_of_the_wrong_length_does_not_count(self) -> None:
        self.assertEqual(complete_track_score(GT, table(walk(5, range(2)))).reconstructed,
                         0)

    def test_one_prediction_can_satisfy_several_ground_truth_tracks(self) -> None:
        """Predictions are not consumed. That is the reference's behaviour and
        it is what Trc counts, so a duplicated ground-truth track scores twice."""
        doubled = table(walk(1, range(3)) + walk(2, range(3)))
        score = complete_track_score(doubled, table(walk(5, range(3))))
        self.assertEqual((score.reconstructed, score.ground_truth, score.predicted),
                         (2, 2, 1))

    def test_both_sides_are_empty_leaves_ct_undefined(self) -> None:
        score = complete_track_score(table([]), table([]))
        self.assertIsNone(score.ct)
        self.assertEqual(score.ground_truth, 0)


class TrackFractionTests(unittest.TestCase):
    def test_a_perfect_prediction_covers_the_whole_track(self) -> None:
        score = track_fraction_score(GT, table(walk(5, range(3))))
        self.assertEqual(score.fractions, [1.0])
        self.assertEqual(score.mean, 1.0)

    def test_a_partial_prediction_reports_the_covered_fraction(self) -> None:
        ground_truth = table(walk(1, range(4)))
        score = track_fraction_score(ground_truth, table(walk(5, range(3))))
        self.assertEqual(score.fractions, [0.75])

    def test_an_unmatched_track_contributes_nothing_not_a_zero(self) -> None:
        """The reference's ``list_fraction.append(0)`` is commented out, so the
        mean is over matched tracks only -- which is why `matched` is reported
        beside it."""
        ground_truth = table(walk(1, range(3)) + walk(2, range(3), row=30))
        pred = table(walk(5, range(3)))
        score = track_fraction_score(ground_truth, pred)
        self.assertEqual(score.fractions, [1.0])
        self.assertEqual((score.matched, score.ground_truth), (1, 2))
        self.assertEqual(score.mean, 1.0)

    def test_each_ground_truth_track_is_assigned_at_most_one_prediction(self) -> None:
        """The flow is what makes this an assignment rather than a per-track
        maximum: two ground-truth tracks cannot both claim one prediction."""
        ground_truth = table(walk(1, range(3)) + walk(2, range(3)))
        score = track_fraction_score(ground_truth, table(walk(5, range(3))))
        self.assertEqual(len(score.fractions), 1)

    def test_no_predictions_yields_no_fractions(self) -> None:
        score = track_fraction_score(GT, table([]))
        self.assertEqual(score.fractions, [])
        self.assertIsNone(score.mean)


class FilterAsymmetryTests(unittest.TestCase):
    """Plan section D.4a. CT uses ``>=`` on both sides; TF uses ``>`` on the
    ground truth and does not filter predictions at all. Harmonising them
    changes the published CT_min20 and TF_min20."""

    LONG = table(walk(1, range(20)))          # exactly 20 frames
    LONG_PRED = table(walk(5, range(20)))

    def test_a_twenty_frame_track_is_counted_by_ct_and_excluded_by_tf(self) -> None:
        counted = complete_track_score(self.LONG, self.LONG_PRED, 20)
        excluded = track_fraction_score(self.LONG, self.LONG_PRED, 20)
        self.assertEqual((counted.ground_truth, counted.predicted), (1, 1))
        self.assertEqual(counted.ct, 1.0)
        self.assertEqual(excluded.fractions, [])
        self.assertEqual(excluded.ground_truth, 0)
        self.assertIsNone(excluded.mean)

    def test_one_less_and_tf_keeps_it(self) -> None:
        """The boundary is the whole point: 20 > 19 but not 20 > 20."""
        kept = track_fraction_score(self.LONG, self.LONG_PRED, 19)
        self.assertEqual(kept.fractions, [1.0])

    def test_tf_does_not_filter_predictions_but_ct_does(self) -> None:
        """A two-frame prediction is invisible to CT_min20 and still scores
        under TF_min20, because the prediction-side filter is commented out."""
        ground_truth = table(walk(1, range(21)))
        short = table(walk(5, range(2)))
        counted = complete_track_score(ground_truth, short, 20)
        scored = track_fraction_score(ground_truth, short, 20)
        self.assertEqual((counted.ground_truth, counted.predicted), (1, 0))
        self.assertEqual(counted.ct, 0.0)
        self.assertEqual(scored.matched, 1)
        # 2/21 rounded onto the 1e-5 grid TF_FACTOR imposes, not 2/21 itself.
        self.assertEqual(scored.fractions[0], 0.09524)

    def test_the_fraction_is_quantised_by_the_flow_solver(self) -> None:
        """TF is exact only to ``1 / TF_FACTOR``.

        The benefit matrix becomes integer edge weights, so every fraction is
        rounded onto a 1e-5 grid before the flow ever sees it. Worth pinning:
        a reader comparing a published TF against a recomputed ratio will find
        the last digits differ, and that is the metric's definition rather than
        a porting tolerance.
        """
        from branch.track.reporting.evaluation import TF_FACTOR

        ground_truth = table(walk(1, range(21)))
        score = track_fraction_score(ground_truth, table(walk(5, range(2))), 20)
        self.assertEqual(TF_FACTOR, 100000)
        self.assertEqual(score.fractions[0] * TF_FACTOR,
                         round(2 / 21 * TF_FACTOR))
        self.assertNotEqual(score.fractions[0], 2 / 21)


class GroundTruthTests(unittest.TestCase):
    def _stack(self):
        """Two branches with distinct identities; one grows a pixel per frame."""
        stack = np.zeros((4, 40, 40), dtype=np.uint16)
        for t in range(4):
            stack[t, 10, 5:20 + t] = 7
            stack[t, 15:26, 30] = 12
        return stack

    def test_identities_come_from_the_stack_and_geometry_from_the_graph(self) -> None:
        tracks = generate_ground_truth_tracks(self._stack())
        self.assertEqual(sorted(set(tracks[:, 0].tolist())), [7.0, 12.0])
        # The growing branch's far tip moves one column per frame; the other
        # branch's endpoints never move.
        moving = tracks[(tracks[:, 0] == 7) & (tracks[:, 3] > 10)]
        self.assertEqual(sorted(moving[:, 3].tolist()), [19.0, 20.0, 21.0, 22.0])
        still = tracks[tracks[:, 0] == 12]
        self.assertEqual(sorted(set(still[:, 2].tolist())), [15.0, 25.0])

    def test_every_frame_contributes_its_tips(self) -> None:
        tracks = generate_ground_truth_tracks(self._stack())
        self.assertEqual(sorted(set(tracks[:, 1].tolist())), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(tracks.shape, (16, 4))

    def test_an_empty_frame_contributes_nothing_rather_than_crashing(self) -> None:
        """The reference indexes ``tips[:, 0]`` on an empty array and dies. A
        simulated movie can legitimately start empty."""
        stack = self._stack()
        stack[0] = 0
        tracks = generate_ground_truth_tracks(stack)
        self.assertEqual(sorted(set(tracks[:, 1].tolist())), [1.0, 2.0, 3.0])

    def test_a_float_stack_is_refused(self) -> None:
        with self.assertRaisesRegex(LabelError, "not an identity map"):
            generate_ground_truth_tracks(self._stack().astype(np.float32))

    def test_negative_identities_are_refused(self) -> None:
        stack = self._stack().astype(np.int32)
        stack[0, 0, 0] = -1
        with self.assertRaisesRegex(LabelError, "non-negative"):
            generate_ground_truth_tracks(stack)

    def test_the_mask_keeps_only_whether_a_pixel_is_a_tip(self) -> None:
        """Identities are dropped on purpose: `validate_labels` would reject a
        track id of 7, and widening the alphabet instead would let a stray 7
        through every other path in the package."""
        mask = track_id_mask(self._stack())
        self.assertEqual(mask.dtype, np.dtype(bool))
        self.assertEqual(int(mask.sum()), int((self._stack() > 0).sum()))


class EvaluateTracksTests(unittest.TestCase):
    def test_several_predictions_are_scored_against_one_ground_truth(self) -> None:
        """The comparison this reproduces has two predictions per movie, so the
        interface takes N from the start rather than being retrofitted."""
        results = evaluate_tracks(
            GT,
            {"flowtrack": table(walk(5, range(3))),
             "utrack": table(walk(5, [0, 1]) + walk(6, [2]))},
            min_track_length=2)
        self.assertEqual(sorted(results), ["flowtrack", "utrack"])
        self.assertEqual(results["flowtrack"].link.f1, 1.0)
        self.assertLess(results["utrack"].link.f1, 1.0)
        self.assertEqual(results["utrack"].label, "utrack")

    def test_both_restricted_and_unrestricted_metrics_are_reported(self) -> None:
        """The published table gives both, so a caller never has to run twice."""
        payload = evaluate_tracks(GT, {"a": table(walk(5, range(3)))},
                                  min_track_length=20)["a"].to_dict()
        self.assertEqual(payload["complete_track"]["min_track_length"], 0)
        self.assertEqual(payload["complete_track_min"]["min_track_length"], 20)
        self.assertEqual(payload["complete_track"]["CT"], 1.0)
        self.assertEqual(payload["complete_track_min"]["Tgt"], 0)

    def test_no_predictions_is_refused(self) -> None:
        with self.assertRaisesRegex(EvaluationError, "at least one"):
            evaluate_tracks(GT, {})

    def test_the_report_is_json_serialisable(self) -> None:
        import json

        payload = evaluate_tracks(GT, {"a": table(walk(5, [0]))})["a"].to_dict()
        restored = json.loads(json.dumps(payload))
        # None, not NaN: NaN is not valid JSON and a reader would have to guess.
        self.assertIsNone(restored["link"]["precision"])


class AggregationTests(unittest.TestCase):
    """Plan section E.5: sum then recompute, never a mean of per-movie ratios.

    The two movies below are deliberately unequal. Every rule below separates
    the correct answer from the mean by more than a tolerance, so a test that
    passes here cannot be passing by accident.
    """

    def _movies(self):
        good = TrackMetrics(
            link=LinkScore(1, 0, 0),
            complete_track=CompleteTrackScore(1, 1, 1),
            complete_track_min=CompleteTrackScore(1, 1, 1, 20),
            fraction=TrackFractionScore([1.0], 1),
            fraction_min=TrackFractionScore([1.0], 1, 20),
            min_track_length=20, label="a")
        bad = TrackMetrics(
            link=LinkScore(0, 9, 0),
            complete_track=CompleteTrackScore(0, 9, 9),
            complete_track_min=CompleteTrackScore(0, 9, 9, 20),
            fraction=TrackFractionScore([0.1] * 9, 9),
            fraction_min=TrackFractionScore([0.1] * 9, 9, 20),
            min_track_length=20, label="a")
        return [good, bad]

    def test_precision_is_recomputed_from_summed_counts(self) -> None:
        aggregate = aggregate_track_metrics(self._movies())
        self.assertEqual(aggregate["link"]["TP"], 1)
        self.assertEqual(aggregate["link"]["FP"], 9)
        self.assertAlmostEqual(aggregate["link"]["precision"], 0.1, places=15)
        self.assertNotAlmostEqual(aggregate["link"]["precision"], 0.5, places=2)

    def test_ct_is_recomputed_from_summed_counts(self) -> None:
        """2*1/(10+10) = 0.1, against a per-movie mean of (1.0 + 0.0)/2 = 0.5."""
        aggregate = aggregate_track_metrics(self._movies())
        self.assertEqual(aggregate["complete_track"]["Tgt"], 10)
        self.assertEqual(aggregate["complete_track"]["Trc"], 1)
        self.assertAlmostEqual(aggregate["complete_track"]["CT"], 0.1, places=15)
        self.assertNotAlmostEqual(aggregate["complete_track"]["CT"], 0.5, places=2)

    def test_track_fractions_are_pooled_not_averaged_per_movie(self) -> None:
        aggregate = aggregate_track_metrics(self._movies())
        self.assertAlmostEqual(aggregate["fraction"]["TF"], 0.19, places=15)
        self.assertNotAlmostEqual(aggregate["fraction"]["TF"], 0.55, places=2)
        self.assertEqual(aggregate["fraction"]["matched"], 10)

    def test_the_restricted_metrics_aggregate_the_same_way(self) -> None:
        aggregate = aggregate_track_metrics(self._movies())
        self.assertAlmostEqual(aggregate["complete_track_min"]["CT"], 0.1, places=15)
        self.assertAlmostEqual(aggregate["fraction_min"]["TF"], 0.19, places=15)
        self.assertEqual(aggregate["min_track_length"], 20)

    def test_mixing_restrictions_is_refused(self) -> None:
        """Summing counts filtered by different rules produces a number that
        belongs to no convention."""
        movies = self._movies()
        movies[1].min_track_length = 10
        with self.assertRaisesRegex(EvaluationError, "different min_track_length"):
            aggregate_track_metrics(movies)

    def test_aggregating_nothing_is_refused(self) -> None:
        with self.assertRaisesRegex(EvaluationError, "nothing to aggregate"):
            aggregate_track_metrics([])


class ReferenceAgreementTests(unittest.TestCase):
    """The reference's own metric functions, on the same tables.

    ``validation_tracking.py`` opens with ``from junction_tracking import *``,
    which pulls in matplotlib, pandas and the whole tracking stack for four
    functions that use none of it. The harness stubs that import and executes
    the real file, so the bodies under comparison are the reference's.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from tests.track._reference_harness import reference_available

        if not reference_available():
            raise unittest.SkipTest("reference/ is not present")
        from tests.track._reference_harness import load_validation_tracking

        cls.reference = load_validation_tracking()

    @staticmethod
    def _random_tracks(rng, count, frames, size=64):
        rows = []
        for track_id in range(count):
            row = int(rng.integers(5, size - 5))
            column = int(rng.integers(5, size - 5))
            for frame in range(frames):
                row = int(np.clip(row + rng.integers(-1, 2), 0, size - 1))
                column = int(np.clip(column + rng.integers(-1, 2), 0, size - 1))
                rows.append([float(track_id), float(frame), float(row), float(column)])
        return np.array(rows, dtype=np.float64).reshape(-1, 4)

    def _pairs(self, trials=25):
        """Ground truth, and a prediction **derived from it** by damage.

        Derived, not independent: two independent random walks on a 64x64 grid
        share almost no exact coordinate, so every link would be a false
        negative, ``TP`` would be zero, and the reference would raise on
        ``f1`` before comparing anything. A sweep like that looks green and
        tests nothing. Each prediction here keeps most of the ground truth and
        then loses detections, splits identities, moves a few points and gains a
        track of its own, so all of TP, FP and FN are populated.
        """
        rng = np.random.default_rng(20260728)
        for _ in range(trials):
            ground_truth = self._random_tracks(rng, int(rng.integers(2, 7)),
                                               int(rng.integers(4, 12)))
            pred = ground_truth.copy()
            pred = pred[rng.random(pred.shape[0]) > 0.10]          # missed detections
            pred[rng.random(pred.shape[0]) < 0.15, 0] += 1000      # identity switches
            pred[rng.random(pred.shape[0]) < 0.05, 3] += 1         # displaced by a pixel
            spurious = self._random_tracks(rng, 1, int(rng.integers(2, 6)))
            spurious[:, 0] += 5000                                 # a track that is not there
            pred = np.concatenate([pred, spurious])
            if pred.shape[0]:
                yield ground_truth, pred

    @staticmethod
    def _attempt(call):
        """The reference's answer, or ``None`` where it dies.

        The reference has no zero-denominator guards: it divides by zero when a
        filter empties both sides, and reduces over a zero-size array when the
        benefit matrix is empty. Those are the cases the port returns ``None``
        or an empty result for (plan section D.6 #6), so they are counted as a
        divergence *checked*, not skipped.
        """
        try:
            return call()
        except (ValueError, ZeroDivisionError):
            return None

    def test_link_score_matches_the_reference(self) -> None:
        compared = 0
        for i, (ground_truth, pred) in enumerate(self._pairs()):
            with self.subTest(trial=i):
                ours = link_score(ground_truth, pred)
                theirs = self._attempt(
                    lambda: self.reference.link_score(ground_truth, pred))
                if theirs is None:
                    self.assertIsNone(ours.f1)
                    continue
                tp, fp, fn, precision, recall, f1 = theirs
                self.assertEqual((ours.true_positives, ours.false_positives,
                                  ours.false_negatives), (tp, fp, fn))
                self.assertAlmostEqual(ours.precision, precision, delta=1e-12)
                self.assertAlmostEqual(ours.recall, recall, delta=1e-12)
                self.assertAlmostEqual(ours.f1, f1, delta=1e-12)
                compared += 1
        self.assertGreater(compared, 15, "the sweep compared almost nothing")

    def test_complete_track_score_matches_the_reference(self) -> None:
        compared = 0
        for i, (ground_truth, pred) in enumerate(self._pairs()):
            for minimum in (0, 3, 6):
                with self.subTest(trial=i, min_track_length=minimum):
                    ours = complete_track_score(ground_truth, pred, minimum)
                    theirs = self._attempt(
                        lambda: self.reference.complete_track_score(
                            ground_truth, pred, minimum))
                    if theirs is None:
                        self.assertIsNone(ours.ct)
                        continue
                    trc, tgt, tpred, ct = theirs
                    self.assertEqual((ours.reconstructed, ours.ground_truth,
                                      ours.predicted), (trc, tgt, tpred))
                    self.assertAlmostEqual(ours.ct, ct, delta=1e-12)
                    compared += 1
        self.assertGreater(compared, 25, "the sweep compared almost nothing")

    def test_track_fraction_score_matches_the_reference(self) -> None:
        """Including the order the flow returned them in, which is fixed by the
        graph's insertion order -- the same reason ``flow_match`` keeps the
        reference's string node names."""
        compared = 0
        for i, (ground_truth, pred) in enumerate(self._pairs()):
            for minimum in (0, 3, 6):
                with self.subTest(trial=i, min_track_length=minimum):
                    ours = track_fraction_score(ground_truth, pred, minimum)
                    theirs = self._attempt(
                        lambda: self.reference.track_fraction_score(
                            ground_truth, pred, minimum))
                    if theirs is None:
                        self.assertEqual(ours.fractions, [])
                        continue
                    self.assertEqual(len(ours.fractions), len(theirs))
                    for mine, wanted in zip(ours.fractions, theirs):
                        self.assertAlmostEqual(mine, float(wanted), delta=1e-12)
                    compared += 1
        self.assertGreater(compared, 20, "the sweep compared almost nothing")

    def test_the_sweep_actually_exercises_all_three_outcomes(self) -> None:
        """Guards the guard.

        An earlier version of this sweep built the prediction independently of
        the ground truth. Nothing matched, ``TP`` was zero everywhere, the
        reference raised before any comparison, and the test passed while
        comparing nothing at all. So the data itself is checked: every trial
        must produce true positives, and the sweep as a whole must produce false
        positives and false negatives too.
        """
        totals = [0, 0, 0]
        for i, (ground_truth, pred) in enumerate(self._pairs()):
            score = link_score(ground_truth, pred)
            with self.subTest(trial=i):
                self.assertGreater(score.true_positives, 0)
            totals[0] += score.true_positives
            totals[1] += score.false_positives
            totals[2] += score.false_negatives
        for name, total in zip(("TP", "FP", "FN"), totals):
            with self.subTest(outcome=name):
                self.assertGreater(total, 0)

    def test_the_reference_dies_where_this_port_reports_the_counts(self) -> None:
        """The divergence, stated as its own case rather than left implicit."""
        empty = table([])
        with self.assertRaises(ZeroDivisionError):
            self.reference.link_score(GT, table(walk(5, [0])))
        self.assertIsNone(link_score(GT, table(walk(5, [0]))).precision)
        with self.assertRaises(ZeroDivisionError):
            self.reference.complete_track_score(empty, empty)
        self.assertIsNone(complete_track_score(empty, empty).ct)
        with self.assertRaises(ValueError):
            self.reference.track_fraction_score(GT, empty)
        self.assertEqual(track_fraction_score(GT, empty).fractions, [])

    def test_generate_ground_truth_tracks_matches_the_reference(self) -> None:
        stack = np.zeros((4, 40, 40), dtype=np.uint16)
        for t in range(4):
            stack[t, 10, 5:20 + t] = 7
            stack[t, 15:26, 30] = 12
        ours = generate_ground_truth_tracks(stack)
        theirs = np.asarray(self.reference.generate_ground_truth_tracks(stack),
                            dtype=np.float64)
        np.testing.assert_array_equal(ours, theirs)


if __name__ == "__main__":
    unittest.main()
