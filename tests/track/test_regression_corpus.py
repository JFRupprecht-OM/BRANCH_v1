"""Agreement with the packaged 26-movie ``flow_track/`` artifacts.

**Skips when the corpus is absent.** Per ``CLAUDE.md``, a green run does not mean
the data-backed paths ran -- inspect the skips. The portable guarantee lives in
``test_regression_synthetic.py``, which never skips.

## What may be gated, and why the rest may not

The artifacts were produced by a skan version nobody recorded (Q8). M1 ran the
**reference implementation itself** against them under skan 0.13.1 and measured
what it could still achieve:

| against the packaged artifacts | the reference achieves |
|---|---|
| tip per-frame detection counts | **26/26** |
| tip row counts | **26/26** |
| tip positions identical | **26/26** (0 of 25,613 differ) |
| tip track counts | 24/26 |
| tip `.npz` byte-identical | 19/26 |
| junction per-frame counts | 21/26 |
| junction track counts | 23/26 |

Every shortfall traces to skan placing ~0.84 % of junction nodes one pixel away
from wherever the artifact-time version placed them, which changes a few
detections and therefore a few tracks.

So only the first two rows are **hard gates**: a gate must be satisfiable by a
correct implementation, and demanding the others would fail this port for a
library difference it did not cause. The rest are **measured against the M1
baseline**, which still catches a regression -- if tip byte-agreement drops below
19/26, something broke.

**The regression floor is only meaningful under `BRANCH_TRACK_RUN_CORPUS=1`.**
It scales with the number of movies run, so on the default single movie the
floors for `tip_track_counts`, `tip_byte_identical` and `junction_track_counts`
are 0 and those three assertions are vacuous. The two hard gates are meaningful
on any number of movies; the floors need the full 26.
""" 

import os
import unittest

import numpy as np

from branch.track.config import TrackConfig
from branch.track.contracts import LabelProfile
from branch.track.pipeline import track_sequence
from branch.track.analysis.trajectories import identity_partition

RUN_ALL = os.environ.get("BRANCH_TRACK_RUN_CORPUS") == "1"

#: Measured in M1 by running the reference against these same artifacts. Used as
#: a regression floor, not as an aspiration.
M1_BASELINE = {
    "tip_frame_counts": 26,
    "tip_row_count": 26,
    "tip_track_counts": 24,
    "tip_byte_identical": 19,
    "junction_track_counts": 23,
}


def corpus_root():
    try:
        from branch.shared.paths import DataPathError, resolve_dataset
    except ImportError:  # pragma: no cover
        return None
    try:
        root = resolve_dataset("new_branch_validation")
    except DataPathError:
        return None
    return root if root.is_dir() else None


def movies():
    root = corpus_root()
    if root is None:
        return []
    found = sorted(
        d for d in root.iterdir()
        if (d / "skeleton" / "skel_stack.tif").is_file()
        and (d / "flow_track" / "tips.npz").is_file()
    )
    return found if RUN_ALL else found[:1]


def track(movie):
    """Trajectories only.

    ``with_branches=False`` because these two classes compare track *tables*:
    reconstructing branches here would triple the corpus run for a result
    nothing in them reads. The branch stage has its own classes below, and they
    share one cached run.
    """
    import tifffile

    stack = tifffile.imread(str(movie / "skeleton" / "skel_stack.tif"))
    return track_sequence(stack, TrackConfig(label_profile=LabelProfile.SOMA_MARKED),
                          with_branches=False)


def packaged(movie, name):
    with np.load(str(movie / "flow_track" / f"{name}.npz")) as payload:
        return np.asarray(payload["track"], dtype=np.float64)


SKIP_REASON = ("new_branch_validation is not provisioned; run "
               "`python reference/data_preflight.py --dataset new_branch_validation`. "
               "Set BRANCH_TRACK_RUN_CORPUS=1 to run all 26 movies instead of one.")


@unittest.skipIf(not movies(), SKIP_REASON)
class CorpusHardGateTests(unittest.TestCase):
    """The two properties the reference still achieves on every movie.

    A failure here is a port bug, not a library difference.
    """

    @classmethod
    def setUpClass(cls):
        cls.results = {m: track(m) for m in movies()}

    def test_tip_detection_counts_per_frame_match_every_movie(self) -> None:
        for movie, result in self.results.items():
            with self.subTest(movie=movie.name):
                mine = np.bincount(result.track_table("tip")[:, 1].astype(int))
                theirs = np.bincount(packaged(movie, "tips")[:, 1].astype(int))
                np.testing.assert_array_equal(mine, theirs)

    def test_tip_positions_are_reproduced_exactly_on_every_movie(self) -> None:
        """M1: 0 of 25,613 tip positions differ across the corpus."""
        for movie, result in self.results.items():
            with self.subTest(movie=movie.name):
                mine = result.track_table("tip")[:, 1:]
                theirs = packaged(movie, "tips")[:, 1:]
                np.testing.assert_array_equal(
                    mine[np.lexsort(mine.T[::-1])], theirs[np.lexsort(theirs.T[::-1])])


@unittest.skipIf(not movies(), SKIP_REASON)
class CorpusMeasuredAgreementTests(unittest.TestCase):
    """Measured against the M1 baseline, which is what the reference scores."""

    @classmethod
    def setUpClass(cls):
        cls.results = {m: track(m) for m in movies()}

    def _tally(self):
        tally = {k: 0 for k in M1_BASELINE}
        differing = []
        for movie, result in self.results.items():
            tips, junctions = result.track_table("tip"), result.track_table("basis")
            packed_tips = packaged(movie, "tips")
            packed_junctions = packaged(movie, "junctions")
            tally["tip_frame_counts"] += int(np.array_equal(
                np.bincount(tips[:, 1].astype(int)),
                np.bincount(packed_tips[:, 1].astype(int))))
            # Row count, not positions: the genuine position check is the hard
            # gate above. Named for what it measures.
            tally["tip_row_count"] += int(len(tips) == len(packed_tips))
            tally["tip_track_counts"] += int(
                len(np.unique(tips[:, 0])) == len(np.unique(packed_tips[:, 0])))
            identical = tips.shape == packed_tips.shape and np.array_equal(tips, packed_tips)
            tally["tip_byte_identical"] += int(identical)
            tally["junction_track_counts"] += int(
                len(np.unique(junctions[:, 0])) == len(np.unique(packed_junctions[:, 0])))
            if not identical:
                differing.append(movie.name)
        return tally, differing

    def test_agreement_does_not_regress_below_the_reference_baseline(self) -> None:
        tally, differing = self._tally()
        total = len(self.results)
        scale = total / 26.0
        print(f"\n  agreement over {total} movie(s):")
        for key, measured in sorted(tally.items()):
            print(f"    {key:<24} {measured}/{total}"
                  f"   (M1 reference: {M1_BASELINE[key]}/26)")
        if differing:
            print("  tips.npz differs on:")
            for name in differing:
                print(f"    {name}")
        for key, measured in tally.items():
            with self.subTest(metric=key):
                floor = int(np.floor(M1_BASELINE[key] * scale))
                self.assertGreaterEqual(
                    measured, floor,
                    f"{key} fell to {measured}/{total}, below the {floor} the reference "
                    "itself achieves; this is a regression, not a library difference")

    def test_where_tips_agree_byte_for_byte_the_partition_agrees_too(self) -> None:
        """A byte-identical table must not hide a different partition."""
        for movie, result in self.results.items():
            tips = result.track_table("tip")
            expected = packaged(movie, "tips")
            if tips.shape == expected.shape and np.array_equal(tips, expected):
                with self.subTest(movie=movie.name):
                    self.assertEqual(identity_partition(tips),
                                     identity_partition(expected))


#: Measured in M7 against the packaged ``branches/<i>/length_over_time.npz``,
#: with ``legacy_replay`` so the packaged 1 s time axis is reproduced on purpose.
#: A movie counts for a metric only if **every** branch agrees.
#:
#: Calibrated the same way M1_BASELINE was -- as what a faithful port can still
#: achieve -- but derived transitively rather than by re-running the reference's
#: writer: ``test_branches`` shows this port's ``get_branches`` reproduces the
#: reference tuple for tuple on identical inputs, and ``test_graphs`` shows the
#: graphs are the reference's. Re-running ``crop_branches_from_path`` itself
#: would add nothing and drags in matplotlib and a directory tree of output.
#:
#: 21 of 26 movies align branch for branch. On those, ``time`` and
#: ``is_contact`` agree everywhere, ``angle`` and ``surrounding`` differ on one
#: movie, and ``length`` differs on 52 of 2,510 branches -- by exactly one pixel
#: on 17 of the 21. The cause was diagnosed against the packaged
#: ``path_coordinates.pickle``: a graph node placed at (1124, 368) where the
#: artifact run had (1125, 368), i.e. the same skan displacement that costs 7
#: movies their byte-identical tips.
M7_BASELINE = {
    "branch_sets_match": 21,
    "time_exact": 21,
    "is_contact_exact": 21,
    "angle_exact": 20,
    "surrounding_exact": 20,
    "length_exact": 3,
}

#: dx is M1's uniquely determined 16 px/um; min_time_points is 3, one of the
#: three values M1 showed are indistinguishable from the artifacts; and
#: legacy_replay reproduces the packaged dt = 1 s axis deliberately, because
#: every other value would make the time column disagree by construction.
BRANCH_CONFIG = dict(label_profile=LabelProfile.SOMA_MARKED, pixels_per_um=16,
                     min_time_points=3, legacy_replay=True)


def packaged_series(movie, index):
    path = movie / "flow_track" / "branches" / str(index) / "length_over_time.npz"
    if not path.is_file():
        return None
    with np.load(str(path)) as payload:
        return {key: payload[key] for key in payload.files}


_BRANCH_OUTPUTS = {}


def branch_outputs():
    """``track_movie`` per corpus movie, computed once for both classes below.

    Cached at module level rather than in a ``setUpClass``, so the two test
    classes share one run instead of tracking every movie twice.
    """
    if not _BRANCH_OUTPUTS:
        import tifffile

        from branch.track.pipeline import track_movie

        for movie in movies():
            stack = tifffile.imread(str(movie / "skeleton" / "skel_stack.tif"))
            outputs = track_movie(stack, TrackConfig(**BRANCH_CONFIG))
            # Rendering is exercised, then dropped. The three stacks are
            # whole-movie int32/uint16 arrays and nothing below reads them;
            # holding 26 movies' worth resident costs gigabytes and pushes the
            # corpus run into swap.
            outputs.renders = None
            _BRANCH_OUTPUTS[movie] = outputs
    return _BRANCH_OUTPUTS


@unittest.skipIf(not movies(), SKIP_REASON)
class CorpusBranchStructureTests(unittest.TestCase):
    """Structural properties of the branch stage, satisfiable on every movie.

    These do not compare against the artifacts at all -- they are invariants a
    correct implementation holds regardless of which skan built the graphs, so
    a failure here is a port bug.
    """

    @classmethod
    def setUpClass(cls):
        cls.outputs = branch_outputs()

    def test_the_numbering_is_contiguous_on_every_movie(self) -> None:
        """A dropped branch keeps its label, so holes are possible in principle
        -- but a branch spanning three frames emitted at least three tuples
        while a dropped one emitted at most two, so descending order puts every
        dropped branch last. All 26 packaged movies number 0..n-1."""
        for movie, outputs in self.outputs.items():
            with self.subTest(movie=movie.name):
                labels = [b.branch_index for b in outputs.result.branches]
                self.assertEqual(labels, list(range(len(labels))))

    def test_no_branch_has_a_frame_gap(self) -> None:
        """M1 proved the same thing from the artifacts -- zero NaN in the
        never-interpolated angle column across 20,497 rows."""
        for movie, outputs in self.outputs.items():
            with self.subTest(movie=movie.name):
                gapped = [b.branch_index for b in outputs.result.branches if b.has_gap]
                self.assertEqual(gapped, [])

    def test_every_branch_survives_the_persistence_drop(self) -> None:
        for movie, outputs in self.outputs.items():
            with self.subTest(movie=movie.name):
                short = [b.branch_index for b in outputs.result.branches
                         if len(b.frames) < 3]
                self.assertEqual(short, [])

    def test_every_branch_has_a_row_for_every_frame_it_spans(self) -> None:
        for movie, outputs in self.outputs.items():
            for branch in outputs.result.branches:
                series = outputs.series[branch.branch_index]
                with self.subTest(movie=movie.name, branch=branch.branch_index):
                    span = branch.frames[-1] - branch.frames[0] + 1
                    self.assertEqual(series.length_um.shape[0], span)
                    self.assertFalse(np.any(np.isnan(series.length_um)))
                    self.assertFalse(np.any(np.isnan(series.angle_rad)))


@unittest.skipIf(not movies(), SKIP_REASON)
class CorpusLengthSeriesTests(unittest.TestCase):
    """The length series against the packaged CSVs, as a regression floor."""

    @classmethod
    def setUpClass(cls):
        cls.outputs = branch_outputs()

    def _tally(self):
        tally = {key: 0 for key in M7_BASELINE}
        for movie, outputs in self.outputs.items():
            ours = {b.branch_index: outputs.series[b.branch_index]
                    for b in outputs.result.branches}
            theirs = {index: packaged_series(movie, index) for index in ours}
            aligned = all(
                theirs[index] is not None
                and theirs[index]["length"].shape == series.length_table.shape
                for index, series in ours.items())
            tally["branch_sets_match"] += int(aligned)
            if not aligned:
                continue
            checks = {"time_exact": True, "length_exact": True, "angle_exact": True,
                      "surrounding_exact": True, "is_contact_exact": True}
            for index, series in ours.items():
                want = theirs[index]
                pairs = {
                    "time_exact": (series.time_min, want["length"][:, 0]),
                    "length_exact": (series.length_um, want["length"][:, 1]),
                    "angle_exact": (series.angle_rad, want["angle"]),
                    "surrounding_exact": (series.surrounding_um, want["surrounding"]),
                }
                for key, (mine, wanted) in pairs.items():
                    finite = np.isfinite(mine) & np.isfinite(wanted)
                    if not np.array_equal(np.isfinite(mine), np.isfinite(wanted)):
                        checks[key] = False
                    elif finite.any() and not np.allclose(mine[finite], wanted[finite],
                                                          rtol=0, atol=1e-9):
                        checks[key] = False
                if not np.array_equal(np.asarray(series.is_contact),
                                      want["is_contact"]):
                    checks["is_contact_exact"] = False
            for key, passed in checks.items():
                tally[key] += int(passed)
        return tally

    def test_the_length_series_does_not_regress_below_the_m7_baseline(self) -> None:
        tally = self._tally()
        total = len(self.outputs)
        scale = total / 26.0
        print(f"\n  branch series over {total} movie(s):")
        for key, measured in sorted(tally.items()):
            print(f"    {key:<20} {measured}/{total}   (M7: {M7_BASELINE[key]}/26)")
        for key, measured in tally.items():
            with self.subTest(metric=key):
                floor = int(np.floor(M7_BASELINE[key] * scale))
                self.assertGreaterEqual(
                    measured, floor,
                    f"{key} fell to {measured}/{total}, below the {floor} measured in "
                    "M7; this is a regression, not a library difference")


#: Measured in M8 by scoring this port's tip tracks against the packaged
#: ``tips.npz`` with the M8 metrics, aggregated by sum-then-recompute.
#:
#: **This is not the article's benchmark.** That one, t1-20250921, scores ten
#: simulated sequences against their known tip tracks; it is archived in the
#: TRACK ZIP of the Zenodo record and the TRACK tutorial reproduces it. What this
#: measures is agreement with the packaged answer -- the same comparison the M6
#: gate makes structurally, expressed in the metrics M8 defines, which turns
#: "19 of 26 byte-identical" into a number for the other seven.
#:
#: Corpus totals: TP 18,494, FP 3, FN 3; 7,108 of 7,116 tracks reproduced
#: exactly. 22 of 26 movies score 1.0 on link and CT; the four that do not are
#: skan-displaced. Note this is 22, not the 19 that are byte-identical --
#: three of the seven differing tables hold the same partition under a
#: different numbering, which is what `test_a_byte_different_table_...` reports.
M8_BASELINE = {"f1": 0.999838, "ct": 0.998876, "tf": 0.999783, "perfect_movies": 22}


@unittest.skipIf(not movies(), SKIP_REASON)
class CorpusMetricsTests(unittest.TestCase):
    """The M8 metrics on real data, against the packaged tables."""

    @classmethod
    def setUpClass(cls):
        from branch.track.reporting.evaluation import evaluate_tracks

        cls.per_movie = {}
        for movie, outputs in branch_outputs().items():
            cls.per_movie[movie] = evaluate_tracks(
                packaged(movie, "tips"),
                {"port": outputs.result.track_table("tip")},
                min_track_length=20)["port"]

    def test_agreement_with_the_packaged_tables_does_not_regress(self) -> None:
        from branch.track.reporting.evaluation import aggregate_track_metrics

        metrics = list(self.per_movie.values())
        aggregate = aggregate_track_metrics(metrics)
        perfect = sum(1 for m in metrics
                      if m.link.f1 == 1.0 and m.complete_track.ct == 1.0)
        print(f"\n  metrics over {len(metrics)} movie(s), vs the packaged tips.npz:")
        print(f"    link  TP={aggregate['link']['TP']} FP={aggregate['link']['FP']} "
              f"FN={aggregate['link']['FN']}  f1={aggregate['link']['f1']:.6f} "
              f"(M8: {M8_BASELINE['f1']})")
        print(f"    CT    {aggregate['complete_track']['Trc']}"
              f"/{aggregate['complete_track']['Tgt']} "
              f"= {aggregate['complete_track']['CT']:.6f} (M8: {M8_BASELINE['ct']})")
        print(f"    TF    {aggregate['fraction']['TF']:.6f} (M8: {M8_BASELINE['tf']})")
        print(f"    movies scoring 1.0 on link and CT: {perfect}/{len(metrics)}")

        for key, measured in (("f1", aggregate["link"]["f1"]),
                              ("ct", aggregate["complete_track"]["CT"]),
                              ("tf", aggregate["fraction"]["TF"])):
            with self.subTest(metric=key):
                self.assertGreaterEqual(
                    measured, M8_BASELINE[key] - 1e-6,
                    f"{key} fell to {measured}, below the {M8_BASELINE[key]} measured "
                    "in M8; this is a regression, not a library difference")
        floor = int(np.floor(M8_BASELINE["perfect_movies"] * len(metrics) / 26.0))
        self.assertGreaterEqual(perfect, floor)

    def test_a_byte_different_table_can_still_be_the_same_partition(self) -> None:
        """Which is worth knowing, because it splits the seven differing movies.

        Three of them differ **only in track numbering** -- their links and
        their complete tracks both score 1.0 -- and four differ in the
        partition. The M6 gate could see that a table differed but not which
        kind of difference it was.
        """
        renumbered, repartitioned = [], []
        for movie, metrics in self.per_movie.items():
            ours = branch_outputs()[movie].result.track_table("tip")
            theirs = packaged(movie, "tips")
            if ours.shape == theirs.shape and np.array_equal(ours, theirs):
                continue
            same = metrics.link.f1 == 1.0 and metrics.complete_track.ct == 1.0
            (renumbered if same else repartitioned).append((movie.name, metrics))
        print(f"\n  byte-different tables: {len(renumbered)} renumbered only, "
              f"{len(repartitioned)} repartitioned")
        for name, metrics in repartitioned:
            # Named rather than merely counted, so a new one shows up by name.
            with self.subTest(movie=name):
                self.assertLess(metrics.link.f1, 1.0)
        for name, metrics in renumbered:
            with self.subTest(movie=name):
                self.assertEqual(metrics.complete_track.ct, 1.0)

    def test_the_min_twenty_restriction_is_inapplicable_to_this_corpus(self) -> None:
        """Every movie is 11 frames, so no track can exceed 20 and both
        restricted metrics filter everything away.

        A second, independent reason the published CT_min20 and TF_min20 need
        ``branch_tracking_validation``: it is not only that the ground truth is
        missing, it is that this corpus is too short to carry the restriction.
        """
        for movie, metrics in self.per_movie.items():
            with self.subTest(movie=movie.name):
                self.assertEqual(metrics.complete_track_min.ground_truth, 0)
                self.assertIsNone(metrics.complete_track_min.ct)
                self.assertEqual(metrics.fraction_min.fractions, [])

    def test_the_aggregate_differs_from_a_mean_of_per_movie_numbers(self) -> None:
        """Plan section E.5, demonstrated on real data rather than a fixture.

        The two agree to about 4e-5 here, which is exactly the problem: it looks
        like a floating-point tolerance and is a different statistic. Vacuous on
        a single movie, where the two coincide by definition.
        """
        from branch.track.reporting.evaluation import aggregate_track_metrics

        metrics = list(self.per_movie.values())
        if len(metrics) < 2:
            self.skipTest("needs more than one movie; set BRANCH_TRACK_RUN_CORPUS=1")
        recomputed = aggregate_track_metrics(metrics)["link"]["f1"]
        averaged = float(np.mean([m.link.f1 for m in metrics]))
        self.assertNotEqual(recomputed, averaged)
        print(f"\n  recomputed f1 {recomputed:.6f} vs mean of per-movie "
              f"{averaged:.6f} (difference {abs(recomputed - averaged):.2e})")


if __name__ == "__main__":
    unittest.main()
