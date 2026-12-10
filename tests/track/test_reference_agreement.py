"""Compare this port against the reference implementation directly.

**Skips without `reference/`.** Every other test compares against *committed
goldens*, which is right for routine use — they are cheap and they pin the
science. This module closes a different gap: two of the strongest claims made
about the port were measured once by harnesses that were never committed, so
nobody could re-derive them.

* `flow_match` "exact on 10,000 seeded random matrices" — no committed test
  compared it against the reference at all.
* `test_regression_corpus.M1_BASELINE` — the calibration of the only corpus
  gate, hard-coded from a scratchpad measurement.

The matrix sweep runs by default (a few seconds). The corpus recomputation is
opt-in behind `BRANCH_TRACK_RUN_CORPUS=1`, because it runs the reference tracker
over 26 movies and takes minutes.
"""

import os
import unittest

import numpy as np

from tests.track._reference_harness import (
    load_reference,
    reference_available,
    run_reference,
    score_against_packaged,
    tally,
)
from tests.track.test_regression_corpus import M1_BASELINE, corpus_root, movies, packaged

RUN_CORPUS = os.environ.get("BRANCH_TRACK_RUN_CORPUS") == "1"
NO_REFERENCE = "reference/branchtrack-copy is not present"

#: Enough to exercise ties, gating, births, deaths and every degenerate shape.
#: The reference is not fast, so this is sized to stay a routine test.
SWEEP_TRIALS = 2000


@unittest.skipIf(not reference_available(), NO_REFERENCE)
class FlowMatchExactnessTests(unittest.TestCase):
    """`flow_match` must agree with the reference on every input.

    Not "usually": `network_simplex` returns an arbitrary optimum among ties and
    insertion order selects it, which is why the port keeps the reference's node
    names verbatim. This is the test that makes that claim checkable.
    """

    @classmethod
    def setUpClass(cls):
        # Store the *module*, not the function: a plain function assigned to a
        # class attribute becomes a bound method and swallows `self`.
        cls.flow_tracking = load_reference().flow_tracking

    def test_matches_the_reference_over_a_seeded_random_sweep(self) -> None:
        from branch.track.matching.assignment import flow_match

        generator = np.random.default_rng(20260727)
        shapes = set()
        for _ in range(SWEEP_TRIALS):
            rows = int(generator.integers(0, 7))
            columns = int(generator.integers(0, 7))
            matrix = generator.uniform(0, 1000, size=(rows, columns))
            matrix[generator.random((rows, columns)) < 0.4] = np.inf
            birth = int(generator.integers(0, 1000))
            death = int(generator.integers(0, 1000))
            shapes.add((rows, columns))
            expected = self.flow_tracking.flow_match(matrix.copy(), birth, death)
            produced = flow_match(matrix.copy(), birth, death)
            np.testing.assert_array_equal(produced[0], expected[0])
            np.testing.assert_array_equal(produced[1], expected[1])
        self.assertGreaterEqual(len(shapes), 30)

    def test_matches_the_reference_on_deliberate_ties(self) -> None:
        """A fully symmetric matrix is where an arbitrary optimum is chosen."""
        from branch.track.matching.assignment import flow_match

        for size in (2, 3, 4, 5):
            matrix = np.full((size, size), 5.0)
            with self.subTest(size=size):
                expected = self.flow_tracking.flow_match(matrix.copy(), 100, 100)
                produced = flow_match(matrix.copy(), 100, 100)
                np.testing.assert_array_equal(produced[0], expected[0])

    def test_matches_the_reference_on_degenerate_shapes(self) -> None:
        from branch.track.matching.assignment import flow_match

        for shape in ((0, 0), (2, 0), (0, 2), (1, 1), (3, 1)):
            matrix = np.zeros(shape)
            with self.subTest(shape=shape):
                expected = self.flow_tracking.flow_match(matrix.copy(), 1, 1)
                produced = flow_match(matrix.copy(), 1, 1)
                np.testing.assert_array_equal(produced[0], expected[0])
                np.testing.assert_array_equal(produced[1], expected[1])


@unittest.skipIf(not reference_available(), NO_REFERENCE)
@unittest.skipIf(corpus_root() is None, "new_branch_validation is not provisioned")
class CorpusBaselineTests(unittest.TestCase):
    """Recompute `M1_BASELINE` from the reference rather than trusting it."""

    def test_the_port_agrees_with_the_reference_on_a_real_movie(self) -> None:
        """Byte for byte, both tables — a stronger statement than equal scores."""
        import tifffile

        from branch.track.config import TrackConfig
        from branch.track.contracts import LabelProfile
        from branch.track.pipeline import track_sequence

        for movie in movies():
            stack = tifffile.imread(str(movie / "skeleton" / "skel_stack.tif"))
            expected = run_reference(stack)
            produced = track_sequence(
                stack, TrackConfig(label_profile=LabelProfile.SOMA_MARKED))
            with self.subTest(movie=movie.name):
                np.testing.assert_array_equal(produced.track_table("tip"),
                                              expected["tips"])
                np.testing.assert_array_equal(produced.track_table("basis"),
                                              expected["junctions"])

    @unittest.skipIf(not RUN_CORPUS, "set BRANCH_TRACK_RUN_CORPUS=1 to recompute")
    def test_the_hard_coded_baseline_is_what_the_reference_scores(self) -> None:
        reference = load_reference()
        scores = []
        for movie in movies():
            import tifffile

            stack = tifffile.imread(str(movie / "skeleton" / "skel_stack.tif"))
            scores.append(score_against_packaged(
                run_reference(stack, reference),
                packaged(movie, "tips"), packaged(movie, "junctions")))
        recomputed = tally(scores)
        print("\n  recomputed reference baseline:", dict(sorted(recomputed.items())))
        for key, expected in M1_BASELINE.items():
            with self.subTest(metric=key):
                self.assertEqual(recomputed[key], expected,
                                 f"M1_BASELINE[{key!r}] says {expected}; the reference "
                                 f"scores {recomputed[key]} on this corpus")


if __name__ == "__main__":
    unittest.main()
