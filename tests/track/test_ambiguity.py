"""The plan's section E.3 difficult cases, and the link diagnostics.

Two halves, and they check different things.

**The diagnostics** (``Link.cost``, ``second_best_local_cost``, ``local_margin``,
``gated_out``) are additive: they are read off the matrices the solver had
already decided on, so turning them off must leave every assignment identical.
That is proved here rather than asserted, because a diagnostic that changed the
answer would be indistinguishable from a bug in the tracker.

**The difficult cases** each get a named test. Every one of them also has a
reference golden and is compared byte for byte in
``test_regression_synthetic`` -- the reference tracked all eleven -- so what is
asserted here is the *property that makes the case difficult*, not merely that
something came out.

Where a case was already covered by an earlier milestone's fixture, the test
says so and points at it rather than building a second one.
"""

import unittest

import numpy as np

from branch.track.config import PROVENANCE_UNKNOWN, TrackConfig
from branch.track.contracts import LabelProfile
from branch.track.graph.detection import neighbour_count, split_nodes
from branch.track.graph.construction import build_graphs
from branch.track.matching.linking import LinkingError
from branch.track.pipeline import track_sequence

from tests.track.fixtures import build
from tests.track.test_graphs import PROFILES
from tests.track.test_regression_synthetic import TRACKABLE


#: ``test_graphs.PROFILES`` deliberately omits the two fixtures whose reference
#: golden is an *error* rather than a graph, because that module asserts a graph
#: for every entry. Both are binary and both are needed here.
PROFILE = {name: profile for name, (profile, _, _) in PROFILES.items()}
PROFILE.setdefault("single_frame", LabelProfile.BINARY)
PROFILE.setdefault("empty_frame", LabelProfile.BINARY)


def run(name, **kwargs):
    return track_sequence(build(name), TrackConfig(label_profile=PROFILE[name]),
                          **kwargs)


def graphs_of(name):
    return build_graphs(build(name), TrackConfig(label_profile=PROFILE[name]))


def tip_lifetimes(result):
    return sorted(t.lifetime for t in result.trajectories if t.kind == "tip")


class AdditiveDiagnosticTests(unittest.TestCase):
    """Plan section A.7: record ambiguity, never feed it back."""

    def test_recording_links_changes_no_assignment(self) -> None:
        """The acceptance criterion, over every trackable fixture.

        If this ever fails, the diagnostics are not diagnostics.
        """
        for name in TRACKABLE:
            with self.subTest(fixture=name):
                with_links = run(name, with_links=True)
                without = run(name, with_links=False)
                np.testing.assert_array_equal(with_links.track_table("tip"),
                                              without.track_table("tip"))
                np.testing.assert_array_equal(with_links.track_table("basis"),
                                              without.track_table("basis"))
                self.assertEqual([b.tip_track_id for b in with_links.branches],
                                 [b.tip_track_id for b in without.branches])
                self.assertEqual(without.links, [])
                self.assertTrue(with_links.links)

    def test_the_run_record_counts_the_diagnostics(self) -> None:
        self.assertEqual(run("binary_y", with_links=False).run["link_diagnostics"], 0)
        result = run("binary_y")
        self.assertEqual(result.run["link_diagnostics"], len(result.links))

    def test_a_link_exists_for_every_accepted_assignment_and_no_other(self) -> None:
        """Births and deaths are not links. ``abrupt_motion`` has both."""
        result = run("abrupt_motion")
        tips = [t for t in result.trajectories if t.kind == "tip"]
        # Each tip trajectory of length L contributes L-1 accepted links.
        expected = sum(t.lifetime - 1 for t in tips)
        self.assertEqual(sum(1 for link in result.links if link.kind == "tip"),
                         expected)

    def test_cost_is_on_the_rescaled_scale_the_solver_quantised(self) -> None:
        """So it is directly comparable to the birth and death prices, and the
        raw cost is recoverable through the rescale recorded in run.json."""
        result = run("binary_y")
        rescale = result.run["cost_rescale"]["tip"]
        for link in result.links:
            if link.kind != "tip":
                continue
            with self.subTest(frame=link.frame, source=link.source_index):
                self.assertGreaterEqual(link.cost, 0.0)
                self.assertLessEqual(link.cost, rescale["int_factor"])

    def test_the_second_best_cost_is_never_better_than_the_chosen_one(self) -> None:
        for name in ("binary_y", "close_tips", "topology_change"):
            for link in run(name).links:
                with self.subTest(fixture=name, frame=link.frame):
                    self.assertGreaterEqual(link.second_best_local_cost, link.cost)
                    self.assertGreaterEqual(link.local_margin, 0.0)

    def test_a_lone_candidate_has_an_infinite_second_best(self) -> None:
        """`inf`, so the margin is `inf` too: there was nothing to compare
        against, which is a different statement from a large margin."""
        lonely = [link for link in run("boundary_tips").links
                  if np.isinf(link.second_best_local_cost)]
        self.assertTrue(lonely)
        for link in lonely:
            self.assertTrue(np.isinf(link.local_margin))

    def test_a_zero_margin_marks_a_genuine_tie(self) -> None:
        """Two tips four pixels apart score identically both ways round, so the
        cost cannot separate them and only the assignment does."""
        margins = [link.local_margin for link in run("close_tips").links
                   if link.kind == "tip"]
        self.assertIn(0.0, margins)

    def test_gated_out_counts_the_candidates_the_gates_removed(self) -> None:
        result = run("abrupt_motion")
        self.assertTrue(any(link.gated_out > 0 for link in result.links))
        for link in result.links:
            with self.subTest(frame=link.frame, source=link.source_index):
                self.assertGreaterEqual(link.gated_out, 0)

    def test_the_diagnostics_survive_the_json_round_trip(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from branch.track.artifacts.serialization import read_track_result, write_track_result

        # boundary_tips, because it has sources with a single admissible
        # candidate and therefore an infinite runner-up to serialise.
        result = run("boundary_tips")
        with tempfile.TemporaryDirectory() as directory:
            write_track_result(directory, result)
            restored = read_track_result(directory)
            payload = json.loads(
                (Path(directory) / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(len(restored.links), len(result.links))
        # An infinite runner-up serialises as null, not as NaN or a huge float.
        infinite = [item for item in payload["links"]["items"]
                    if item["second_best_local_cost"] is None]
        self.assertTrue(infinite)
        self.assertTrue(all(item["local_margin"] is None for item in infinite))


class NoiseAndSpurTests(unittest.TestCase):
    def test_a_wandering_path_does_not_change_the_topology(self) -> None:
        """Section E.3, "noise on skeleton edges". The pixel path is longer and
        its coordinates move -- which is what the structural cost reads -- while
        the detections stay where they were."""
        for graph in graphs_of("noisy_edges"):
            tips, junctions = split_nodes(graph)
            self.assertEqual((len(tips), len(junctions)), (3, 1))
        self.assertEqual(tip_lifetimes(run("noisy_edges")), [4, 4, 4])

    def test_a_wandering_path_is_longer_than_the_straight_one(self) -> None:
        """Otherwise the fixture is not exercising anything."""
        from branch.track.graph.paths import path_length

        def longest(name):
            graph = graphs_of(name)[0]
            return max(path_length(graph[u][v]["coordinates"])
                       for u, v in graph.edges())

        self.assertGreater(longest("noisy_edges"), longest("binary_y"))

    def test_a_three_pixel_spur_produces_no_basis(self) -> None:
        """``branchtrack.py:41-46`` keeps an incident edge only when its stored
        path has **more than four** pixels, so a skeletonization artefact is
        absorbed into the junction instead of becoming a branch."""
        from branch.track.graph.detection import basis_pairs

        graph = graphs_of("spurious_spur")[0]
        _, junctions = split_nodes(graph)
        bases = basis_pairs(graph, junctions, 4)
        short = [(u, v) for u, v in graph.edges()
                 if graph[u][v]["coordinates"].shape[0] <= 4]
        self.assertTrue(short, "the fixture has no short edge to filter")
        for u, v in short:
            self.assertNotIn((u, v), bases)
            self.assertNotIn((v, u), bases)

    def test_the_spur_still_adds_a_junction_and_a_tip(self) -> None:
        """Which is the part that surprises: invisible to the basis stage,
        visible to the tip stage."""
        plain = graphs_of("binary_y")[0]
        spurred = graphs_of("spurious_spur")[0]
        self.assertEqual(len(split_nodes(spurred)[0]), len(split_nodes(plain)[0]) + 1)
        self.assertEqual(len(split_nodes(spurred)[1]), len(split_nodes(plain)[1]) + 1)


class CloseTipTests(unittest.TestCase):
    def test_tips_inside_the_jaccard_tolerance_stay_distinct(self) -> None:
        """The cost cannot separate them -- both pairings score zero -- so this
        pins that the *assignment* still keeps them apart."""
        result = run("close_tips")
        for frame in range(build("close_tips").shape[0]):
            ids = [t.track_id for t in result.trajectories if t.kind == "tip"
                   for o in t.observations if o.frame == frame]
            with self.subTest(frame=frame):
                self.assertEqual(len(ids), len(set(ids)))

    def test_the_close_pair_is_closer_than_the_tolerance(self) -> None:
        """Otherwise the fixture is not the case it claims to be."""
        graph = graphs_of("close_tips")[0]
        tips = sorted(split_nodes(graph)[0])
        distances = sorted(
            float(np.hypot(a[0] - b[0], a[1] - b[1]))
            for i, a in enumerate(tips) for b in tips[i + 1:])
        self.assertLess(distances[0], TrackConfig().pixel_dist_accepted)


class GateTests(unittest.TestCase):
    def test_motion_beyond_the_distance_gate_is_refused(self) -> None:
        """A 60-pixel jump against a 48-pixel gate. Two trajectories is the
        right answer: the tracker is being asked to refuse a link."""
        result = run("abrupt_motion")
        self.assertEqual(tip_lifetimes(result), [3, 3, 3, 3, 3, 3])
        for trajectory in result.trajectories:
            with self.subTest(track=trajectory.track_id):
                frames = [o.frame for o in trajectory.observations]
                self.assertFalse(2 in frames and 3 in frames,
                                 "a trajectory bridged the jump")

    def test_a_frame_without_junctions_severs_the_tips(self) -> None:
        """No junction means no basis, so that pair has no anchor and every tip
        cost is ``inf``. The rescale skips the pair -- it holds nothing finite --
        and the rest of the movie still scales."""
        stack = build("junctionless_frame")
        graphs = graphs_of("junctionless_frame")
        self.assertEqual(len(split_nodes(graphs[1])[1]), 0)
        result = run("junctionless_frame")
        for trajectory in result.trajectories:
            with self.subTest(track=trajectory.track_id):
                frames = [o.frame for o in trajectory.observations]
                self.assertFalse(0 in frames and 2 in frames)
        # What survives the gap still reconstructs.
        self.assertEqual([len(b.frames) for b in result.branches], [3, 3, 3])
        self.assertEqual(stack.shape[0], 5)

    def test_a_movie_with_no_junction_at_all_is_refused(self) -> None:
        """The other side of the same coin, and it must fail loudly: with no
        basis anywhere there is nothing to anchor a structural cost on."""
        bare = np.zeros((3, 48, 48), dtype=np.uint8)
        bare[:, 10, 5:40] = 1
        with self.assertRaises(LinkingError) as caught:
            track_sequence(bare, TrackConfig(label_profile=LabelProfile.BINARY))
        self.assertIn("no admissible link", str(caught.exception))


class LifetimeTests(unittest.TestCase):
    def test_a_two_frame_tip_is_tracked_but_has_no_branch(self) -> None:
        """A trajectory needs two frames; a branch needs three. The gap between
        those two thresholds is where a short-lived tip lives."""
        result = run("two_frame_tip")
        self.assertEqual(tip_lifetimes(result), [2, 4, 4, 4])
        self.assertEqual([len(b.frames) for b in result.branches], [4, 4, 4])

    def test_a_retracting_branch_ends_rather_than_jumping(self) -> None:
        """Retraction to nothing is a real event. The tip has no successor, so
        the trajectory must stop -- not adopt some other tip."""
        result = run("full_retraction")
        short = [t for t in result.trajectories
                 if t.kind == "tip" and t.lifetime == 2]
        self.assertEqual(len(short), 1)
        self.assertEqual(short[0].last_frame, 1)

    def test_branches_of_equal_lifetime_are_numbered_stably(self) -> None:
        """93 % of real branches share a sort key, so the index-to-label mapping
        is *undefined* for almost all of them. Stable across runs is what
        reproducibility needs, and is a weaker claim than defined."""
        first = run("equal_lifetime_branches").branches
        second = run("equal_lifetime_branches").branches
        counts = [b.emitted_count for b in first]
        self.assertEqual(len(set(counts)), 1, "the fixture has no tie")
        self.assertEqual([(b.branch_index, b.tip_track_id) for b in first],
                         [(b.branch_index, b.tip_track_id) for b in second])


class BoundaryTests(unittest.TestCase):
    def test_tips_on_the_first_row_and_last_column_are_detected(self) -> None:
        graph = graphs_of("boundary_tips")[0]
        tips = split_nodes(graph)[0]
        self.assertIn(0, [node[0] for node in tips])
        self.assertIn(47, [node[1] for node in tips])

    def test_the_length_series_clips_at_the_border(self) -> None:
        """The surrounding ray is masked to the movie and the contact disk is
        shape-limited, so a tip on the border must not read outside it."""
        from branch.track.analysis.dynamics import attach_length_series
        from branch.track.graph.paths import coordinate_index

        stack = build("boundary_tips")
        config = TrackConfig(label_profile=LabelProfile.BINARY, pixels_per_um=16,
                             frame_interval_s=30, min_time_points=3)
        result = track_sequence(stack, config)
        indices = [coordinate_index(g) for g in build_graphs(stack, config)]
        for series in attach_length_series(result.branches, indices, stack, config):
            with self.subTest(frames=series.frames):
                self.assertFalse(np.any(np.isnan(series.length_um)))
                self.assertTrue(np.all(series.surrounding_um >= 0))

    def test_the_crop_box_is_clamped_to_the_movie(self) -> None:
        from branch.track.graph.paths import coordinate_index
        from branch.track.reporting.visualization import crop_box

        stack = build("boundary_tips")
        config = TrackConfig(label_profile=LabelProfile.BINARY)
        result = track_sequence(stack, config)
        indices = [coordinate_index(g) for g in build_graphs(stack, config)]
        for branch in result.branches:
            t0, t1, r0, r1, c0, c1 = crop_box(branch, indices, stack.shape, margin=20)
            with self.subTest(branch=branch.branch_index):
                self.assertGreaterEqual(r0, 0)
                self.assertGreaterEqual(c0, 0)
                self.assertLessEqual(r1, stack.shape[1])
                self.assertLessEqual(c1, stack.shape[2])


class TopologyTests(unittest.TestCase):
    def test_a_junction_splitting_in_two_does_not_lose_the_tips(self) -> None:
        """The detection set changes shape rather than position, which is where
        "the same branch" stops being a question about coordinates."""
        counts = [len(split_nodes(g)[1]) for g in graphs_of("topology_change")]
        self.assertEqual(counts, [1, 2, 2, 2])
        self.assertEqual(tip_lifetimes(run("topology_change")), [4, 4, 4, 4])

    def test_a_closed_loop_is_a_self_loop_and_its_node_is_a_tip(self) -> None:
        """networkx counts a self-loop **twice** in ``degree`` while the
        reference counts *neighbours*, so ``degree`` would call this node a
        junction. Using ``degree`` once cost two tip tracks on real data while
        every unit test passed, because no other fixture has a self-loop.
        """
        graph = graphs_of("isolated_loop")[0]
        looped = [node for node in graph if graph.has_edge(node, node)]
        self.assertEqual(len(looped), 1)
        node = looped[0]
        self.assertEqual(neighbour_count(graph, node), 1)
        self.assertEqual(graph.degree(node), 2)
        self.assertIn(node, split_nodes(graph)[0])

    def test_the_loop_does_not_disturb_the_rest_of_the_tree(self) -> None:
        """The ring has no basis to anchor it, so it cannot be tip-linked --
        and the Y beside it must still track through all four frames."""
        result = run("isolated_loop")
        full = [t for t in result.trajectories if t.kind == "tip" and t.lifetime == 4]
        self.assertEqual(len(full), 3)


class AlreadyCoveredTests(unittest.TestCase):
    """Section E.3 cases an earlier milestone's fixture already exercises.

    Named here so the list can be read against the plan without cross-checking
    five files, and asserted rather than merely cited.
    """

    def test_two_bases_share_one_row_and_column(self) -> None:
        from branch.track.graph.detection import extract_detections

        graph = graphs_of("two_bases_one_junction")[0]
        bases = [d for d in extract_detections(graph, 0, TrackConfig())
                 if d.kind == "basis"]
        positions = [d.node for d in bases]
        self.assertGreater(len(positions), len(set(positions)),
                           "no two bases share a position")
        self.assertEqual(len({d.identity for d in bases}), len(bases))

    def test_a_dropped_middle_frame_is_tracked(self) -> None:
        result = run("dropped_middle_frame")
        self.assertTrue(result.trajectories)
        for branch in result.branches:
            self.assertFalse(branch.has_gap)

    def test_a_single_frame_movie_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two frames"):
            run("single_frame")

    def test_an_empty_frame_severs_the_movie(self) -> None:
        with self.assertRaises(LinkingError):
            run("empty_frame")

    def test_a_degenerate_rescale_is_refused(self) -> None:
        with self.assertRaises(LinkingError) as caught:
            run("degenerate_rescale")
        self.assertIn("no range to normalise", str(caught.exception))

    def test_an_empty_prediction_is_covered_by_the_metrics(self) -> None:
        """The zero-denominator case lives with the metric that has it."""
        from branch.track.reporting.evaluation import link_score

        score = link_score(np.array([[1.0, 0, 5, 5], [1.0, 1, 5, 6]]),
                           np.zeros((0, 4)))
        self.assertIsNone(score.precision)
        self.assertEqual(score.false_negatives, 1)


class ProvenanceTests(unittest.TestCase):
    def test_every_difficult_case_has_a_reference_golden(self) -> None:
        """The point of adding them to ``fixtures.FIXTURES``: each is compared
        byte for byte against the reference, not merely exercised."""
        from pathlib import Path

        data = Path(__file__).resolve().parent / "data"
        for name in ("noisy_edges", "spurious_spur", "close_tips", "abrupt_motion",
                     "two_frame_tip", "full_retraction", "boundary_tips",
                     "topology_change", "isolated_loop", "junctionless_frame",
                     "equal_lifetime_branches"):
            with self.subTest(fixture=name):
                self.assertTrue((data / f"{name}.json").is_file())
                self.assertTrue((data / f"{name}.npz").is_file())
                self.assertIn(name, TRACKABLE)

    def test_the_provenance_record_lists_them(self) -> None:
        import json
        from pathlib import Path

        data = Path(__file__).resolve().parent / "data"
        provenance = json.loads((data / "PROVENANCE.json").read_text(encoding="utf-8"))
        for name in TRACKABLE:
            self.assertIn(name, provenance["fixtures"])


if __name__ == "__main__":
    unittest.main()
