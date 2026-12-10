"""Branch reconstruction: hand cases, the guards, and agreement with the reference.

The hand cases build the shortest-path and coordinate dictionaries directly,
without a graph, so the mechanism under test is ``get_branches`` and nothing
else. Two of them exist to pin quirks that look like bugs and are not:
boundary frames are emitted twice, and the per-frame data is the *last* tuple
emitted for a frame.

The characterization test runs the reference's own ``get_branches`` on *the same
inputs* this package produced, so a disagreement can only come from the port of
that function.
"""

import unittest

import numpy as np

from branch.track.analysis.branches import (
    BranchError,
    get_branches,
    reconstruct_branches,
    select_branches,
    tracked_by_frame,
)
from branch.track.config import TrackConfig
from branch.track.contracts import Detection, Observation, TrackedBranch, Trajectory
from branch.track.pipeline import track_sequence

from tests.track.fixtures import build
from tests.track.test_graphs import PROFILES

# A one-edge skeleton: a basis at (0, 0) whose edge runs to the tip at (0, 5).
BASIS, TIP = (0, 0), (0, 5)
LINE = np.array([[0, column] for column in range(6)])

# A two-edge skeleton for the basis-switch cases: B1 -- B2 -- TIP.
B1, B2 = (0, 0), (0, 2)
E12 = np.array([[0, 0], [0, 1], [0, 2]])
E2T = np.array([[0, 2], [0, 3], [0, 4], [0, 5]])


def one_edge(frames, *, basis_frames=None, tip_frames=None, reachable=None):
    """``(tracked_bases, tracked_tips, shortest_paths, indices)`` for BASIS--TIP.

    ``reachable`` lists the frames in which the tip can be reached from the
    basis; elsewhere the frame's path dictionary omits it, which is how a
    skeleton that breaks apart presents itself.
    """
    basis_frames = range(frames) if basis_frames is None else basis_frames
    tip_frames = range(frames) if tip_frames is None else tip_frames
    reachable = range(frames) if reachable is None else reachable

    bases = [[(0, BASIS, TIP)] if t in basis_frames else [] for t in range(frames)]
    tips = [[(0, TIP)] if t in tip_frames else [] for t in range(frames)]
    paths, indices = [], []
    for t in range(frames):
        if t in reachable:
            paths.append({BASIS: {BASIS: [BASIS], TIP: [BASIS, TIP]},
                          TIP: {TIP: [TIP], BASIS: [TIP, BASIS]}})
        else:
            paths.append({BASIS: {BASIS: [BASIS]}, TIP: {TIP: [TIP]}})
        indices.append({BASIS: {TIP: LINE}, TIP: {BASIS: LINE}})
    return bases, tips, paths, indices


def two_edge(frames=3):
    """B1 lives frames 0-1, B2 lives frames 1-2, so the branch must switch basis.

    B2 lies on the path from B1 to the tip, which is what makes the switch
    admissible and what the link path is charged against.
    """
    bases = [
        [(0, B1, B2)],
        [(0, B1, B2), (1, B2, TIP)],
        [(1, B2, TIP)],
    ][:frames]
    tips = [[(0, TIP)] for _ in range(frames)]
    paths = [{
        B1: {B1: [B1], B2: [B1, B2], TIP: [B1, B2, TIP]},
        B2: {B2: [B2], B1: [B2, B1], TIP: [B2, TIP]},
        TIP: {TIP: [TIP], B2: [TIP, B2], B1: [TIP, B2, B1]},
    } for _ in range(frames)]
    indices = [{B1: {B2: E12}, B2: {B1: E12, TIP: E2T}, TIP: {B2: E2T}}
               for _ in range(frames)]
    return bases, tips, paths, indices


class GetBranchesTests(unittest.TestCase):
    def test_a_stable_branch_emits_one_tuple_per_frame(self) -> None:
        result = get_branches(*one_edge(3), TrackConfig())
        self.assertEqual(list(result), [0])
        self.assertEqual([frame for frame, _, _ in result[0]], [0, 1, 2])
        self.assertEqual([path for _, path, _ in result[0]], [[BASIS, TIP]] * 3)
        self.assertEqual([link for _, _, link in result[0]], [[], [], []])

    def test_a_single_frame_tip_emits_nothing(self) -> None:
        """``while current_t < t_max`` never runs, so the branch has no paths and
        the persistence drop removes it. The sort key is 0, not 1."""
        result = get_branches(*one_edge(2, tip_frames=[0]), TrackConfig())
        self.assertEqual(result, {0: []})

    def test_a_basis_switch_emits_the_boundary_frame_twice(self) -> None:
        """The quirk that makes the sort key exceed the lifetime.

        Frame 1 ends the first segment and starts the second, so it appears
        twice: four tuples over three frames.
        """
        result = get_branches(*two_edge(), TrackConfig())
        frames = [frame for frame, _, _ in result[0]]
        self.assertEqual(frames, [0, 1, 1, 2])
        self.assertGreater(len(result[0]), len(set(frames)))

    def test_the_link_path_is_charged_only_at_the_switch(self) -> None:
        """The link path is the route from the old basis to the new one, and it
        is emitted exactly once -- on the first frame of the new segment."""
        result = get_branches(*two_edge(), TrackConfig())
        links = [link for _, _, link in result[0]]
        self.assertEqual(links, [[], [], [B1, B2], []])

    def test_the_second_emission_of_a_frame_carries_the_new_basis(self) -> None:
        paths = [path for _, path, _ in get_branches(*two_edge(), TrackConfig())[0]]
        self.assertEqual(paths[1], [B1, B2, TIP])   # first emission, old basis
        self.assertEqual(paths[2], [B2, TIP])       # second emission, new basis

    def test_key_order_follows_first_appearance(self) -> None:
        """The branch numbering is derived from this dict's order, so it is part
        of the contract rather than an implementation detail."""
        bases, tips, paths, indices = one_edge(3)
        tips = [[(7, TIP)], [(7, TIP), (3, TIP)], [(3, TIP)]]
        paths = [dict(p) for p in paths]
        result = get_branches(bases, tips, paths, indices, TrackConfig())
        self.assertEqual(list(result), [7, 3])


class GuardTests(unittest.TestCase):
    """Plan section D.6. Each replaces a reference failure that was silent,
    unactionable or non-terminating -- never a case the reference completed."""

    def test_a_tip_with_no_rooting_basis_is_named(self) -> None:
        """D.6 #3: the reference reduces over a zero-size array and reports
        neither the tip nor the frame."""
        arguments = one_edge(2, basis_frames=[0])
        with self.assertRaises(BranchError) as caught:
            get_branches(*arguments, TrackConfig())
        self.assertIn("no basis rooting it at frame 0", str(caught.exception))

    def test_a_gapped_basis_trajectory_fails_loudly(self) -> None:
        """D.6 #2: ``entries[t - first_t]`` is only correct without gaps. v1 has
        no gap closing, so this fires only on constructed or future input -- and
        it must fire rather than read the wrong sample."""
        with self.assertRaises(BranchError) as caught:
            get_branches(*one_edge(3, basis_frames=[0, 2]), TrackConfig())
        self.assertIn("no sample at frame 1", str(caught.exception))

    def test_a_branch_that_cannot_advance_is_refused_rather_than_hanging(self) -> None:
        """Found by this port, beyond D.6.

        When every candidate basis loses sight of the tip at the next frame, the
        reference leaves ``next_max_t == current_t``, assigns it to ``current_t``
        and loops forever, appending a tuple each pass. A hang with unbounded
        memory growth, so there is no behaviour to reproduce.
        """
        with self.assertRaises(BranchError) as caught:
            get_branches(*one_edge(3, reachable=[0]), TrackConfig())
        self.assertIn("cannot advance past frame 0", str(caught.exception))
        self.assertIn("does not terminate", str(caught.exception))

    def test_mismatched_frame_counts_are_refused(self) -> None:
        bases, tips, paths, indices = one_edge(3)
        with self.assertRaises(BranchError) as caught:
            get_branches(bases[:2], tips, paths, indices, TrackConfig())
        self.assertIn("same movie", str(caught.exception))

    def test_an_asymmetric_path_dictionary_is_named(self) -> None:
        """The reference indexes the path dict unchecked at lines 79 and 89.

        A dict built by an undirected all-pairs search cannot trigger either --
        the rooting test already found a path between the same two nodes the
        other way -- so both call sites share one guard, and the message
        describes the only condition that reaches it.
        """
        bases, tips, paths, indices = two_edge()
        paths[1] = {node: dict(edges) for node, edges in paths[1].items()}
        del paths[1][B2][TIP]
        with self.assertRaises(BranchError) as caught:
            get_branches(bases, tips, paths, indices, TrackConfig())
        self.assertIn("asymmetric", str(caught.exception))

    def test_the_asymmetry_guard_names_both_endpoints_and_the_frame(self) -> None:
        from branch.track.analysis.branches import _reachable_path

        with self.assertRaises(BranchError) as caught:
            _reachable_path({B1: {B1: [B1]}}, B1, TIP, 4, 12)
        message = str(caught.exception)
        for fragment in ("tip track 12", str(B1), str(TIP), "frame 4"):
            self.assertIn(fragment, message)


class ReachabilityTests(unittest.TestCase):
    def test_an_emitted_path_is_never_empty(self) -> None:
        """Proven rather than hoped for, and it is why D.6 #5 cannot fire here.

        Every frame a segment covers was checked reachable before the segment
        was chosen: frame ``current_t`` by the rooting test, and the rest by the
        stability loop. So ``get_branches`` cannot emit the empty path its
        ``else`` branch provides for, and the branches it produces have no
        holes. M1 measured the same thing from the other side -- zero NaN in the
        never-interpolated ``angle`` column across 20,497 corpus rows.
        """
        for name in ("binary_y", "soma_marked_y", "dropped_middle_frame",
                     "two_bases_one_junction", "contact_closed_loop"):
            with self.subTest(fixture=name):
                result = track_sequence(build(name),
                                        TrackConfig(label_profile=PROFILES[name][0]))
                self.assertTrue(result.branches, f"{name} produced no branches")
                for branch in result.branches:
                    self.assertFalse(branch.has_gap)
                    for path in branch.path_nodes:
                        self.assertGreaterEqual(len(path), 2)


class SelectBranchesTests(unittest.TestCase):
    """The sort, the persistence drop and the numbering -- ``extract_branches``
    lines 24-41, which is what named every packaged ``branches/<i>/``."""

    def _paths(self, spec):
        """``{key: [(frame, [BASIS, TIP], []), ...]}`` from ``{key: [frames]}``."""
        return {key: [(frame, [BASIS, TIP], []) for frame in frames]
                for key, frames in spec.items()}

    INDICES = [{BASIS: {TIP: LINE}, TIP: {BASIS: LINE}} for _ in range(8)]

    def test_the_sort_key_is_the_emitted_count_not_the_lifetime(self) -> None:
        """M1's correction to the plan. Track 1 lives one frame longer, track 0
        emitted one tuple more, and the emitted count wins."""
        paths = self._paths({0: [0, 1, 1, 2], 1: [0, 1, 2]})
        selected = select_branches(paths, self.INDICES, TrackConfig())
        self.assertEqual([(b.tip_track_id, b.branch_index) for b in selected],
                         [(0, 0), (1, 1)])
        self.assertEqual([b.emitted_count for b in selected], [4, 3])
        self.assertEqual([len(b.frames) for b in selected], [3, 3])

    def test_the_label_is_the_rank_before_the_drop(self) -> None:
        """Removing a branch does not renumber the ones after it, so the
        numbering can carry a hole. Track 1 emitted four tuples -- enough to
        outrank track 2 -- but covers only two distinct frames, so it is dropped
        and label 1 goes unused."""
        paths = self._paths({0: [0, 1, 2, 3, 4], 1: [0, 0, 1, 1], 2: [0, 1, 2]})
        selected = select_branches(paths, self.INDICES, TrackConfig())
        self.assertEqual([b.branch_index for b in selected], [0, 2])
        self.assertEqual([b.tip_track_id for b in selected], [0, 2])

    def test_real_input_never_produces_a_hole(self) -> None:
        """The hole above is constructible but not reachable, and the reason is
        structural rather than lucky.

        Three or more distinct frames needs two or more segments, hence three or
        more emitted tuples; a branch the drop removes spans at most two frames
        and so emitted at most two. Descending order therefore places every
        dropped branch after every kept one. All 26 packaged movies number their
        branches ``0..n-1`` with no gaps, which is the same statement measured
        from the artifacts.
        """
        for name in ("binary_y", "soma_marked_y", "two_bases_one_junction",
                     "dropped_middle_frame", "contact_closed_loop"):
            with self.subTest(fixture=name):
                branches = track_sequence(
                    build(name), TrackConfig(label_profile=PROFILES[name][0])).branches
                labels = [b.branch_index for b in branches]
                self.assertEqual(labels, list(range(len(labels))))

    def test_a_twice_emitted_frame_collapses_onto_its_last_emission(self) -> None:
        first, second = [B1, B2, TIP], [B2, TIP]
        paths = {0: [(0, first, []), (1, first, []), (1, second, [B1, B2]),
                     (2, second, [])]}
        indices = [{B1: {B2: E12}, B2: {B1: E12, TIP: E2T}, TIP: {B2: E2T}}
                   for _ in range(3)]
        branch = select_branches(paths, indices, TrackConfig())[0]
        self.assertEqual(branch.frames, [0, 1, 2])
        self.assertEqual(branch.path_nodes[1], second)
        self.assertEqual(branch.link_path_nodes[1], [B1, B2])

    def test_labels_are_ordered_by_descending_emitted_count(self) -> None:
        """The invariant both sort kinds satisfy; they differ only on ties."""
        paths = self._paths({0: [0, 1, 2], 1: [0, 1, 2, 3, 4], 2: [0, 1, 2, 3]})
        for kind in ("quicksort", "stable"):
            with self.subTest(kind=kind):
                selected = select_branches(paths, self.INDICES,
                                           TrackConfig(branch_sort_kind=kind))
                counts = [b.emitted_count for b in selected]
                self.assertEqual(counts, sorted(counts, reverse=True))
                self.assertEqual([b.branch_index for b in selected], [0, 1, 2])

    def test_both_sort_kinds_keep_the_same_branches(self) -> None:
        paths = self._paths({k: list(range(3 + k % 3)) for k in range(9)})
        kept = {kind: {b.tip_track_id
                       for b in select_branches(paths, self.INDICES,
                                                TrackConfig(branch_sort_kind=kind))}
                for kind in ("quicksort", "stable")}
        self.assertEqual(kept["quicksort"], kept["stable"])

    def test_no_branches_selects_nothing(self) -> None:
        self.assertEqual(select_branches({}, self.INDICES, TrackConfig()), [])
        self.assertEqual(select_branches({0: []}, self.INDICES, TrackConfig()), [])


class TrackedByFrameTests(unittest.TestCase):
    def _detections(self):
        return [[
            Detection(frame=0, index=0, kind="tip", node=TIP, angle=0.0),
            Detection(frame=0, index=0, kind="basis", node=BASIS, edge_target=TIP,
                      angle=0.0),
            Detection(frame=0, index=1, kind="basis", node=BASIS, edge_target=B2,
                      angle=1.0),
        ]]

    def _trajectory(self, track_id, kind, index):
        return Trajectory(track_id=track_id, kind=kind, observations=[
            Observation(frame=0, detection_index=index, row=0.0, column=0.0)])

    def test_a_basis_row_carries_the_edge_target_that_gives_it_identity(self) -> None:
        """Bases share a junction coordinate -- 2.8 of them per junction on the
        corpus -- so the row must be the pair, not the node."""
        rows = tracked_by_frame(
            [self._trajectory(5, "basis", 0), self._trajectory(6, "basis", 1)],
            self._detections(), "basis")
        self.assertEqual(rows, [[(5, BASIS, TIP), (6, BASIS, B2)]])

    def test_rows_come_out_in_detection_order(self) -> None:
        rows = tracked_by_frame(
            [self._trajectory(6, "basis", 1), self._trajectory(5, "basis", 0)],
            self._detections(), "basis")
        self.assertEqual([row[0] for row in rows[0]], [5, 6])

    def test_a_tip_row_has_no_edge_target(self) -> None:
        rows = tracked_by_frame([self._trajectory(2, "tip", 0)],
                                self._detections(), "tip")
        self.assertEqual(rows, [[(2, TIP)]])

    def test_a_detection_belonging_to_no_trajectory_is_refused(self) -> None:
        with self.assertRaises(BranchError) as caught:
            tracked_by_frame([self._trajectory(5, "basis", 0)],
                             self._detections(), "basis")
        self.assertIn("belongs to no trajectory", str(caught.exception))


class ContractTests(unittest.TestCase):
    def test_branch_index_and_emitted_count_survive_a_round_trip(self) -> None:
        branch = TrackedBranch(tip_track_id=3, frames=[0, 1, 2],
                               path_nodes=[[BASIS, TIP]] * 3,
                               link_path_nodes=[[]] * 3,
                               branch_index=7, emitted_count=4)
        restored = TrackedBranch.from_dict(branch.to_dict())
        self.assertEqual(restored.branch_index, 7)
        self.assertEqual(restored.emitted_count, 4)

    def test_a_negative_branch_index_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative integer or None"):
            TrackedBranch(tip_track_id=0, frames=[0], branch_index=-1)

    def test_the_pipeline_can_be_asked_not_to_reconstruct_branches(self) -> None:
        """The reference's ``--do_not_do_branch``: tips and junctions only."""
        result = track_sequence(build("binary_y"),
                                TrackConfig(label_profile=PROFILES["binary_y"][0]),
                                with_branches=False)
        self.assertEqual(result.branches, [])
        self.assertFalse(result.run["branches_reconstructed"])
        self.assertTrue(result.trajectories)


class ReferenceAgreementTests(unittest.TestCase):
    """The reference's own ``get_branches``, on this package's inputs.

    Feeding both the same per-frame views, shortest paths and coordinate
    indices isolates the port of that one function.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from tests.track._reference_harness import reference_available

        if not reference_available():
            raise unittest.SkipTest("reference/ is not present")

    def _prepared(self, name):
        """What ``track_graphs`` feeds ``reconstruct_branches``, rebuilt here."""
        from branch.track.graph.detection import basis_edges, basis_positions, extract_detections, of_kind
        from branch.track.graph.paths import all_pairs_paths, coordinate_index
        from branch.track.graph.construction import build_graph
        from branch.track.matching.linking import basis_mapping, link_bases, link_tips
        from branch.track.analysis.trajectories import build_trajectories, chain_matchings

        config = TrackConfig(label_profile=PROFILES[name][0])
        stack = build(name)
        graphs, detections, paths, indices = [], [], [], []
        for t in range(stack.shape[0]):
            graph = build_graph(stack[t], config)
            graphs.append(graph)
            detections.append(extract_detections(graph, t, config))
            paths.append(all_pairs_paths(graph))
            indices.append(coordinate_index(graph))

        positions = [basis_positions(d) for d in detections]
        edges = [basis_edges(d) for d in detections]
        tips = [[d.node for d in of_kind(d_list, "tip")] for d_list in detections]

        basis_result = link_bases(positions, config)
        basis_ids = chain_matchings(basis_result.backward,
                                    [p.shape[0] for p in positions])
        trajectories = build_trajectories(
            basis_ids, [of_kind(d, "basis") for d in detections], "basis")
        mappings = basis_mapping(basis_result.forward, edges)
        tip_result = link_tips(tips, mappings, paths, indices, graphs, config)
        tip_ids = chain_matchings(tip_result.backward, [len(t) for t in tips])
        trajectories += build_trajectories(
            tip_ids, [of_kind(d, "tip") for d in detections], "tip")
        return config, detections, paths, indices, trajectories

    #: Every fixture the tracker can carry end to end. `root_ring` and
    #: `degenerate_rescale` are refused before branch reconstruction is reached.
    FIXTURES = ("binary_y", "soma_marked_y", "contact_closed_loop",
                "two_bases_one_junction", "dropped_middle_frame")

    def test_the_port_reproduces_the_reference_tuple_for_tuple(self) -> None:
        from tests.track._reference_harness import load_reference

        reference = load_reference()
        for name in self.FIXTURES:
            with self.subTest(fixture=name):
                config, detections, paths, indices, trajectories = self._prepared(name)
                bases = tracked_by_frame(trajectories, detections, "basis")
                tips = tracked_by_frame(trajectories, detections, "tip")
                ours = get_branches(bases, tips, paths, indices, config)

                # The reference spells a basis `(track_id, u, (u, v))`, carrying
                # `u` twice, and takes track ids as the floats its tables hold.
                theirs = reference.track_branch.get_branches(
                    [[(float(i), node, (node, target)) for i, node, target in frame]
                     for frame in bases],
                    [[(float(i), node) for i, node in frame] for frame in tips],
                    indices, paths, config.min_jaccard, config.pixel_tolerance)

                self.assertEqual(list(ours), [int(key) for key in theirs])
                for key, emitted in ours.items():
                    expected = theirs[float(key)]
                    self.assertEqual(len(emitted), len(expected))
                    for mine, yours in zip(emitted, expected):
                        self.assertEqual(mine[0], yours[0])
                        self.assertEqual(list(mine[1]), list(yours[1]))
                        self.assertEqual(list(mine[2]), list(yours[2]))

    def test_reconstruct_branches_matches_selecting_from_the_reference(self) -> None:
        """End to end: the shipped entry point against the reference's paths."""
        from tests.track._reference_harness import load_reference

        reference = load_reference()
        for name in self.FIXTURES:
            with self.subTest(fixture=name):
                config, detections, paths, indices, trajectories = self._prepared(name)
                theirs = reference.track_branch.get_branches(
                    [[(float(i), node, (node, target))
                      for i, node, target in tracked_by_frame(trajectories, detections, "basis")[t]]
                     for t in range(len(detections))],
                    [[(float(i), node)
                      for i, node in tracked_by_frame(trajectories, detections, "tip")[t]]
                     for t in range(len(detections))],
                    indices, paths, config.min_jaccard, config.pixel_tolerance)
                expected = select_branches({int(k): v for k, v in theirs.items()},
                                           indices, config)
                ours = reconstruct_branches(trajectories, detections, paths, indices,
                                            config)
                self.assertEqual([(b.branch_index, b.tip_track_id, b.frames)
                                  for b in ours],
                                 [(b.branch_index, b.tip_track_id, b.frames)
                                  for b in expected])


if __name__ == "__main__":
    unittest.main()
