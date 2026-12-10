"""End-to-end linking against the M2 trajectory goldens.

This is milestone M5's acceptance centrepiece: the basis and tip trajectories
this package produces must equal the ones the reference produced on the same
fixtures. The wiring here is deliberately explicit rather than hidden behind a
helper -- M6 formalises it into the CLI, and until then a reader should be able
to see every stage the comparison depends on.
"""

import json
import unittest
from pathlib import Path

import numpy as np

from branch.track.config import TrackConfig
from branch.track.graph.detection import basis_edges, basis_positions, extract_detections
from branch.track.graph.construction import build_graph_legacy
from branch.track.labels import adapt_frame
from branch.track.matching.linking import LinkingError, basis_mapping, link_bases
from branch.track.pipeline import track_sequence

from tests.track.fixtures import build
from tests.track.test_graphs import PROFILES

DATA = Path(__file__).resolve().parent / "data"


def run_fixture(name):
    """Track one fixture through the production pipeline.

    M5 did this wiring inline so the golden comparison was auditable stage by
    stage. M6 moved the wiring into ``branch.track.pipeline``, so the test now
    exercises the shipped path rather than a parallel copy of it -- which is the
    point: a golden test against a private re-implementation proves nothing
    about what users run.
    """
    profile, _, _ = PROFILES[name]
    config = TrackConfig(label_profile=profile)
    result = track_sequence(build(name), config)
    return {"tips": result.track_table("tip"),
            "junctions": result.track_table("basis")}


def golden_arrays(name):
    path = DATA / f"{name}.npz"
    if not path.exists():
        return {}
    with np.load(str(path)) as payload:
        return {key: payload[key] for key in payload.files}


#: Fixtures whose golden holds complete tip and basis tracks. root_ring and
#: degenerate_rescale are excluded: the reference dies in its tip stage on both,
#: so there is nothing to compare against.
COMPLETE = ["binary_y", "soma_marked_y", "contact_closed_loop",
            "two_bases_one_junction", "dropped_middle_frame"]


class TrajectoryGoldenTests(unittest.TestCase):
    def test_tip_tracks_match_the_reference_exactly(self) -> None:
        for name in COMPLETE:
            expected = golden_arrays(name).get("tips_npz")
            self.assertIsNotNone(expected, f"{name} golden has no tip tracks")
            with self.subTest(fixture=name):
                np.testing.assert_array_equal(run_fixture(name)["tips"], expected)

    def test_basis_tracks_match_the_reference_exactly(self) -> None:
        for name in COMPLETE:
            expected = golden_arrays(name).get("junctions_npz")
            self.assertIsNotNone(expected, f"{name} golden has no basis tracks")
            with self.subTest(fixture=name):
                np.testing.assert_array_equal(run_fixture(name)["junctions"], expected)

    def test_track_counts_match_the_reference(self) -> None:
        for name in COMPLETE:
            golden = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            produced = run_fixture(name)
            with self.subTest(fixture=name):
                self.assertEqual(len(np.unique(produced["tips"][:, 0])),
                                 golden["tip_track_count"])
                self.assertEqual(len(np.unique(produced["junctions"][:, 0])),
                                 golden["basis_track_count"])

    def test_mapped_basis_counts_match_the_reference(self) -> None:
        """The tip stage is anchored on these, so a mismatch here would explain
        any tip disagreement downstream."""
        for name in COMPLETE:
            golden = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            profile, has_contact, has_root = PROFILES[name]
            config = TrackConfig(label_profile=profile)
            stack = build(name)
            detections, positions, edges = [], [], []
            for t in range(stack.shape[0]):
                graph = build_graph_legacy(adapt_frame(stack[t], profile),
                                           has_contact=has_contact, has_root=has_root)
                d = extract_detections(graph, t, config)
                detections.append(d)
                positions.append(basis_positions(d))
                edges.append(basis_edges(d))
            result = link_bases(positions, config)
            mappings = basis_mapping(result.forward, edges)
            with self.subTest(fixture=name):
                self.assertEqual([len(m) for m in mappings],
                                 golden["mapped_bases_per_pair"])


class ReferenceFailureTests(unittest.TestCase):
    """Where the reference dies, this package must fail clearly instead."""

    def test_a_single_basis_movie_is_refused_with_an_explanation(self) -> None:
        """root_ring and degenerate_rescale leave one admissible cost of 0.0, so
        the rescale is degenerate. The reference raises 'zero-size array to
        reduction operation maximum', which names neither cause nor fix."""
        for name in ("root_ring", "degenerate_rescale"):
            golden = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            self.assertIn("tip_error", golden)
            with self.subTest(fixture=name), self.assertRaises(LinkingError):
                run_fixture(name)


if __name__ == "__main__":
    unittest.main()
