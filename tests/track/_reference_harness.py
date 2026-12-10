"""Load and run the reference tracker, for tests that must compare against it.

Underscore-prefixed so ``unittest`` discovery ignores it; imported explicitly by
``test_reference_agreement.py`` and usable from a REPL.

This exists because two of the strongest claims about this port -- that
``flow_match`` is exact, and that the corpus baseline in
``test_regression_corpus.M1_BASELINE`` is what the reference itself scores --
were measured once by scratchpad harnesses that were never committed. A number
nobody can re-derive is not evidence, and ``M1_BASELINE`` is the calibration of
the only corpus gate there is.

Requires ``reference/`` on disk. ``reference/`` is never modified.
"""

from __future__ import annotations

import collections
import importlib.util
import sys
import types
from pathlib import Path
from typing import Dict, List

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BRANCHTRACK = REPOSITORY_ROOT / "reference/branchtrack-copy/src/branchtrack"
FLOW_MATCHING_GRAPH = REPOSITORY_ROOT / "reference/flow_matching/graph_handling/graph_handling.py"
VALIDATION_TRACKING = REPOSITORY_ROOT / "reference/flow_matching/validation_tracking.py"


def reference_available() -> bool:
    """Whether the reference tree is present. Tests skip on False."""
    return BRANCHTRACK.is_dir() and FLOW_MATCHING_GRAPH.is_file()


def _load(name: str, path: Path, package: str | None = None):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    if package:
        module.__package__ = package
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_reference():
    """The reference tracker plus flow_matching's graph builder.

    ``branchtrack-copy``'s ``__init__`` imports three ``treetrack*`` modules that
    do not exist, so ``import branchtrack`` fails. A stub package object carrying
    the right ``__path__`` is installed first and the modules are loaded
    individually -- the same trick ``_generate_goldens.py`` uses.
    """
    if "branchtrack" not in sys.modules:
        package = types.ModuleType("branchtrack")
        package.__path__ = [str(BRANCHTRACK)]
        sys.modules["branchtrack"] = package
    reference = types.SimpleNamespace()
    for name in ("flow_tracking", "graph_handling", "junction_tracking",
                 "structure_based_point_tracking", "track_branch", "branchtrack"):
        reference_name = f"branchtrack.{name}"
        if reference_name not in sys.modules:
            _load(reference_name, BRANCHTRACK / f"{name}.py", "branchtrack")
        setattr(reference, name, sys.modules[reference_name])
    reference.to_graph_module = _load("fm_graph_handling", FLOW_MATCHING_GRAPH)
    return reference


def load_validation_tracking():
    """``flow_matching/validation_tracking.py``, without its import chain.

    The module opens with ``from junction_tracking import *``, which transitively
    pulls in matplotlib, pandas, a ``test_flow_tracking`` helper and the whole
    tracking stack -- none of which its four metric functions touch. They use
    ``numpy``, ``networkx``, ``tqdm``, and (for ``generate_ground_truth_tracks``)
    ``to_graph`` and ``get_tips_and_junctions``.

    So ``junction_tracking`` and ``useful`` are stubbed with exactly those names
    and the real file is then executed. The function *bodies* are the
    reference's, unmodified, which is the whole point -- a transcription would
    only test this port against itself. ``reference/`` is not touched.
    """
    import tqdm

    graph_handling = _load("fm_graph_handling", FLOW_MATCHING_GRAPH)

    stub = types.ModuleType("junction_tracking")
    stub.tqdm = tqdm
    stub.np = np
    stub.to_graph = graph_handling.to_graph
    stub.get_tips_and_junctions = graph_handling.get_tips_and_junctions
    sys.modules["junction_tracking"] = stub

    useful = types.ModuleType("useful")
    for name in ("find_files", "resolve_dataset", "resolve_output"):
        setattr(useful, name, lambda *a, **k: None)
    sys.modules["useful"] = useful

    return _load("fm_validation_tracking", VALIDATION_TRACKING)


SPARSE_AGE = REPOSITORY_ROOT / "reference/flow_matching/generate_sparse_age_stack_from_tracks.py"


def load_sparse_age_export():
    """``generate_sparse_age_stack_from_tracks.py``, without its ``useful`` import.

    The module needs ``useful`` only in its ``__main__`` block, for path
    resolution this repository does differently. Everything the exporter itself
    touches -- numpy, tqdm, skimage.io, matplotlib -- is installed.
    """
    if "useful" not in sys.modules:
        useful = types.ModuleType("useful")
        for name in ("find_files", "resolve_dataset", "resolve_output", "safe_child"):
            setattr(useful, name, lambda *a, **k: None)
        sys.modules["useful"] = useful
    return _load("fm_sparse_age", SPARSE_AGE)


def adapt_soma_marked(frame: np.ndarray) -> np.ndarray:
    """``script_tracking.py:146-151`` -- the profile that made the artifacts."""
    from skimage import morphology

    adapted = frame.copy()
    soma = adapted == 2
    adapted[morphology.binary_dilation(soma) * (adapted == 1)] = 3
    adapted[soma] = 0
    return adapted


def run_reference(stack: np.ndarray, reference=None) -> Dict[str, np.ndarray]:
    """Replicate ``script_tracking.py``'s ``skel_stack`` branch, unmodified.

    Returns the two tables in the packaged layout,
    ``[track_id, frame, row, column]``.
    """
    import networkx as nx

    reference = reference or load_reference()
    graphs, paths, coordinate_indices = [], [], []
    positions, edges, tips = [], [], []

    for t in range(stack.shape[0]):
        graph = reference.to_graph_module.to_graph(
            adapt_soma_marked(stack[t]), has_contact=False, has_root=True)
        frame_tips, junctions = reference.branchtrack.get_tips_and_junctions(graph)
        graphs.append(graph)
        paths.append(dict(nx.shortest_path(graph, weight="length")))
        coordinate_indices.append(reference.graph_handling.get_dict_path_coordinates(graph))
        frame_positions, frame_edges = [], []
        for u in junctions:
            for v in graph[u]:
                if graph[u][v]["coordinates"].shape[0] > 4:
                    point = [*u]
                    point.append(np.angle(v[0] + 1j * v[1] - u[0] - 1j * u[1]))
                    frame_positions.append(np.array(point))
                    frame_edges.append((u, v))
        positions.append(np.array(frame_positions))
        edges.append(frame_edges)
        tips.append(frame_tips)

    reconstructed = reference.junction_tracking.reconstruct_tracks(
        positions, distance_thresh=30, birth_cost=0.3, death_cost=0.3)

    mappings = []
    for t in range(len(reconstructed) - 1):
        current, following = reconstructed[t], reconstructed[t + 1]
        mapping = {}
        for i in range(current.shape[0]):
            match = np.nonzero(following[:, 0] == current[i, 0])[0]
            if match.shape[0] > 0:
                mapping[edges[t][i]] = edges[t + 1][match[0]]
        mappings.append(mapping)

    tip_tracks = reference.structure_based_point_tracking.reconstruct_tracks(
        tips, mappings, paths, coordinate_indices,
        birth_cost=0.7, death_cost=0.7, max_angle=np.pi / 2, max_dist=48)

    rows = []
    for t in range(len(tip_tracks)):
        for i in range(len(tip_tracks[t])):
            rows.append([tip_tracks[t][i][0], tip_tracks[t][i][1],
                         tips[t][i][0], tips[t][i][1]])
    return {"tips": np.array(rows).reshape(-1, 4),
            "junctions": np.concatenate(reconstructed)[:, :-1]}


def score_against_packaged(produced: Dict[str, np.ndarray],
                           packaged_tips: np.ndarray,
                           packaged_junctions: np.ndarray) -> Dict[str, bool]:
    """The five metrics ``M1_BASELINE`` holds, for one movie.

    Names match ``test_regression_corpus.M1_BASELINE`` exactly so the baseline
    can be recomputed rather than asserted as a literal.
    """
    tips, junctions = produced["tips"], produced["junctions"]
    return {
        "tip_frame_counts": bool(np.array_equal(
            np.bincount(tips[:, 1].astype(int)),
            np.bincount(packaged_tips[:, 1].astype(int)))),
        "tip_row_count": bool(len(tips) == len(packaged_tips)),
        "tip_track_counts": bool(
            len(np.unique(tips[:, 0])) == len(np.unique(packaged_tips[:, 0]))),
        "tip_byte_identical": bool(tips.shape == packaged_tips.shape
                                   and np.array_equal(tips, packaged_tips)),
        "junction_track_counts": bool(
            len(np.unique(junctions[:, 0])) == len(np.unique(packaged_junctions[:, 0]))),
    }


def tally(scores: List[Dict[str, bool]]) -> Dict[str, int]:
    """Sum per-movie scores into the ``M1_BASELINE`` shape."""
    total: Dict[str, int] = collections.defaultdict(int)
    for score in scores:
        for key, value in score.items():
            total[key] += int(value)
    return dict(total)
