"""Regenerate ``tests/track/data/`` from the reference implementations.

Run by hand, never by the test suite: the leading underscore keeps it out of
``unittest`` discovery, which collects ``test*.py``.

    python tests/track/_generate_goldens.py

Every golden records the reference call that produced it -- module, function,
arguments and the SHA-256 of the source file -- so a later reader can tell what
a number means and regenerate it. The fixtures are synthetic and built in code
(``fixtures.py``), so no image is committed and the goldens stay small.

Requires ``skan`` (both reference graph builders import it) and reads
``reference/`` by path. ``reference/`` is never modified.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / "data"
BT_SRC = REPO / "reference/branchtrack-copy/src/branchtrack"
FM_GRAPH = REPO / "reference/flow_matching/graph_handling/graph_handling.py"

sys.path.insert(0, str(HERE))
import fixtures  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str, path: Path, package: str | None = None):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    if package:
        mod.__package__ = package
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_reference():
    """branchtrack-copy plus flow_matching's graph builder.

    branchtrack-copy's ``__init__`` imports three ``treetrack*`` modules that do
    not exist, so a stub package object carrying the right ``__path__`` is
    installed first and the modules are loaded individually.
    """
    if "branchtrack" not in sys.modules:
        pkg = types.ModuleType("branchtrack")
        pkg.__path__ = [str(BT_SRC)]
        sys.modules["branchtrack"] = pkg
    ns = types.SimpleNamespace()
    for name in ("flow_tracking", "graph_handling", "junction_tracking",
                 "structure_based_point_tracking", "track_branch", "branchtrack"):
        setattr(ns, name, _load(f"branchtrack.{name}", BT_SRC / f"{name}.py", "branchtrack"))
    ns.to_graph_module = _load("fm_graph_handling", FM_GRAPH)
    return ns


# Which label profile each fixture is meant to be read under. Never inferred
# from a filename -- plan section A.4.
PROFILES = {
    "binary_y": ("binary_v1", False, False),
    "soma_marked_y": ("soma_marked_v1", False, True),
    "root_ring": ("soma_marked_v1", False, True),
    "contact_closed_loop": ("contact_marked_v1", True, True),
    "two_bases_one_junction": ("binary_v1", False, False),
    "dropped_middle_frame": ("binary_v1", False, False),
    "empty_frame": ("binary_v1", False, False),
    "single_frame": ("binary_v1", False, False),
    "degenerate_rescale": ("binary_v1", False, False),
    # M9's section E.3 cases. All binary: none carries a soma, root or contact,
    # so the difficulty is in the geometry rather than the label alphabet.
    "noisy_edges": ("binary_v1", False, False),
    "spurious_spur": ("binary_v1", False, False),
    "close_tips": ("binary_v1", False, False),
    "abrupt_motion": ("binary_v1", False, False),
    "two_frame_tip": ("binary_v1", False, False),
    "full_retraction": ("binary_v1", False, False),
    "boundary_tips": ("binary_v1", False, False),
    "topology_change": ("binary_v1", False, False),
    "isolated_loop": ("binary_v1", False, False),
    "junctionless_frame": ("binary_v1", False, False),
    "equal_lifetime_branches": ("binary_v1", False, False),
}


def adapt(frame, profile):
    """script_tracking.py:146-151 for soma_marked_v1; identity otherwise."""
    from skimage import morphology
    temp = frame.copy()
    if profile == "soma_marked_v1":
        soma = temp == 2
        temp[morphology.binary_dilation(soma) * (temp == 1)] = 3
        temp[soma] = 0
    return temp


def sparse_finite(matrix):
    """Cost matrices are mostly ``inf``; store only what is finite."""
    matrix = np.asarray(matrix, dtype=float)
    rows, cols = np.nonzero(np.isfinite(matrix))
    return {
        "shape": [int(x) for x in matrix.shape],
        "rows": rows.tolist(),
        "cols": cols.tolist(),
        "values": [round(float(v), 12) for v in matrix[rows, cols]],
    }


def describe_frame(graph, ref):
    tips, junctions = ref.branchtrack.get_tips_and_junctions(graph)
    bases = []
    for u in junctions:
        for v in graph[u]:
            if graph[u][v]["coordinates"].shape[0] > 4:
                bases.append({
                    "node": [int(u[0]), int(u[1])],
                    "edge_target": [int(v[0]), int(v[1])],
                    "angle": round(float(np.angle(v[0] + 1j * v[1] - u[0] - 1j * u[1])), 12),
                })
    return {
        "nodes": sorted([int(n[0]), int(n[1])] for n in graph.nodes()),
        "edges": sorted(
            [[int(u[0]), int(u[1])], [int(v[0]), int(v[1])],
             round(float(graph[u][v]["length"]), 12)]
            for u, v in graph.edges()
        ),
        "tips": sorted([int(n[0]), int(n[1])] for n in tips),
        "n_junctions": len(junctions),
        "bases": sorted(bases, key=lambda b: (b["node"], b["edge_target"])),
    }


def run_fixture(name, ref):
    import networkx as nx

    profile, has_contact, has_root = PROFILES[name]
    stack = fixtures.build(name)
    golden = {
        "fixture": name,
        "profile": profile,
        "graph_builder": "legacy_to_graph_v0",
        "has_contact": has_contact,
        "has_root": has_root,
        "shape": [int(x) for x in stack.shape],
        "produced_by": {
            "graph": "reference/flow_matching/graph_handling/graph_handling.py::to_graph",
            "detections": "reference/branchtrack-copy/.../branchtrack.py::get_tips_and_junctions "
                          "plus the >4-coordinate basis filter of branchtrack.py:41-46",
            "basis_tracks": "branchtrack/junction_tracking.py::reconstruct_tracks"
                            "(distance_thresh=30, birth_cost=0.3, death_cost=0.3)",
            "tip_tracks": "branchtrack/structure_based_point_tracking.py::reconstruct_tracks"
                          "(birth_cost=0.7, death_cost=0.7, max_angle=pi/2, max_dist=48)",
            "branches": "branchtrack/track_branch.py::get_branches(min_jaccard=0.7, pixel_tolerance=5)",
        },
    }

    graphs, paths, pcds, positions, edges, tips = [], [], [], [], [], []
    try:
        for t in range(stack.shape[0]):
            g = ref.to_graph_module.to_graph(adapt(stack[t], profile),
                                             has_contact=has_contact, has_root=has_root)
            graphs.append(g)
            paths.append(dict(nx.shortest_path(g, weight="length")))
            pcds.append(ref.graph_handling.get_dict_path_coordinates(g))
            tp, jn = ref.branchtrack.get_tips_and_junctions(g)
            pos, ed = [], []
            for u in jn:
                for v in g[u]:
                    if g[u][v]["coordinates"].shape[0] > 4:
                        point = [*u]
                        point.append(np.angle(v[0] + 1j * v[1] - u[0] - 1j * u[1]))
                        pos.append(np.array(point))
                        ed.append((u, v))
            positions.append(np.array(pos))
            edges.append(ed)
            tips.append(tp)
        golden["frames"] = [describe_frame(g, ref) for g in graphs]
    except Exception as exc:
        golden["graph_error"] = {"type": type(exc).__name__, "message": str(exc)[:200]}
        return golden, None

    # cost matrices for the first three basis frame pairs, pre-rescale
    cost_goldens = []
    for t in range(min(3, len(positions) - 1)):
        p0, p1 = positions[t], positions[t + 1]
        if p0.size and p1.size:
            dm = ref.flow_tracking.euclidian_dist(p0[:, :2], p1[:, :2])
            dm[dm > 30] = np.inf
            ad = ref.flow_tracking.angle_dist(p0[:, 2], p1[:, 2])
            ad[ad > 2 * np.pi / 3] = np.inf
            cost_goldens.append(sparse_finite(dm + 10 * ad))
        else:
            cost_goldens.append({"shape": [int(p0.shape[0]), int(p1.shape[0])],
                                 "rows": [], "cols": [], "values": []})
    golden["basis_cost_matrices"] = cost_goldens

    arrays = {}
    try:
        recon = ref.junction_tracking.reconstruct_tracks(
            positions, distance_thresh=30, birth_cost=0.3, death_cost=0.3)
        arrays["junctions_npz"] = np.concatenate(recon)[:, :-1]
        golden["basis_track_count"] = int(len({int(r[0]) for a in recon for r in a}))
    except Exception as exc:
        golden["basis_error"] = {"type": type(exc).__name__, "message": str(exc)[:200]}
        return golden, arrays

    mapping = []
    for t in range(len(recon) - 1):
        a, b = recon[t], recon[t + 1]
        m = {}
        for i in range(a.shape[0]):
            xx = np.nonzero(b[:, 0] == a[i, 0])[0]
            if xx.shape[0] > 0:
                m[edges[t][i]] = edges[t + 1][xx[0]]
        mapping.append(m)
    golden["mapped_bases_per_pair"] = [len(m) for m in mapping]

    try:
        tips_track = ref.structure_based_point_tracking.reconstruct_tracks(
            tips, mapping, paths, pcds,
            birth_cost=0.7, death_cost=0.7, max_angle=np.pi / 2, max_dist=48)
    except Exception as exc:
        golden["tip_error"] = {"type": type(exc).__name__, "message": str(exc)[:200]}
        return golden, arrays

    rows = []
    for t in range(len(tips_track)):
        for i in range(len(tips_track[t])):
            rows.append([tips_track[t][i][0], tips_track[t][i][1],
                         tips[t][i][0], tips[t][i][1]])
    arrays["tips_npz"] = np.array(rows).reshape(-1, 4)
    golden["tip_track_count"] = int(len({int(r[0]) for a in tips_track for r in a}))

    tracked_tips = [[(tips_track[t][i, 0], tips[t][i]) for i in range(len(tips_track[t]))]
                    for t in range(len(tips_track))]
    tracked_basis = [[(recon[t][i, 0], edges[t][i][0], edges[t][i])
                      for i in range(recon[t].shape[0])] for t in range(len(recon))]
    try:
        branches = ref.track_branch.get_branches(
            tracked_basis, tracked_tips, pcds, paths, min_jaccard=0.7, pixel_tolerance=5)
        golden["branch_sort_keys"] = sorted((len(v) for v in branches.values()), reverse=True)
        golden["branch_count"] = len(branches)
        golden["branch_frames"] = {str(int(k)): sorted({int(t) for t, _, _ in v})
                                   for k, v in sorted(branches.items())}
    except Exception as exc:
        golden["branch_error"] = {"type": type(exc).__name__, "message": str(exc)[:200]}
    return golden, arrays


def main():
    ref = load_reference()
    DATA.mkdir(exist_ok=True)
    provenance = {
        "generated_from": "reference/, unmodified, loaded by path",
        "source_sha256": {
            "flow_matching/graph_handling/graph_handling.py": _sha256(FM_GRAPH),
            **{f"branchtrack/{n}.py": _sha256(BT_SRC / f"{n}.py")
               for n in ("flow_tracking", "graph_handling", "junction_tracking",
                         "structure_based_point_tracking", "track_branch", "branchtrack")},
        },
        "versions": {},
        "fixtures": sorted(fixtures.FIXTURES),
    }
    import networkx
    import skan
    provenance["versions"] = {
        "numpy": np.__version__, "networkx": networkx.__version__,
        "skan": skan.__version__, "python": sys.version.split()[0],
    }

    for name in fixtures.FIXTURES:
        golden, arrays = run_fixture(name, ref)
        (DATA / f"{name}.json").write_text(
            json.dumps(golden, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        if arrays:
            np.savez_compressed(DATA / f"{name}.npz", **arrays)
        status = [k for k in golden if k.endswith("_error")] or ["ok"]
        print(f"{name:<24} {status[0]}")

    (DATA / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in DATA.iterdir())
    print(f"\nwrote {len(list(DATA.iterdir()))} files, {total/1024:.1f} KiB total")


if __name__ == "__main__":
    main()
