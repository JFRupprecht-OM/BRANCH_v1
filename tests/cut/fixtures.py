"""Synthetic frames and the delivered-code harness for the Branch.Cut tests.

The synthetic frames are small label images (1 skeleton, 2 soma) drawn with
straight lines, so a reader can see where each cycle is. Every frame holds
more than 200 skeleton pixels, because the algorithm removes smaller objects.

``run_legacy`` runs the delivered code, unmodified, in a subprocess (see
``_legacy_runner.py``) and ``run_port`` runs ``branch.cut`` on the same
inputs, recording the same intermediate values, so the two can be compared
call by call.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence
from unittest import mock

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DELIVERY = REPOSITORY_ROOT / "reference" / "CUTMEP05122026"
RUNNER = Path(__file__).with_name("_legacy_runner.py")

#: The three delivered files the port was written from, relative to DELIVERY.
DELIVERED_FILES = (
    "neuron_structure_run_script.py",
    "tree_structure/acyclic_functions.py",
    "graph_handling/graph_handling.py",
)


def legacy_available() -> bool:
    """Whether the delivered cut code is on disk. Tests skip on False."""
    return all((DELIVERY / name).is_file() for name in DELIVERED_FILES)


# --------------------------------------------------------------------------
# Synthetic frames
# --------------------------------------------------------------------------

SHAPE = (200, 200)


def _blank(shape=SHAPE) -> np.ndarray:
    return np.zeros(shape, dtype=np.uint8)


def _soma(frame: np.ndarray, rows=(90, 110), columns=(8, 28)) -> None:
    frame[rows[0]:rows[1], columns[0]:columns[1]] = 2


def _rectangle(frame: np.ndarray, top: int, left: int, bottom: int, right: int) -> None:
    frame[top, left:right + 1] = 1
    frame[bottom, left:right + 1] = 1
    frame[top:bottom + 1, left] = 1
    frame[top:bottom + 1, right] = 1


def loop_frame() -> np.ndarray:
    """A soma, a trunk, one square loop and a branch leaving the loop."""
    frame = _blank()
    _soma(frame)
    frame[100, 28:60] = 1
    _rectangle(frame, 50, 60, 150, 139)
    frame[100, 139:190] = 1
    return frame


def ladder_frame() -> np.ndarray:
    """Two loops that share one side."""
    frame = _blank()
    _soma(frame)
    frame[100, 28:50] = 1
    _rectangle(frame, 40, 50, 160, 110)
    _rectangle(frame, 40, 110, 160, 170)
    frame[40:20:-1, 170] = 1
    return frame


def lattice_frame() -> np.ndarray:
    """A 3 x 3 lattice of loops, with branches leaving it."""
    frame = _blank()
    _soma(frame)
    frame[100, 28:40] = 1
    for index in range(4):
        frame[40 + 40 * index, 40:161] = 1
        frame[40:161, 40 + 40 * index] = 1
    frame[20:40, 80] = 1
    frame[160:185, 120] = 1
    frame[60, 160:190] = 1
    return frame


def nested_frame() -> np.ndarray:
    """A small loop inside a large one, joined by two bridges."""
    frame = _blank()
    _soma(frame)
    frame[100, 28:40] = 1
    _rectangle(frame, 30, 40, 170, 180)
    _rectangle(frame, 70, 80, 130, 140)
    frame[100, 40:80] = 1
    frame[30:70, 110] = 1
    return frame


def soma_loop_frame() -> np.ndarray:
    """A loop that leaves the soma and returns to it, and a loop outside it."""
    frame = _blank()
    _soma(frame, rows=(80, 120), columns=(10, 50))
    frame[85, 50:120] = 1
    frame[115, 50:120] = 1
    frame[85:116, 119] = 1
    frame[100, 119:150] = 1
    _rectangle(frame, 70, 150, 130, 190)
    return frame


def islands_frame() -> np.ndarray:
    """The loop frame plus pieces too small to keep, and single pixels."""
    frame = loop_frame()
    frame[10, 10:40] = 1
    frame[180:195, 20] = 1
    frame[5, 150] = 1
    frame[190, 190] = 1
    return frame


def no_soma_frame() -> np.ndarray:
    """A lattice without any soma label."""
    frame = lattice_frame()
    frame[frame == 2] = 0
    return frame


SYNTHETIC_FRAMES = {
    "loop": loop_frame,
    "ladder": ladder_frame,
    "lattice": lattice_frame,
    "nested": nested_frame,
    "soma_loop": soma_loop_frame,
    "islands": islands_frame,
    "no_soma": no_soma_frame,
}


def random_map(shape, seed: int, planes: int = 1) -> np.ndarray:
    """A float32 map like the delivered ones: raw values, some negative, no zero."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.25, 1.0, size=(planes,) + tuple(shape)).astype(np.float32)
    values[values == 0] = np.float32(1e-3)
    return values


def tied_map(shape, seed: int, planes: int = 1) -> np.ndarray:
    """A float32 map made to tie: five levels, among them exact zeros."""
    rng = np.random.default_rng(seed)
    levels = np.array([-0.25, 0.0, 0.25, 0.5, 0.75], dtype=np.float32)
    return levels[rng.integers(0, levels.size, size=(planes,) + tuple(shape))]


# --------------------------------------------------------------------------
# The delivered code, and the port run the same way
# --------------------------------------------------------------------------


@dataclass
class Case:
    """One movie for the two implementations."""

    labels: np.ndarray
    forward: np.ndarray
    backward: np.ndarray
    age_max: int = 64
    n_pass: int = 3


@dataclass
class Trace:
    """What one implementation produced for one case.

    ``graphs`` holds, per ``make_graph`` call and in call order, the node
    array, the edge array ``[u_row, u_col, v_row, v_col, length, pixels]`` and
    the soma-node array, each in iteration order. ``cut_calls`` holds the
    array returned by each ``get_cut_points`` call.
    """

    structure: np.ndarray
    graphs: List[tuple]
    cut_calls: List[np.ndarray]


def two_frame_case(frame: np.ndarray, first_map: np.ndarray, second_map: np.ndarray,
                   n_pass: int = 3) -> Case:
    """The same frame twice with ``age_max=2``.

    The maps then have one plane each: frame 0 is cut on ``first_map`` (the
    persistence plane, the forward frame being padded) and frame 1 on
    ``second_map`` (the forward plane, the persistence frame being padded).
    """
    return Case(labels=np.stack([frame, frame]),
                forward=np.asarray(second_map).reshape((1,) + frame.shape),
                backward=np.asarray(first_map).reshape((1,) + frame.shape),
                age_max=2, n_pass=n_pass)


def run_legacy(cases: Sequence[Case], timeout: float = 1800.0) -> List[Trace]:
    """Run the delivered code on ``cases`` in one subprocess."""
    with tempfile.TemporaryDirectory() as folder:
        input_path = os.path.join(folder, "input.npz")
        output_path = os.path.join(folder, "output.npz")
        arrays = {"case_count": np.array(len(cases))}
        for k, case in enumerate(cases):
            arrays[f"labels_{k}"] = case.labels
            arrays[f"forward_{k}"] = case.forward
            arrays[f"backward_{k}"] = case.backward
            arrays[f"age_max_{k}"] = np.array(case.age_max)
            arrays[f"n_pass_{k}"] = np.array(case.n_pass)
        np.savez(input_path, **arrays)
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            [sys.executable, "-B", str(RUNNER), str(DELIVERY), input_path, output_path],
            cwd=folder, env=environment, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                "the delivered code failed:\n" + completed.stdout + completed.stderr)
        with np.load(output_path) as data:
            traces = []
            for k in range(len(cases)):
                graphs = [(data[f"graph_{k}_{i}_nodes"], data[f"graph_{k}_{i}_edges"],
                           data[f"graph_{k}_{i}_soma"])
                          for i in range(int(data[f"graph_count_{k}"]))]
                cut_calls = [data[f"cut_call_{k}_{i}"]
                             for i in range(int(data[f"cut_call_count_{k}"]))]
                traces.append(Trace(data[f"structure_{k}"], graphs, cut_calls))
    return traces


def graph_arrays(graph, soma_nodes):
    """The same arrays as ``_legacy_runner.graph_arrays``, for the port."""
    nodes = np.array([[float(n[0]), float(n[1])] for n in graph.nodes], dtype=np.float64)
    edges = np.array([[float(u[0]), float(u[1]), float(v[0]), float(v[1]),
                       float(data["length"]), float(len(data["coordinates"]))]
                      for u, v, data in graph.edges(data=True)], dtype=np.float64)
    soma = np.array([[float(n[0]), float(n[1])] for n in soma_nodes], dtype=np.float64)
    return nodes.reshape(-1, 2), edges.reshape(-1, 6), soma.reshape(-1, 2)


def run_port(case: Case) -> Trace:
    """Run ``branch.cut`` on one case, recording the same calls."""
    from branch.cut import cycles, pipeline
    from branch.cut.config import CutConfig

    graphs: List[tuple] = []
    cut_calls: List[np.ndarray] = []

    def make_graph(*args, **kwargs):
        graph, soma_nodes = cycles.make_graph(*args, **kwargs)
        graphs.append(graph_arrays(graph, soma_nodes))
        return graph, soma_nodes

    def get_cut_points(*args, **kwargs):
        search = cycles.get_cut_points(*args, **kwargs)
        cut_calls.append(np.array(search.points, dtype=np.float64).reshape(-1, 2))
        return search

    config = CutConfig(age_window=case.age_max, stability_passes=case.n_pass)
    with mock.patch.object(pipeline, "make_graph", make_graph), \
            mock.patch.object(pipeline, "get_cut_points", get_cut_points):
        result = pipeline.cut_movie(case.labels, case.forward, case.backward, config)
    return Trace(result.labels, graphs, cut_calls)


def trace_differences(port: Trace, legacy: Trace) -> List[str]:
    """Every way two traces differ; empty when they are identical."""
    problems = []
    if port.structure.dtype != legacy.structure.dtype:
        problems.append(f"dtype {port.structure.dtype} != {legacy.structure.dtype}")
    if port.structure.shape != legacy.structure.shape:
        problems.append(f"shape {port.structure.shape} != {legacy.structure.shape}")
    elif not np.array_equal(port.structure, legacy.structure):
        problems.append(
            f"{int(np.count_nonzero(port.structure != legacy.structure))} pixels differ")
    if len(port.graphs) != len(legacy.graphs):
        problems.append(f"{len(port.graphs)} graphs != {len(legacy.graphs)}")
    else:
        for index, (a, b) in enumerate(zip(port.graphs, legacy.graphs)):
            for name, x, y in zip(("nodes", "edges", "soma nodes"), a, b):
                if x.shape != y.shape or not np.array_equal(x, y):
                    problems.append(f"graph {index}: {name} differ")
    if len(port.cut_calls) != len(legacy.cut_calls):
        problems.append(f"{len(port.cut_calls)} cut searches != {len(legacy.cut_calls)}")
    else:
        for index, (a, b) in enumerate(zip(port.cut_calls, legacy.cut_calls)):
            if a.shape != b.shape or not np.array_equal(a, b):
                problems.append(f"cut search {index}: {a.tolist()} != {b.tolist()}")
    return problems
