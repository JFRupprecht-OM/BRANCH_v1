"""Run the delivered cut code, unmodified, on prepared inputs. A subprocess script.

Underscore-prefixed so ``unittest`` discovery ignores it. It is started by
``tests/cut/legacy.py`` as::

    python -B _legacy_runner.py DELIVERY_DIR INPUT.npz OUTPUT.npz

from a neutral working directory, with ``-B`` so that no bytecode is written
into the immutable delivery folder.

What runs is the delivered code itself:

* ``tree_structure/acyclic_functions.py`` and ``graph_handling/graph_handling.py``
  are imported as they are;
* the body of ``neuron_structure_run_script.py`` (lines 50-159, the part under
  ``if __name__ == "__main__"`` that turns three arrays into the structure
  stack) is read from the file and executed verbatim. It cannot be imported.

Nothing in the delivery folder is edited. Three things are supplied around the
code, none of which changes a result: ``tqdm.trange`` is replaced by ``range``,
``pdb.set_trace`` raises instead of waiting for a keyboard, and
``af.make_graph`` / ``af.get_cut_points`` are wrapped to record what they
return, so that the port can be compared call by call and not only on the
final image.

``INPUT.npz`` holds ``case_count`` and, per case ``k``: ``labels_k``,
``forward_k``, ``backward_k``, ``age_max_k``, ``n_pass_k``. An array can be
replaced by the path of a TIFF, as ``labels_path_k`` and so on, for a whole
movie. ``record_graphs_k = 0`` leaves the graphs out of the output, which a
whole movie would fill with thousands of arrays. ``OUTPUT.npz`` holds, per
case, ``structure_k``, the graph of each ``make_graph`` call and the points of
each ``get_cut_points`` call.
"""

import hashlib
import pdb
import sys
import textwrap
import types
from pathlib import Path

import numpy as np

RUN_SCRIPT = "neuron_structure_run_script.py"
RUN_SCRIPT_SHA256 = "567faa1e04d444fb50db8f5dbe3b6d644f64a61316c99ef3356f6efc2753c6e0"
BODY_FIRST_LINE, BODY_LAST_LINE = 50, 159


def _refuse_debugger(*args, **kwargs):
    raise RuntimeError("the delivered code reached pdb.set_trace()")


def graph_arrays(graph, soma_nodes):
    """A graph as arrays, in iteration order: what decides every tie."""
    nodes = np.array([[float(n[0]), float(n[1])] for n in graph.nodes], dtype=np.float64)
    edges = np.array([[float(u[0]), float(u[1]), float(v[0]), float(v[1]),
                       float(data["length"]), float(len(data["coordinates"]))]
                      for u, v, data in graph.edges(data=True)], dtype=np.float64)
    soma = np.array([[float(n[0]), float(n[1])] for n in soma_nodes], dtype=np.float64)
    return nodes.reshape(-1, 2), edges.reshape(-1, 6), soma.reshape(-1, 2)


def main(argv):
    delivery, input_path, output_path = Path(argv[1]), argv[2], argv[3]
    script = delivery / RUN_SCRIPT
    raw = script.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != RUN_SCRIPT_SHA256:
        raise SystemExit(
            f"{script} has SHA-256 {digest}, not the pinned {RUN_SCRIPT_SHA256}: the "
            "line numbers of its body can no longer be trusted")
    lines = raw.decode("utf-8").splitlines()
    body = textwrap.dedent("\n".join(lines[BODY_FIRST_LINE - 1:BODY_LAST_LINE])) + "\n"
    # Blank lines above keep the line numbers of a traceback equal to the file's.
    code = compile("\n" * (BODY_FIRST_LINE - 1) + body, str(script), "exec")

    sys.path.insert(0, str(delivery))
    pdb.set_trace = _refuse_debugger

    from skimage import io, morphology  # noqa: E402  (the run script's own imports)
    import tree_structure.acyclic_functions as af  # noqa: E402
    import graph_handling.graph_handling as gh  # noqa: E402

    recorded_graphs = []
    recorded_cuts = []
    original_make_graph = af.make_graph
    original_get_cut_points = af.get_cut_points

    def make_graph(*args, **kwargs):
        graph, soma_nodes = original_make_graph(*args, **kwargs)
        recorded_graphs.append(graph_arrays(graph, soma_nodes))
        return graph, soma_nodes

    def get_cut_points(*args, **kwargs):
        points = original_get_cut_points(*args, **kwargs)
        recorded_cuts.append(np.array(points, dtype=np.float64).reshape(-1, 2))
        return points

    af.make_graph = make_graph
    af.get_cut_points = get_cut_points
    quiet_tqdm = types.SimpleNamespace(trange=range)

    data = np.load(input_path)

    def stack(name, k):
        if f"{name}_path_{k}" in data.files:
            # The run script reads its three files with skimage.io.imread.
            return io.imread(str(data[f"{name}_path_{k}"]))
        return data[f"{name}_{k}"]

    out = {}
    for k in range(int(data["case_count"])):
        del recorded_graphs[:]
        del recorded_cuts[:]
        keep_graphs = (int(data[f"record_graphs_{k}"])
                       if f"record_graphs_{k}" in data.files else 1)
        namespace = {
            "io": io, "morphology": morphology, "np": np, "tqdm": quiet_tqdm,
            "af": af, "gh": gh,
            "args": types.SimpleNamespace(age_max=int(data[f"age_max_{k}"]),
                                          n_pass=int(data[f"n_pass_{k}"])),
            "skel_stack": stack("labels", k),
            "forward": stack("forward", k),
            "backward": stack("backward", k),
            "print": lambda *a, **kw: None,
        }
        exec(code, namespace)
        out[f"structure_{k}"] = namespace["contact_skeleton"]
        if not keep_graphs:
            del recorded_graphs[:]
        out[f"graph_count_{k}"] = np.array(len(recorded_graphs))
        for i, (nodes, edges, soma) in enumerate(recorded_graphs):
            out[f"graph_{k}_{i}_nodes"] = nodes
            out[f"graph_{k}_{i}_edges"] = edges
            out[f"graph_{k}_{i}_soma"] = soma
        out[f"cut_call_count_{k}"] = np.array(len(recorded_cuts))
        for i, points in enumerate(recorded_cuts):
            out[f"cut_call_{k}_{i}"] = points
    np.savez(output_path, **out)


if __name__ == "__main__":
    main(sys.argv)
