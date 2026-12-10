"""Frame-to-frame assignment as a minimum-cost flow.

Port of ``flow_tracking.flow_match``. The graph is a bipartite matching with an
explicit birth node per target and death node per source, so every detection is
matched to exactly one thing -- a partner, a birth, or a death -- which is the
balanced assignment the manuscript describes.

**The string node names and the insertion order are preserved deliberately, and
this is a considered rejection of the plan's original section 0.3 note about
replacing them with typed nodes.** ``network_simplex`` returns *an* optimum, not
a canonical one, and which optimum depends on the order the graph was built in.
M1 measured that 0.10 % of basis and 0.16 % of tip decisions are settled by a
tied truncated cost, so renaming or reordering nodes would silently flip those
ties -- and reproducing the reference exactly is this milestone's acceptance
criterion. Tidiness here would cost correctness.

Costs are truncated with ``int()``, not rounded: ``1.9`` becomes ``1`` and
``2.6`` becomes ``2``. Combined with the movie-wide rescale to ~1000 levels in
``matching.linking``, that truncation is what manufactures the ties above.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


class AssignmentError(ValueError):
    """Raised when an assignment problem is malformed."""


def flow_match(distance_matrix: np.ndarray, birth_price: int, death_price: int
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Match sources to targets, allowing births and deaths.

    ``distance_matrix`` is ``(N, M)``; ``np.inf`` marks a pair that may not be
    linked. ``birth_price`` and ``death_price`` are integers on the same scale as
    the matrix.

    Returns ``(forward, backward)``: ``forward[i]`` is the target matched to
    source ``i`` or ``-1`` if it died, and ``backward[j]`` is the source matched
    to target ``j`` or ``-1`` if it was born.
    """
    import networkx as nx

    matrix = np.asarray(distance_matrix, dtype=float)
    if matrix.ndim != 2:
        raise AssignmentError(f"a cost matrix is 2-D; got shape {matrix.shape}")
    rows, columns = matrix.shape

    graph = nx.DiGraph()
    graph.add_node("source", demand=-rows)
    graph.add_node("sink", demand=rows)

    for i in range(rows):
        name = "t_" + str(i)
        graph.add_edge("source", name, capacity_a=1, weight_a=0)
        graph.add_edge("death_" + str(i), "sink", capacity_a=1, weight_a=0)
        graph.add_edge(name, "death_" + str(i), capacity_a=1, weight_a=death_price)

    for j in range(columns):
        name = "t1_" + str(j)
        graph.add_edge(name, "sink", capacity_a=1, weight_a=0)
        graph.add_edge("source", "birth_" + str(j), capacity_a=1, weight_a=0)
        graph.add_edge("birth_" + str(j), name, capacity_a=1, weight_a=birth_price)

    source_indices, target_indices = np.nonzero(matrix < np.inf)
    for i, j in zip(source_indices, target_indices):
        # int() truncates toward zero; the solver never sees the fractional part.
        graph.add_edge("t_" + str(i), "t1_" + str(j),
                       capacity_a=1, weight_a=int(matrix[i, j]))

    flow = nx.min_cost_flow(graph, demand="demand", capacity="capacity_a", weight="weight_a")

    forward = -np.ones((rows,), dtype=int)
    backward = -np.ones((columns,), dtype=int)
    for tail in flow:
        if tail.split("_")[0] != "t":
            continue
        i = int(tail.split("_")[1])
        for head, amount in flow[tail].items():
            if head.split("_")[0] == "t1" and amount == 1:
                j = int(head.split("_")[1])
                forward[i] = j
                backward[j] = i
    return forward, backward


def tied_decisions(matrix: np.ndarray, death_price: int) -> int:
    """Count sources whose winning truncated cost is not unique.

    A diagnostic, never an input to the assignment. This is the quantity M1
    measured over the corpus: it bounds how much of a disagreement with the
    packaged artifacts can be attributed to tie-breaking rather than to a
    genuine difference.
    """
    array = np.asarray(matrix, dtype=float)
    if array.size == 0:
        return 0
    truncated = np.where(np.isfinite(array), np.trunc(array), np.inf)
    tied = 0
    for i in range(truncated.shape[0]):
        finite = truncated[i][np.isfinite(truncated[i])]
        if finite.size == 0:
            continue
        best = finite.min()
        if (finite == best).sum() > 1 or best == death_price:
            tied += 1
    return tied
