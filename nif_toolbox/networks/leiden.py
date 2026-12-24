"""Leiden modularity partitioning (leidenalg / igraph), as in the NICF notebook."""
from __future__ import annotations

import numpy as np


def leiden_partition(A, seed=None):
    import igraph as ig
    import leidenalg

    A = np.asarray(A, dtype=float)
    A = (A + A.T) / 2.0
    np.fill_diagonal(A, 0)
    n = A.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int), 0.0
    if not np.any(A > 0):
        return np.zeros(n, dtype=int), 0.0
    iu, ju = np.nonzero(np.triu(A, 1))
    g = ig.Graph(n=n, edges=list(zip(iu.tolist(), ju.tolist())), directed=False)
    g.es["weight"] = A[iu, ju].tolist()
    part = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition,
                                    weights="weight", seed=seed)
    # weighted modularity of the partition; leidenalg's part.q / part.modularity
    # ignore the edge weights (leidenalg 0.12), the optimisation itself does not
    q = g.modularity(part.membership, weights="weight")
    return np.asarray(part.membership, dtype=int), float(q)
