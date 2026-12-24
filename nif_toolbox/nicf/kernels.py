"""RBF kernel multiplex network over participants (NICF_example_code.m / RBF.m).

One layer per pair of selected features, **including self-pairs**:
    K_ab[i, j] = exp(-gamma * (F[i, a] - F[j, b])^2)       i, j = participants
Each layer is symmetrised, its diagonal removed, and it is sparsified by
modified percolation.

Fix vs MATLAB: ``nchoosek(1:Sf,2)`` and self-pairs over ``1:length(Sf)``
indexed the wrong features; here pairs are taken over the selected feature
indices themselves.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from ..networks.thresholding import percolation_threshold


def rbf(x, y, gamma):
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    y = np.asarray(y, dtype=float).reshape(len(y), -1)
    d = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None, :] - 2 * x @ y.T
    return np.exp(-gamma * np.maximum(d, 0))


def kernel_layers(F, selected, gamma=2.0, standardise=False):
    """Return (layers [n x n x L], layer_pairs list of (a, b))."""
    F = np.nan_to_num(np.asarray(F, dtype=float))
    if standardise:
        sd = F.std(axis=0)
        sd[sd == 0] = 1
        F = (F - F.mean(axis=0)) / sd
    sel = list(selected)
    pairs = list(combinations(sel, 2)) + [(f, f) for f in sel]
    layers = []
    for a, b in pairs:
        K = rbf(F[:, a], F[:, b], gamma)
        K = (K + K.T) / 2.0
        np.fill_diagonal(K, 0.0)
        K, _ = percolation_threshold(K)
        layers.append(K)
    if not layers:
        return np.zeros((F.shape[0], F.shape[0], 0)), []
    return np.stack(layers, axis=2), pairs
