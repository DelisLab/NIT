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

import os
from itertools import combinations

import numpy as np

from ..networks.thresholding import percolation_threshold


def rbf(x, y, gamma):
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    y = np.asarray(y, dtype=float).reshape(len(y), -1)
    d = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None, :] - 2 * x @ y.T
    return np.exp(-gamma * np.maximum(d, 0))


def free_memory():
    """Free memory in bytes (physical), or None when it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (k, ctypes.c_ulonglong) for k in ("total", "free", "total_page", "free_page", "total_virtual",
                                                      "free_virtual", "free_extended")]
            st = Status(length=ctypes.sizeof(Status))
            return int(st.free) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else None
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:  # noqa: BLE001 - unknown platform: no check
        return None


def kernel_layers(F, selected, gamma=2.0, standardise=False):
    """Return (layers [n x n x L], layer_pairs list of (a, b))."""
    F = np.nan_to_num(np.asarray(F, dtype=float))
    if standardise:
        sd = F.std(axis=0)
        sd[sd == 0] = 1
        F = (F - F.mean(axis=0)) / sd
    sel = list(selected)
    pairs = list(combinations(sel, 2)) + [(f, f) for f in sel]
    n = F.shape[0]
    need, free = 8.0 * n * n * len(pairs), free_memory()
    if free is not None and need > free:
        raise ValueError(f"Clustering {n:,} rows on {len(sel):,} selected features needs {len(pairs):,} kernel layers "
                         f"of {n:,} x {n:,}, about {need / 2**30:,.0f} GB of memory; {free / 2**30:,.0f} GB is free. "
                         "Use fewer rows (e.g. one per participant) or a stricter feature selection.")
    layers = np.empty((n, n, len(pairs)))
    for k, (a, b) in enumerate(pairs):
        K = rbf(F[:, a], F[:, b], gamma)
        K = (K + K.T) / 2.0
        np.fill_diagonal(K, 0.0)
        K, _ = percolation_threshold(K)
        layers[:, :, k] = K
    return layers, pairs
