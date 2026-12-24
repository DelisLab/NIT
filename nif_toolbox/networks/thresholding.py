"""Modified percolation analysis (Bordier, Nicolini & Bifone 2017).

Adapted from the user's ``modified_percolation_analysis.py`` (itself a port of
the MATLAB ``modified_percolation_analysis.m`` / communityalg functions).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components


def get_components(adj):
    adj = np.asarray(adj)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError("This adjacency matrix is not square")
    b = adj != 0
    b = b | b.T
    np.fill_diagonal(b, True)
    n_comp, labels = connected_components(b, directed=False, connection="weak")
    return labels, np.bincount(labels, minlength=n_comp)


def number_connected_components(A):
    comps, sizes = get_components(A)
    return len(sizes), comps, sizes


def threshold_absolute(W, thr):
    W = np.array(W, dtype=float, copy=True)
    np.fill_diagonal(W, 0.0)
    W[W < thr] = 0.0
    return W


def _bottleneck(A):
    """Largest c at which the graph of edges {A_ij >= c, A_ij != 0} (either direction) is connected.

    This is the smallest edge of a maximum spanning tree (Kruskal); +inf for one node, -inf if the
    graph is not connected even with every non-zero edge. connected(c) <=> c <= bottleneck.
    """
    n = A.shape[0]
    if n <= 1:
        return np.inf
    iu, ju = np.triu_indices(n, 1)
    a, b = A[iu, ju], A[ju, iu]
    w = np.maximum(np.where(a != 0, a, -np.inf), np.where(b != 0, b, -np.inf))
    w = np.where(np.isnan(w), np.inf, w)              # NaN survives every threshold, as before
    ok = w > -np.inf                                  # zero pairs are not edges
    iu, ju, w = iu[ok], ju[ok], w[ok]
    order = np.argsort(-w, kind="stable")
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    left = n - 1
    for k in order.tolist():
        ri, rj = find(int(iu[k])), find(int(ju[k]))
        if ri != rj:
            parent[ri] = rj
            left -= 1
            if left == 0:
                return float(w[k])
    return -np.inf


def modified_percolation_analysis(A):
    """Absolute threshold at which the graph starts to lose its giant component.

    Same bisection (same steps, same result) as the original code, but each step's connectivity test
    is the exact comparison c <= bottleneck instead of a connected-components pass.
    """
    A = np.asarray(A, dtype=float)
    threshold = np.finfo(np.float64).tiny
    w_star = _bottleneck(A)
    if not w_star > -np.inf:
        return float(np.min(A))
    a = float(np.max(A))
    b = float(np.min(A))
    TOL = 1e-12
    i, imax = 1, 10000
    cond_it = cond_tol = True
    conn_a = a <= w_star
    while cond_it and cond_tol:
        cond_it = i < imax
        cond_tol = abs(b - a) / 2 > TOL
        c = (a + b) / 2
        conn_c = c <= w_star
        if conn_c or (abs(b - a) / 2 < TOL):
            threshold = c
        if conn_c == conn_a:
            a = c
            conn_a = conn_c
        else:
            b = c
        i += 1
    return float(threshold)


def _modified_percolation_analysis_bisect(A):
    """Reference implementation (connected components at every step); kept for the tests."""
    A = np.asarray(A, dtype=float)
    threshold = np.finfo(np.float64).tiny
    if number_connected_components(A)[0] > 1:
        return float(np.min(A))
    a = float(np.max(A))
    b = float(np.min(A))
    TOL = 1e-12
    i, imax = 1, 10000
    cond_it = cond_tol = True
    nc_a = number_connected_components(threshold_absolute(A, a) != 0)[0]
    while cond_it and cond_tol:
        cond_it = i < imax
        cond_tol = abs(b - a) / 2 > TOL
        c = (a + b) / 2
        nc_c = number_connected_components(threshold_absolute(A, c) != 0)[0]
        if (nc_c - 1 == 0) or (abs(b - a) / 2 < TOL):
            threshold = c
        if np.sign(nc_c - 1) == np.sign(nc_a - 1):
            a = c
            nc_a = nc_c
        else:
            b = c
        i += 1
    return float(threshold)


def percolation_threshold(A, clip_negative=True):
    """Apply modified percolation thresholding; returns (A_thresholded, threshold).

    Values below the threshold are set to zero and, as in the MATLAB code,
    negative values are also set to zero.
    """
    A = np.nan_to_num(np.asarray(A, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    thr = modified_percolation_analysis(A)
    At = A.copy()
    At[At < thr] = 0.0
    if clip_negative:
        At[At < 0] = 0.0
    return At, thr
