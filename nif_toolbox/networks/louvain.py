"""Louvain modularity maximisation and consensus clustering (BCT ports)."""
from __future__ import annotations

import numpy as np


def community_louvain(W_in, gamma=1.0, M0=None, rng=None):
    """BCT ``community_louvain`` (modularity). Returns (M, Q), M is 0-based."""
    rng = np.random.default_rng(rng)
    W = np.asarray(W_in, dtype=float).copy()
    n = W.shape[0]
    s = np.sum(W)
    if s == 0:
        return np.arange(n), 0.0
    ki = W.sum(axis=1, keepdims=True)
    kj = W.sum(axis=0, keepdims=True)
    B = (W - gamma * (ki @ kj) / s) / s
    B = (B + B.T) / 2.0

    M0 = np.arange(n) if M0 is None else np.asarray(M0, dtype=int)
    _, Mb = np.unique(M0, return_inverse=True)
    M = Mb.copy()

    Hnm = np.zeros((n, Mb.max() + 1))
    for m in range(Mb.max() + 1):
        Hnm[:, m] = B[:, Mb == m].sum(axis=1)

    Q0 = -np.inf
    Q = np.sum(B[Mb[:, None] == Mb[None, :]])
    first = True
    while Q - Q0 > 1e-10:
        flag = True
        while flag:
            flag = False
            for u in rng.permutation(n):
                ma = Mb[u]
                dQ = Hnm[u, :] - Hnm[u, ma] + B[u, u]
                dQ[ma] = 0.0
                mb = int(np.argmax(dQ))
                if dQ[mb] > 1e-10:
                    flag = True
                    Mb[u] = mb
                    Hnm[:, mb] += B[:, u]
                    Hnm[:, ma] -= B[:, u]
        _, Mb = np.unique(Mb, return_inverse=True)
        M0c = M.copy()
        if first:
            M = Mb.copy()
            first = False
        else:
            for u in range(len(Mb)):
                M[M0c == u] = Mb[u]
        n_new = Mb.max() + 1
        # aggregate: B1 = H' B H with H the membership indicator
        H = np.zeros((len(Mb), n_new))
        H[np.arange(len(Mb)), Mb] = 1.0
        B = H.T @ B @ H
        Mb = np.arange(n_new)
        Hnm = B.copy()
        Q0, Q = Q, np.trace(B)
        n = n_new
    return M, float(Q)


def agreement(ci):
    """Agreement matrix from partitions ci [nodes x partitions] (diag zeroed)."""
    ci = np.asarray(ci)
    n = ci.shape[0]
    D = np.zeros((n, n))
    for p in range(ci.shape[1]):
        c = ci[:, p]
        D += (c[:, None] == c[None, :])
    np.fill_diagonal(D, 0)
    return D


def _relabel(ci):
    out = np.zeros_like(ci)
    for j in range(ci.shape[1]):
        _, first = np.unique(ci[:, j], return_index=True)
        order = np.argsort(first)
        lab = np.unique(ci[:, j])[order]
        mp = {v: i + 1 for i, v in enumerate(lab)}
        out[:, j] = [mp[v] for v in ci[:, j]]
    return out


def consensus_clustering(D, reps=100, tau=1.0, rng=None, method=None):
    """Lancichinetti & Fortunato consensus clustering (BCT / Nicolini version)."""
    rng = np.random.default_rng(rng)
    method = method or (lambda A: community_louvain(A, rng=rng)[0])
    D = np.asarray(D, dtype=float)
    n = len(D)
    for _ in range(1000):
        dt = D * (D >= tau) * (1 - np.eye(n))
        if np.count_nonzero(dt) == 0:
            return np.arange(n)
        ci = np.column_stack([method(dt) for _ in range(reps)])
        ci = _relabel(ci)
        uniq = np.unique(ci, axis=1)
        if uniq.shape[1] == 1:
            return uniq[:, 0] - 1
        D = agreement(ci) / reps
    return ci[:, 0] - 1


def louvain_consensus(layers, rng=None, return_vs=False):
    """EMG2Task ``Consensus.m`` (Type 1, monolayer).

    Louvain is run on every layer of a multiplex network; the binary node
    co-membership matrices are summed, and Louvain on that sum gives the number
    of communities (the rank). Used separately on the spatial multiplex (one
    network per time pair) and the temporal multiplex (one network per spatial
    pair) in space-by-time analyses.

    layers : iterable of (n x n) undirected adjacency matrices
    """
    rng = np.random.default_rng(rng)
    Vs = None
    for A in layers:
        M, _ = community_louvain(A, rng=rng)
        co = (M[:, None] == M[None, :]).astype(float)
        np.fill_diagonal(co, 0.0)            # squareform(v): zero diagonal
        Vs = co if Vs is None else Vs + co
    if Vs is None:
        return (1, None, 0.0) if return_vs else 1
    M, Q = community_louvain(Vs, rng=rng)
    rank = int(M.max() + 1)
    return (rank, Vs, Q) if return_vs else rank
