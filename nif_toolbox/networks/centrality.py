"""Communicability (Estrada & Hatano 2008) for node centrality in plots.

The paper defines C(i) = sum_j [e^A]_ij. Muscle_PID's communicability_wu.m
intends a strength normalisation, but its D is the identity, so the result is
expm(A). That behaviour is reproduced here.
"""
import numpy as np
from scipy.linalg import expm


def communicability(A):
    return expm(np.asarray(A, dtype=float))


def communicability_centrality(A):
    return communicability(A).sum(axis=1)


def remove_below_mean_communicability(A):
    """Keep edges whose communicability is at least the average (for visualisation)."""
    G = communicability(A)
    mask = np.triu(np.ones_like(A, dtype=bool), 1)
    thr = G[mask].mean() if mask.any() else 0
    out = np.where(G >= thr, A, 0.0)
    np.fill_diagonal(out, 0)
    return out
