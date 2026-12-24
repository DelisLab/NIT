"""Task-irrelevant couplings I(source i; source j | task) with the gcmi functions as
published (Ince et al. 2017, Hum Brain Mapp; github.com/robince/gcmi, python/gcmi.py).

    continuous task : gcmi.gccmi_ccc(x, y, z)
    discrete task   : gcmi.gccmi_ccd(x, y, z, Zm)[0]    (any number of categories)

To save computation, the copula normalisation that those functions repeat on every
call is done once beforehand, with ``gcmi.copnorm``, and the functions they call are
then used with the option that skips it:

    gccmi_ccc = copnorm(x), copnorm(y), copnorm(z) -> gcmi.cmi_ggg(cx, cy, cz, True, True)
    gccmi_ccd = per category: copnorm(x[:, z == c]), copnorm(y[:, z == c])
                -> gcmi.mi_gg(cx_c, cy_c, True, True), weighted by the category's share
                   of samples

(``True, True`` = bias correction, and ``demeaned``: the data are already copula-
normalised). Each source and task column is copula-normalised once (for a discrete
task, once within each category), which gives the same values as calling
gccmi_ccc / gccmi_ccd on the raw data. The categories of a discrete task are its
distinct values, coded 0 .. Zm-1 in ascending order. A failed estimate (e.g. a
constant source) is set to 0, as for the PID.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import gcmi

THREADS_FROM_SAMPLES = 1000                         # below this, threads do not pay off


def discrete_codes(z):
    """Category codes 0 .. Zm-1 (ascending values) of a discrete variable, Zm and the
    category values. Values are compared to 9 decimals, so labels that went through
    floating-point resampling (e.g. 1.0000000002) keep their category."""
    v = np.round(np.asarray(z, dtype=np.float64).ravel(), 9)
    cats, codes = np.unique(v, return_inverse=True)
    return codes.astype(np.int64), int(len(cats)), cats


def check_discrete_task(z, name, n_vars):
    """Raise ValueError unless every category of a discrete task has enough samples for
    the Gaussian fit of `n_vars` source variables within each category (gccmi_ccd)."""
    z = np.asarray(z, dtype=np.float64).ravel()
    if not np.all(np.isfinite(z)):
        raise ValueError(f"Task parameter '{name}' is discrete (2-10 distinct values) but has missing values.")
    codes, zm, _ = discrete_codes(z)
    counts = np.bincount(codes, minlength=zm)
    need = n_vars + 2
    if zm < 2:
        raise ValueError(f"Task parameter '{name}' is discrete but has a single value here; "
                         "CMI conditioned on it is not defined.")
    if counts.min() < need:
        few = int((counts < need).sum())
        raise ValueError(
            f"Task parameter '{name}' is discrete and has {zm} categories here; {few} of them have fewer than "
            f"{need} samples (smallest: {int(counts.min())}), too few for the CMI within each category. "
            "Use more trials or fewer variables per node, or leave this task parameter out.")
    return zm


def compute_cmi(X, node_slices, Y, pairs, discrete, progress=None, cancel=None, n_threads=None):
    """CMI in bits for many (node i, node j, task column k) triplets.

    X           : (K, n_cols) raw source matrix (samples first, as stored)
    node_slices : (start, stop) column range of every node in X (1 or 2 columns)
    Y           : (K, n_targets) raw task matrix
    pairs       : (n, 3) int array of (node_i, node_j, target_k)
    discrete    : (n_targets,) bool, True for a discrete task column (gccmi_ccd)

    Returns (cmi (n,), n_failed, repeated); `repeated` is gcmi's warning condition (a
    source or continuous task with more than 10% repeated values: gcmi.copnorm then
    orders tied values by position).
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 3)
    n = len(pairs)
    out = np.full(n, np.nan)
    if n == 0:
        return out, 0, False
    K = X.shape[0]
    Xt = np.asarray(X, dtype=np.float64).T                   # (cols, K): samples last, as gcmi
    Yt = np.asarray(Y, dtype=np.float64).T
    discrete = np.asarray(discrete, dtype=bool)
    rows = [np.arange(s, e) for s, e in node_slices]
    used = np.unique(np.concatenate([rows[a] for a in np.unique(pairs[:, :2])]))
    targets = [int(k) for k in np.unique(pairs[:, 2])]
    cont = [k for k in targets if not discrete[k]]
    repeated = any(np.unique(Xt[c]).size < 0.9 * K for c in used) or \
        any(np.unique(Yt[k]).size < 0.9 * K for k in cont)

    # copula normalisation, once per variable (gcmi.copnorm: along the last axis)
    CX = np.zeros_like(Xt)
    if cont:
        CX[used] = gcmi.copnorm(Xt[used])
    CZ = {k: gcmi.copnorm(Yt[k:k + 1]) for k in cont}
    per_cat = {}                                              # k -> (weights Pz, [copnormed X within category])
    for k in targets:
        if discrete[k]:
            codes, zm, _ = discrete_codes(Yt[k])
            blocks, pz = [], np.zeros(zm)
            for c in range(zm):
                idx = codes == c
                B = np.zeros((Xt.shape[0], int(idx.sum())))
                B[used] = gcmi.copnorm(Xt[used][:, idx])
                blocks.append(B)
                pz[c] = idx.sum()
            per_cat[k] = (pz / float(K), blocks)

    def one(t):
        i, j, k = pairs[t]
        try:
            if k in per_cat:                                  # gccmi_ccd
                pz, blocks = per_cat[k]
                icond = np.array([gcmi.mi_gg(B[rows[i]], B[rows[j]], True, True) for B in blocks])
                return float(np.sum(pz * icond))
            return gcmi.cmi_ggg(CX[rows[i]], CX[rows[j]], CZ[k], True, True)     # gccmi_ccc
        except (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError):
            return np.nan

    chunk = 5000 if K < 10000 else 500
    if n_threads is not None:
        threads = max(1, int(n_threads))
    else:
        threads = 1 if K < THREADS_FROM_SAMPLES else max(1, min(8, (os.cpu_count() or 2) - 1))
    with np.errstate(all="ignore"):
        pool = ThreadPoolExecutor(threads) if threads > 1 else None
        try:
            for s0 in range(0, n, chunk):
                if cancel and cancel():
                    raise InterruptedError("CMI computation cancelled")
                idx = range(s0, min(n, s0 + chunk))
                vals = list(pool.map(one, idx)) if pool else [one(t) for t in idx]
                out[s0:s0 + len(vals)] = vals
                if progress:
                    progress(s0 + len(vals), n)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
    bad = ~np.isfinite(out)
    out[bad] = 0.0
    return out, int(bad.sum()), repeated
