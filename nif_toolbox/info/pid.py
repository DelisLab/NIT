"""PID dispatcher.

Every PID evaluation is a triplet (source node i, source node j, target column k).
Sources are scalar (amplitude, envelope, cos or sin of a phase) or 2-variable
(phase as one source, z/|z| = [cos, sin]). Every triplet goes to the neural PID
for its source sizes: [1,1,1], [1,2,1], [2,1,1] or [2,2,1] (see neural_pid.py).
These replace the Monte Carlo exact Gaussian PID, which is kept in
gaussian_pid.py only as a reference for tests.

The same covariances also give the Gaussian-copula conditional mutual information
I(source i; source j | target) (Ince et al. 2017, ``gcmi.cmi_ggg`` with bias
correction): the coupling between two sources that the target does not explain
(task-irrelevant couplings, O'Reilly & Delis, eLife 2024; EMG2Task). It is computed
in closed form, with no network, when ``cmi=True``.

No significance masking is applied here: raw atoms are returned. Network
sparsification is done later by percolation thresholding only.
NaN/inf atoms (degenerate estimates, e.g. a constant channel) are set to zero,
as in the MATLAB code (``catch -> 0``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from scipy.special import psi

from .gcmi import copnorm, copnorm_ties
from .neural_pid import SUPPORTED, pid_batch

ATOMS = ("R", "U1", "U2", "S")


UNIQUE_FRACTION_FOR_TIES = 0.9   # gcmi warns when more than 10% of values repeat


def copnorm_auto(x):
    """Copula normalisation along the last axis, chosen per variable (row):
    ``gcmi.copnorm_ties`` (tied values share their average rank) if fewer than
    90% of its values are unique, otherwise ``gcmi.copnorm``. A constant
    variable becomes all zeros."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    out = np.empty_like(x)
    n = x.shape[-1]
    flat, oflat = x.reshape(-1, n), out.reshape(-1, n)
    for i, row in enumerate(flat):
        tied = np.unique(row).size < UNIQUE_FRACTION_FOR_TIES * n
        oflat[i] = (copnorm_ties if tied else copnorm)(row[None, :])[0]
    return out


def copnorm_columns(x):
    """Copula-normalise each column of a (samples, cols) array with ``copnorm_auto``:
    columns with fewer than 90% unique values (sparse or discretised data, e.g.
    many exact zeros) use tie-aware ranks, so ties are not ordered by sample
    position."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return copnorm_auto(x.T).T


@dataclass
class PIDResult:
    atoms: np.ndarray            # (n, 4) [R, U1, U2, S], bits, NaN -> 0
    jmi: np.ndarray              # (n,) joint MI = sum of atoms
    estimator: np.ndarray        # (n,) source sizes as d1*10 + d2: 11, 12, 21 or 22
    n_zeroed: int = 0
    cmi: np.ndarray | None = None  # (n,) I(source i; source j | target), bits, bias-corrected; NaN -> 0
    null_mu: np.ndarray | None = field(default=None, repr=False)     # unused (NaN); kept for API
    null_sigma: np.ndarray | None = field(default=None, repr=False)  # unused (NaN); kept for API


def _dot_cols(A, ia, B, ib, chunk=20000):
    """Column-pair dot products sum_k A[k, ia] * B[k, ib], chunked."""
    out = np.empty(len(ia))
    for s in range(0, len(ia), chunk):
        e = s + chunk
        out[s:e] = np.einsum("kn,kn->n", A[:, ia[s:e]], B[:, ib[s:e]])
    return out


def _logdet_sub(Cs, idx):
    """log det of the sub-covariances Cs[:, idx, idx]; NaN where not positive definite."""
    sign, ld = np.linalg.slogdet(Cs[:, idx][:, :, idx])
    return np.where(sign > 0, ld, np.nan)


def _bias(nvar, n_samples):
    """gcmi bias correction of a Gaussian entropy of `nvar` variables (nats, without the
    constant that cancels in a CMI)."""
    dterm = (np.log(2.0) - np.log(n_samples - 1.0)) / 2.0
    return nvar * dterm + psi((n_samples - np.arange(1, nvar + 1)) / 2.0).sum() / 2.0


def cmi_from_cov(Cs, d1, d2, n_samples, biascorrect=True):
    """I(X; Y | Z) in bits from covariances Cs (n, d1 + d2 + 1, d1 + d2 + 1) ordered
    [X (d1), Y (d2), Z (1)], as ``gcmi.cmi_ggg`` (Gaussian entropies, gcmi bias
    correction). NaN where a sub-covariance is not positive definite."""
    Cs = np.asarray(Cs, dtype=np.float64)
    x = list(range(d1))
    y = list(range(d1, d1 + d2))
    z = [d1 + d2]
    h = {}
    for name, idx in (("z", z), ("xz", x + z), ("yz", y + z), ("xyz", x + y + z)):
        h[name] = 0.5 * _logdet_sub(Cs, idx)
        if biascorrect:
            h[name] = h[name] - _bias(len(idx), float(n_samples))
    return (h["xz"] + h["yz"] - h["xyz"] - h["z"]) / np.log(2.0)


def compute_pid(F, node_slices, T, pairs, progress=None, cancel=None, pid=True, cmi=False, **_unused):
    """Compute PID atoms for many (i, j, k) triplets with the neural PID.

    pid / cmi : which measures to compute. With pid=False the atoms and JMI are 0 and the
                neural networks are not run; with cmi=True ``cmi`` holds I(i; j | k).

    F           : (K, n_cols) copula-normalised source matrix
    node_slices : list of (start, stop) column ranges for every node in F (1 or 2 columns)
    T           : (K, n_targets) copula-normalised targets (univariate each)
    pairs       : (n, 3) int array of (node_i, node_j, target_k)
    (``n_mc``, ``seed``, ``n_jobs`` of the former Monte Carlo path are accepted and ignored.)
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 3)
    n = len(pairs)
    K = F.shape[0]
    atoms = np.full((n, 4), np.nan) if pid else np.zeros((n, 4))
    cm = np.full(n, np.nan) if cmi else None
    if n == 0:
        return PIDResult(atoms.reshape(0, 4), np.zeros(0), np.zeros(0, dtype=np.int8),
                         cmi=np.zeros(0) if cmi else None)
    starts = np.array([s for s, _ in node_slices])
    dims = np.array([e - s for s, e in node_slices])
    d_i, d_j = dims[pairs[:, 0]], dims[pairs[:, 1]]
    est_flag = (10 * d_i + d_j).astype(np.int8)
    bad_sizes = sorted({(int(a), int(b)) for a, b in zip(d_i, d_j)} - set(SUPPORTED))
    if bad_sizes:
        raise ValueError(f"No neural PID for source sizes {bad_sizes}; sources must have 1 or 2 variables.")

    done = 0
    for d1, d2 in SUPPORTED:
        idx = np.flatnonzero((d_i == d1) & (d_j == d2))
        if not len(idx):
            continue
        d = d1 + d2 + 1
        # columns of each triplet: source i, source j, target
        cols_i = starts[pairs[idx, 0]][:, None] + np.arange(d1)[None, :]
        cols_j = starts[pairs[idx, 1]][:, None] + np.arange(d2)[None, :]
        tk = pairs[idx, 2]
        chunk = max(1, int(4e7 // (K * d)))          # bounds memory: K x chunk x d values
        for s0 in range(0, len(idx), chunk):
            if cancel and cancel():
                raise InterruptedError("PID computation cancelled")
            sl = slice(s0, s0 + chunk)
            M = np.concatenate([F[:, cols_i[sl]], F[:, cols_j[sl]], T[:, tk[sl]][:, :, None]], axis=2)
            M = M - M.mean(axis=0)
            Cs = np.einsum("knd,kne->nde", M, M) / (K - 1)
            if pid:
                atoms[idx[sl]] = pid_batch(Cs, (d1, d2))["atoms"]
            if cmi:
                cm[idx[sl]] = cmi_from_cov(Cs, d1, d2, K)
            done += len(Cs)
            if progress:
                progress(done, n)

    bad = ~np.isfinite(atoms)
    bad_row = bad.any(axis=1)
    atoms[bad] = 0.0
    if cmi:
        bad_c = ~np.isfinite(cm)
        bad_row = bad_row | bad_c
        cm[bad_c] = 0.0
    jmi = atoms.sum(axis=1)
    return PIDResult(atoms, jmi, est_flag, int(bad_row.sum()), cmi=cm)
