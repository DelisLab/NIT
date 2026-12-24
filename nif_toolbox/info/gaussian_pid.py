"""Exact Gaussian PID with the I_ccs redundancy measure (Ince, 2017).

Port of Muscle_PID: ``Gaussian_PID.m``, ``lattice2d.m``, ``calc_pi_mvn.m``,
``Iccs_mvn_P2.m`` and ``logmvnpdf.m``. Supports multivariate sources (e.g. a
2-D phase source [cos, sin]) and a univariate (or multivariate) target.
All values are in bits.

Lattice for two sources (Williams & Beer):
    {1}{2} -> redundancy, {1} -> unique 1, {2} -> unique 2, {12} -> synergy
"""
from __future__ import annotations

import numpy as np


LN2 = np.log(2.0)


def _copnorm_cols(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    from .pid import copnorm_auto   # local import: pid imports this module
    return copnorm_auto(x.T).T  # tie-aware if < 90% unique values


def _chol(C):
    return np.linalg.cholesky(C)  # lower triangular


def _half_logdet(C):
    return np.sum(np.log(np.diag(_chol(C))))


def _logmvnpdf(x, mu, Sigma):
    """Log density of x (n, D) under N(mu, Sigma); mu is (n, D) or (D,)."""
    D = x.shape[1]
    L = _chol(Sigma)
    xc = x - mu
    sol = np.linalg.solve(L, xc.T)  # L^{-1} xc'
    term1 = -0.5 * np.sum(sol * sol, axis=0)
    return term1 - 0.5 * D * np.log(2 * np.pi) - np.sum(np.log(np.diag(L)))


def mi_from_cov(C, a_idx, s_idx):
    """Closed-form I(A;S) in bits from a joint covariance (Iccs_mvn_P2, NA==1)."""
    a_idx = np.asarray(a_idx)
    s_idx = np.asarray(s_idx)
    as_idx = np.concatenate([a_idx, s_idx])
    HA = _half_logdet(C[np.ix_(a_idx, a_idx)])
    HS = _half_logdet(C[np.ix_(s_idx, s_idx)])
    HAS = _half_logdet(C[np.ix_(as_idx, as_idx)])
    return (HA + HS - HAS) / LN2


def iccs_redundancy(C, idx1, idx2, s_idx, n_mc=100_000, rng=None):
    """I_ccs redundancy between two sources about S (Monte-Carlo, pairwise maxent P2)."""
    rng = np.random.default_rng(rng)
    idx1, idx2, s_idx = (np.asarray(i) for i in (idx1, idx2, s_idx))
    a12 = np.concatenate([idx1, idx2])
    full = np.concatenate([a12, s_idx])
    Cf = C[np.ix_(full, full)]
    n1, n2, ns = len(idx1), len(idx2), len(s_idx)
    i1 = np.arange(n1)
    i2 = np.arange(n1, n1 + n2)
    i12 = np.arange(n1 + n2)
    isx = np.arange(n1 + n2, n1 + n2 + ns)

    Cs = Cf[np.ix_(isx, isx)]
    Cs_pinv = np.linalg.pinv(Cs)

    def conditional(ia):
        Ca = Cf[np.ix_(ia, ia)]
        Caoff = Cf[np.ix_(ia, isx)]
        M = Caoff @ Cs_pinv
        Cacs = Ca - M @ Cf[np.ix_(isx, ia)]
        return Ca, M, Cacs

    Ca1, M1, C1cs = conditional(i1)
    Ca2, M2, C2cs = conditional(i2)
    C12, M12, C12cs = conditional(i12)

    # sample from the full joint Gaussian
    L = _chol(Cf)
    mcx = rng.standard_normal((n_mc, Cf.shape[0])) @ L.T
    s = mcx[:, isx]

    px = _logmvnpdf(mcx[:, i1], np.zeros(n1), Ca1)
    pxcs = _logmvnpdf(mcx[:, i1], s @ M1.T, C1cs)
    py = _logmvnpdf(mcx[:, i2], np.zeros(n2), Ca2)
    pycs = _logmvnpdf(mcx[:, i2], s @ M2.T, C2cs)
    pxy = _logmvnpdf(mcx[:, i12], np.zeros(n1 + n2), C12)
    pxycs = _logmvnpdf(mcx[:, i12], s @ M12.T, C12cs)

    dhx = pxcs - px
    dhy = pycs - py
    dhxy = pxycs - pxy
    lnii = dhx + dhy - dhxy
    sx = np.sign(dhx)
    keep = (sx == np.sign(lnii)) & (sx == np.sign(dhy)) & (sx == np.sign(dhxy))
    lnii = np.where(keep, lnii, 0.0)
    return np.nanmean(lnii) / LN2


def pid_from_cov(C, sizes, n_mc=100_000, rng=None):
    """PID atoms [R, U1, U2, S] from a joint covariance ordered [src1, src2, target].

    sizes : (d1, d2, dt)
    """
    d1, d2, dt = sizes
    if C.shape[0] != d1 + d2 + dt:
        raise ValueError("wrong number of variables specified")
    idx1 = np.arange(d1)
    idx2 = np.arange(d1, d1 + d2)
    s_idx = np.arange(d1 + d2, d1 + d2 + dt)

    I1 = mi_from_cov(C, idx1, s_idx)
    I2 = mi_from_cov(C, idx2, s_idx)
    I12 = mi_from_cov(C, np.concatenate([idx1, idx2]), s_idx)
    red = iccs_redundancy(C, idx1, idx2, s_idx, n_mc=n_mc, rng=rng)

    # Williams & Beer summation on the 2-source lattice (calc_pi_mvn.m)
    R = red
    U1 = I1 - R
    U2 = I2 - R
    S = I12 - R - U1 - U2
    return np.array([R, U1, U2, S])


def gaussian_pid(Y, Z, X, n_mc=100_000, rng=None):
    """Port of Gaussian_PID.m: sources Y, Z (possibly multivariate), target X.

    Returns (R, S, UY, UZ) in bits, matching the MATLAB output order.
    """
    y = _copnorm_cols(Y)
    z = _copnorm_cols(Z)
    x = _copnorm_cols(X)
    n = x.shape[0]
    xyz = np.hstack([y, z, x])
    C = (xyz.T @ xyz) / (n - 1)
    R, U1, U2, S = pid_from_cov(C, (y.shape[1], z.shape[1], x.shape[1]), n_mc=n_mc, rng=rng)
    return R, S, U1, U2
