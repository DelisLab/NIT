"""Seed-free p-values for the [1, 1, 1] neural PID (NICF mRMR).

Same atom-specific null distributions as ``npid/neural_pid_111.py`` (null="atom"),
but each is evaluated on fixed quasi-random points instead of random draws:

- conditional nulls (U1, U2, S): the only random quantity is the partial correlation
  g, g^2 ~ Beta(1/2, (N-3)/2) with a random sign -> midpoint quantiles of g;
- marginal nulls (R): Wishart(N-1, Sigma0), Bartlett decomposition -> 6-D Sobol points.

Every pair uses the same points, so a p-value depends only on the pair's own
correlations and N: not on a seed, the batch, or the order of pairs or features.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.special import betaincinv, gammaincinv, ndtri
from scipy.stats import qmc


@lru_cache(maxsize=8)
def _partial_corr_points(n, m):
    """m midpoint quantiles of the null partial correlation (both signs)."""
    v = 2 * (np.arange(m) + 0.5) / m - 1              # sign and |g| quantile
    return np.sign(v) * np.sqrt(betaincinv(0.5, (max(n, 4.0) - 3.0) / 2.0, np.abs(v)))


def _pow2(m):
    return 2 ** int(np.ceil(np.log2(max(2, m))))


def _n_points(n_points):
    """Number of null points used: as asked (at least 2)."""
    return max(2, int(n_points))


@lru_cache(maxsize=8)
def _bartlett_points(n, m):
    """m lower-triangular Bartlett factors of Wishart(n-1, I_3): the first m points of a Sobol
    sequence (any m; a power of 2 is perfectly balanced)."""
    M = _pow2(m)
    u = qmc.Sobol(6, scramble=False).random(M) + 0.5 / M       # inside (0, 1)
    # SciPy only prints an ignored exception when its Sobol table is missing (frozen builds)
    if np.any(np.abs(u.mean(0) - 0.5) > 1.0 / M) or len(np.unique(u[:, 5])) != M:
        raise RuntimeError("Sobol points are invalid: SciPy's Sobol table is missing.")
    u = u[:m]
    df = max(n, 4.0) - 1.0
    A = np.zeros((m, 3, 3))
    A[:, 1, 0], A[:, 2, 0], A[:, 2, 1] = ndtri(u[:, 0]), ndtri(u[:, 1]), ndtri(u[:, 2])
    for i in range(3):
        A[:, i, i] = np.sqrt(2.0 * gammaincinv((df - i) / 2.0, u[:, 3 + i]))
    return A


def _marginal(r12, keep, n, m, cols=None):
    """H0: source 1 uncorrelated with T. keep = r(source 2, T). Returns r12, r1t, r2t (k, m),
    or (k, len(cols)) for the null points `cols` only."""
    lim = np.sqrt(np.maximum(0.999 - r12 ** 2, 0.0))
    keep = np.clip(keep, -lim, lim)
    S = np.zeros((len(r12), 3, 3))
    S[:, [0, 1, 2], [0, 1, 2]] = 1.0
    S[:, 0, 1] = S[:, 1, 0] = r12
    S[:, 1, 2] = S[:, 2, 1] = keep
    A = _bartlett_points(n, m)
    LA = np.einsum("kij,mjl->kmil", np.linalg.cholesky(S), A if cols is None else A[cols])
    W = LA @ np.swapaxes(LA, -1, -2)
    s = np.sqrt(np.einsum("...ii->...i", W))
    return (W[..., 0, 1] / (s[..., 0] * s[..., 1]), W[..., 0, 2] / (s[..., 0] * s[..., 2]),
            W[..., 1, 2] / (s[..., 1] * s[..., 2]))


def _conditional(r12, other, n, m, cols=None):
    """H0: T independent of the tested source given the other. Returns r(tested, T) (k, m),
    or (k, len(cols)) for the null points `cols` only."""
    scale = np.sqrt(np.maximum(1 - r12 ** 2, 0)) * np.sqrt(np.maximum(1 - other ** 2, 0))
    g = _partial_corr_points(n, m)
    return (r12 * other)[:, None] + scale[:, None] * (g if cols is None else g[cols])


def stable_p_values(est, r12, r1t, r2t, atoms, n_samples, n_points=1024, max_rows=1_000_000):
    """p-values (k, 4) for atoms [R, U1, U2, S]; NaN where the atoms are NaN.

    est: the vendored [1, 1, 1] estimator. n_points: number of null points (smallest p-value
    1 / (n_points + 1)).
    """
    m = _n_points(n_points)
    n = float(n_samples)
    p = np.full((len(r12), 4), np.nan)
    good = np.flatnonzero(np.all(np.isfinite(atoms), axis=1))

    def pv(null, obs):
        return (1 + np.sum(null >= obs[:, None] - 1e-12, axis=1)) / (m + 1)

    step = max(1, max_rows // (2 * m))
    for i in range(0, len(good), step):
        sl = good[i:i + step]
        r, a, b, obs = r12[sl], r1t[sl], r2t[sl], atoms[sl]
        rr = np.broadcast_to(r[:, None], (len(sl), m))
        # the tested source comes first in every ensemble, so swapping the two sources
        # of a pair swaps U1 and U2 and leaves R and S unchanged
        ps = []
        for j, other in ((1, b), (2, a)):
            new = _conditional(r, other, n, m)
            at = est.atoms_from_correlations(rr, new, np.broadcast_to(other[:, None], new.shape))[0]
            p[sl, j] = pv(at[..., 1], obs[:, j])
            ps.append(pv(at[..., 3], obs[:, 3]))
        p[sl, 3] = np.maximum(*ps)
        p[sl, 0] = 1.0                                # a clipped R of 0 can never be significant
        pos = np.flatnonzero(obs[:, 0] > 0)
        if len(pos):
            pr = [pv(est.atoms_from_correlations(*_marginal(r[pos], o[pos], n, m))[0][..., 0], obs[pos, 0])
                  for o in (b, a)]
            p[sl[pos], 0] = np.maximum(*pr)
    return p


_BLOCK = 2_048                                # rows per thread in stable_significance
_THREADS = min(8, os.cpu_count() or 1)


@lru_cache(maxsize=8)
def _spread_order(m):
    """Bit-reversed order of 0..m-1: every prefix is spread evenly over the sorted
    partial-correlation points, so a prefix is a fair sample (m not a power of 2: the
    bit-reversed order of the next power of 2, keeping the indices below m)."""
    M = _pow2(m)
    bits = max(1, int(np.log2(M)))
    order = np.array([int(format(v, f"0{bits}b")[::-1], 2) for v in range(M)]) if M > 1 else np.arange(M)
    return order[order < m]


def _decide(ens, obs, need, m, alpha, order, chunk):
    """Sequential count of null values >= obs, stopping an atom once its decision p < alpha
    is fixed. obs, need: (k, A). ens(rows, cols) -> null atoms (len(rows), len(cols), A).

    p = (1 + count) / (m + 1) can only grow as points are added, and can grow by at most the
    points left, so the decision is fixed once (1 + count) / (m + 1) >= alpha (not
    significant) or (1 + count + left) / (m + 1) < alpha (significant). The result is the
    same as counting over all m points."""
    k, A = obs.shape
    cnt = np.zeros((k, A), dtype=np.int64)
    done = ~need
    sig = np.zeros((k, A), dtype=bool)
    s, size = 0, chunk
    while s < m:
        rows = np.flatnonzero(~done.all(axis=1))
        if not len(rows):
            break
        cols = order[s:s + size]
        null = ens(rows, cols)
        cnt[rows] += np.sum(null >= obs[rows][:, None, :] - 1e-12, axis=1)
        s += len(cols)
        if s > chunk:                       # chunks c, c, 2c, 4c, ...: most atoms stop early
            size *= 2
        left = m - s
        no = (1 + cnt) / (m + 1) >= alpha
        yes = (1 + cnt + left) / (m + 1) < alpha
        sig |= ~done & yes
        done |= no | yes
    return sig & need


def stable_significance(est, r12, r1t, r2t, atoms, n_samples, alpha, n_points=1024, chunk=128,
                        max_rows=1_000_000):
    """Significance (k, 4) bool, identical to ``stable_p_values(...) < alpha`` (False where
    the atoms are NaN), but faster: each atom is tested on the null points in chunks and
    stops as soon as its decision can no longer change, and the second null of R and S is
    evaluated only where the first one was significant. The p-values themselves are not
    returned (an atom that stops early has only a bound on its p-value)."""
    m = _n_points(n_points)
    n = float(n_samples)
    chunk = max(1, min(int(chunk), m))
    sig = np.zeros((len(r12), 4), dtype=bool)
    good = np.flatnonzero(np.all(np.isfinite(atoms), axis=1))
    order_c = _spread_order(m)                 # partial-correlation points are sorted
    order_w = np.arange(m)                     # Sobol prefixes are already balanced
    step = max(1, max_rows // chunk)

    def atoms_of(r12_, r1t_, r2t_):
        """est.atoms_from_correlations split into row blocks run in parallel threads (the
        estimator only uses threads above 8,192 rows); each row is computed on its own,
        so the split does not change any value."""
        shape = np.broadcast_shapes(np.shape(r12_), np.shape(r1t_), np.shape(r2t_))
        x = [np.broadcast_to(v, shape).ravel() for v in (r12_, r1t_, r2t_)]
        blocks = [slice(i, i + _BLOCK) for i in range(0, len(x[0]), _BLOCK)]
        if len(blocks) == 1:
            out = est.atoms_from_correlations(*x)[0]
        else:
            with ThreadPoolExecutor(_THREADS) as pool:
                out = np.concatenate(list(pool.map(lambda b: est.atoms_from_correlations(*(v[b] for v in x))[0],
                                                   blocks)))
        return out.reshape(*shape, 4)

    def cond(r, other):                        # tested source first: U(tested) at 1, S at 3
        def ens(rows, cols):
            new = _conditional(r[rows], other[rows], n, m, cols)
            rr = np.broadcast_to(r[rows][:, None], new.shape)
            oo = np.broadcast_to(other[rows][:, None], new.shape)
            return atoms_of(rr, new, oo)[..., [1, 3]]
        return ens

    def marg(r, keep):
        def ens(rows, cols):
            return atoms_of(*_marginal(r[rows], keep[rows], n, m, cols))[..., [0]]
        return ens

    for i in range(0, len(good), step):
        sl = good[i:i + step]
        r, a, b, obs = r12[sl], r1t[sl], r2t[sl], atoms[sl]
        k = len(sl)
        everything = np.ones((k, 2), dtype=bool)
        s1 = _decide(cond(r, b), obs[:, [1, 3]], everything, m, alpha, order_c, chunk)
        s2 = _decide(cond(r, a), obs[:, [2, 3]], np.column_stack([np.ones(k, bool), s1[:, 1]]),
                     m, alpha, order_c, chunk)
        sig[sl, 1], sig[sl, 2], sig[sl, 3] = s1[:, 0], s2[:, 0], s1[:, 1] & s2[:, 1]
        pos = obs[:, 0] > 0                    # a clipped R of 0 is never significant
        r1 = _decide(marg(r, b), obs[:, [0]], pos[:, None], m, alpha, order_w, chunk)
        r2 = _decide(marg(r, a), obs[:, [0]], r1, m, alpha, order_w, chunk)
        sig[sl, 0] = r2[:, 0]
    return sig
