"""Neural PID estimators (https://github.com/Davidoreilly12/neural-PID), by source sizes.

Two sources and a scalar target, varsizes [d1, d2, 1]:

    [1, 1, 1]  scalar sources                         -> npid/neural_pid_111.py
    [1, 2, 1]  scalar + 2-variable source             -> npid/neural_pid_121.py
    [2, 1, 1]  2-variable + scalar (sources swapped)  -> npid/neural_pid_121.py
    [2, 2, 1]  two 2-variable sources (e.g. phases)   -> npid/neural_pid_221.py

Each network predicts only the CCS redundancy as a fraction of the joint MI; the MI
terms are closed-form and the atoms follow from the Williams-Beer lattice
(``calc_pi_mvn``, forcenn on R, U1, U2). Together they replace the Monte Carlo
exact Gaussian PID. The repo modules are vendored unchanged in ``npid/``.

Significance (used only by NICF mRMR): atom-specific permutation nulls by default
(``null="atom"``), or the global null (``null="global"``).

This wrapper only
- loads each model once (``resources/neural_pid*``),
- re-seeds the null RNG on every call (``seed``), so results do not depend on
  call history (a call matches a freshly loaded repo estimator with that seed),
- marks degenerate matrices (zero variance, collinear variables, not positive
  definite) as NaN instead of letting one of them fail a whole batch.
"""
from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

from ..resources import resource_path
from .npid import neural_pid_111 as _m111
from .npid import neural_pid_121 as _m121
from .npid import neural_pid_221 as _m221

ATOM_NAMES = ("R", "U1", "U2", "S")
N_NULL_DEFAULT = 1000
SUPPORTED = ((1, 1), (1, 2), (2, 1), (2, 2))
MIN_EIG = 1e-10


@lru_cache(maxsize=None)
def _estimator(d1, d2):
    if (d1, d2) == (1, 1):
        return _m111.NeuralPIDEstimator.load(resource_path("neural_pid"), n_null=N_NULL_DEFAULT)
    if (d1, d2) == (1, 2):
        return _m121.NeuralPID121Estimator.load(resource_path("neural_pid_121"), n_null=N_NULL_DEFAULT)
    if (d1, d2) == (2, 1):
        return _m121.NeuralPID211Estimator.load(resource_path("neural_pid_121"), n_null=N_NULL_DEFAULT)
    if (d1, d2) == (2, 2):
        return _m221.NeuralPID221Estimator.load(resource_path("neural_pid_221"), n_null=N_NULL_DEFAULT)
    raise ValueError(f"No neural PID for source sizes [{d1}, {d2}, 1]; supported: "
                     + ", ".join(f"[{a}, {b}, 1]" for a, b in SUPPORTED))


def _seed(est, seed):
    target = est.__dict__.get("inner", est)       # [2,1,1] wraps the [1,2,1] estimator
    target.rng = np.random.default_rng(seed)


def valid_matrices(Cs):
    """Rows whose correlation matrix is finite and positive definite."""
    Cs = np.asarray(Cs, dtype=np.float64)
    d = np.einsum("kii->ki", Cs)
    ok = np.all(np.isfinite(Cs), axis=(1, 2)) & np.all(d > 0, axis=1)
    if ok.any():
        s = np.sqrt(np.where(d > 0, d, 1.0))
        R = Cs / (s[:, :, None] * s[:, None, :])
        R = np.where(np.isfinite(R), R, 0.0)
        ok &= np.linalg.eigvalsh(R)[:, 0] > MIN_EIG
    return ok


def pid_batch(Cs, varsizes, n_samples=None, n_null=0, seed=0, null="atom", forcenn=True):
    """PID atoms for k covariance matrices ordered [source 1, source 2, target].

    Cs       : (k, d, d), d = d1 + d2 + 1
    varsizes : (d1, d2) or (d1, d2, 1)
    n_null   : > 0 (with n_samples) adds p_values, null_mu, null_sigma, p_jmi.
    Returns a dict of arrays; degenerate rows are NaN.
    """
    d1, d2 = int(varsizes[0]), int(varsizes[1])
    if len(varsizes) > 2 and int(varsizes[2]) != 1:
        raise ValueError("The neural PID needs a scalar target.")
    est = _estimator(d1, d2)
    Cs = np.asarray(Cs, dtype=np.float64).reshape(-1, d1 + d2 + 1, d1 + d2 + 1)
    k = len(Cs)
    ok = valid_matrices(Cs)
    test = bool(n_null) and n_samples is not None
    keys = ["atoms", "atoms_raw", "mi_source1", "mi_source2", "jmi"]
    if test:
        keys += ["p_values", "null_mu", "null_sigma", "p_jmi"]
    out = {key: np.full((k, 4) if key in ("atoms", "atoms_raw", "p_values", "null_mu", "null_sigma") else k,
                        np.nan) for key in keys}
    if not ok.any():
        return out
    kw = dict(forcenn=forcenn, n_null=n_null if test else 0)
    if test:
        kw["null"] = null
        ns = np.broadcast_to(np.asarray(n_samples, dtype=np.float64), (k,))[ok]
    else:
        ns = 1.0
    _seed(est, seed)
    res = est.predict_batch(Cs[ok], ns, **kw)
    for key in keys:
        out[key][ok] = res[key]
    return out


class NeuralPID:
    """[1, 1, 1] estimator with the correlation-triplet interface used by mRMR and the tests."""

    def __init__(self, n_null=N_NULL_DEFAULT, seed=0):
        self.n_null = n_null
        self.seed = seed

    def predict_batch(self, Cs, n_samples=None, n_null=None, seed=None, null="atom", forcenn=True, **_):
        Cs = np.asarray(Cs, dtype=np.float64)
        d = Cs.shape[-1]
        if d != 3:
            raise ValueError("NeuralPID handles 3x3 matrices; use pid_batch for other source sizes.")
        n_null = self.n_null if n_null is None else n_null
        out = pid_batch(Cs.reshape(-1, 3, 3), (1, 1), n_samples, n_null, self.seed if seed is None else seed,
                        null, forcenn)
        if "p_values" in out:
            out["significant_atoms"] = np.where(out["p_values"] < 0.05, out["atoms"], 0.0)
        return out

    def predict_from_covariance(self, C, n_samples=None, **kw):
        res = self.predict_batch(np.asarray(C)[None], n_samples, **kw)
        return {k: v[0] for k, v in res.items()}

    def predict_from_correlations(self, r12, r1t, r2t, n_samples=None, n_null=None, seed=None,
                                  null="atom", forcenn=True, warn=True):
        r12, r1t, r2t = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (r12, r1t, r2t))
        Cs = np.empty((len(r12), 3, 3))
        Cs[:, [0, 1, 2], [0, 1, 2]] = 1.0
        Cs[:, 0, 1] = Cs[:, 1, 0] = r12
        Cs[:, 0, 2] = Cs[:, 2, 0] = r1t
        Cs[:, 1, 2] = Cs[:, 2, 1] = r2t
        if warn and len(Cs) and not valid_matrices(Cs).all():
            warnings.warn("Neural PID: correlation matrix not positive definite for some inputs (atoms NaN).")
        return self.predict_batch(Cs, n_samples, n_null, seed, null, forcenn)


def correlations_from_columns(A, B):
    """Pearson correlations between matching columns of A and B (n x k each)."""
    A = A - A.mean(0)
    B = B - B.mean(0)
    den = np.sqrt((A * A).sum(0) * (B * B).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (A * B).sum(0) / np.where(den > 0, den, 1), 0.0)


@lru_cache(maxsize=1)
def get_estimator() -> NeuralPID:
    return NeuralPID()
