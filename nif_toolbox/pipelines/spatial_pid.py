"""Spatial functional networks (Muscle_PID ``example_code.m``; iScience 2024).

For every participant, task parameter and network (feature combination), PID
is computed for every edge over all samples (timepoints x trials pooled), and/or
the task-irrelevant coupling I(x; y | task) (Gaussian-copula CMI; O'Reilly & Delis,
eLife 2024), with the gcmi functions (gccmi_ccc, or gccmi_ccd for a discrete task;
info/cmi.py). Each quantity (R, UY, UZ, S, CMI) gives an adjacency matrix that is
sparsified by modified percolation. No significance masking is applied.
"""
from __future__ import annotations

import numpy as np

from ..info.cmi import compute_cmi
from ..info.pid import compute_pid, copnorm_columns
from ..networks.thresholding import percolation_threshold
from ..info.pid import PIDResult
from .common import ATOM_KEYS, CMI_INDEX, QUANTITY_KEYS, nan_to_zero, needs_cmi, needs_pid


def pid_and_cmi(F, X, slices, T, Y, trip, discrete, cfg, progress=None, cancel=None):
    """PID atoms (neural PID on the copula-normalised F, T) and/or the CMI (gcmi on the raw
    sources X and task Y; info/cmi.py) of every triplet. ``res.cmi_repeated`` is True if
    gcmi would warn about more than 10% repeated values."""
    pid, cmi = needs_pid(cfg.models), needs_cmi(cfg.models)
    n = len(trip)

    def part(i):                    # one progress bar over both measures
        if not progress or not (pid and cmi):
            return progress
        return lambda d, m: progress(i * m + d, 2 * m)
    if pid:
        res = compute_pid(F, slices, T, trip, progress=part(0), cancel=cancel, pid=True, cmi=False)
    else:
        res = PIDResult(np.zeros((n, 4)), np.zeros(n), np.zeros(n, dtype=np.int8))
    res.cmi_repeated = False
    if cmi:
        res.cmi, bad, res.cmi_repeated = compute_cmi(X, slices, Y, trip, discrete, progress=part(1), cancel=cancel)
        res.n_zeroed += bad
    return res


def spatial_pid_participant(fs, networks, layout, task_idx, cfg, progress=None, cancel=None, log=None):
    """Raw PID and/or CMI for one participant (which ones: ``cfg.models``).

    Returns raw [G, C, E, 5] (R, UY, UZ, S, CMI; quantities not computed are 0) and
    jmi [G, C, E] over the layout's edges.
    """
    X, Y = fs.stacked()
    if Y is None:
        raise ValueError("PID needs task parameters for every participant")
    F = copnorm_columns(X)
    T = copnorm_columns(Y[:, task_idx])
    slices = fs.slices
    G, C, Np = len(networks), len(task_idx), layout.E

    trip, where = [], []
    for g, net in enumerate(networks):
        for c in range(C):
            for e, a, b in net.compute:
                trip.append((a, b, c))
                where.append((g, c, e))
    disc = {i for i in task_idx if fs.task_discrete(i)}
    res = pid_and_cmi(F, X, slices, T, Y[:, task_idx], np.array(trip), [t in disc for t in task_idx],
                      cfg, progress, cancel)
    if res.n_zeroed and log:
        log(f"  {res.n_zeroed} estimate(s) failed or non-finite and were set to 0")
    raw = np.zeros((G, C, Np, len(QUANTITY_KEYS)))
    jmi = np.zeros((G, C, Np))
    w = np.array(where)
    if len(w):
        raw[w[:, 0], w[:, 1], w[:, 2], :4] = res.atoms
        jmi[w[:, 0], w[:, 1], w[:, 2]] = res.jmi
        if res.cmi is not None:
            raw[w[:, 0], w[:, 1], w[:, 2], CMI_INDEX] = res.cmi
    return raw, jmi, res


def threshold_spatial(raw, layout, channels=None):
    """Percolation-threshold every (network, task, quantity) layer.

    raw : [G, C, E, Q]  ->  thr (same shape), thresholds [G, C, Q]
    channels : quantities to threshold (default all); the others stay 0.
    """
    G, C, Np, A = raw.shape
    thr = np.zeros_like(raw)
    th = np.zeros((G, C, A))
    for g in range(G):
        for c in range(C):
            for a in (range(A) if channels is None else channels):
                M = layout.to_square(nan_to_zero(raw[g, c, :, a]))
                Mt, t = percolation_threshold(M)
                thr[g, c, :, a] = layout.to_vec(Mt)
                th[g, c, a] = t
    return thr, th


def jmi_normalise(thr, jmi):
    """Thresholded atoms / joint MI (per pair); 0/0 and NaN -> 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = thr / jmi[..., None]
    out[~np.isfinite(out)] = 0.0
    out[out < 0] = 0.0
    return out


__all__ = ["spatial_pid_participant", "threshold_spatial", "jmi_normalise", "ATOM_KEYS"]
