"""Space-by-time functional networks (Muscle_PID ``SpaceTime_EMG_PID.m``, EMG2Task).

Input tensor [T x cols x trials]. For every spatial edge (i, j) of a network
(feature a of channel i, feature b of channel j) and time pair (t1, t2)
(t1 < t2, followed by same-timepoint pairs t1 == t2):

    sources : feature a of channel i at t1, feature b of channel j at t2   (samples = trials)
    target  : task parameter c at t2

and/or the task-irrelevant coupling I(source at t1; source at t2 | task c at t2)
(Gaussian-copula CMI with the gcmi functions, gccmi_ccc or gccmi_ccd for a discrete task
(info/cmi.py); EMG2Task ``SpaceTime_II_Continuous.m`` ST_COND; there the
task is taken at t1 for pairs of different time points, here at t2 as for the PID,
so the two kinds of network describe the same triplets).

Spatial networks (one per time pair and task) and temporal networks (one per
node pair and task; diagonal = same-timepoint pairs) are percolation-
thresholded separately. The space-time heuristic (EMG2Task ``SpaceTime_II.m``)
keeps a value only if it survives both, so the two views are congruent.

Bug fixed (unless ``matlab_compat``): the MATLAB temporal loop indexes
``R(ii, ...)`` without the task index, so every task used task 1's temporal
networks.
"""
from __future__ import annotations

import numpy as np

from ..info.pid import copnorm_columns
from ..networks.thresholding import percolation_threshold
from .spatial_pid import pid_and_cmi
from .common import (CMI_INDEX, QUANTITY_KEYS, combos, nan_to_zero, needs_cmi, needs_pid,  # noqa: F401
                     square_to_vec, vec_to_square)


def time_pairs(T):
    return np.vstack([combos(T), np.column_stack([np.arange(T), np.arange(T)])])


def spacetime_pid_participant(fs, networks, layout, task_idx, cfg, progress=None, cancel=None, log=None):
    """Raw space-time PID and/or CMI for one participant (which ones: ``cfg.models``).

    Returns raw [G, C, n_tp, E, 5] (R, UY, UZ, S, CMI; quantities not computed are 0),
    jmi [G, C, n_tp, E].
    """
    X, Y = fs.tensor()                       # [T, cols, K], [T, P, K]
    if Y is None:
        raise ValueError("PID needs task parameters for every participant")
    T, ncols, K = X.shape
    Y = Y[:, task_idx, :]
    C = Y.shape[1]
    F = copnorm_columns(X.transpose(2, 0, 1).reshape(K, T * ncols))   # col = t*ncols + c
    Tm = copnorm_columns(Y.transpose(2, 0, 1).reshape(K, T * C))      # col = t*C + c
    base = fs.slices
    n_nodes = len(base)
    slices = [(t * ncols + s, t * ncols + e) for t in range(T) for (s, e) in base]  # id = t*n_nodes + node

    tp = time_pairs(T)
    G, Ntp, Nsp = len(networks), len(tp), layout.E

    trip, where = [], []
    for g, net in enumerate(networks):
        sp_idx = net.compute[:, 0]
        a_nodes = net.compute[:, 1]
        b_nodes = net.compute[:, 2]
        for c in range(C):
            for k, (t1, t2) in enumerate(tp):
                trip.append(np.column_stack([t1 * n_nodes + a_nodes, t2 * n_nodes + b_nodes,
                                             np.full(len(sp_idx), t2 * C + c)]))
                where.append(np.column_stack([np.full(len(sp_idx), g), np.full(len(sp_idx), c),
                                              np.full(len(sp_idx), k), sp_idx]))
    trip = np.vstack(trip)
    where = np.vstack(where)
    Xr = X.transpose(2, 0, 1).reshape(K, T * ncols)                  # raw, for the gcmi CMI
    Yr = Y.transpose(2, 0, 1).reshape(K, T * C)
    disc = {i for i in task_idx if fs.task_discrete(i)}
    res = pid_and_cmi(F, Xr, slices, Tm, Yr, trip, [task_idx[c] in disc for _ in range(T) for c in range(C)],
                      cfg, progress, cancel)
    if res.n_zeroed and log:
        log(f"  {res.n_zeroed} estimate(s) failed or non-finite and were set to 0")
    raw = np.zeros((G, C, Ntp, Nsp, len(QUANTITY_KEYS)))
    jmi = np.zeros((G, C, Ntp, Nsp))
    raw[where[:, 0], where[:, 1], where[:, 2], where[:, 3], :4] = res.atoms
    if res.cmi is not None:
        raw[where[:, 0], where[:, 1], where[:, 2], where[:, 3], CMI_INDEX] = res.cmi
    jmi[where[:, 0], where[:, 1], where[:, 2], where[:, 3]] = res.jmi
    return raw, jmi, res


def temporal_square(v_tp, T):
    """Time-pair vector (pairs then same-t) -> T x T matrix with diagonal."""
    n_off = T * (T - 1) // 2
    return vec_to_square(v_tp[:n_off], T, diag=v_tp[n_off:])


def temporal_vec(A):
    return np.concatenate([square_to_vec(A), np.diag(A)])


def threshold_spacetime(raw, layout, T, matlab_compat=False, cancel=None, channels=None):
    """Spatial + temporal percolation and the space-time heuristic.

    raw : [G, C, n_tp, n_sp, Q]; channels: quantities to threshold (default all, others stay 0)
    Returns
      st      : [G, C, n_tp, n_sp, Q] values surviving both thresholds (unnormalised)
      sp_thr  : [G, C, n_tp, n_sp, Q] spatially thresholded layers
      tm_thr  : [G, C, n_tp, n_sp, Q] temporally thresholded layers
    """
    raw = nan_to_zero(raw)
    G, C, Ntp, Nsp, A = raw.shape
    sp_thr = np.zeros_like(raw)
    tm_thr = np.zeros_like(raw)
    for g in range(G):
        for c in range(C):
            if cancel and cancel():
                raise InterruptedError("cancelled")
            for a in (range(A) if channels is None else channels):
                for k in range(Ntp):
                    M = layout.to_square(raw[g, c, k, :, a])
                    Mt, _ = percolation_threshold(M)
                    sp_thr[g, c, k, :, a] = layout.to_vec(Mt)
                c_src = 0 if matlab_compat else c
                for i in range(Nsp):
                    M = temporal_square(raw[g, c_src, :, i, a], T)
                    Mt, _ = percolation_threshold(M)
                    tm_thr[g, c, :, i, a] = temporal_vec(Mt)
    keep = (sp_thr > 0) & (tm_thr > 0) & (sp_thr == tm_thr)
    st = np.where(keep, sp_thr, 0.0)
    return st, sp_thr, tm_thr
