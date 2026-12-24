"""Synthetic signal/task/clinical data for demos and tests.

Extends Muscle_PID ``simulate_emg_data.m``. Muscles share task encoding
(redundancy) and correlated noise. Two participant groups differ in how
strongly a subset of muscles encodes the task, and a clinical score tracks
group membership.
"""
from __future__ import annotations

import numpy as np


def simulate_participant(n_muscles=6, n_trials=30, n_samples=400, fs=1000.0, group=0, rng=None):
    rng = np.random.default_rng(rng)
    t = np.arange(n_samples) / fs
    emg, task = [], []
    freqs = rng.uniform(20, 150, size=(n_muscles, 25))
    for k in range(n_trials):
        # continuous task parameter: smooth force-like profile, varies across trials
        amp = rng.uniform(0.5, 1.5)
        phase = rng.uniform(0, 2 * np.pi)
        tau = amp * (1 + np.sin(2 * np.pi * 1.5 * t + phase)) / 2 + 0.05 * rng.standard_normal(n_samples)
        common = rng.standard_normal(n_samples)
        X = np.zeros((n_samples, n_muscles))
        for m in range(n_muscles):
            carrier = np.sin(2 * np.pi * freqs[m][:, None] * t[None, :] + rng.uniform(0, 6.28, (25, 1))).sum(0)
            carrier = carrier / np.abs(carrier).max()
            if group == 0:
                gain = 1.0 if m < n_muscles // 2 else 0.2
            else:
                gain = 0.2 if m < n_muscles // 2 else 1.0
            drive = 0.3 + gain * tau
            noise_corr = 0.6 if m % 2 == 0 else 0.0
            noise = noise_corr * common + np.sqrt(1 - noise_corr ** 2) * rng.standard_normal(n_samples)
            X[:, m] = carrier * drive + 0.3 * noise
        emg.append(X)
        task.append(tau[:, None])
    return emg, task


def simulate_cohort(n_participants=8, n_muscles=6, n_trials=30, n_samples=400, fs=1000.0, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.array([i % 2 for i in range(n_participants)])
    data = []
    for i, g in enumerate(groups):
        emg, task = simulate_participant(n_muscles, n_trials, n_samples, fs, g, rng.integers(1 << 31))
        data.append((emg, task))
    clinical = groups * 10 + rng.normal(0, 2, n_participants) + 20
    names = [f"Ch{m + 1}" for m in range(n_muscles)]
    return data, clinical, groups, names


def write_demo_files(folder, **kw):
    """Write a demo cohort as CSV files (one signal + one task file per participant)."""
    from pathlib import Path
    import pandas as pd
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data, clinical, groups, names = simulate_cohort(**kw)
    paths = []
    for i, (emg, task) in enumerate(data):
        e = pd.DataFrame(np.vstack(emg), columns=names)
        tsk = pd.DataFrame(np.vstack(task), columns=["Force"])
        ep, tp = folder / f"P{i + 1:02d}_emg.csv", folder / f"P{i + 1:02d}_task.csv"
        e.to_csv(ep, index=False)
        tsk.to_csv(tp, index=False)
        paths.append((ep, tp))
    cp = folder / "clinical.csv"
    pd.DataFrame({"ClinicalScore": clinical}).to_csv(cp, index=False)
    return paths, cp, len(data[0][0][0]), groups   # samples per trial
