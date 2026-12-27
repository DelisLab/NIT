"""Ground-truth tests on simulated data, one block per step of the toolbox.

Each test builds data whose answer is known in advance (a planted amplitude modulation, a planted phase,
a redundant or synergistic pair of channels, a time window that carries the task, participant groups that
differ in known features) and checks that the step recovers it.

    python -m pytest tests/test_simulated.py -q
"""
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nit_toolbox.io.loaders import Participant, TrialSpec, load_array, load_clinical, split_trials  # noqa: E402
from nit_toolbox.pipelines.common import PIDConfig  # noqa: E402
from nit_toolbox.pipelines.run import run_pipeline  # noqa: E402
from nit_toolbox.preprocessing.signals import Band, PreprocessConfig, preprocess  # noqa: E402

R_, UY_, UZ_, S_ = range(4)          # atom order in every raw/threshold array


# =====================================================================================
# Step 1: loading files
# =====================================================================================
def _write_all_formats(folder, data, names):
    """The same [samples x channels] array in every supported format."""
    import h5py
    import pandas as pd
    from scipy.io import savemat
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    pd.DataFrame(data, columns=names).to_csv(folder / "h.csv", index=False)
    out["csv with header"] = folder / "h.csv"
    pd.DataFrame(data).to_csv(folder / "n.csv", index=False, header=False)
    out["csv without header"] = folder / "n.csv"
    pd.DataFrame(data, columns=names).to_csv(folder / "t.tsv", index=False, sep="\t")
    out["tsv"] = folder / "t.tsv"
    np.savetxt(folder / "w.txt", data, delimiter=" ")
    out["txt whitespace"] = folder / "w.txt"
    np.savetxt(folder / "s.txt", data, delimiter=";")
    out["txt semicolon"] = folder / "s.txt"
    np.save(folder / "a.npy", data)
    out["npy"] = folder / "a.npy"
    np.savez(folder / "z.npz", emg=data, other=np.zeros(3))
    out["npz"] = folder / "z.npz"
    savemat(folder / "m5.mat", {"emg": data, "other": np.zeros(3)})
    out["mat v5"] = folder / "m5.mat"
    # MATLAB v7.3 = HDF5 with a 512-byte MATLAB header; MATLAB stores arrays column-major (transposed)
    p = folder / "m73.mat"
    with h5py.File(p, "w", userblock_size=512) as f:
        f.create_dataset("emg", data=data.T)
    with open(p, "r+b") as f:
        f.write(b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Mon Jan  1 00:00:00 2024 HDF5 schema 1.00 .".ljust(116))
        f.seek(124)
        f.write(b"\x00\x02IM")
    out["mat v7.3"] = p
    return out


def test_every_file_format_loads_the_same_array(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(50, 3))
    names = ["TA", "GM", "SOL"]
    for kind, path in _write_all_formats(tmp_path, data, names).items():
        a = load_array(path, "emg" if path.suffix in (".npz", ".mat") else None)
        assert a.data.shape == data.shape, kind
        np.testing.assert_allclose(a.data, data, rtol=1e-6, atol=1e-6, err_msg=kind)
        if kind in ("csv with header", "tsv"):
            assert a.names == names, kind


def test_trial_structures_recover_planted_trials():
    rng = np.random.default_rng(1)
    trials = [rng.normal(size=(40, 2)) + 10 * k for k in range(5)]       # trial k has mean 10k
    stacked = np.vstack(trials)
    for spec in (TrialSpec("n_trials", 5), TrialSpec("trial_length", 40)):
        got, cols = split_trials(stacked, spec)
        assert len(got) == 5 and cols == [0, 1]
        for k in range(5):
            np.testing.assert_array_equal(got[k], trials[k])
    # trial-ID column (unequal lengths, IDs not sorted): the ID column is dropped from the channels
    ids = np.repeat([7, 3, 9], [30, 45, 20])
    X = np.column_stack([rng.normal(size=(95, 2)), ids])
    got, cols = split_trials(X, TrialSpec("id_column", 2))
    assert [len(t) for t in got] == [30, 45, 20] and cols == [0, 1]
    # 3-D [time x channels x trials]
    cube = np.stack(trials, axis=2)
    got, _ = split_trials(cube, TrialSpec("single"))
    assert len(got) == 5 and np.array_equal(got[3], trials[3])
    with pytest.raises(ValueError):
        split_trials(stacked[:-1], TrialSpec("n_trials", 5))


def test_participant_load_aligns_task_per_sample_and_per_trial(tmp_path):
    import pandas as pd
    rng = np.random.default_rng(2)
    emg = rng.normal(size=(200, 3))
    pd.DataFrame(emg, columns=["A", "B", "C"]).to_csv(tmp_path / "e.csv", index=False)
    task_s = np.column_stack([np.arange(200.0), -np.arange(200.0)])
    pd.DataFrame(task_s, columns=["speed", "load"]).to_csv(tmp_path / "ts.csv", index=False)
    task_t = np.array([[1.0], [2.0], [3.0], [4.0]])                   # one value per trial
    np.save(tmp_path / "tt.npy", task_t)

    p = Participant("P", str(tmp_path / "e.csv"), str(tmp_path / "ts.csv"),
                    trial_spec=TrialSpec("n_trials", 4), task_columns=[1]).load()
    assert p.channel_names == ["A", "B", "C"] and p.task_names == ["load"]
    np.testing.assert_array_equal(p.task_trials[2][:, 0], -np.arange(100.0, 150.0))

    p = Participant("P", str(tmp_path / "e.csv"), str(tmp_path / "tt.npy"),
                    trial_spec=TrialSpec("trial_length", 50)).load()
    assert [float(t[0, 0]) for t in p.task_trials] == [1, 2, 3, 4]
    assert all(np.all(t == t[0]) and len(t) == 50 for t in p.task_trials)   # broadcast across time

    bad = Participant("P", str(tmp_path / "e.csv"), str(tmp_path / "tt.npy"), trial_spec=TrialSpec("n_trials", 5))
    with pytest.raises(ValueError):
        bad.load()


def test_clinical_file_row_or_column(tmp_path):
    y = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    np.save(tmp_path / "row.npy", y[None, :])
    np.save(tmp_path / "col.npy", np.column_stack([y, -y]))
    np.testing.assert_array_equal(load_clinical(tmp_path / "row.npy"), y)
    np.testing.assert_array_equal(load_clinical(tmp_path / "col.npy", column=1), -y)


# =====================================================================================
# Step 2: preprocessing
# =====================================================================================
FS = 1000.0


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def test_envelope_recovers_planted_amplitude_modulation():
    t = np.arange(4000) / FS
    m = 1 + 0.6 * np.sin(2 * np.pi * 2 * t)                     # planted 2 Hz modulation
    x = (m * np.sin(2 * np.pi * 150 * t))[:, None]
    core = slice(500, -500)                                      # ignore filter edge effects
    rect = preprocess([x], None, ["ch"], None, PreprocessConfig(fs=FS, lp_cutoff=10)).trials[0][:, 0]
    assert _corr(rect[core], m[core]) > 0.999
    np.testing.assert_allclose(rect[core], 2 / np.pi * m[core], rtol=0.02)    # mean of |sin| = 2/pi
    hil = preprocess([x], None, ["ch"], None,
                     PreprocessConfig(fs=FS, lp_cutoff=10, envelope_amplitude="hilbert")).trials[0][:, 0]
    np.testing.assert_allclose(hil[core], m[core], rtol=0.02)               # Hilbert amplitude = m
    raw = preprocess([x], None, ["ch"], None, PreprocessConfig(fs=FS, lp_cutoff=10, rectify=False)).trials[0][:, 0]
    assert np.abs(raw[core]).max() < 0.01                      # low-passing an unrectified 150 Hz wave removes it


def test_bands_recover_planted_amplitude_and_phase():
    t = np.arange(6000) / FS
    a10 = 1 + 0.5 * np.sin(2 * np.pi * 0.5 * t)
    a50 = 0.5 + 0.3 * np.cos(2 * np.pi * 0.7 * t)
    theta = 2 * np.pi * 10 * t + 0.8
    x = (a10 * np.cos(theta) + a50 * np.cos(2 * np.pi * 50 * t))[:, None]
    cfg = PreprocessConfig(fs=FS, mode="bands", bands=[Band("Alpha", 8, 12, True, True),
                                                       Band("Gamma", 40, 60, True, False)])
    fs = preprocess([x], None, ["ch"], None, cfg)
    assert [nd.label for nd in fs.nodes] == ["ch|Alpha-Amp", "ch|Alpha-Phase", "ch|Gamma-Amp"]
    X = fs.trials[0]
    core = slice(1000, -1000)
    np.testing.assert_allclose(X[core, 0], a10[core], rtol=0.03)
    np.testing.assert_allclose(X[core, 3], a50[core], rtol=0.05)
    est = np.angle(X[:, 1] + 1j * X[:, 2])
    err = np.angle(np.exp(1j * (est - theta)))
    assert np.abs(err[core]).max() < 0.05                         # planted phase recovered (radians)
    np.testing.assert_allclose(np.hypot(X[:, 1], X[:, 2]), 1, atol=1e-9)
    # the same with the high-pass + low-pass design and separate cos / sin features
    cfg2 = PreprocessConfig(fs=FS, mode="bands", band_filter="hp_lp", phase_2d=False,
                            bands=[Band("Alpha", 8, 12, False, True)])
    fs2 = preprocess([x], None, ["ch"], None, cfg2)
    assert [nd.kind for nd in fs2.nodes] == ["phase_cos", "phase_sin"]
    err2 = np.angle(np.exp(1j * (np.angle(fs2.trials[0][:, 0] + 1j * fs2.trials[0][:, 1]) - theta)))
    assert np.abs(err2[core]).max() < 0.1


def test_band_above_nyquist_is_skipped_with_a_warning():
    x = np.random.default_rng(0).normal(size=(500, 1))
    cfg = PreprocessConfig(fs=200, mode="bands", bands=[Band("Beta", 12, 30), Band("Gamma", 80, 120)])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fs = preprocess([x], None, ["c"], None, cfg)
    assert [nd.band for nd in fs.nodes] == ["Beta"] and any("Nyquist" in str(m.message) for m in w)


def test_alignment_normalisation_downsampling_and_channel_choice():
    rng = np.random.default_rng(4)
    trials = [rng.normal(size=(n, 3)) for n in (300, 410, 520)]             # unequal lengths
    tasks = [np.full((len(tr), 1), float(k)) for k, tr in enumerate(trials)]
    cfg = PreprocessConfig(fs=FS, mode="bands", bands=[Band("Beta", 12, 30, True, True)],
                           time_normalise=100, bin_step=10, peak_normalise=True)
    fs = preprocess(trials, tasks, ["a", "b", "c"], ["T"], cfg, channels=[2, 0])
    assert fs.muscle_names == ["c", "a"] and fs.equal_length()
    assert all(t.shape == (10, 6) for t in fs.trials)                      # 100 points / bins of 10
    assert [float(t[0, 0]) for t in fs.task_trials] == pytest.approx([0, 1, 2])   # constant task stays constant
    for s, nd in zip([sl[0] for sl in fs.slices], fs.nodes):
        if nd.kind == "phase":                                               # phase stays on the unit circle
            assert all(np.allclose(np.hypot(t[:, s], t[:, s + 1]), 1) for t in fs.trials)
    # peak normalisation (applied before alignment): amplitude peak = 1 per channel across trials
    pk = preprocess(trials, tasks, ["a", "b", "c"], ["T"], PreprocessConfig(
        fs=FS, mode="bands", bands=[Band("Beta", 12, 30, True, True)], peak_normalise=True))
    for s, nd in zip([sl[0] for sl in pk.slices], pk.nodes):
        if nd.kind == "amp":
            assert max(np.abs(t[:, s]).max() for t in pk.trials) == pytest.approx(1.0)
    ds = preprocess([trials[2]], [tasks[2]], ["a", "b", "c"], ["T"], PreprocessConfig(fs=FS, downsample_fs=250))
    assert len(ds.trials[0]) == 130 and len(ds.task_trials[0]) == 130 and ds.fs == 250


# =====================================================================================
# Step 3: functional networks (PID)
# =====================================================================================
def _planted_raw_cohort(n_participants=3, n_trials=8, n=400, seed=0):
    """5 channels, scalar Gaussian signals (no preprocessing):

    ch0 = T + noise, ch1 = T + noise    -> the pair (0, 1) is redundant about T
    ch2 = Z,         ch3 = T + Z        -> the pair (2, 3) is synergistic (ch2 cancels ch3's noise)
    ch4 = independent noise             -> carries nothing
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_participants):
        emg, task = [], []
        for _ in range(n_trials):
            T = rng.normal(size=n)
            Z = rng.normal(size=n)
            X = np.column_stack([T + 0.5 * rng.normal(size=n), T + 0.5 * rng.normal(size=n), Z, T + Z,
                                 rng.normal(size=n)])
            emg.append(X)
            task.append(T[:, None])
        out.append(preprocess(emg, task, [f"ch{i}" for i in range(5)], ["T"], PreprocessConfig(fs=FS, mode="none")))
    return out


@pytest.fixture(scope="module")
def planted_spatial():
    fsets = _planted_raw_cohort()
    return run_pipeline(fsets, ["P1", "P2", "P3"], PIDConfig(seed=0))


def test_pid_finds_planted_redundant_and_synergistic_pairs(planted_spatial):
    res = planted_spatial
    L = res.layout
    for raw in res.raw:                                     # [networks, tasks, edges, atoms]
        R = L.to_square(raw[0, 0, :, R_])
        S = L.to_square(raw[0, 0, :, S_])
        assert np.unravel_index(np.argmax(np.triu(R, 1)), R.shape) == (0, 1)
        assert np.unravel_index(np.argmax(np.triu(S, 1)), S.shape) == (2, 3)
        # ch4 is pure noise: every atom of an edge between ch4 and another noise-only source is ~0
        assert raw[0, 0, :, :].max() > 0.3
        assert L.to_square(raw[0, 0, :, R_])[2, 4] < 0.02
        # unique information: in (ch0, ch4), ch0 holds everything
        e = [k for k, (i, j) in enumerate(zip(*np.triu_indices(5, 1))) if (i, j) == (0, 4)][0]
        assert raw[0, 0, e, UY_] > 0.3 and raw[0, 0, e, UZ_] < 0.02


def test_factorisation_components_contain_the_planted_edges(planted_spatial):
    res = planted_spatial
    assert {"R", "S", "UYZ"} <= set(res.models)
    def strongest_edge(key):
        best, where = -1, None
        for _, M in res.component_networks(key):
            M = np.triu(M, 1)
            if M.max() > best:
                best, where = M.max(), np.unravel_index(np.argmax(M), M.shape)
        return where
    assert strongest_edge("R") == (0, 1)
    assert strongest_edge("S") == (2, 3)
    F, names = res.activation_features()
    assert F.shape[0] == 3 and len(names) == F.shape[1] and np.isfinite(F).all()
    for m in res.models.values():
        assert 0 < m.VAF <= 1 and np.isfinite(m.X).all() and (m.X >= 0).all()


def test_spacetime_finds_the_planted_time_window():
    """The task is encoded only in the first half of each trial: temporal networks must put their
    weight on time pairs whose target time is in that half."""
    rng = np.random.default_rng(5)
    Tn, K = 8, 120
    emg, task = [], []
    for _ in range(K):
        y = rng.normal(size=Tn)
        X = rng.normal(size=(Tn, 3))
        X[: Tn // 2, 0] = y[: Tn // 2] + 0.4 * rng.normal(size=Tn // 2)
        X[: Tn // 2, 1] = y[: Tn // 2] + 0.4 * rng.normal(size=Tn // 2)
        emg.append(X)
        task.append(y[:, None])
    fs = preprocess(emg, task, ["a", "b", "c"], ["y"], PreprocessConfig(fs=FS, mode="none"))
    res = run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("R",), seed=0,
                                                         rank_override={"R": (2, 2)}))
    from nit_toolbox.pipelines.spacetime_pid import time_pairs
    tp = time_pairs(Tn)
    thr = res.thr[0][0, 0]                                   # [time pairs, edges, atoms]
    early = (tp[:, 0] == tp[:, 1]) & (tp[:, 1] < Tn // 2)    # same-time pairs inside the window
    late = (tp[:, 0] == tp[:, 1]) & (tp[:, 1] >= Tn // 2)
    assert thr[early, 0, R_].min() > 0.2                     # edge (a, b) redundant inside the window
    assert thr[late, :, R_].max() < 0.05                     # nothing outside it
    m = res.models["R"]
    assert m.Wi.shape[1] == 2 and m.Wb.shape[0] == 2 and np.isfinite(m.Acal).all()


# -------------------------------------------------------------------------------------
# Task-irrelevant couplings (Gaussian-copula CMI)
# -------------------------------------------------------------------------------------
def _planted_cmi_cohort(n_participants=3, n_trials=8, n=400, seed=0):
    """ch0 = A + 0.5e, ch1 = A + 0.5e, A independent of the task  -> task-irrelevant coupling,
    I(ch0; ch1 | T) = 0.5 log2(1 / (1 - 0.8^2)) = 0.737 bits;
    ch2 = T + 0.5e, ch3 = T + 0.5e  -> coupled only through the task: I(ch2; ch3 | T) = 0;
    ch4 = noise."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_participants):
        emg, task = [], []
        for _ in range(n_trials):
            T, A = rng.normal(size=n), rng.normal(size=n)
            e = 0.5 * rng.normal(size=(n, 4))
            emg.append(np.column_stack([A + e[:, 0], A + e[:, 1], T + e[:, 2], T + e[:, 3], rng.normal(size=n)]))
            task.append(T[:, None])
        out.append(preprocess(emg, task, [f"ch{i}" for i in range(5)], ["T"], PreprocessConfig(fs=FS, mode="none")))
    return out


def test_cmi_finds_planted_task_irrelevant_coupling():
    fsets = _planted_cmi_cohort()
    both = run_pipeline(fsets, ["P1", "P2", "P3"], PIDConfig(seed=0, models=("R", "S", "UYZ", "CMI")))
    only = run_pipeline(fsets, ["P1", "P2", "P3"], PIDConfig(seed=0, models=("CMI",)))
    pid = run_pipeline(fsets, ["P1", "P2", "P3"], PIDConfig(seed=0))
    L = both.layout
    for raw in both.raw:
        C = L.to_square(raw[0, 0, :, 4])
        R = L.to_square(raw[0, 0, :, R_])
        assert np.unravel_index(np.argmax(np.triu(C, 1)), C.shape) == (0, 1)
        assert C[0, 1] == pytest.approx(0.737, abs=0.06)          # theory for 3,200 samples
        assert abs(C[2, 3]) < 0.02 and R[2, 3] > 0.5               # task-driven pair: no CMI, high redundancy
        assert R[0, 1] < 0.02                                      # task-irrelevant pair carries no task information
    for a, b in zip(both.raw, only.raw):                           # CMI does not depend on PID being computed
        np.testing.assert_array_equal(a[..., 4], b[..., 4])
        assert np.all(b[..., :4] == 0)
    for a, b in zip(both.raw, pid.raw):                            # PID unchanged by adding CMI
        np.testing.assert_array_equal(a[..., :4], b[..., :4])
        assert np.all(b[..., 4] == 0)
    for k in ("R", "S", "UYZ"):
        np.testing.assert_array_equal(both.models[k].W, pid.models[k].W)
    m = both.models["CMI"]
    assert set(only.models) == {"CMI"} and 0 < m.VAF <= 1
    best = max((np.triu(M, 1).max(), np.unravel_index(np.argmax(np.triu(M, 1)), M.shape))
               for _, M in both.component_networks("CMI"))
    assert best[1] == (0, 1)
    F, names = both.activation_features()
    assert any(n.startswith("CMI") for n in names) and np.isfinite(F).all()


def test_cmi_discrete_task_uses_gccmi_ccd():
    """A 3-category task (per trial) with category-specific means: conditioning on it as a
    discrete variable (gccmi_ccd) removes the coupling that only the category means create;
    the pipeline values equal gcmi.gccmi_ccd on the raw data."""
    import warnings
    from nit_toolbox.info import gcmi
    rng = np.random.default_rng(5)
    emg, task = [], []
    for k in range(30):
        g = k % 3
        n = 200
        A = rng.normal(size=n)
        X = rng.normal(size=(n, 4))
        X[:, 0] = A + 0.5 * rng.normal(size=n)                   # task-irrelevant coupling
        X[:, 1] = A + 0.5 * rng.normal(size=n)
        X[:, 2] += 3.0 * g ** 2                                   # pair (2, 3) coupled only through the category means
        X[:, 3] += 3.0 * g ** 2
        emg.append(X)
        task.append(np.full((n, 1), [2.0, 5.0, 11.0][g]))
    from types import SimpleNamespace
    from nit_toolbox.io.loaders import classify_tasks
    part = SimpleNamespace(task_trials=[t.copy() for t in task])
    cats = classify_tasks([part])                                 # 3 values: discrete, recoded 0, 1, 2
    assert cats == [[2.0, 5.0, 11.0]]
    fs = preprocess(emg, part.task_trials, ["a", "b", "c", "d"], ["group"], PreprocessConfig(fs=FS, mode="none"),
                    task_categories=cats)
    fsc = preprocess(emg, task, ["a", "b", "c", "d"], ["group"], PreprocessConfig(fs=FS, mode="none"))
    base = dict(seed=0, models=("CMI",), community_detection=False, factorise=False)
    disc = run_pipeline([fs], ["P1"], PIDConfig(**base), log=(lines := []).append)
    cont = run_pipeline([fsc], ["P1"], PIDConfig(**base))
    assert any("gccmi_ccd (discrete)" in ln for ln in lines)
    L = disc.layout
    Cd, Cc = L.to_square(disc.raw[0][0, 0, :, 4]), L.to_square(cont.raw[0][0, 0, :, 4])
    assert Cd[0, 1] > 0.5 and Cc[0, 1] > 0.5                    # shared signal found either way
    assert abs(Cd[2, 3]) < 0.02 and Cc[2, 3] > 0.1               # only the discrete CMI removes the mean effect
    X, Y = fs.stacked()
    z = np.unique(Y[:, 0], return_inverse=True)[1].astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = gcmi.gccmi_ccd(X[:, 2][None], X[:, 3][None], z, 3)[0]
    assert Cd[2, 3] == pytest.approx(ref, abs=1e-12)
    bad = [preprocess([e[:, :2] for e in emg], [t.copy() for t in part.task_trials], ["a", "b"], ["group"],
                      PreprocessConfig(fs=FS, mode="none"), task_categories=cats)]
    bad[0].task_trials[0][:5, 0] = np.linspace(0.1, 0.9, 5)       # a few in-between values
    with pytest.raises(ValueError, match="fewer than"):
        run_pipeline(bad, ["P1"], PIDConfig(**base))
    with pytest.raises(ValueError, match="differ in which task parameters are discrete"):
        run_pipeline([fs, fsc], ["P1", "P2"], PIDConfig(**base))


def test_cmi_spacetime_finds_the_planted_window():
    """Channels a and b share a task-independent signal only in the first half of each trial."""
    rng = np.random.default_rng(12)
    Tn, K = 8, 150
    emg, task = [], []
    for _ in range(K):
        y = rng.normal(size=Tn)
        X = rng.normal(size=(Tn, 3))
        s = rng.normal(size=Tn // 2)
        X[: Tn // 2, 0] = s + 0.4 * rng.normal(size=Tn // 2)
        X[: Tn // 2, 1] = s + 0.4 * rng.normal(size=Tn // 2)
        emg.append(X)
        task.append(y[:, None])
    fs = preprocess(emg, task, ["a", "b", "c"], ["y"], PreprocessConfig(fs=FS, mode="none"))
    res = run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("CMI",), seed=0,
                                                         rank_override={"CMI": (2, 2)}))
    from nit_toolbox.pipelines.spacetime_pid import time_pairs
    tp = time_pairs(Tn)
    thr = res.thr[0][0, 0]                                     # [time pairs, edges, quantities]
    early = (tp[:, 0] == tp[:, 1]) & (tp[:, 1] < Tn // 2)
    late = (tp[:, 0] == tp[:, 1]) & (tp[:, 1] >= Tn // 2)
    assert thr[early, 0, 4].min() > 0.6                       # I(a; b | y) = 0.5 log2(1 / (1 - (1/1.16)^2)) = 0.98
    assert thr[late, :, 4].max() < 0.05
    m = res.models["CMI"]
    assert m.Wi.shape[1] == 2 and m.Wb.shape[0] == 2 and np.isfinite(m.Acal).all()


# =====================================================================================
# Step 4: NICF
# =====================================================================================
def _purity(labels, truth):
    """Share of participants whose cluster's majority group is their own group."""
    labels, truth = np.asarray(labels), np.asarray(truth)
    return sum(np.bincount(truth[labels == c]).max() for c in np.unique(labels)) / len(labels)


def test_nicf_recovers_planted_groups_and_selects_the_informative_features():
    """Features 1 and 5 separate two groups that differ in the clinical measure; the other six are noise.
    Leiden chooses the number of clusters itself, so the check is that every cluster is (almost) pure."""
    from nit_toolbox.nicf.run import NICFConfig, run_nicf
    rng = np.random.default_rng(6)
    n = 24
    groups = np.repeat([0, 1], n // 2)
    F = rng.normal(size=(n, 8))
    F[:, 1] += 3.0 * groups                                   # informative features 1 and 5
    F[:, 5] -= 2.5 * groups
    clinical = 20 + 10 * groups + rng.normal(0, 2, n)
    out = run_nicf(F, [f"f{i}" for i in range(8)], [f"P{i}" for i in range(n)], clinical, NICFConfig(recursive=False))
    assert set(out.mrmr.selected) <= {1, 5} and out.mrmr.selected      # only informative features selected
    assert set(np.argsort(-out.mrmr.relevance)[:2]) == {1, 5}          # and they are the two most relevant
    assert _purity(out.labels_first, groups) >= 0.95
    assert out.stats_first["rows"][0]["p"] < 0.01
    assert np.all((out.certainty_first >= 0) & (out.certainty_first <= 1))


def test_nicf_recursive_split_finds_nested_groups():
    """Three groups: A vs (B1 + B2) differ in f0, B1 vs B2 only in f1. Every cluster, at the first level and
    after recursive division, must lie inside one planted group, and the clinical measure must differ."""
    from nit_toolbox.nicf.run import NICFConfig, run_nicf
    rng = np.random.default_rng(7)
    g = np.repeat([0, 1, 2], 10)
    F = rng.normal(0, 0.3, size=(30, 5))
    F[:, 0] += 4.0 * (g > 0)
    F[:, 1] += 3.0 * (g == 2)
    clinical = np.array([10.0, 20.0, 30.0])[g] + rng.normal(0, 1, 30)
    out = run_nicf(F, [f"f{i}" for i in range(5)], [f"P{i}" for i in range(30)], clinical,
                   NICFConfig(recursive=True, min_size=4))
    assert set(out.mrmr.selected) == {0, 1}
    assert _purity(out.labels_first, g) == 1.0 and len(set(out.labels_first)) >= 3
    assert _purity(out.labels_final, g) == 1.0                    # recursion only refines the planted groups
    assert out.stats_first["rows"][0]["test"] == "Kruskal-Wallis" and out.stats_first["rows"][0]["p"] < 0.001
    # clustering again with the same feature selection: mRMR is skipped, results equal a full run
    said = []
    again = run_nicf(F, [f"f{i}" for i in range(5)], [f"P{i}" for i in range(30)], clinical,
                     NICFConfig(recursive=False), log=said.append, mrmr=out.mrmr)
    full = run_nicf(F, [f"f{i}" for i in range(5)], [f"P{i}" for i in range(30)], clinical, NICFConfig(recursive=False))
    assert again.mrmr is out.mrmr and "reusing the selected features" in said[0]
    np.testing.assert_array_equal(again.labels_final, full.labels_final)
    with pytest.raises(InterruptedError):         # Cancel stops the feature selection and the clustering
        run_nicf(F, [f"f{i}" for i in range(5)], [f"P{i}" for i in range(30)], clinical, NICFConfig(),
                 cancel=lambda: True)
    with pytest.raises(InterruptedError):
        run_nicf(F, [f"f{i}" for i in range(5)], [f"P{i}" for i in range(30)], clinical, NICFConfig(),
                 cancel=lambda: True, mrmr=out.mrmr)


def test_cluster_comparison_matches_scipy():
    """Two clusters: Mann-Whitney U only. More than two: Kruskal-Wallis only."""
    from scipy.stats import kruskal, mannwhitneyu
    from nit_toolbox.nicf.stats import compare_clusters
    rng = np.random.default_rng(8)
    labels = np.repeat([0, 1, 2], [6, 7, 8])
    y = rng.normal(size=21) + labels
    (r,) = compare_clusters(labels, y)["rows"]
    H, p = kruskal(*(y[labels == g] for g in range(3)))
    assert r["test"] == "Kruskal-Wallis" and r["df"] == 2 and "U" not in r and r["n"] == "6, 7, 8"
    assert r["H"] == pytest.approx(H) and r["p"] == pytest.approx(p)
    two = labels < 2
    (r,) = compare_clusters(labels[two], y[two])["rows"]
    U, p = mannwhitneyu(y[labels == 0], y[labels == 1], alternative="two-sided")
    assert r["test"] == "Mann-Whitney U" and "H" not in r
    assert r["U"] == pytest.approx(U) and r["p"] == pytest.approx(p)
    assert r["r_rb"] == pytest.approx(2 * U / 42 - 1)
    assert compare_clusters(np.zeros(5, int), y[:5])["rows"] == []
    for k in (2, 3):                                # identical values everywhere: no difference
        assert compare_clusters(np.arange(12) % k, np.ones(12))["rows"][0]["p"] == 1.0


# =====================================================================================
# Exports and settings
# =====================================================================================
def test_exports_contain_the_results(tmp_path, planted_spatial):
    import pandas as pd
    from scipy.io import loadmat
    from nit_toolbox import settings as S
    from nit_toolbox.export import export_nicf, export_pipeline
    from nit_toolbox.nicf.run import NICFConfig, run_nicf
    res = planted_spatial
    st = S.build(functional_networks=S.pid_section(res.config, ["T"]))
    export_pipeline(res, tmp_path, st)
    z = np.load(tmp_path / "nit_pid.npz")
    m = loadmat(tmp_path / "nit_pid.mat")
    np.testing.assert_allclose(z["R_W"], res.models["R"].W)
    H = res.models["R"].H
    np.testing.assert_allclose(m["R_H"], H.T)                      # layers x components
    np.testing.assert_allclose(z["R_H"], H.T)
    h = pd.read_csv(tmp_path / "nit_pid_R_H.csv")
    assert list(h.columns) == ["participant", "task", "network"] + [f"C{k + 1}" for k in range(H.shape[0])]
    assert len(h) == len(res.layers) and h["participant"].iloc[0] == res.participants[res.layers[0][0]]
    np.testing.assert_allclose(h.iloc[:, 3:].to_numpy(), H.T)
    from nit_toolbox.reload import load_pipeline
    np.testing.assert_allclose(load_pipeline(tmp_path)[0].models["R"].H, H)  # read back as components x layers
    # W and H as tensors: W [channel, channel, module], H [participant, task, module] (one network)
    c = np.load(tmp_path / "nit_components.npz")
    cm = loadmat(tmp_path / "nit_components.mat")
    cmeta = json.loads((tmp_path / "nit_components_metadata.json").read_text(encoding="utf-8"))
    K, n = H.shape[0], len(res.node_labels)
    assert c["R_W"].shape == (n, n, K) and np.allclose(c["R_W"], c["R_W"].transpose(1, 0, 2))
    np.testing.assert_allclose(c["R_W"][..., 0], res.layout.to_square(res.models["R"].W[:, 0]))
    assert c["R_H"].shape == (len(res.participants), len(res.task_names), K)
    for li, (p, t, _) in enumerate(res.layers):
        np.testing.assert_allclose(c["R_H"][p, t], H[:, li])
    np.testing.assert_allclose(cm["R_H"], c["R_H"])
    assert [a["name"] for a in cmeta["arrays"]["R_H"]["axes"]] == ["participant", "task", "module"]
    assert list(c["R_H_labels_1"]) == res.participants
    F, names = res.activation_features()
    np.testing.assert_allclose(pd.read_csv(tmp_path / "nit_pid_activation_features.csv", index_col=0).to_numpy(), F)
    meta = json.loads((tmp_path / "nit_pid_metadata.json").read_text(encoding="utf-8"))
    assert meta["participants"] == ["P1", "P2", "P3"] and meta["node_labels"] == [f"ch{i}" for i in range(5)]
    assert S.pid_config(S.read(tmp_path / "nit_pid_settings.json")["functional_networks"]) == res.config

    rng = np.random.default_rng(9)
    Fn = rng.normal(size=(12, 4))
    Fn[6:, 0] += 3
    out = run_nicf(Fn, list("abcd"), [f"P{i}" for i in range(12)], np.r_[np.zeros(6), np.ones(6) * 5] + rng.normal(size=12),
                   NICFConfig(recursive=False))
    export_nicf(out, tmp_path, S.build(nicf=S.nicf_section(NICFConfig(recursive=False))))
    clu = pd.read_csv(tmp_path / "nicf_clusters.csv", index_col=0)
    np.testing.assert_array_equal(clu["cluster_first_level"].to_numpy(), out.labels_first + 1)
    meta = json.loads((tmp_path / "nicf_metadata.json").read_text(encoding="utf-8"))
    assert meta["selected_features"] == [list("abcd")[i] for i in out.mrmr.selected]
    assert S.read(tmp_path / "nicf_settings.json")["nicf"]["recursive"] is False


def test_settings_of_another_format_are_refused(tmp_path):
    from nit_toolbox import settings as S
    d = S.build(nicf=S.nicf_section(S.nicf_config({"gamma": 3.0})))
    S.write(tmp_path / "ok.json", d)
    assert S.nicf_config(S.read(tmp_path / "ok.json")["nicf"]).gamma == 3.0
    d["format"] = "another_settings"
    S.write(tmp_path / "other.json", d)
    with pytest.raises(ValueError):
        S.read(tmp_path / "other.json")


# =====================================================================================
# Whole workflow from files on disk, and the GUI
# =====================================================================================
def test_end_to_end_from_files(tmp_path):
    """Demo cohort written to CSV -> load -> envelope -> spatial PID -> NICF: the two planted groups
    (which differ in which muscles encode the task) are recovered from the activation coefficients."""
    from nit_toolbox.nicf.run import NICFConfig, run_nicf
    from nit_toolbox.synthetic import write_demo_files
    paths, clin_path, trial_len, groups = write_demo_files(tmp_path, n_participants=10, n_muscles=4,
                                                           n_trials=15, n_samples=300, seed=11)
    parts = [Participant(ep.stem, str(ep), str(tp), trial_spec=TrialSpec("trial_length", trial_len)).load()
             for ep, tp in paths]
    assert all(len(p.emg_trials) == 15 and p.channel_names == ["Ch1", "Ch2", "Ch3", "Ch4"] for p in parts)
    fsets = [preprocess(p.emg_trials, p.task_trials, p.channel_names, p.task_names, PreprocessConfig(fs=1000))
             for p in parts]
    res = run_pipeline(fsets, [p.name for p in parts], PIDConfig(seed=0))
    F, fn = res.activation_features()
    out = run_nicf(F, fn, res.participants, load_clinical(clin_path), NICFConfig(recursive=False))
    lab = out.labels_first
    assert max(np.mean(lab == groups), np.mean(lab == 1 - groups)) >= 0.9


@pytest.mark.slow
def test_gui_walkthrough(tmp_path):
    """Every page driven through the GUI (offscreen): demo cohort, bands with amplitude and phase, spatial
    and space-time networks, NICF, exports in the night theme, settings saved and loaded back."""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "gui_smoke.py"), str(tmp_path)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for line in ("SETTINGS ROUND TRIP OK", "GUI SMOKE OK"):
        assert line in r.stdout


def test_sparsified_networks_are_exported(tmp_path):
    """nit_networks.* hold the networks after thresholding and before factorisation, for PID and CMI."""
    import pandas as pd
    from scipy.io import loadmat
    from nit_toolbox.export import export_pipeline
    res = run_pipeline(_planted_cmi_cohort(), ["P1", "P2", "P3"], PIDConfig(seed=0, models=("R", "S", "UYZ", "CMI")))
    export_pipeline(res, tmp_path)
    z = np.load(tmp_path / "nit_networks.npz")
    L = res.layout
    for q, a in (("R", 0), ("UY", 1), ("UZ", 2), ("S", 3), ("CMI", 4)):
        A = z[f"{q}_networks"]
        assert A.shape == (3, 1, 1, 5, 5)
        for p in range(3):
            np.testing.assert_allclose(A[p, 0, 0], L.to_square(np.clip(res.thr[p][0, 0, :, a], 0, None)))
    assert "CMI_networks_normalised" not in z.files and "R_networks_normalised" in z.files
    assert z["CMI_networks"][0, 0, 0, 0, 1] > 0.5 and z["R_networks"][0, 0, 0, 2, 3] > 0.5
    np.testing.assert_allclose(loadmat(tmp_path / "nit_networks.mat")["CMI_networks"], z["CMI_networks"])
    e = pd.read_csv(tmp_path / "nit_networks_edges.csv")
    cmi = e[(e.quantity == "CMI") & (e.participant == "P1")]
    assert set(cmi.edge) >= {"ch0-ch1"} and (e.bits > 0).all()
    meta = json.loads((tmp_path / "nit_networks_metadata.json").read_text(encoding="utf-8"))
    assert meta["quantities"] == ["R", "UY", "UZ", "S", "CMI"]


def test_sparsified_spacetime_networks_are_exported(tmp_path):
    import pandas as pd
    from nit_toolbox.export import export_networks
    from nit_toolbox.pipelines.spacetime_pid import time_pairs
    rng = np.random.default_rng(3)
    emg = [rng.normal(size=(6, 3)) for _ in range(60)]
    for X in emg:
        X[:, 1] = X[:, 0] + 0.3 * rng.normal(size=6)
    task = [rng.normal(size=(6, 1)) for _ in range(60)]
    fs = preprocess(emg, task, ["a", "b", "c"], ["y"], PreprocessConfig(fs=FS, mode="none"))
    res = run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("CMI",), seed=0,
                                                         rank_override={"CMI": (1, 1)}))
    export_networks(res, tmp_path)
    z = np.load(tmp_path / "nit_networks.npz")
    tp = time_pairs(6)
    Sp, Tm = z["CMI_spatial_networks"], z["CMI_temporal_networks"]
    assert Sp.shape == (2, 1, 1, len(tp), 3, 3) and Tm.shape == (2, 1, 1, 3, 6, 6)
    st = res.thr[0][0, 0, :, :, 4]
    k = int(np.flatnonzero((tp[:, 0] == 2) & (tp[:, 1] == 2))[0])
    assert Sp[0, 0, 0, k, 0, 1] == pytest.approx(st[k, 0]) and Tm[0, 0, 0, 0, 2, 2] == pytest.approx(st[k, 0])
    assert st[k, 0] > 0.5 and not any(f.startswith("R_") for f in z.files)
    e = pd.read_csv(tmp_path / "nit_networks_edges.csv")
    assert {"t1", "t2"} <= set(e.columns) and set(e.quantity) == {"CMI"}


def test_spacetime_spatial_rank_uses_link_consensus_by_default():
    """Space-time: spatial rank N from link-community consensus (default) or Louvain; temporal P from Louvain."""
    from nit_toolbox.networks.link_communities import link_consensus
    from nit_toolbox.networks.louvain import louvain_consensus
    from nit_toolbox.pipelines.spacetime_pid import time_pairs
    rng = np.random.default_rng(5)
    emg = [rng.normal(size=(6, 4)) for _ in range(60)]
    for X in emg:
        X[:, 1] = X[:, 0] + 0.3 * rng.normal(size=6)
    task = [rng.normal(size=(6, 1)) for _ in range(60)]
    fs = preprocess(emg, task, list("abcd"), ["y"], PreprocessConfig(fs=FS, mode="none"))
    assert PIDConfig().st_spatial_consensus == "link"
    res = run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("CMI",), seed=0))
    lou = run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("CMI",), seed=0,
                                                         st_spatial_consensus="louvain"))
    m, ml = res.models["CMI"], lou.models["CMI"]
    assert m.rank_source.startswith("link-community") and ml.rank_source.startswith("Louvain")
    L, ntp = res.layout, len(time_pairs(6))
    sp = [L.for_communities(L.to_square(r["sp_thr"][0, 0, k, :, 4])) for r in res.raw for k in range(ntp)]
    N_link, _, _ = link_consensus(sp, 3, rng=0, return_vs=True)
    N_lou, _, _ = louvain_consensus(sp, rng=0, return_vs=True)
    assert m.rank[1] == min(N_link, L.E) and ml.rank[1] == min(N_lou, L.E)
    assert m.rank[0] == ml.rank[0]                                 # temporal rank: Louvain in both
    # one rank set manually, the other still chosen by consensus
    for ov, want in (((0, 2), (m.rank[0], 2)), ((2, 0), (2, m.rank[1]))):
        part = run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("CMI",), seed=0,
                                                              rank_override={"CMI": ov})).models["CMI"]
        assert part.rank == want and "manual" in part.rank_source and "consensus" in part.rank_source
    with pytest.raises(ValueError, match="manual rank"):
        run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("CMI",), community_detection=False,
                                                       rank_override={"CMI": (0, 2)}))
    with pytest.raises(ValueError):
        run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("CMI",),
                                                       st_spatial_consensus="other"))


def test_community_detection_and_factorisation_switches(tmp_path):
    """Networks only; community detection only; factorisation with manual ranks only; both."""
    from nit_toolbox.export import export_pipeline
    fsets = _planted_cmi_cohort()
    names = ["P1", "P2", "P3"]
    both = run_pipeline(fsets, names, PIDConfig(seed=0, models=("R", "CMI")))
    none = run_pipeline(fsets, names, PIDConfig(seed=0, models=("R", "CMI"), community_detection=False,
                                                factorise=False))
    cd = run_pipeline(fsets, names, PIDConfig(seed=0, models=("R", "CMI"), factorise=False))
    man = run_pipeline(fsets, names, PIDConfig(seed=0, models=("R", "CMI"), community_detection=False,
                                               rank_override={"R": 2, "CMI": 1}))
    for r in (none, cd, man):                       # the networks do not depend on the later steps
        for a, b in zip(r.thr, both.thr):
            np.testing.assert_array_equal(a, b)
    assert none.models == {} and none.activation_features()[0].shape == (3, 0)
    assert all(not m.factorised for m in cd.models.values())
    for k in ("R", "CMI"):
        assert cd.models[k].rank >= both.models[k].rank      # factorisation caps the rank at the data's size
        np.testing.assert_array_equal(cd.models[k].consensus_matrix, both.models[k].consensus_matrix)
    assert cd.activation_features()[0].shape == (3, 0)
    assert man.models["R"].rank == 2 and man.models["R"].consensus_matrix is None
    assert man.models["R"].rank_source == "manual" and man.models["R"].factorised
    with pytest.raises(ValueError, match="manual rank"):
        run_pipeline(fsets, names, PIDConfig(seed=0, models=("R",), community_detection=False))
    for i, r in enumerate((none, cd)):               # exports work without components
        export_pipeline(r, tmp_path / str(i))
        assert (tmp_path / str(i) / "nit_networks.npz").exists()


def test_network_export_options(tmp_path):
    """Sparsified and/or not, unnormalised and/or normalised; community detection uses sparsified bits."""
    import pandas as pd
    from nit_toolbox.export import export_networks
    from nit_toolbox.networks.link_communities import link_consensus
    res = run_pipeline(_planted_cmi_cohort(), ["P1", "P2", "P3"], PIDConfig(seed=0, models=("R", "CMI")))
    L = res.layout
    # community detection input = sparsified, unnormalised values
    lay = [L.for_communities(L.to_square(res.thr[p][g, c, :, 0])) for (p, c, g) in res.layers]
    _, Vs, _ = link_consensus(lay, 3, rng=0, return_vs=True)
    np.testing.assert_array_equal(Vs, res.models["R"].consensus_matrix)
    out = export_networks(res, tmp_path / "all", sparsified=True, unsparsified=True, unnormalised=True,
                          normalised=True)
    z = np.load(out / "nit_networks.npz")
    assert {"R_networks", "R_networks_normalised", "R_networks_unsparsified", "R_networks_unsparsified_normalised",
            "CMI_networks", "CMI_networks_unsparsified"} <= set(z.files)
    assert "CMI_networks_normalised" not in z.files
    raw0 = L.to_square(np.nan_to_num(res.raw[0][0, 0, :, 0]))
    np.testing.assert_allclose(z["R_networks_unsparsified"][0, 0, 0], raw0)
    with np.errstate(all="ignore"):
        rn = np.nan_to_num(res.raw[0][0, 0, :, 0] / res.jmi[0][0, 0], posinf=0, neginf=0)
    np.testing.assert_allclose(z["R_networks_unsparsified_normalised"][0, 0, 0], L.to_square(rn))
    assert (z["R_networks_unsparsified"] != 0).sum() >= (z["R_networks"] != 0).sum()
    e = pd.read_csv(out / "nit_networks_edges.csv")
    assert set(e.stage) == {"sparsified", "unsparsified"} and {"bits", "normalised"} <= set(e.columns)
    out = export_networks(res, tmp_path / "norm", sparsified=False, unsparsified=True, unnormalised=False,
                          normalised=True)
    z = np.load(out / "nit_networks.npz")
    assert set(z.files) == {f"{q}_networks_unsparsified_normalised" for q in ("R", "UY", "UZ", "S")}
    assert "bits" not in pd.read_csv(out / "nit_networks_edges.csv").columns
    with pytest.raises(ValueError):
        export_networks(res, tmp_path / "x", sparsified=False, unsparsified=False)


def _same_result(a, b):
    assert (a.participants, a.task_names, a.node_labels, a.layers, a.n_time) == \
        (b.participants, b.task_names, b.node_labels, b.layers, b.n_time)
    assert [n.name for n in a.networks] == [n.name for n in b.networks]
    for x, y in zip(a.thr + a.jmi, b.thr + b.jmi):
        np.testing.assert_array_equal(x, y)
    assert list(a.models) == list(b.models)
    for k, m in a.models.items():
        n = b.models[k]
        assert m.rank == n.rank and m.rank_source == n.rank_source
        for f in ("X", "W", "H", "Wi", "Wb", "Acal", "consensus_matrix", "consensus_matrix_t"):
            x, y = getattr(m, f), getattr(n, f)
            assert (x is None) == (y is None), f
            if x is not None:
                np.testing.assert_array_equal(x, y)
    (Fa, na), (Fb, nb) = a.activation_features(), b.activation_features()
    np.testing.assert_array_equal(Fa, Fb)
    assert na == nb


def test_exported_results_reload_unchanged(tmp_path, planted_spatial):
    """Spatial results and a recursive NICF: everything the pages show comes back exactly, names that
    become equal in the file included, and older exports without the unsparsified estimates too."""
    from copy import copy
    from nit_toolbox import reload, settings as S
    from nit_toolbox.export import export_networks, export_nicf, export_pipeline
    from nit_toolbox.nicf.run import NICFConfig, run_nicf

    res = copy(planted_spatial if not isinstance(planted_spatial, tuple) else planted_spatial[0])
    res.participants = ["P-1", "P_1"] + [f"a long participant name that exceeds the limit of the file {i}"
                                         for i in range(len(res.participants) - 2)]
    st = S.build(functional_networks=S.pid_section(res.config))
    export_pipeline(res, tmp_path, st)
    assert reload.find(tmp_path)["pipeline"][2] == [] and reload.find(tmp_path)["nicf"][2]
    back, got = reload.load_pipeline(tmp_path)
    _same_result(res, back)
    for x, y in zip(res.raw, back.raw):
        np.testing.assert_array_equal(x, y)
    assert got["functional_networks"] == st["functional_networks"]
    (tmp_path / "nit_pid_unsparsified.npz").unlink()
    back, _ = reload.load_pipeline(tmp_path)
    assert back.raw == []
    export_networks(back, tmp_path / "again")
    with pytest.raises(ValueError, match="reloaded"):
        export_networks(back, tmp_path / "again", unsparsified=True)

    rng = np.random.default_rng(0)
    y = np.repeat([0.0, 1.0, 5.0, 6.0], 6)
    F = np.column_stack([y + 0.05 * rng.standard_normal(24), (y > 3) + 0.05 * rng.standard_normal(24),
                         rng.standard_normal(24)])
    cfg = NICFConfig()
    r = run_nicf(F, ["f1", "f2", "f3"], [f"P{i}" for i in range(24)], y + 0.01 * rng.standard_normal(24), cfg)
    export_nicf(r, tmp_path, S.build(nicf=S.nicf_section(cfg)))
    q, _ = reload.load_nicf(tmp_path)

    def same_tree(a, b):
        assert a.depth == b.depth and len(a.children) == len(b.children)
        for f in ("members", "labels", "Vs", "certainty"):
            x, z = getattr(a, f), getattr(b, f)
            assert (x is None) == (z is None)
            if x is not None:
                np.testing.assert_array_equal(x, z)
        for c, d in zip(a.children, b.children):
            same_tree(c, d)

    same_tree(r.tree, q.tree)
    assert r.mrmr.selected == q.mrmr.selected and r.mrmr.forward_order == q.mrmr.forward_order
    assert [tuple(p) for p in r.layer_pairs] == q.layer_pairs and r.stats_final == q.stats_final
    for f in ("clinical", "layers", "labels_first", "labels_final", "certainty", "certainty_first"):
        np.testing.assert_array_equal(getattr(r, f), getattr(q, f))


def _same_models(a, b):
    assert set(a.models) == set(b.models)
    for k in a.models:
        ma, mb = a.models[k], b.models[k]
        assert ma.rank == mb.rank
        for f in ("X", "W", "H", "Wi", "Wb", "Acal", "consensus_matrix", "consensus_matrix_t"):
            x, y = getattr(ma, f), getattr(mb, f)
            assert (x is None) == (y is None), f
            if x is not None:
                np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12, err_msg=f"{k} {f}")


@pytest.mark.parametrize("domain", ["spatial", "spacetime"])
def test_components_from_reloaded_networks_match_a_full_run(tmp_path, domain):
    """Networks computed with community detection and dimensionality reduction off, exported and
    reloaded, then given those two steps alone: the same components as one full run."""
    from nit_toolbox import reload, settings as S
    from nit_toolbox.export import export_pipeline
    from nit_toolbox.pipelines.run import run_components

    if domain == "spatial":
        fsets, names = _planted_raw_cohort(), ["P1", "P2", "P3"]
        full_cfg = PIDConfig(seed=0)
    else:
        rng = np.random.default_rng(5)
        emg, task = [], []
        for _ in range(60):
            y = rng.normal(size=6)
            X = rng.normal(size=(6, 3))
            X[:3, 0] = y[:3] + 0.4 * rng.normal(size=3)
            X[:3, 1] = y[:3] + 0.4 * rng.normal(size=3)
            emg.append(X)
            task.append(y[:, None])
        fs = preprocess(emg, task, ["a", "b", "c"], ["y"], PreprocessConfig(fs=FS, mode="none"))
        fsets, names = [fs, fs], ["P1", "P2"]
        full_cfg = PIDConfig(domain="spacetime", models=("R", "S"), seed=0)
    full = run_pipeline(fsets, names, full_cfg)
    nets_cfg = PIDConfig(**{**full_cfg.__dict__, "community_detection": False, "factorise": False})
    nets = run_pipeline(fsets, names, nets_cfg)
    assert not nets.models
    export_pipeline(nets, tmp_path, S.build(functional_networks=S.pid_section(nets.config)))
    back, _ = reload.load_pipeline(tmp_path)
    out = run_components(back, full_cfg)
    _same_models(full, out)
    assert out.activation_features()[0].shape[1] > 0 and not back.models

    if domain == "spacetime":            # an export without the estimates before thresholding
        (tmp_path / "nit_pid_unsparsified.npz").unlink()
        back, _ = reload.load_pipeline(tmp_path)
        lines = []
        approx = run_components(back, full_cfg, log=lines.append)    # community detection on the sparsified
        assert any("sparsified networks" in ln for ln in lines) and approx.activation_features()[0].shape[1]
        print("ranks full / sparsified-only:", {k: (full.models[k].rank, approx.models[k].rank) for k in full.models})
        ranks = {k: full.models[k].rank for k in full.models}
        manual = PIDConfig(**{**full_cfg.__dict__, "community_detection": False, "rank_override": ranks})
        a = run_components(back, manual)
        b = run_pipeline(fsets, names, manual)
        for k in a.models:
            np.testing.assert_allclose(a.models[k].Acal, b.models[k].Acal, rtol=1e-9, atol=1e-12)


def test_clinical_table_from_excel_matched_by_participant_code(tmp_path):
    """A variable in the middle of a sheet, rows in another order and with extra participants: matching by
    code puts every value on its participant; unknown, repeated and ambiguous codes are named."""
    import pandas as pd
    from nit_toolbox.io.loaders import excel_sheets, match_ids, read_table

    names = ["emg_P01-T2_L", "emg_P01-T2_R", "S7", "S17"]
    t = pd.DataFrame({"Sex": ["F", "M", "F", "M", "F"],
                      "code": ["P01-T2_R", "17", "P99", "P01-T2_L", "7"],
                      "GDI": [61.5, 70.0, 80.0, 55.25, np.nan], "Notes": ["", "x", "y", "z", ""]})
    path = tmp_path / "clinical.xlsx"
    with pd.ExcelWriter(path) as x:
        pd.DataFrame({"about": ["text only"]}).to_excel(x, sheet_name="Info", index=False)
        t.to_excel(x, sheet_name="Data", index=False)
    assert excel_sheets(path) == ["Info", "Data"]
    r = read_table(path, "Data")
    assert list(r.columns) == ["Sex", "code", "GDI", "Notes"] and len(r) == 5
    rows = match_ids(names, r["code"].tolist())
    np.testing.assert_array_equal(r["GDI"].to_numpy()[rows], [55.25, 61.5, np.nan, 70.0])
    with pytest.raises(ValueError, match="no row: S8"):
        match_ids(["S7", "S8"], r["code"].tolist())
    with pytest.raises(ValueError, match="two different codes"):
        match_ids(["emg_P01_P02"], ["P01", "P02"])
    from nit_toolbox.io.loaders import match_values     # one row per trial: fine when the rows agree
    y, info = match_values(["S1", "S2"], ["S2", "S1", "S1", "S2", "S1"], [5.0, 1.0, 1.0, 5.0, np.nan])
    np.testing.assert_array_equal(y, [1.0, 5.0])
    assert info["repeated"] == 2 and info["differ"] == 0 and not info["shared"]
    with pytest.raises(ValueError, match="different values: S1"):
        match_values(["S1"], ["S1", "S1"], [1.0, 2.0], combine="agree")
    # one row per stride: averaged (or median); a person code shared by two recordings is reported
    strides = pd.DataFrame({"Person": ["P01"] * 5 + ["P02"] * 2,
                            "Recording": ["P01-T0_L"] * 2 + ["P01-T0_R"] * 3 + ["P02-T0_L"] * 2,
                            "GDI": [80.0, 90.0, 70.0, 71.0, 78.0, 60.0, np.nan]})
    recs = ["emg_P01-T0_L", "emg_P01-T0_R", "emg_P02-T0_L"]
    from nit_toolbox.io.loaders import best_id_column
    assert best_id_column(recs, strides) == "Recording"
    y, info = match_values(recs, strides["Recording"].tolist(), strides["GDI"])
    np.testing.assert_allclose(y, [85.0, 73.0, 60.0])
    assert info["differ"] == 2 and not info["shared"]
    y, _ = match_values(recs, strides["Recording"].tolist(), strides["GDI"], combine="median")
    np.testing.assert_allclose(y, [85.0, 71.0, 60.0])
    y, info = match_values(recs, strides["Person"].tolist(), strides["GDI"])
    assert info["shared"] == [["emg_P01-T0_L", "emg_P01-T0_R"]] and y[0] == y[1]
    t.to_csv(tmp_path / "clinical.csv", index=False)
    assert read_table(tmp_path / "clinical.csv")["code"].tolist() == r["code"].tolist()
    with pytest.raises(ValueError, match="xlsx"):
        read_table(tmp_path / "old.xls")


def test_unique_information_joined_along_space():
    """Space-by-time UYZ: UY and UZ side by side along the spatial dimension (2 x edges columns), split
    into UY and UZ parts per spatial module, one set of activation coefficients per module."""
    rng = np.random.default_rng(7)
    emg, task = [], []
    for _ in range(60):
        y = rng.normal(size=6)
        X = rng.normal(size=(6, 4))
        X[:3, 0] = y[:3] + 0.4 * rng.normal(size=3)
        X[:3, 2] = y[:3] + 0.6 * X[:3, 1]
        emg.append(X)
        task.append(y[:, None])
    fs = preprocess(emg, task, ["a", "b", "c", "d"], ["y"], PreprocessConfig(fs=FS, mode="none"))
    res = run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(domain="spacetime", models=("UYZ",), seed=0,
                                                         community_detection=False,
                                                         rank_override={"UYZ": (2, 3)}))
    m, E, ntp = res.models["UYZ"], res.layout.E, len(res.layers) and res.thr[0].shape[2]
    assert E == 6 and m.X.shape[1] == 2 * E and m.X.shape[0] == ntp * len(res.layers)
    assert m.Wb.shape == (3, 2 * E) and m.Wi.shape == (ntp, 2) and m.Acal.shape == (len(res.layers), 2, 3)
    sp = res.component_networks("UYZ")["spatial"]
    assert [t for t, _ in sp][:2] == ["UYZ spatial module 1 (UY part)", "UYZ spatial module 1 (UZ part)"]
    assert len(sp) == 6 and len(res.component_networks("UYZ")["temporal"]) == 2
    np.testing.assert_array_equal(res.layout.to_vec(sp[1][1]), m.Wb[0, E:])


def test_one_network_per_trial_and_feature_shaping(tmp_path):
    import pandas as pd
    from nit_toolbox.synthetic import simulate_cohort
    """Per-trial spatial networks: each trial is estimated on its own samples; activation
    coefficients get a row per participant and trial and can be reshaped for clustering."""
    import dataclasses
    from nit_toolbox import settings as S
    from nit_toolbox.export import export_pipeline
    from nit_toolbox.nicf.shape import available_axes, default_rows, shape_features
    from nit_toolbox.reload import load_pipeline
    data, _, _, names = simulate_cohort(n_participants=4, n_muscles=3, n_trials=5, n_samples=300)
    cfgp = PreprocessConfig(fs=1000.0)
    fsets = [preprocess(list(e), list(t), names, ["Force"], cfgp) for e, t in data]
    fsets[1] = dataclasses.replace(fsets[1], trials=fsets[1].trials[:3], task_trials=fsets[1].task_trials[:3])
    cfg = PIDConfig(per_trial=True, models=("R",), rank_override={"R": 2}, community_detection=False)
    res = run_pipeline(fsets, ["A", "B", "C", "D"], cfg, log=lambda *a: None)
    assert len(res.participants) == 18 and res.participants[0] == "A|trial1" and res.trial_of[5] == (1, 0)
    one = dataclasses.replace(fsets[2], trials=[fsets[2].trials[1]], task_trials=[fsets[2].task_trials[1]])
    alone = run_pipeline([one], ["x"], dataclasses.replace(cfg, per_trial=False, factorise=False), log=lambda *a: None)
    np.testing.assert_allclose(res.raw[res.participants.index("C|trial2")], alone.raw[0])
    assert default_rows(res) == ["participant", "trial"]
    assert available_axes(res) == ["participant", "trial", "task", "module"]
    F, fn, rows, part = shape_features(res, ["participant", "trial"])
    assert F.shape == (18, 2) and rows[0] == "A|1" and part[5] == "B"     # B's missing trials dropped
    F2, fn2, rows2, _ = shape_features(res, ["participant"])
    assert F2.shape == (4, 10) and fn2[0] == "1|Force|R1"
    np.testing.assert_allclose(F2[0, :2], F[0])                         # A trial 1, both modules
    with pytest.raises(ValueError):
        shape_features(res, [])
    export_pipeline(res, tmp_path, settings=S.build(functional_networks=S.pid_section(cfg)))
    af = pd.read_csv(tmp_path / "nit_pid_activation_features.csv")
    assert list(af.columns[:2]) == ["recording", "trial"] and len(af) == 18
    assert np.load(tmp_path / "nit_components.npz")["R_H"].shape == (4, 5, 1, 2)
    back = load_pipeline(tmp_path)[0]
    assert back.trial_of == res.trial_of and back.config.per_trial
    with pytest.raises(ValueError):
        run_pipeline(fsets, ["A", "B", "C", "D"], dataclasses.replace(cfg, domain="spacetime"), log=lambda *a: None)


def test_clustering_too_large_for_memory_is_refused(monkeypatch):
    """The kernel layers are rows x rows per feature pair: refused with a message when they cannot fit."""
    from nit_toolbox.nicf import kernels
    F = np.random.default_rng(0).normal(size=(20, 3))
    layers, pairs = kernels.kernel_layers(F, [0, 2])
    assert layers.shape == (20, 20, 3) and pairs == [(0, 2), (0, 0), (2, 2)]
    monkeypatch.setattr(kernels, "free_memory", lambda: 1000)
    with pytest.raises(ValueError, match="memory"):
        kernels.kernel_layers(F, [0, 2])


def test_activations_of_undefined_couplings_are_exactly_zero():
    """A module of within-channel couplings only is not defined in a network of one signal: its
    activation there is exactly 0 (not rounding noise), so feature selection leaves it out."""
    from nit_toolbox.pipelines.factorisation import opnmf
    from nit_toolbox.pipelines.run import ModelResult
    rng = np.random.default_rng(0)
    X = np.zeros((10, 400))
    X[:6] = np.outer(rng.uniform(0.5, 1, 6), rng.uniform(0.2, 1, 400))      # between channels: every network
    X[6:, 200:] = np.outer(rng.uniform(0.5, 1, 4), rng.uniform(0.2, 1, 200))   # within: amplitude-phase only
    W, H, _ = opnmf(X, 2, rng=0)
    m = ModelResult("CMI", 2, "manual", X, W=W, H=H)
    within = int(np.argmax(W[6:].sum(0)))
    assert (m.H[within, :200] == 0).all() and (m.H[within, 200:] > 0.01).all()
    assert (m.H[1 - within] > 0.01).all()
    big = H > 1e-6
    assert np.array_equal(m.H[big], H[big])
