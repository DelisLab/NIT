import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

from nif_toolbox.info.gaussian_pid import gaussian_pid, mi_from_cov, pid_from_cov  # noqa: E402
from nif_toolbox.info.neural_pid import get_estimator  # noqa: E402
from nif_toolbox.info.pid import compute_pid, copnorm_columns  # noqa: E402
from nif_toolbox.networks.link_communities import link_communities, link_consensus  # noqa: E402
from nif_toolbox.networks.louvain import community_louvain  # noqa: E402
from nif_toolbox.networks.thresholding import percolation_threshold  # noqa: E402
from nif_toolbox.pipelines.common import PIDConfig  # noqa: E402
from nif_toolbox.pipelines.factorisation import opnmf, snm3f  # noqa: E402
from nif_toolbox.pipelines.run import run_pipeline  # noqa: E402
from nif_toolbox.preprocessing.signals import Band, PreprocessConfig, amplitude_phase, preprocess  # noqa: E402
from nif_toolbox.synthetic import simulate_cohort  # noqa: E402

NEURAL_REF = os.environ.get("NEURAL_PID_REF")  # path to neural-PID repo, for the torch parity test


def corr3(r):
    return np.array([[1, r[0], r[1]], [r[0], 1, r[2]], [r[1], r[2], 1]])


def _random_cov(rng, d, n=60):
    return np.cov(rng.normal(size=(d, d)) @ rng.normal(size=(d, n)))


@pytest.mark.skipif(not NEURAL_REF, reason="set NEURAL_PID_REF to a neural-PID checkout to test parity")
def test_neural_matches_reference():
    """Every source-size order against the repo's own estimators (atoms, atom nulls, p-values)."""
    import importlib.util
    from nif_toolbox.info.neural_pid import pid_batch

    def load(name):
        spec = importlib.util.spec_from_file_location("ref_" + name, Path(NEURAL_REF) / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    m111, m121, m221 = load("neural_pid"), load("neural_pid_121"), load("neural_pid_221")
    refs = {(1, 1): lambda s: m111.NeuralPIDEstimator.load(Path(NEURAL_REF) / "neural_pid_output", n_null=200, seed=s),
            (1, 2): lambda s: m121.NeuralPID121Estimator.load(Path(NEURAL_REF) / "neural_pid_121_output", n_null=200, seed=s),
            (2, 1): lambda s: m121.NeuralPID211Estimator.load(Path(NEURAL_REF) / "neural_pid_121_output", n_null=200, seed=s),
            (2, 2): lambda s: m221.NeuralPID221Estimator.load(Path(NEURAL_REF) / "neural_pid_221_output", n_null=200, seed=s)}
    rng = np.random.default_rng(0)
    for (d1, d2), make in refs.items():
        for i in range(10):
            C = _random_cov(rng, d1 + d2 + 1)
            n = int(rng.integers(20, 5000))
            a = make(i).predict_batch(C[None], n)
            b = pid_batch(C[None], (d1, d2), n, n_null=200, seed=i)
            for k in ("atoms", "atoms_raw", "jmi", "null_mu", "null_sigma", "p_values", "p_jmi"):
                assert np.allclose(a[k], b[k], atol=1e-12, rtol=0), ((d1, d2), k)


def test_neural_multivariate_close_to_exact():
    """[1 2 1], [2 1 1] and [2 2 1] networks vs the toolbox's exact (Monte Carlo, np.ix_) Gaussian PID."""
    from nif_toolbox.info.neural_pid import pid_batch
    rng = np.random.default_rng(5)
    for d1, d2 in ((1, 2), (2, 1), (2, 2)):
        errs = []
        while len(errs) < 8:
            C = _random_cov(rng, d1 + d2 + 1, n=200)
            d = np.sqrt(np.diag(C)); C = C / np.outer(d, d)
            if np.linalg.eigvalsh(C).min() < 0.05:
                continue
            ex = pid_from_cov(C, (d1, d2, 1), n_mc=100_000, rng=len(errs))
            R = max(ex[0], 0.0)                                  # forcenn, as calc_pi_mvn and the networks
            U1, U2 = max(ex[0] + ex[1] - R, 0.0), max(ex[0] + ex[2] - R, 0.0)
            ex = np.array([R, U1, U2, ex.sum() - R - U1 - U2])
            errs.append(np.abs(pid_batch(C[None], (d1, d2))["atoms"][0] - ex))
        assert np.mean(errs) < 0.01, ((d1, d2), np.mean(errs, 0))


def test_phase_split_option():
    from nif_toolbox.pipelines.common import build_networks
    rng = np.random.default_rng(0)
    trials = [rng.normal(size=(1500, 3)) for _ in range(4)]
    tasks = [rng.normal(size=(1500, 1)) for _ in range(4)]
    for two_d, kinds in ((True, {"amp", "phase"}), (False, {"amp", "phase_cos", "phase_sin"})):
        fs = preprocess(trials, tasks, ["A", "B", "C"], ["F"],
                        PreprocessConfig(fs=1000, mode="bands", bands=[Band("Beta", 12, 30, True, True)], phase_2d=two_d))
        assert {n.kind for n in fs.nodes} == kinds and fs.trials[0].shape[1] == 9
        nets, _ = build_networks(fs.nodes, ("phase-phase", "amp-phase"))
        names = sorted(n.name for n in nets)
        if two_d:
            assert len(nets) == 2                       # phase x phase, amp x phase
        else:                                           # cos x cos, cos x sin, sin x sin, amp x cos, amp x sin
            assert len(nets) == 5, names
        res = run_pipeline([fs, fs], ["P1", "P2"], PIDConfig(pair_types=("phase-phase", "amp-phase"), models=("R",)))
        assert np.all(np.isfinite(np.asarray(res.raw[0])))


def test_neural_v2_exact_parts():
    est = get_estimator()
    res = est.predict_from_correlations([0.4, 0.2], [0.0, 0.5], [0.0, -0.3], 200, n_null=200)
    assert np.allclose(res["atoms"][0], 0)                       # unrelated target: atoms exactly 0
    assert np.isclose(res["atoms"][1].sum(), res["jmi"][1])      # lattice sums to joint MI
    assert res["p_values"][1, 1] < 0.05 and res["p_values"][0].min() > 0.5
    swap = est.predict_from_correlations([0.2], [-0.3], [0.5], 200, n_null=0)["atoms"][0]
    assert np.allclose(swap, res["atoms"][1][[0, 2, 1, 3]])      # exactly symmetric in the sources


def test_gaussian_pid_atoms_sum_to_jmi():
    C = corr3([0.3, 0.5, 0.2])
    atoms = pid_from_cov(C, (1, 1, 1), n_mc=20000, rng=0)
    jmi = mi_from_cov(C, [0, 1], [2])
    assert np.isclose(atoms.sum(), jmi, atol=1e-10)


def test_neural_close_to_exact_in_range():
    est = get_estimator()
    rng = np.random.default_rng(3)
    errs = []
    for k in range(25):
        r = rng.uniform(-0.6, 0.6, 3)
        C = corr3(r)
        if np.linalg.eigvalsh(C).min() < 0.1:
            continue
        errs.append(np.abs(est.predict_from_covariance(C, 1000)["atoms"] - pid_from_cov(C, (1, 1, 1), rng=k)))
    assert np.mean(errs) < 0.03


def test_redundancy_vs_synergy_scenarios():
    rng = np.random.default_rng(0)
    n = 4000
    t = rng.normal(size=n)
    # redundant: both sources copy the target
    R = gaussian_pid(t + 0.5 * rng.normal(size=n), t + 0.5 * rng.normal(size=n), t, n_mc=20000, rng=0)
    assert R[0] > R[1]  # R > S
    # synergistic: target = difference of two independent sources
    a, b = rng.normal(size=n), rng.normal(size=n)
    S = gaussian_pid(a, b, a - b + 0.3 * rng.normal(size=n), n_mc=20000, rng=0)
    assert S[1] > S[0]


def test_phase_source_uses_neural_121_and_unit_circle():
    fs = 1000
    t = np.arange(2000) / fs
    x = np.sin(2 * np.pi * 20 * t)[:, None] + 0.1 * np.random.default_rng(0).normal(size=(2000, 1))
    amp, c, s = amplitude_phase(x)
    assert np.allclose(c ** 2 + s ** 2, 1, atol=1e-9)
    F = copnorm_columns(np.column_stack([amp[:, 0], c[:, 0], s[:, 0]]))
    T = copnorm_columns(amp[:, 0] + np.random.default_rng(1).normal(size=2000))
    res = compute_pid(F, [(0, 1), (1, 3)], T, [(0, 1, 0)])
    assert res.estimator[0] == 12 and np.all(np.isfinite(res.atoms)) and res.n_zeroed == 0


def test_degenerate_pid_becomes_zero():
    F = np.column_stack([np.ones(100), np.ones(100), np.ones(100)])
    T = np.ones((100, 1))
    res = compute_pid(F, [(0, 2), (2, 3)], T, [(0, 1, 0)])
    assert np.all(res.atoms == 0) and res.n_zeroed == 1


def test_percolation_keeps_connectivity():
    rng = np.random.default_rng(0)
    A = rng.random((10, 10))
    A = (A + A.T) / 2
    np.fill_diagonal(A, 0)
    At, thr = percolation_threshold(A)
    from scipy.sparse.csgraph import connected_components
    assert connected_components(At > 0)[0] == 1
    assert (At > 0).sum() < (A > 0).sum()


def test_link_consensus_two_cliques():
    A = np.zeros((8, 8))
    A[:4, :4] = 1
    A[4:, 4:] = 1
    A[3, 4] = A[4, 3] = 0.1
    np.fill_diagonal(A, 0)
    assert link_consensus([A, A], rng=0) == 2
    M = link_communities(A)
    assert M.shape[0] == 2


@pytest.mark.parametrize("n", [4, 7])
def test_fast_link_consensus_matches_original(n, monkeypatch):
    """Stacked fast path == the original per-layer link consensus (co-membership, rank, Q)."""
    import contextlib
    import io
    from nif_toolbox.networks.link_communities import comembership_sum
    from nif_toolbox.networks.link_consensus_large import link_consensus as original
    rng = np.random.default_rng(1)
    X = rng.random((3000, n, n))
    X = (X + X.transpose(0, 2, 1)) / 2
    X[rng.random(X.shape) < 0.45] = 0
    X[::7] = np.round(X[::7] * 4) / 4            # tied weights
    X[::11] = 0                                   # empty layers
    X[5::13, 0, 1] = X[5::13, 1, 0] = 0.3         # asymmetric single links
    X[5::13, 1, 0] = 0
    for min_nodes in (2, 3):
        with contextlib.redirect_stdout(io.StringIO()):
            r0, V0, Q0, _ = original(X, n_jobs=1, seed=0, min_nodes=min_nodes, layers_last=False)
        assert np.array_equal(comembership_sum(X, min_nodes), V0)
        r1, V1, Q1 = link_consensus([X[:1000], X[1000:]], min_nodes, rng=0, return_vs=True, n_jobs=1)
        assert (r1, Q1) == (r0, Q0) and np.array_equal(V1, V0)
    # worker processes give the same sum
    import nif_toolbox.networks.link_communities as lcm
    monkeypatch.setattr(lcm, "PARALLEL_MIN_LAYERS", 100)
    r2, V2, _ = link_consensus([X[i:i + 500] for i in range(0, 3000, 500)], 3, rng=0, return_vs=True,
                               n_layers=3000, n_jobs=2)
    assert np.array_equal(V2, comembership_sum(X, 3))


def test_louvain_two_blocks():
    A = np.zeros((10, 10))
    A[:5, :5] = 1
    A[5:, 5:] = 1
    np.fill_diagonal(A, 0)
    M, Q = community_louvain(A, rng=0)
    assert len(set(M[:5])) == 1 and len(set(M[5:])) == 1 and M[0] != M[5]


def test_snm3f_testdata():
    from scipy.io import loadmat
    d = loadmat(str(ROOT / "tests" / "snm3f_testdata.mat"))
    best = max((snm3f(d["Mb"], 3, 3, 10, orthogonalize=True, rng=r) for r in range(5)), key=lambda o: o["VAF"])
    assert best["VAF"] > 0.97


def test_opnmf_recovers_parts():
    rng = np.random.default_rng(0)
    W = np.zeros((30, 3))
    W[:10, 0] = W[10:20, 1] = W[20:, 2] = 1
    X = W @ rng.random((3, 40)) + 0.01 * rng.random((30, 40))
    Wo, H, info = opnmf(X, 3)
    C = np.abs(np.corrcoef(W.T, Wo.T)[:3, 3:])
    assert C.max(axis=1).min() > 0.95 and info["VAF"] > 0.9


def test_factorisation_input_has_no_nan():
    X = np.array([[np.nan, 1.0], [np.inf, 2.0], [1.0, 1.0]])
    W, H, info = opnmf(X, 1)
    assert np.all(np.isfinite(W)) and info["n_nonfinite_zeroed"] == 2


@pytest.fixture(scope="module")
def cohort():
    return simulate_cohort(n_participants=8, n_muscles=5, n_trials=15, n_samples=300, seed=1)


def test_pipeline_order_of_operations(cohort, monkeypatch):
    data, clin, groups, names = cohort
    data = [(e, t) for e, t in data]
    data[0][0][0][:, 2] = 0.0  # constant chunk -> degenerate estimates must not leak NaN
    fsets = [preprocess(e, t, names, ["F"], PreprocessConfig(fs=1000)) for e, t in data]
    import nif_toolbox.pipelines.run as runmod
    seen = {}
    real_lc, real_op = runmod.link_consensus, runmod.opnmf

    def spy_lc(layers, *a, **k):
        layers = [L for X in layers for L in (X if np.ndim(X) == 3 else [X])]   # stacks -> layers
        seen.setdefault("lc", layers)
        return real_lc(layers, *a, **k)

    def spy_op(X, *a, **k):
        seen.setdefault("X", X)
        return real_op(X, *a, **k)

    monkeypatch.setattr(runmod, "link_consensus", spy_lc)
    monkeypatch.setattr(runmod, "opnmf", spy_op)
    res = run_pipeline(fsets, [f"P{i}" for i in range(8)], PIDConfig(models=("R",), n_jobs=1))
    # link consensus sees thresholded *unnormalised* PID; OPNMF sees thresholded / JMI
    p, c, g = res.layers[0]
    first = seen["lc"][0]
    assert np.allclose(res.layout.to_vec(first), res.thr[p][g, c, :, 0])
    with np.errstate(all="ignore"):
        expected = np.nan_to_num(res.thr[p][g, c, :, 0] / res.jmi[p][g, c])
    assert np.allclose(seen["X"][:, 0], expected)
    assert np.all(np.isfinite(seen["X"]))
    # no neural significance masking: thresholded values are a subset of raw values
    raw = res.raw[p][g, c, :, 0]
    thr = res.thr[p][g, c, :, 0]
    assert np.all((thr == 0) | np.isclose(thr, raw))


def test_spacetime_and_bands(cohort, monkeypatch):
    """Space-time ranks, separately: link-community consensus (default) on the spatial multiplex
    (channel x channel, one per time pair) and Louvain consensus (EMG2Task Consensus.m) on the
    temporal multiplex (T x T, one per spatial edge)."""
    data, clin, groups, names = cohort
    cfg = PreprocessConfig(fs=1000, mode="bands", bands=[Band("Beta", 12, 30, True, True)],
                           time_normalise=60, bin_step=10)
    fsets = [preprocess(e, t, names, ["F"], cfg) for e, t in data[:3]]
    import nif_toolbox.pipelines.run as runmod
    calls = []

    def spy(name):
        real = getattr(runmod, name)

        def f(layers, *a, **k):
            layers = [L for X in layers for L in (X if np.ndim(X) == 3 else [X])]   # stacks -> layers
            calls.append((name, {L.shape for L in layers}))
            return real(layers, *a, **k)
        return f

    for name in ("louvain_consensus", "link_consensus"):
        monkeypatch.setattr(runmod, name, spy(name))
    res = run_pipeline(fsets, ["A", "B", "C"], PIDConfig(domain="spacetime", pair_types=("amp-amp",),
                                                         snm3f_reps=1, n_jobs=1, models=("R",)))
    assert calls == [("link_consensus", {(5, 5)}), ("louvain_consensus", {(6, 6)})]   # spatial, then temporal
    m = res.models["R"]
    assert isinstance(m.rank, tuple) and m.consensus_matrix.shape == (5, 5)
    assert m.consensus_matrix_t.shape == (6, 6)
    cn = res.component_networks("R")
    assert cn["temporal"][0][1].shape == (6, 6)
    # space-time heuristic: kept values survive both the spatial and the temporal threshold
    st, sp, tm = res.thr[0], res.raw[0]["sp_thr"], res.raw[0]["tm_thr"]
    assert np.all((st == 0) | ((sp > 0) & (tm > 0)))


def test_feature_combinations_and_within_channel():
    from nif_toolbox.pipelines.common import build_networks
    from nif_toolbox.preprocessing.signals import Node
    nodes = [Node(m, f"C{m}", b, k, 2 if k == "phase" else 1)
             for m in range(3) for b in ("Theta", "Beta") for k in ("amp", "phase")]
    # envelope-like single feature: undirected, no diagonal possible
    nets, L = build_networks(nodes, ("amp-amp",), features=[("Beta", "amp")], within=True)
    assert [n.name for n in nets] == ["Beta-Amp"] and not L.directed and not L.within and L.E == 3
    # amp-amp across bands: lower triangle + diagonal (within-channel Theta-Amp x Beta-Amp)
    nets, L = build_networks(nodes, ("amp-amp",), within=True)
    assert [n.name for n in nets] == ["Theta-Amp", "Theta-Amp x Beta-Amp", "Beta-Amp"]
    assert not L.directed and L.within and L.E == 3 + 3
    assert [tuple(e) for e in L.edges] == [(0, 1), (0, 2), (1, 2), (0, 0), (1, 1), (2, 2)]   # diagonal last
    assert len(nets[0].compute) == 3                              # pairs only, no diagonal
    assert len(nets[1].compute) == 6                              # pairs + diagonal
    A = L.to_square(np.arange(1.0, 7.0))
    assert np.allclose(A, A.T) and np.allclose(np.diag(A), [4, 5, 6])
    assert np.allclose(L.to_vec(A), np.arange(1.0, 7.0))
    # four combinations; amp-phase and phase-amp hold the two node orders, so both are kept
    nets, L = build_networks(nodes, ("amp-amp", "phase-phase", "amp-phase", "phase-amp"), cross_band=False)
    assert [n.name for n in nets] == ["Theta-Amp", "Theta-Phase", "Theta-Amp x Theta-Phase", "Theta-Phase x Theta-Amp",
                                      "Beta-Amp", "Beta-Phase", "Beta-Amp x Beta-Phase", "Beta-Phase x Beta-Amp"]
    nets, _ = build_networks(nodes, ("phase-amp",))
    assert [n.name for n in nets] == ["Theta-Phase x Theta-Amp", "Theta-Phase x Beta-Amp", "Beta-Phase x Beta-Amp"]
    nets, _ = build_networks(nodes, ("amp-phase", "phase-amp"))
    assert len(nets) == 6
    # space-time: same layout, one value per channel pair
    nets, L = build_networks(nodes, ("amp-amp",), domain="spacetime")
    assert len(nets[0].compute) == 3 and L.E == 3


def test_louvain_consensus_two_cliques():
    from nif_toolbox.networks.louvain import louvain_consensus
    A = np.zeros((8, 8))
    A[:4, :4] = 1
    A[4:, 4:] = 1
    A[3, 4] = A[4, 3] = 0.05
    np.fill_diagonal(A, 0)
    assert louvain_consensus([A, A, A], rng=0) == 2


def test_within_channel_spatial_pipeline(cohort):
    data, clin, groups, names = cohort
    bands = [Band("Theta", 4, 8, True, False), Band("Beta", 12, 30, True, False)]
    fsets = [preprocess(e, t, names, ["F"], PreprocessConfig(fs=1000, mode="bands", bands=bands))
             for e, t in data[:3]]
    res = run_pipeline(fsets, ["A", "B", "C"], PIDConfig(within_channel=True, n_jobs=1, models=("R",)))
    g_sym = [n.name for n in res.networks].index("Theta-Amp")
    g_x = [n.name for n in res.networks].index("Theta-Amp x Beta-Amp")
    A = res.layout.to_square(res.raw[0][g_sym, 0, :, 0])
    B = res.layout.to_square(res.raw[0][g_x, 0, :, 0])
    assert np.allclose(A, A.T) and np.allclose(np.diag(A), 0)
    assert np.any(np.diag(B) > 0)
    W = res.component_networks("R")[0][1]
    assert W.shape == (5, 5)


def test_nicf_recovers_groups_and_requires_clinical(cohort):
    from nif_toolbox.nicf.run import NICFConfig, run_nicf
    from nif_toolbox.nicf.clustering import tree_layout
    data, clin, groups, names = simulate_cohort(n_participants=12, n_muscles=6, n_trials=20, n_samples=400, seed=3)
    fsets = [preprocess(e, t, names, ["F"], PreprocessConfig(fs=1000)) for e, t in data]
    res = run_pipeline(fsets, [f"P{i}" for i in range(12)], PIDConfig(n_jobs=1))
    F, fn = res.activation_features()
    with pytest.raises(ValueError):
        run_nicf(F, fn, [f"P{i}" for i in range(12)], None, NICFConfig())
    for rec in (False, True):
        out = run_nicf(F, fn, [f"P{i}" for i in range(12)], clin, NICFConfig(recursive=rec))
        lab = out.labels_first
        ari_like = max(np.mean(lab == groups), np.mean(lab == 1 - groups))
        assert ari_like == 1.0
        order, segs, leaf_y, pts = tree_layout(out.tree)
        assert sorted(order) == list(range(12))
        assert out.stats_first["rows"][0]["p"] < 0.05


def test_discrete_target_must_be_binary():
    from nif_toolbox.nicf.mrmr import mrmr_sfbs_pid
    rng = np.random.default_rng(0)
    F = rng.normal(size=(40, 4))
    y = np.repeat([3, 7], 20)                      # any two labels are accepted
    F[:, 0] += (y == 7)
    assert mrmr_sfbs_pid(F, y, discrete=True).selected
    for bad in (np.repeat([0, 1, 2], [14, 13, 13]), np.zeros(40)):
        with pytest.raises(ValueError, match="must have exactly 2"):
            mrmr_sfbs_pid(F, bad, discrete=True)
    mrmr_sfbs_pid(F, np.repeat([0, 1, 2, 3], 10), discrete=False)   # continuous mode is unaffected


def test_mrmr_n_eff_weakens_significance():
    from nif_toolbox.nicf.mrmr import mrmr_sfbs_pid
    rng = np.random.default_rng(1)
    y = rng.normal(size=80)
    F = rng.normal(size=(80, 6)); F[:, :3] += 0.4 * y[:, None]
    full = {tuple(r[:2]): r[2:] for r in mrmr_sfbs_pid(F, y).pid_pairs}
    small = {tuple(r[:2]): r[2:] for r in mrmr_sfbs_pid(F, y, n_eff=10).pid_pairs}
    common = set(full) & set(small)
    assert common
    assert sum((small[k] != 0).sum() for k in common) < sum((full[k] != 0).sum() for k in common)


def test_mrmr_computes_only_scored_pairs():
    """Pair PIDs are computed lazily: only (candidate, selected) pairs, never all nf^2/2."""
    from nif_toolbox.nicf.mrmr import mrmr_sfbs_pid
    rng = np.random.default_rng(2)
    y = (rng.random(60) < 0.5).astype(float)
    F = rng.normal(size=(60, 30)); F[:, :3] += np.outer(y, [1.5, 1.0, 0.8])
    res = mrmr_sfbs_pid(F, y, discrete=True)
    fwd = res.forward_order
    pairs = {tuple(sorted(map(int, r[:2]))) for r in res.pid_pairs}
    assert all(set(p) & set(fwd) for p in pairs)            # every pair involves a selected feature
    assert len(pairs) < 30 * 29 // 2
    assert all(tuple(sorted((a, b))) in pairs for i, a in enumerate(fwd) for b in fwd[:i])


def test_copnorm_auto_ties_rule():
    from nif_toolbox.info.gcmi import copnorm
    from nif_toolbox.info.pid import copnorm_auto
    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    assert np.array_equal(copnorm_auto(x), copnorm(x[None]))              # no ties: unchanged
    few = x.copy(); few[:5] = 0                                              # 96% unique: plain copnorm
    assert np.array_equal(copnorm_auto(few), copnorm(few[None]))
    sp = x.copy(); sp[:40] = 0                                               # 61% unique: ties share a value
    c = copnorm_auto(sp)[0]
    assert np.unique(c[:40]).size == 1
    p = rng.permutation(100)                                                 # and row order no longer matters
    assert np.allclose(copnorm_auto(sp[p])[0], c[p])
    assert np.all(copnorm_auto(np.ones(50)) == 0)                            # constant -> zeros


def test_leiden_reports_weighted_modularity():
    # leidenalg's part.q ignores edge weights; the toolbox must report weighted Q
    import igraph as ig
    from nif_toolbox.networks.leiden import leiden_partition
    rng = np.random.default_rng(0)
    A = rng.random((20, 20)); A = (A + A.T) / 2
    A[:10, :10] += 0.5; A[10:, 10:] += 0.5
    np.fill_diagonal(A, 0)
    lab, q = leiden_partition(A, seed=0)
    k, m2 = A.sum(1), A.sum()
    manual = ((A - np.outer(k, k) / m2) * (lab[:, None] == lab[None, :])).sum() / m2
    assert len(np.unique(lab)) == 2 and q > 0.1 and abs(q - manual) < 1e-9



def test_bands_never_rectify():
    # bands: band-pass and Hilbert on the raw signal; rectification is only for the envelope mode
    from nif_toolbox.preprocessing.signals import (Band, PreprocessConfig, amplitude_phase, bandpass,
                                                   preprocess)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 1))
    out = preprocess([x], None, ["m"], [], PreprocessConfig(fs=1000, mode="bands",
                                                            bands=[Band("Beta", 12, 30, True, True)]))
    amp, c, s_ = amplitude_phase(bandpass(x, 1000, 12, 30, 4))
    assert np.allclose(out.trials[0], np.column_stack([amp[:, 0], c[:, 0], s_[:, 0]]))
    assert not hasattr(PreprocessConfig(), "rectify_bands")



def test_band_and_full_wave_amplitude_options():
    # each waveform (band-passed or full wave) is either rectified or Hilbert-transformed;
    # phase always comes from the Hilbert transform of the unrectified waveform
    from nif_toolbox.preprocessing.signals import (Band, PreprocessConfig, amplitude_phase, bandpass,
                                                   lowpass_envelope, preprocess)
    from scipy.signal import hilbert
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 2)) + 0.3
    bands = [Band("Beta", 12, 30, True, True), Band("Full", 0, 0, True, True)]
    xb = bandpass(x, 1000, 12, 30, 4)
    xf = x - x.mean(0)
    for mode, amp_fn in (("hilbert", lambda w: amplitude_phase(w)[0]), ("rectified", np.abs)):
        out = preprocess([x], None, ["a", "b"], [], PreprocessConfig(fs=1000, mode="bands", bands=bands,
                                                                     band_amplitude=mode)).trials[0]
        exp = []
        for m in range(2):
            for w in (xb, xf):
                _, c, s_ = amplitude_phase(w)
                exp += [amp_fn(w)[:, m], c[:, m], s_[:, m]]
        assert np.allclose(out, np.column_stack(exp))
    env_h = preprocess([x], None, ["a", "b"], [], PreprocessConfig(fs=1000, envelope_amplitude="hilbert")).trials[0]
    assert np.allclose(env_h, lowpass_envelope(np.abs(hilbert(xf, axis=0)), 1000, 20, 4, rectify=False))
    env_r = preprocess([x], None, ["a", "b"], [], PreprocessConfig(fs=1000)).trials[0]
    assert np.allclose(env_r, lowpass_envelope(np.abs(x), 1000, 20, 4, rectify=False))
    with pytest.raises(ValueError):
        PreprocessConfig(band_amplitude="squared")


def test_band_filter_hp_lp():
    """band_filter='hp_lp': Butterworth high-pass at the low edge, then low-pass at the high edge."""
    from scipy.signal import butter, sosfiltfilt
    from nif_toolbox.preprocessing.signals import Band, PreprocessConfig, amplitude_phase, preprocess
    fs = 250.0
    t = np.arange(0, 20, 1 / fs)
    x = (np.sin(2 * np.pi * 20 * t) + np.sin(2 * np.pi * 2 * t) + np.sin(2 * np.pi * 70 * t))[:, None]
    cfg = PreprocessConfig(fs=fs, mode="bands", bands=[Band("Beta", 12, 30, True, True)], band_filter="hp_lp")
    out = preprocess([x], None, ["m"], None, cfg).trials[0]
    xb = sosfiltfilt(butter(4, 12 / (fs / 2), "high", output="sos"), x, axis=0)
    xb = sosfiltfilt(butter(4, 30 / (fs / 2), "low", output="sos"), xb, axis=0)
    amp, c, s = amplitude_phase(xb)
    assert np.allclose(out, np.column_stack([amp[:, 0], c[:, 0], s[:, 0]]))
    mid = slice(len(t) // 4, 3 * len(t) // 4)
    assert abs(np.median(out[mid, 0]) - 1.0) < 0.05          # 20 Hz passes, 2 and 70 Hz removed
    with pytest.raises(ValueError):
        PreprocessConfig(band_filter="fir")


def _null_test_pairs(k=40, n=40):
    from nif_toolbox.info.neural_pid import _estimator, get_estimator
    rng = np.random.default_rng(5)
    X = rng.normal(size=(k, n, 3))
    X[..., 1] += X[..., 0] * rng.uniform(-0.8, 0.8, (k, 1))
    X[..., 2] += X[..., 0] * 0.3 + X[..., 1] * 0.3
    C = np.array([np.corrcoef(x.T) for x in X])
    r = C[:, 0, 1], C[:, 0, 2], C[:, 1, 2]
    return _estimator(1, 1), r, get_estimator().predict_from_correlations(*r)["atoms"], n


def test_stable_null_independent_of_batch_and_source_order():
    from nif_toolbox.info.stable_null import stable_p_values
    est, r, atoms, n = _null_test_pairs()
    p = stable_p_values(est, *r, atoms, n)
    est.rng = np.random.default_rng(123)                       # no dependence on any RNG state
    sub = [7, 3, 21]
    assert np.array_equal(stable_p_values(est, *(v[sub] for v in r), atoms[sub], n), p[sub])
    swapped = stable_p_values(est, r[0], r[2], r[1], atoms[:, [0, 2, 1, 3]], n)
    assert np.allclose(swapped[:, [0, 2, 1, 3]], p, atol=2 / 1025)


def test_stable_null_matches_monte_carlo():
    from nif_toolbox.info.neural_pid import get_estimator
    from nif_toolbox.info.stable_null import stable_p_values
    est, r, atoms, n = _null_test_pairs()
    mc = get_estimator().predict_from_correlations(*r, n, n_null=4000, seed=1)["p_values"]
    p = stable_p_values(est, *r, atoms, n)
    assert np.abs(p - mc).max() < 0.05
    assert np.abs((p - mc).mean(0)).max() < 0.01


def test_mrmr_selection_independent_of_feature_order():
    from nif_toolbox.nicf.mrmr import mrmr_sfbs_pid
    rng = np.random.default_rng(1)
    y = (rng.random(52) < 0.5).astype(float)
    F = rng.normal(size=(52, 25)); F[:, :4] += np.outer(y, [1.5, 1.0, 0.8, 0.6])
    ref = mrmr_sfbs_pid(F, y, discrete=True)
    perm = rng.permutation(25)
    res = mrmr_sfbs_pid(F[:, perm], y, discrete=True)
    assert [int(perm[i]) for i in res.forward_order] == ref.forward_order
    assert [int(perm[i]) for i in res.selected] == ref.selected

def test_settings_round_trip(tmp_path):
    from nif_toolbox import settings as S
    from nif_toolbox.io.loaders import Participant
    from nif_toolbox.nicf.run import NICFConfig
    from nif_toolbox.pipelines.common import PIDConfig
    from nif_toolbox.preprocessing.signals import Band, PreprocessConfig

    pre = PreprocessConfig(fs=2000.0, mode="bands", bands=[Band("Beta", 12, 30, True, True), Band("Full", 0, 0)],
                           time_normalise=100, bin_step=10, band_amplitude="rectified", band_filter="hp_lp")
    pid = PIDConfig(domain="spacetime", pair_types=("amp-amp", "amp-phase"), features=[("Beta", "amp")],
                    task_columns=[0], seed=7, rank_override={"R": (3, 2), "S": 4}, models=("R", "S"))
    nicf = NICFConfig(p_value=0.9, gamma=1.5, recursive=False, n_null=512)
    parts = [Participant("P1", "a.csv", "b.csv", emg_var="emg")]
    d = S.build(data=S.data_section(parts, 2000, "trial_length", 400, [0]),
                preprocessing=S.preprocessing_section(pre, ["ch1", "ch2"]),
                functional_networks=S.pid_section(pid, ["speed"]), nicf=S.nicf_section(nicf, clinical_file="c.csv"))
    path = S.write(tmp_path / "s.json", d)
    back = S.read(path)
    assert S.preprocess_config(back["preprocessing"]) == pre
    assert back["preprocessing"]["channels"] == ["ch1", "ch2"]
    p2 = S.pid_config(back["functional_networks"])
    assert p2.rank_override == {"R": (3, 2), "S": 4} and p2.features == [("Beta", "amp")]
    assert p2.pair_types == pid.pair_types and p2.models == pid.models and p2.seed == 7
    assert back["functional_networks"]["task_names"] == ["speed"]
    assert S.nicf_config(back["nicf"]) == nicf
    assert back["data"]["participants"][0]["time_series_variable"] == "emg"
    (tmp_path / "bad.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        S.read(tmp_path / "bad.json")


def test_stable_significance_matches_p_values():
    """The early-stopping test gives exactly the decisions of the full p-values, at several cut-offs."""
    from nif_toolbox.info.stable_null import stable_p_values, stable_significance
    est, r, atoms, n = _null_test_pairs()
    atoms = atoms.copy()
    atoms[3] = np.nan                                           # NaN atoms are never significant
    p = stable_p_values(est, *r, atoms, n)
    for alpha in (0.01, 0.05, 0.2):
        s = stable_significance(est, *r, atoms, n, alpha)
        assert np.array_equal(s, np.nan_to_num(p, nan=1.0) < alpha), alpha
        assert s[(p >= alpha) | np.isnan(p)].sum() == 0
    assert np.array_equal(stable_significance(est, *r, atoms, n, 0.05, chunk=1024), p < 0.05)
    # any number of permutations (not only powers of 2): p on a 1/(N+1) grid, same decisions
    p100 = stable_p_values(est, *r, atoms, n, n_points=100)
    ok = np.isfinite(p100)
    assert np.allclose(p100[ok] * 101, np.round(p100[ok] * 101)) and np.nanmin(p100) >= 1 / 101 - 1e-12
    for alpha in (0.02, 0.05, 0.2):
        assert np.array_equal(stable_significance(est, *r, atoms, n, alpha, n_points=100),
                              np.nan_to_num(p100, nan=1.0) < alpha), alpha
    from nif_toolbox.nicf.run import NICFConfig, check_null_size
    assert NICFConfig().n_null == 100
    check_null_size(0.95, 100)
    with pytest.raises(ValueError, match="at least 200 permutations"):
        check_null_size(0.995, 100)


def test_cmi_matches_gcmi_cmi_ggg():
    """Closed-form CMI from covariances equals Ince's gcmi.cmi_ggg (bias-corrected), for every source size."""
    from nif_toolbox.info.gcmi import cmi_ggg
    from nif_toolbox.info.pid import cmi_from_cov
    rng = np.random.default_rng(0)
    for d1, d2 in ((1, 1), (1, 2), (2, 1), (2, 2)):
        for K in (30, 400):
            d = d1 + d2 + 1
            X = rng.normal(size=(d, d)) @ rng.normal(size=(d, K))
            X = X - X.mean(axis=1, keepdims=True)
            C = X @ X.T / (K - 1)
            ref = cmi_ggg(X[:d1], X[d1:d1 + d2], X[-1:], True, True)
            assert abs(cmi_from_cov(C[None], d1, d2, K)[0] - ref) < 1e-9
            ref_nb = cmi_ggg(X[:d1], X[d1:d1 + d2], X[-1:], False, True)
            assert abs(cmi_from_cov(C[None], d1, d2, K, biascorrect=False)[0] - ref_nb) < 1e-9


def test_cmi_equals_gcmi_gccmi_ccc_and_ccd():
    """compute_cmi (copnorm once, then cmi_ggg / mi_gg with copnorm switched off) equals the
    gcmi functions called on the raw data: gccmi_ccc for a continuous task, gccmi_ccd for a
    discrete one with several categories; for 1- and 2-variable sources."""
    import warnings
    from nif_toolbox.info import gcmi
    from nif_toolbox.info.cmi import compute_cmi, discrete_codes
    rng = np.random.default_rng(3)
    for K, n_cat in ((120, 2), (600, 3), (3000, 5)):
        X = rng.gamma(2.0, size=(K, 6))                       # skewed, raw (not copula-normalised)
        X[:, 1] += X[:, 0]
        task_d = rng.choice([1.5, 4.0, 7.0, 9.0, 12.0][:n_cat], size=K)
        X[:, 5] += task_d
        Y = np.column_stack([X[:, 0] + rng.normal(size=K), task_d])
        sl = [(0, 1), (1, 2), (2, 4), (4, 5), (5, 6)]             # node 2 has 2 variables
        trip = np.array([(a, b, k) for a in range(5) for b in range(5) if a != b for k in (0, 1)])
        got, bad, _ = compute_cmi(X, sl, Y, trip, [False, True], n_threads=2 if K > 1000 else None)
        z, zm, cats = discrete_codes(task_d)
        assert zm == n_cat and np.array_equal(cats[z], task_d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = [gcmi.gccmi_ccc(X[:, slice(*sl[a])].T, X[:, slice(*sl[b])].T, Y[:, 0][None]) if k == 0 else
                   gcmi.gccmi_ccd(X[:, slice(*sl[a])].T, X[:, slice(*sl[b])].T, z, zm)[0] for a, b, k in trip]
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
        assert bad == 0


def test_cmi_discrete_checks_and_failures():
    from nif_toolbox.info.cmi import check_discrete_task, compute_cmi
    rng = np.random.default_rng(4)
    assert check_discrete_task(np.repeat([0.0, 1.0, 2.0], 50), "g", 2) == 3
    with pytest.raises(ValueError, match="single value"):             # 1 + 1e-12 is the same category
        check_discrete_task(np.repeat([1.0, 1.0 + 1e-12], 50), "g", 2)
    with pytest.raises(ValueError, match="single value"):
        check_discrete_task(np.ones(100), "g", 2)
    with pytest.raises(ValueError, match="fewer than 4 samples"):
        check_discrete_task(np.r_[np.zeros(100), np.linspace(0.1, 0.9, 30)], "g", 2)
    # constant source: gcmi.copnorm orders the ties by position (as in gcmi), so the CMI is ~0, and the
    # repeated-values condition of gcmi's warning is reported
    X = np.column_stack([rng.normal(size=200), np.zeros(200)])
    cm, bad, rep = compute_cmi(X, [(0, 1), (1, 2)], rng.normal(size=(200, 1)), np.array([[0, 1, 0]]), [False])
    assert abs(cm[0]) < 0.03 and bad == 0 and rep


def test_compute_pid_measures_flags():
    """pid=False skips the networks (atoms 0); cmi=True adds I(i; j | k); a degenerate triplet is zeroed."""
    rng = np.random.default_rng(1)
    K = 300
    T = rng.normal(size=K)
    A = rng.normal(size=K)
    F = copnorm_columns(np.column_stack([A + 0.3 * rng.normal(size=K), A + 0.3 * rng.normal(size=K),
                                         T + rng.normal(size=K), np.zeros(K)]))
    Tm = copnorm_columns(T[:, None])
    sl = [(i, i + 1) for i in range(4)]
    trip = np.array([[0, 1, 0], [0, 2, 0], [0, 3, 0]])
    both = compute_pid(F, sl, Tm, trip, cmi=True)
    only = compute_pid(F, sl, Tm, trip, pid=False, cmi=True)
    pid_only = compute_pid(F, sl, Tm, trip)
    assert pid_only.cmi is None and np.array_equal(pid_only.atoms, both.atoms)
    assert np.all(only.atoms == 0) and np.array_equal(only.cmi, both.cmi)
    assert both.cmi[0] > 1.0 and abs(both.cmi[1]) < 0.05       # shared non-task signal vs independent
    assert both.cmi[2] == 0 and both.n_zeroed >= 1               # constant channel: degenerate -> 0


def test_percolation_threshold_matches_bisection_reference():
    """The exact-connectivity percolation gives bit-identical thresholds to the component-count bisection."""
    from nif_toolbox.networks.thresholding import (_modified_percolation_analysis_bisect,
                                                   modified_percolation_analysis)
    rng = np.random.default_rng(1)
    for trial in range(1200):
        n = int(rng.integers(1, 30))
        A = rng.normal(size=(n, n))
        kind = trial % 6
        if kind in (0, 1):
            A = (A + A.T) / 2
        if kind == 1:
            A = np.abs(A)
        if kind == 2:
            A[rng.random((n, n)) < 0.6] = 0
        if kind == 3:
            A = np.round(A, 1)
        if kind == 4:
            A[rng.random((n, n)) < 0.9] = 0
        if kind == 5:
            A = np.full((n, n), 0.3)
        if trial % 3 == 0:
            np.fill_diagonal(A, 0)
        assert modified_percolation_analysis(A) == _modified_percolation_analysis_bisect(A)


def test_trial_preview_with_time_normalised_task():
    """Task rows time-normalised (e.g. 101 points) while the signal trial has more samples."""
    from matplotlib.figure import Figure
    from nif_toolbox.gui.plots import plot_trial_preview
    rng = np.random.default_rng(0)
    fig = Figure()
    plot_trial_preview(fig, rng.normal(size=(1449, 4)), ["a", "b", "c", "d"], rng.normal(size=(101, 15)),
                       [f"T{i}" for i in range(15)], 1259.26, title="t")
    task_ax = fig.axes[4]
    assert len(task_ax.lines) == 15
    assert np.isclose(task_ax.lines[0].get_xdata()[-1], 1448 / 1259.26)


@pytest.mark.parametrize("case", ["csv_id_column", "mat_3d", "npy_single", "npz_n_trials", "tsv_no_header",
                                  "txt_trial_length"])
def test_export_preprocessed_round_trip(tmp_path, case):
    """Exported files keep each input's format and layout, and load back to the preprocessed data."""
    import pandas as pd
    from scipy.io import savemat
    from nif_toolbox.export import export_preprocessed
    from nif_toolbox.io.loaders import Participant, TrialSpec
    from nif_toolbox.preprocessing.signals import PreprocessConfig, preprocess
    rng = np.random.default_rng(1)
    K, T, C = 4, 300, 3
    sig = [rng.normal(size=(T, C)) for _ in range(K)]
    task = [np.cumsum(rng.normal(size=(T, 2)), axis=0) for _ in range(K)]
    src = tmp_path / "in"
    src.mkdir()
    names = ["TA", "GM", "SOL"]
    if case == "csv_id_column":           # trial-ID column in the middle, header; per-trial task csv
        X = np.vstack([np.insert(s, 1, k + 7, axis=1) for k, s in enumerate(sig)])
        pd.DataFrame(X, columns=["TA", "trial", "GM", "SOL"]).to_csv(src / "p1.csv", index=False)
        pd.DataFrame([t[0] for t in task], columns=["speed", "load"]).to_csv(src / "t1.csv", index=False)
        task = [np.repeat(t[:1], T, axis=0) for t in task]
        spec, es, ts = TrialSpec("id_column", 1), src / "p1.csv", src / "t1.csv"
    elif case == "mat_3d":                # [T x C x trials] signals and task
        savemat(src / "p1.mat", {"emg": np.stack(sig, 2)})
        savemat(src / "t1.mat", {"task": np.stack(task, 2)})
        spec, es, ts = TrialSpec(), src / "p1.mat", src / "t1.mat"
    elif case == "npy_single":
        sig, task = [np.vstack(sig)], [np.vstack(task)]
        np.save(src / "p1.npy", sig[0])
        np.save(src / "t1.npy", task[0])
        spec, es, ts = TrialSpec(), src / "p1.npy", src / "t1.npy"
    elif case == "npz_n_trials":
        np.savez(src / "p1.npz", data=np.vstack(sig))
        np.savez(src / "t1.npz", task=np.vstack(task))
        spec, es, ts = TrialSpec("n_trials", K), src / "p1.npz", src / "t1.npz"
    elif case == "tsv_no_header":
        pd.DataFrame(np.vstack(sig)).to_csv(src / "p1.tsv", sep="\t", index=False, header=False)
        pd.DataFrame(np.vstack(task)).to_csv(src / "t1.tsv", sep="\t", index=False, header=False)
        spec, es, ts = TrialSpec("trial_length", T), src / "p1.tsv", src / "t1.tsv"
    else:
        pd.DataFrame(np.vstack(sig), columns=names).to_csv(src / "p1.txt", sep=" ", index=False)
        pd.DataFrame(np.vstack(task), columns=["a", "b"]).to_csv(src / "t1.txt", sep=" ", index=False)
        spec, es, ts = TrialSpec("trial_length", T), src / "p1.txt", src / "t1.txt"
    p = Participant("p1", str(es), str(ts), trial_spec=spec).load()
    cfg = PreprocessConfig(fs=1000.0, mode="envelope", downsample_fs=250.0)
    fs = preprocess(p.emg_trials, p.task_trials, p.channel_names, p.task_names, cfg, list(range(C)))
    out = tmp_path / "out"
    files = export_preprocessed([p], [fs], out, {"time_normalise": None})
    assert sorted(f.name for f in files) == sorted([f"p1_processed{es.suffix}", f"t1_processed{ts.suffix}",
                                                    "nit_preprocessed.json", "nit_preprocessed.npz"])
    # load back with the same trial settings, the new trial length where it was a fixed length
    spec2 = TrialSpec("trial_length", len(fs.trials[0])) if spec.mode == "trial_length" else spec
    q = Participant("p1", str(out / f"p1_processed{es.suffix}"), str(out / f"t1_processed{ts.suffix}"),
                    trial_spec=spec2).load()
    assert len(q.emg_trials) == len(fs.trials)
    for a, b in zip(q.emg_trials, fs.trials):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)
    for a, b in zip(q.task_trials, fs.task_trials):
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)
    if p.channel_names[0] == "TA":        # the header is kept, with feature names
        assert q.channel_names == [f"{n}|Envelope" for n in names] or "Envelope" in q.channel_names[0]
    if case == "csv_id_column":           # trial IDs back in the same column with the same values
        df = pd.read_csv(out / "p1_processed.csv")
        assert list(df.columns)[1] == "trial" and sorted(df["trial"].unique()) == [7, 8, 9, 10]


def test_task_parameters_with_up_to_10_values_are_discrete(tmp_path):
    """At load, a task parameter with 2-10 distinct values (over all participants) is discrete and
    recoded 0 .. N-1; more values: continuous. Preprocessing never interpolates the codes, and the
    exported task files hold the original values."""
    import pandas as pd
    from nif_toolbox.io.loaders import Participant, TrialSpec, classify_tasks
    from nif_toolbox.preprocessing.signals import PreprocessConfig, preprocess
    rng = np.random.default_rng(3)
    parts = []
    for k, levels in enumerate(([7.0, 1.0, 3.0], [3.0, 7.0, 7.0])):
        n = 3 * 40
        pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"]).to_csv(tmp_path / f"e{k}.csv", index=False)
        lab = np.repeat(levels, 40)
        lab[45:50] = 1.0                                  # label changes within trial 2
        many = np.round(rng.normal(size=n), 2)            # continuous
        ten = np.arange(n) % 10 + 0.5                     # exactly 10 values: discrete
        pd.DataFrame({"lab": lab, "many": many, "ten": ten}).to_csv(tmp_path / f"t{k}.csv", index=False)
        parts.append(Participant(f"P{k}", str(tmp_path / f"e{k}.csv"), str(tmp_path / f"t{k}.csv"),
                                 trial_spec=TrialSpec("n_trials", 3)).load())
    raw_lab = np.vstack(parts[0].task_trials)[:, 0].copy()
    cats = classify_tasks(parts)
    assert cats[0] == [1.0, 3.0, 7.0] and cats[1] is None and cats[2] == [x + 0.5 for x in range(10)]
    codes = np.vstack(parts[0].task_trials)[:, 0]
    assert set(codes) == {0.0, 1.0, 2.0} and np.array_equal(np.asarray(cats[0])[codes.astype(int)], raw_lab)
    assert set(np.vstack(parts[1].task_trials)[:, 2]) == set(range(10))
    assert all(p.task_categories == cats for p in parts)
    cfg = PreprocessConfig(fs=100.0, mode="none", time_normalise=33, bin_step=3)
    fs = preprocess(parts[0].emg_trials, parts[0].task_trials, parts[0].channel_names, parts[0].task_names,
                    cfg, task_categories=parts[0].task_categories)
    Y = np.vstack(fs.task_trials)
    assert set(np.unique(Y[:, 0])) <= {0.0, 1.0, 2.0} and set(np.unique(Y[:, 2])) <= set(range(10))
    assert len(np.unique(Y[:, 1])) > 10                   # continuous column still interpolated/averaged
    assert fs.task_discrete(0) and not fs.task_discrete(1) and fs.task_discrete(2)
    assert set(np.unique(np.vstack(fs.task_values())[:, 0])) <= {1.0, 3.0, 7.0}
    one = [Participant("C", str(tmp_path / "e0.csv"), str(tmp_path / "t0.csv"),
                       trial_spec=TrialSpec("n_trials", 3)).load()]
    one[0].task_trials = [np.array(t) for t in one[0].task_trials]
    for t in one[0].task_trials:
        t[:, 0] = 4.0                                     # a single value: not discrete
    assert classify_tasks(one)[0] is None
