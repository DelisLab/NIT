"""mRMR sequential forward-backward selection (SFBS) for the NICF.

Default: the PID criterion from the user's ``mrmr_SFBS.py`` (Nov 17 2026 version). Pairwise PID
between features about the clinical target comes from the neural PID v2
estimator. Atoms whose permutation-null p-value is not below 1 - p_value are
zeroed for *feature selection* only (v2 replaced the collapsed Gaussian null
heads that the mu + z * sigma cut-off relied on). The score of feature x given
selected s is U(x) + S(x, s) - R(x, s).

Correlations follow neural PID v2: features copula-normalised, a binary target
as its 0/1 indicator (not copula-normalised), a continuous target
copula-normalised; true Pearson correlations, so a 0/1 target is not scaled
down by its variance.

Otherwise as the user's ``mrmr_SFBS.py`` (Nov 2026): features copula-normalised
per column across participants (``gcmi.copnorm(F.T).T``; the toolbox switches to
``gcmi.copnorm_ties`` for any variable with < 90% unique values), relevance via
mi_gg / mi_model_gd, the same forward and backward steps. Pairwise PID is
computed only for the pairs the selection scores, the null is evaluated on fixed
points (no seed; ``info/stable_null.py``), and discrete labels may be any two
values (recoded 0/1).

Discrete targets are restricted to 2 categories: the pairwise PID treats the
category codes as a numeric target, so with 3+ categories the outcome depends
on the numbering and non-monotonic effects are missed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..info import gcmi
from ..info.neural_pid import _estimator, correlations_from_columns, get_estimator
from ..info.pid import copnorm_auto, copnorm_columns
from ..info.stable_null import stable_significance


@dataclass
class MRMRResult:
    selected: list[int]          # selected feature indices, in selection order
    relevance: np.ndarray        # MI(feature; target) per feature (bits)
    forward_order: list[int]     # selection order before backward elimination
    pid_pairs: np.ndarray | None # rows: f1, f2, R, U1, U2, S (significant atoms) for the pairs scored
    criterion: str = "pid"

    @property
    def mask(self):
        m = np.zeros(len(self.relevance), dtype=bool)
        m[self.selected] = True
        return m


MAX_DISCRETE_CATEGORIES = 2

DISCRETE_CATEGORY_MESSAGE = (
    "This discrete clinical measure has {k} categories; it must have exactly 2. Discrete variables with "
    "greater than two categories must be dummy coded into separate variables.")


def _discrete_codes(y):
    _, codes = np.unique(np.asarray(y).ravel(), return_inverse=True)
    return codes.astype(int)


def check_discrete_target(y):
    """Raise ValueError unless a discrete target has exactly 2 categories."""
    k = len(np.unique(np.asarray(y).ravel()))
    if k != MAX_DISCRETE_CATEGORIES:
        raise ValueError(DISCRETE_CATEGORY_MESSAGE.format(k=k))


def _relevance(F, y, discrete, say=None):
    """MI(feature; target) per feature. With tie-aware copula normalisation a
    feature can have zero variance overall or within one class (e.g. all zeros);
    the Gaussian MI is then undefined and the relevance is set to 0."""
    out = np.zeros(F.shape[1])
    degenerate = []
    for i in range(F.shape[1]):
        try:
            if discrete:
                out[i] = gcmi.mi_model_gd(F[:, i], y, int(y.max()) + 1, True, True)
            else:
                out[i] = gcmi.mi_gg(y, F[:, i], True, True)
        except np.linalg.LinAlgError:
            out[i] = 0.0
            degenerate.append(i)
    if degenerate and say:
        say(f"Relevance set to 0 for feature(s) {degenerate}: constant overall or within a class "
            "(tied values), so the Gaussian MI is undefined.")
    out[~np.isfinite(out)] = 0.0
    return out


def mrmr_sfbs_pid(F, y, p_value=0.95, discrete=False, log=None, n_eff=None, n_null=100, cancel=None):
    """PID-based mRMR SFBS (user's mrmr_SFBS.py, Nov 17 2026).

    p_value : confidence level; an atom counts if its permutation p-value < 1 - p_value.
    n_eff   : effective sample size for the significance test (default: number of
              samples; use less for autocorrelated samples).
    n_null  : permutations (points) of the seed-free null (``info/stable_null.py``); the
              smallest p-value is 1 / (n_null + 1).
    cancel  : callable; when it returns True the selection stops with InterruptedError.
    """
    say = log or (lambda *_: None)

    def check():
        if cancel and cancel():
            raise InterruptedError("Cancelled by user")
    F = np.nan_to_num(np.asarray(F, dtype=np.float64))
    n, nf = F.shape
    Fc = copnorm_columns(F)
    if discrete:
        check_discrete_target(y)
        y = _discrete_codes(y)
        yc = y.astype(float)
    else:
        yc = copnorm_auto(np.asarray(y, dtype=float).ravel())[0]
    rel = _relevance(Fc, y if discrete else yc, discrete, say)
    order = np.argsort(-rel, kind="stable")
    if rel[order[0]] <= 0:
        say("No relevant features with positive MI found; stopping.")
        return MRMRResult([], rel, [], None)

    est = get_estimator()
    alpha = 1.0 - p_value
    n_test = n if n_eff is None else n_eff
    block = max(2, int(2e7 // n))           # pairs per block: bounds the memory of the correlations

    def correlations(a, s):
        """r(x, s), r(x, target) and r(s, target) for the features x in ``a``."""
        out = np.empty((3, len(a)))
        for k in range(0, len(a), block):
            q = a[k:k + block]
            Xq, Xs = Fc[:, q], Fc[:, np.full(len(q), s)]
            T = np.repeat(yc[:, None], len(q), axis=1)
            out[0, k:k + block] = correlations_from_columns(Xq, Xs)
            out[1, k:k + block] = correlations_from_columns(Xq, T)
            out[2, k:k + block] = correlations_from_columns(Xs, T)
        return out

    def compute(a, s):
        """Significant atoms [len(a), 4] (neural PID with its null) of the pairs (x, s), x in ``a``.
        Only pairs the selection scores are computed: (candidate, selected) during the forward
        pass, which also covers every pair within the selected set for the backward pass."""
        check()
        # Pearson correlations: copnormed features; binary target as its 0/1
        # indicator, continuous target copnormed (neural PID v2 preprocessing)
        r12, r1t, r2t = correlations(a, s)
        atoms = est.predict_from_correlations(r12, r1t, r2t, warn=False)["atoms"]
        keep = stable_significance(_estimator(1, 1), r12, r1t, r2t, atoms, n_test, alpha, n_null)
        return np.where(keep, atoms, 0.0)

    first = int(order[0])
    Si = [first]
    Xi = np.array([f for f in range(nf) if f != first], dtype=np.int64)     # candidates
    total = np.zeros(nf)                    # score of every candidate summed over the selected set
    rounds = []                             # (selected feature, candidates, atoms): one array per round
    while len(Xi):
        sig = compute(Xi, Si[-1])
        rounds.append((Si[-1], Xi, sig))
        total[Xi] += (sig[:, 1] + sig[:, 3]) - sig[:, 0]
        best = int(np.argmax(total[Xi]))
        if total[Xi[best]] > 0:
            Si.append(int(Xi[best]))
            Xi = np.delete(Xi, best)
            if len(Si) % 50 == 0:
                say(f"Feature selection: {len(Si)} features selected so far")
        else:
            break
    forward = list(Si)

    pid = {}                                # atoms of the pairs within the selected set, both orders
    rank = {f: k for k, f in enumerate(forward)}
    for s, a, sig in rounds:
        for k in np.flatnonzero(np.isin(a, forward)):
            x, v = int(a[k]), sig[k]
            if rank[x] > rank[s]:
                pid[(x, s)] = v
                pid[(s, x)] = np.array([v[0], v[2], v[1], v[3]])

    def score(x, s):
        R, Ux, _, S = pid[(x, s)]
        return (Ux + S) - R

    Sf = list(Si)
    while len(Sf) > 1:
        removed = False
        for i in range(len(Si) - 1, -1, -1):
            if len(Sf) <= 1:
                break
            tgt = Si[i] if i < len(Si) else None
            if tgt is None or tgt not in Sf:
                continue
            others = [Si[j] for j in range(len(Si) - 1, -1, -1) if j != i and Si[j] in Sf]
            if not others:
                continue
            sc = min(score(tgt, o) for o in others)
            if sc <= 0:
                if tgt in Si:
                    Si.remove(tgt)
                if tgt in Sf:
                    Sf.remove(tgt)
                removed = True
                say(f"Removed feature {tgt}")
        if not removed:
            break
    say(f"Selected features: {Sf}")
    rows = np.empty((sum(len(a) for _, a, _ in rounds), 6))
    k = 0
    for i, (f2, a, sig) in enumerate(rounds):
        rows[k:k + len(a), 0], rows[k:k + len(a), 1], rows[k:k + len(a), 2:] = a, f2, sig
        rounds[i] = (f2, a[:0], sig[:0])          # free each round once copied
        k += len(a)
    return MRMRResult(Sf, rel, forward, rows if len(rows) else None, "pid")

