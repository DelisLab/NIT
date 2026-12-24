"""Shared definitions for the functional-network (PID) pipelines.

Networks are channel x channel adjacency matrices, one per *feature
combination* (feature a on the row channel, feature b on the column channel).
A feature is a (band, amplitude|phase) signal of each channel; in envelope
mode there is a single amplitude feature.

Every network is undirected (no direction of influence) and is stored as the
vectorised lower triangle (one value per channel pair, MATLAB nchoosek order)
with the diagonal concatenated at the bottom when within-channel interactions
are included. Every network is therefore symmetric.

* Same feature on both sides (e.g. Beta-Amp x Beta-Amp): pairs i < j, no diagonal
  (the same signal twice is not defined).
* Different features (another band and/or amplitude vs phase): the pair {i, j}
  holds PID(feature a of channel i, feature b of channel j) for i < j. The other
  node order is the network with the features swapped (amplitude-phase vs
  phase-amplitude). The diagonal A[i, i] couples two features of the *same*
  channel (within-channel interactions) and can optionally be included.

All networks of one analysis share an ``EdgeLayout``. ``EdgeLayout.directed``
(both node orders as separate edges) is kept only to reload exports of earlier
versions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

ATOM_KEYS = ("R", "UY", "UZ", "S")          # order of PID atoms in arrays
QUANTITY_KEYS = ATOM_KEYS + ("CMI",)        # last axis of raw / thresholded arrays
CMI_INDEX = 4                               # I(x; y | task): task-irrelevant coupling (bits)
PID_MODELS = ("R", "S", "UYZ")              # factorised task-relevant interaction types (PID)
CMI_MODELS = ("CMI",)                       # factorised task-irrelevant couplings (Gaussian-copula CMI)
MODEL_KEYS = PID_MODELS + CMI_MODELS        # every factorisable interaction type
MODEL_LABELS = {"R": "Redundancy", "S": "Synergy", "UYZ": "Unique (UY + UZ)", "CMI": "Task-irrelevant (CMI)"}


def needs_pid(models):
    return any(k in PID_MODELS for k in models)


def needs_cmi(models):
    return any(k in CMI_MODELS for k in models)


def missing_ranks(cfg):
    """Models without a complete manual rank (space-time needs both the temporal P and the spatial N)."""
    def complete(r):
        return all(r) if isinstance(r, tuple) else bool(r)
    return [k for k in cfg.models if not complete(cfg.rank_override.get(k))]


PAIR_TYPES = ("amp-amp", "phase-phase", "amp-phase", "phase-amp")
PAIR_TYPE_LABELS = {"amp-amp": "Amplitude–amplitude", "phase-phase": "Phase–phase",
                    "amp-phase": "Amplitude–phase", "phase-amp": "Phase–amplitude"}


@dataclass
class PIDConfig:
    domain: str = "spatial"                 # 'spatial' | 'spacetime'
    per_trial: bool = False                 # spatial: one network per trial (each trial's samples only)
                                            # instead of one per recording over all trials pooled
    pair_types: tuple = ("amp-amp",)        # subset of PAIR_TYPES
    cross_band: bool = True                 # combinations between different bands
    within_channel: bool = False            # diagonal (same channel, different features)
    features: list | None = None            # feature keys (band, kind); None = all
    task_columns: list | None = None        # subset of task parameters; None = all
    n_jobs: int | None = None               # unused (neural PID runs in threads); kept for old scripts
    seed: int = 42
    matlab_compat: bool = False             # reproduce original MATLAB behaviour (API only)
    link_min_nodes: int = 3                 # link-community size filter (MATLAB: >2)
    community_detection: bool = True        # consensus community detection (ranks, co-membership)
    factorise: bool = True                  # dimensionality reduction (OPNMF / sNM3F); needs ranks from
                                            # community detection or rank_override
    st_spatial_consensus: str = "link"      # space-time spatial rank N: 'link' (Link_Consensus_large) | 'louvain'
                                            # (temporal rank P always uses Louvain consensus)
    rank_override: dict = field(default_factory=dict)   # {'R': 3} or {'R': (P, N)}; 0 in (P, N) = auto
    opnmf_max_iter: int = 50000
    snm3f_reps: int = 1                     # sNM3F runs (best kept); 1 = single run
    snm3f_max_iter: int = 1000
    models: tuple = PID_MODELS              # any of MODEL_KEYS; PID and/or CMI ("CMI")


def combos(n):
    return np.array(list(combinations(range(n), 2)), dtype=np.int64).reshape(-1, 2)


def vec_to_square(v, n, diag=None):
    """Pair vector (combinations order) -> symmetric matrix (MATLAB squareform)."""
    A = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    A[iu] = v
    A = A + A.T
    if diag is not None:
        A[np.diag_indices(n)] = diag
    return A


def square_to_vec(A):
    n = A.shape[0]
    return A[np.triu_indices(n, 1)]


@dataclass
class EdgeLayout:
    """Edge order shared by every network of an analysis."""
    n: int
    directed: bool = False                  # both node orders as separate edges: exports of earlier
                                            # versions only (every network is undirected)
    within: bool = False                    # diagonal concatenated after the pairs
    edges: np.ndarray = field(init=False)

    def __post_init__(self):
        if not self.directed:
            off = [tuple(e) for e in combos(self.n)]              # lower triangle, nchoosek order
        else:
            off = [(i, j) for i in range(self.n) for j in range(self.n) if i != j]
        diag = [(i, i) for i in range(self.n)] if self.within else []
        self.edges = np.array(off + diag, dtype=np.int64).reshape(-1, 2)

    @property
    def E(self):
        return len(self.edges)

    def to_square(self, v):
        A = np.zeros((self.n, self.n))
        A[self.edges[:, 0], self.edges[:, 1]] = v
        if not self.directed:
            A[self.edges[:, 1], self.edges[:, 0]] = v
        return A

    def to_vec(self, A):
        return np.asarray(A)[self.edges[:, 0], self.edges[:, 1]]

    def for_communities(self, A):
        """Undirected, loop-free version of a layer for community detection."""
        S = (A + A.T) / 2.0 if self.directed else np.array(A, dtype=float)
        np.fill_diagonal(S, 0.0)
        return S

    def community_stack(self, V):
        """``for_communities(to_square(v))`` for every row of V [k, E] -> [k, n, n]."""
        V = np.asarray(V, dtype=float)
        A = np.zeros((len(V), self.n, self.n))
        A[:, self.edges[:, 0], self.edges[:, 1]] = V
        if not self.directed:
            A[:, self.edges[:, 1], self.edges[:, 0]] = V
        else:
            A = (A + A.transpose(0, 2, 1)) / 2.0
        d = np.arange(self.n)
        A[:, d, d] = 0.0
        return A

    def edge_labels(self, labels):
        return [f"{labels[i]} (within)" if i == j else f"{labels[i]}-{labels[j]}"
                for i, j in self.edges]


@dataclass
class NetworkDef:
    name: str
    feat_a: tuple                 # (band, kind) on the row channel (source 1, UY)
    feat_b: tuple                 # (band, kind) on the column channel (source 2, UZ)
    pair_type: str
    labels: list[str]             # channel names
    src_a: list[int]              # node index of feat_a for every channel
    src_b: list[int]              # node index of feat_b for every channel
    compute: np.ndarray = None    # [k, 3]: edge index, node a, node b

    @property
    def n(self):
        return len(self.labels)

    @property
    def symmetric(self):
        return self.feat_a == self.feat_b


def kind_category(kind):
    return "phase" if kind in ("phase", "phase_cos", "phase_sin") else "amp"


def pair_type(kind_a, kind_b):
    return f"{kind_category(kind_a)}-{kind_category(kind_b)}"


def _feature_label(band, kind):
    from ..preprocessing.signals import feature_label
    return feature_label(band, kind)


def feature_combinations(feats, pair_types, cross_band=True):
    """Ordered (feature a, feature b, pair type) combinations.

    Bands keep their table order (low to high frequency). For bands bi <= bj:
    amp-amp (bi A, bj A), phase-phase (bi P, bj P), amp-phase (bi A, bj P),
    phase-amp (bi P, bj A). Within one band, amplitude-phase and phase-amplitude
    are kept as two networks: with one value per channel pair, each holds one
    node order. Two phase features of one band (cos and sin) are combined once.
    """
    bands = list(dict.fromkeys(b for b, _ in feats))
    by = {}
    for b, k in feats:                    # phase split into cos and sin gives 2 phase features
        by.setdefault((b, kind_category(k)), []).append((b, k))
    out, seen = [], set()
    for i, bi in enumerate(bands):
        for bj in bands[i:]:
            if bi != bj and not cross_band:
                continue
            for pt in PAIR_TYPES:
                if pt not in pair_types:
                    continue
                ca, cb = pt.split("-")
                for fa in by.get((bi, ca), []):
                    for fb in by.get((bj, cb), []):
                        same = bi == bj and kind_category(fa[1]) == kind_category(fb[1])
                        key = frozenset([fa, fb]) if same else (fa, fb)
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append((fa, fb, pt))
    return out


def build_networks(nodes, pair_types, features=None, cross_band=True, within=False, domain="spatial"):
    """Network definitions and their shared edge layout.

    Returns (networks, layout).
    """
    feats = list(dict.fromkeys(nd.feature for nd in nodes))
    if features:
        keep = set(map(tuple, features))
        feats = [f for f in feats if f in keep]
    chans = list(dict.fromkeys(nd.muscle for nd in nodes))
    labels = [next(nd.muscle_name for nd in nodes if nd.muscle == c) for c in chans]
    index = {(nd.muscle, nd.feature): i for i, nd in enumerate(nodes)}
    combos_ = feature_combinations(feats, set(pair_types), cross_band)
    if not combos_:
        raise ValueError("No networks: the selected features do not support the selected "
                         "amplitude/phase combinations.")
    if len(chans) < 2 and not (within and any(fa != fb for fa, fb, _ in combos_)):
        raise ValueError("Networks need at least two channels (or within-channel interactions).")
    different = any(fa != fb for fa, fb, _ in combos_)
    layout = EdgeLayout(len(chans), within=within and different)
    nets = []
    for fa, fb, pt in combos_:
        src_a = [index[(c, fa)] for c in chans]
        src_b = [index[(c, fb)] for c in chans]
        sym = fa == fb
        comp = [(e, src_a[i], src_b[j]) for e, (i, j) in enumerate(layout.edges)
                if not (i == j and sym)]                   # same signal twice: not defined
        name = (_feature_label(*fa) if sym else f"{_feature_label(*fa)} x {_feature_label(*fb)}")
        nets.append(NetworkDef(name, fa, fb, pt, labels, src_a, src_b,
                               np.array(comp, dtype=np.int64).reshape(-1, 3)))
    return nets, layout


def nan_to_zero(x, log=None, what=""):
    x = np.asarray(x, dtype=float)
    bad = ~np.isfinite(x)
    n = int(bad.sum())
    if n:
        x = np.where(bad, 0.0, x)
        if log:
            log(f"{what}: {n} non-finite value(s) set to 0")
    return x
