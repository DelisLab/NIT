"""NICF orchestration: mRMR -> RBF kernel multiplex -> Leiden divisive clustering
-> cluster certainty -> cluster comparison of the clinical measure
(Mann-Whitney U or Kruskal-Wallis)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .clustering import (ClusterNode, divisive_clustering, final_labels, first_level_labels,
                         participant_certainty)
from .kernels import kernel_layers
from .mrmr import MRMRResult, mrmr_sfbs_pid
from .stats import compare_clusters


@dataclass
class NICFConfig:
    p_value: float = 0.95         # atom counts if permutation p < 1 - p_value (mrmr_SFBS.py)
    n_eff: int | None = None      # effective sample size for the null (default: participants)
    n_null: int = 100             # permutations (points) of the mRMR null (fixed, no seed)
    discrete: bool = False        # clinical measure is categorical
    gamma: float = 2.0            # RBF kernel parameter
    standardise: bool = False     # z-score features before the kernel
    recursive: bool = True        # False -> first level only
    max_depth: int = 8
    min_size: int = 3
    seed: int = 42
    matlab_compat: bool = False


@dataclass
class NICFResult:
    feature_names: list[str]
    participant_names: list[str]
    clinical: np.ndarray
    mrmr: MRMRResult
    layer_pairs: list
    layers: np.ndarray
    tree: ClusterNode
    labels_first: np.ndarray
    labels_final: np.ndarray
    certainty: np.ndarray            # per participant, at deepest split
    certainty_first: np.ndarray      # per participant, first level (intra prob)
    stats_first: dict = field(default_factory=dict)
    stats_final: dict = field(default_factory=dict)


def check_null_size(p_value, n_null):
    """Raise ValueError when no atom could pass the null quantile with this many permutations."""
    if 1.0 / (int(n_null) + 1) >= 1.0 - p_value - 1e-12:
        need = int(np.ceil(1.0 / (1.0 - p_value))) if p_value < 1 else 0
        raise ValueError(f"With {int(n_null)} permutations the smallest p-value is 1/{int(n_null) + 1}, so no "
                         f"PID atom can pass the {p_value:g} null quantile. Use at least {need} permutations, "
                         "or a lower quantile.")


SELECTION_FIELDS = ("p_value", "n_eff", "n_null", "discrete", "matlab_compat")   # settings that change mRMR


def run_nicf(F, feature_names, participant_names, clinical, cfg: NICFConfig, log=None, cancel=None,
             mrmr=None):
    """``mrmr``: a feature selection made earlier on the same features, clinical measure and
    SELECTION_FIELDS settings; it is reused and only the clustering runs."""
    say = log or (lambda *_: None)
    F = np.nan_to_num(np.asarray(F, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if clinical is None:
        raise ValueError("NICF needs a clinical measure (one value per participant), "
                         "distinct from the task parameters.")
    y = np.asarray(clinical, dtype=float).ravel()
    if len(y) != F.shape[0]:
        raise ValueError(f"Clinical measure has {len(y)} values but there are {F.shape[0]} participants")
    if np.any(~np.isfinite(y)):
        raise ValueError("Clinical measure contains missing values")
    check_null_size(cfg.p_value, cfg.n_null)
    n = F.shape[0]
    if n < 4:
        raise ValueError("NICF needs at least 4 participants")
    if mrmr is not None:
        m = mrmr
        say("Feature selection unchanged: reusing the selected features ("
            + ", ".join(feature_names[s] for s in m.selected) + "); clustering only.")
    else:
        keep = F.std(axis=0) > 0
        say(f"{F.shape[1]} features ({(~keep).sum()} constant feature(s) excluded from selection)")
        idx = np.flatnonzero(keep)
        m = mrmr_sfbs_pid(F[:, idx], y, cfg.p_value, cfg.discrete, say, n_eff=cfg.n_eff, n_null=cfg.n_null,
                          cancel=cancel)
        rel = np.zeros(F.shape[1])
        rel[idx] = m.relevance
        m = MRMRResult([int(idx[s]) for s in m.selected], rel, [int(idx[s]) for s in m.forward_order],
                       m.pid_pairs, m.criterion)
        if not m.selected:
            raise ValueError("mRMR selected no features: no feature carries information about the clinical "
                             "measure.")
        say("Selected: " + ", ".join(feature_names[s] for s in m.selected))

    layers, pairs = kernel_layers(F, m.selected, cfg.gamma, cfg.standardise)
    say(f"RBF kernel multiplex: {layers.shape[2]} layers (all selected-feature pairs incl. self-pairs)")
    tree = divisive_clustering(layers, recursive=cfg.recursive, max_depth=cfg.max_depth,
                               min_size=cfg.min_size, seed=cfg.seed, cancel=cancel)
    lf = first_level_labels(tree, n)
    lfin = final_labels(tree, n) if cfg.recursive else lf
    cert = participant_certainty(tree, n)
    cert_first = tree.certainty[:, 0] if tree.certainty is not None else np.full(n, np.nan)
    say(f"First level: {len(np.unique(lf))} cluster(s); final: {len(np.unique(lfin))} cluster(s)")
    return NICFResult(list(feature_names), list(participant_names), y, m, pairs, layers, tree, lf, lfin,
                      cert, cert_first, compare_clusters(lf, y), compare_clusters(lfin, y))
