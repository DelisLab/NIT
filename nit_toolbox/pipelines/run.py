"""End-to-end functional-network pipeline (PID and/or task-irrelevant CMI).

Order of operations (as agreed):
  1. PID (raw atoms, no significance masking) and/or the Gaussian-copula CMI
     I(x; y | task) of every edge (task-irrelevant couplings; eLife 2024, EMG2Task)
  2. modified percolation thresholding of every network layer
     (space-time: spatial and temporal layers separately + space-time heuristic)
  3. rank selection on the *unnormalised* thresholded layers
     spatial   : link-community consensus (Link_Consensus_large.py: Leiden on the
                 summed link-community co-membership)
     space-time: spatial multiplex (-> spatial rank N): link-community consensus by
                 default (cfg.st_spatial_consensus='louvain' for Louvain consensus);
                 temporal multiplex (-> temporal rank P): Louvain consensus
                 (EMG2Task Consensus.m, Type 1); the two are ranked separately
  4. normalisation by joint MI (JMI) of the thresholded PID values (CMI stays in
     bits, as in EMG2Task)
  5. NaN/inf -> 0, then dimensionality reduction
     (spatial: OPNMF; space-time: orthogonal sNM3F)
  6. activation coefficients per participant, ready for the NICF
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..info.cmi import check_discrete_task
from ..networks.link_communities import link_consensus
from ..networks.louvain import louvain_consensus
from .common import (ATOM_KEYS, CMI_INDEX, MODEL_KEYS, QUANTITY_KEYS, EdgeLayout, PIDConfig,  # noqa: F401
                     build_networks, missing_ranks, nan_to_zero, needs_cmi, needs_pid)
from .factorisation import opnmf, snm3f
from .spacetime_pid import spacetime_pid_participant, temporal_square, threshold_spacetime, time_pairs
from .spatial_pid import spatial_pid_participant, threshold_spatial

ATOM_INDEX = {"R": [0], "S": [3], "UYZ": [1, 2], "CMI": [CMI_INDEX]}   # channels of each model


def _factorisation_values(thr, jmi, key):
    """Thresholded values of one model's channels: PID atoms / JMI (0/0, NaN -> 0, clipped
    at 0); CMI in bits (NaN -> 0, clipped at 0). thr [..., Q], jmi [...] -> [..., len(channels)]."""
    if key in ("CMI",):
        out = np.array(thr[..., ATOM_INDEX[key]], dtype=float)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = thr[..., ATOM_INDEX[key]] / jmi[..., None]
    out[~np.isfinite(out)] = 0.0
    out[out < 0] = 0.0
    return out


def _spatial_input(res, key):
    """Factorisation input [edges x channels, layers]: column l holds layer res.layers[l] (its
    channels one after another). One array operation when the layers are the full grid
    (network, task, participant), as computed; else layer by layer."""
    P, C, G = len(res.thr), len(res.task_names), len(res.networks)
    grid = [(p, c, g) for g in range(G) for c in range(C) for p in range(P)]
    if [tuple(l) for l in res.layers] == grid:
        V = np.stack([_factorisation_values(np.asarray(res.thr[p]), np.asarray(res.jmi[p]), key)
                      for p in range(P)])                          # [P, G, C, E, n_ch]
        n_ch, E = V.shape[-1], V.shape[-2]
        return V.transpose(4, 3, 1, 2, 0).reshape(n_ch * E, G * C * P)
    cols = []
    for (p, c, g) in res.layers:
        vals = _factorisation_values(res.thr[p][g, c], res.jmi[p][g, c], key)  # [n_pairs, n_ch]
        cols.append(np.concatenate([vals[:, i] for i in range(vals.shape[1])]))
    return np.column_stack(cols)


def _check_discrete(fs, disc, domain, n_vars, participant):
    """Every discrete task parameter needs enough samples in each category (per time point
    for space-by-time, where the samples are the trials)."""
    if not disc:
        return
    if domain == "spatial":
        _, Y = fs.stacked()
        cols = [(Y[:, i], fs.task_names[i]) for i in disc]
    else:
        _, Y = fs.tensor()                      # [T, P, K]
        cols = [(Y[t, i], f"{fs.task_names[i]}' at time point {t + 1} of '{participant}") for i in disc
                for t in range(Y.shape[0])]
    try:
        for z, name in cols:
            check_discrete_task(z, name, n_vars)
    except ValueError as e:
        raise ValueError(f"{participant}: {e}" if domain == "spatial" else str(e)) from None


NEGLIGIBLE = 1e-9            # activations below this fraction of the model's largest are rounding noise


def zero_negligible(A):
    """Set the rounding noise that non-negative factorisation leaves in place of zeros to exactly 0.

    A module made only of within-channel couplings has no activation in a network of one signal
    (e.g. Beta-Phase): there the within-channel couplings are not defined. Multiplicative updates
    leave values around 1e-17 instead, which rank-based feature selection would take for real."""
    if A is None or not np.size(A):
        return A
    A = np.array(A, dtype=float)
    top = np.nanmax(A) if np.isfinite(A).any() else 0.0
    A[A < NEGLIGIBLE * top] = 0.0
    return A


@dataclass
class ModelResult:
    key: str                       # 'R' | 'S' | 'UYZ' | 'CMI'
    rank: int | tuple              # spatial: K ; space-time: (P temporal, N spatial)
    rank_source: str               # 'link consensus' | 'manual'
    X: np.ndarray                  # factorisation input (PID: JMI-normalised; CMI: bits)
    W: np.ndarray | None = None    # spatial: [rows x K]
    H: np.ndarray | None = None    # spatial: [K x layers]
    Wi: np.ndarray | None = None   # space-time temporal modules [rows_t x P]
    Wb: np.ndarray | None = None   # space-time spatial modules [N x n_sp]
    Acal: np.ndarray | None = None # space-time activations [S x P x N]
    VAF: float = np.nan
    consensus_Q: float = np.nan
    consensus_matrix: np.ndarray | None = None      # spatial: node co-membership
    consensus_Q_t: float = np.nan                    # space-time: temporal multiplex
    consensus_matrix_t: np.ndarray | None = None

    def __post_init__(self):
        self.H, self.Acal = zero_negligible(self.H), zero_negligible(self.Acal)

    @property
    def factorised(self):
        return self.W is not None or self.Acal is not None


@dataclass
class PipelineResult:
    config: PIDConfig
    participants: list[str]
    networks: list                  # NetworkDef
    node_labels: list[str]          # channel names (network nodes)
    task_names: list[str]
    layers: list[tuple]             # (participant, task, network) per sample/column
    layout: EdgeLayout | None = None    # shared edge order of every network
    raw: list = field(default_factory=list)          # per participant raw atoms
    jmi: list = field(default_factory=list)
    thr: list = field(default_factory=list)          # spatial: thresholded; space-time: st heuristic
    models: dict = field(default_factory=dict)       # key -> ModelResult
    n_time: int | None = None
    log_lines: list = field(default_factory=list)
    recordings: list | None = None      # per-trial analysis: the recordings; participants are recording|trialK
    trial_of: list | None = None        # per-trial analysis: (recording index, trial index) of every participant
    timings: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def activation_features(self, models=None):
        """Participant x feature matrix of activation coefficients (for NICF).

        Columns: for each model, each component (spatial) or temporal x spatial component pair
        (space-by-time), then each (task, network) pair in sorted order. One vectorised pass over
        the layers, so it stays fast with hundreds of thousands of layers.
        """
        models = models or list(self.models)
        P = len(self.participants)
        L = np.asarray(self.layers, dtype=np.int64).reshape(-1, 3)
        pairs, inv = np.unique(L[:, 1:], axis=0, return_inverse=True)     # sorted (task, network)
        inv = inv.reshape(-1)
        part = L[:, 0]
        tail = [f"{self.task_names[c]}|{self.networks[g].name}" for c, g in pairs.tolist()]
        blocks, names = [], []
        for key in models:
            m = self.models[key]
            if not m.factorised:
                continue
            if self.config.domain == "spatial":
                H = np.asarray(m.H, dtype=float)                         # [K, layers]
                M = np.zeros((H.shape[0], len(pairs), P))
                M[:, inv, part] = H
                blocks.append(M.reshape(-1, P))
                names += [f"{key}{k + 1}|{t}" for k in range(H.shape[0]) for t in tail]
            else:
                A = np.asarray(m.Acal, dtype=float)                      # [layers, P temporal, N spatial]
                Pm, Nm = A.shape[1], A.shape[2]
                M = np.zeros((Pm, Nm, len(pairs), P))
                M[:, :, inv, part] = A.transpose(1, 2, 0)
                blocks.append(M.reshape(-1, P))
                names += [f"{key}-T{i + 1}S{j + 1}|{t}" for i in range(Pm) for j in range(Nm) for t in tail]
        F = np.vstack(blocks).T if blocks else np.zeros((P, 0))
        return nan_to_zero(F), names

    def component_networks(self, key):
        """Adjacency matrices for each extracted component.

        spatial  : list of (title, matrix) per component; UYZ gives UY and UZ parts
        spacetime: dict(spatial=[...], temporal=[...])
        """
        m = self.models[key]
        L = self.layout
        if self.config.domain == "spatial":
            out = []
            for k in range(m.W.shape[1]):
                w = m.W[:, k]
                if key == "UYZ":
                    out.append((f"UYZ{k + 1} (UY part)", L.to_square(w[:L.E])))
                    out.append((f"UYZ{k + 1} (UZ part)", L.to_square(w[L.E:])))
                else:
                    out.append((f"{key}{k + 1}", L.to_square(w)))
            return out
        T = self.n_time
        ntp = len(time_pairs(T))
        spatial = []
        for j in range(m.Wb.shape[0]):
            w = m.Wb[j]
            if key == "UYZ" and len(w) == 2 * L.E:          # UY and UZ side by side along space
                spatial.append((f"{key} spatial module {j + 1} (UY part)", L.to_square(w[:L.E])))
                spatial.append((f"{key} spatial module {j + 1} (UZ part)", L.to_square(w[L.E:])))
            else:
                spatial.append((f"{key} spatial module {j + 1}", L.to_square(w)))
        temporal = []
        for i in range(m.Wi.shape[1]):
            w = m.Wi[:, i]
            if key == "UYZ" and len(w) == 2 * ntp:          # results of earlier versions: stacked along time
                temporal.append((f"{key} temporal module {i + 1} (UY part)", temporal_square(w[:ntp], T)))
                temporal.append((f"{key} temporal module {i + 1} (UZ part)", temporal_square(w[ntp:], T)))
            else:
                temporal.append((f"{key} temporal module {i + 1}", temporal_square(w, T)))
        return {"spatial": spatial, "temporal": temporal}


class _Progress:
    def __init__(self, cb):
        self.cb = cb

    def __call__(self, stage, frac=None):
        if self.cb:
            self.cb(stage, frac)


MIN_TRIAL_SAMPLES = 50


def split_trials(feature_sets, names):
    """Every trial of every recording as its own feature set (one-network-per-trial analysis).

    Returns (feature sets, names 'recording|trialK', recording names, [(recording, trial) ...]).
    """
    import dataclasses
    out, out_names, of = [], [], []
    for r, (nm, fs) in enumerate(zip(names, feature_sets)):
        for k, X in enumerate(fs.trials):
            if len(X) < MIN_TRIAL_SAMPLES:
                raise ValueError(f"Trial {k + 1} of {nm} has {len(X)} samples; one network per trial needs at "
                                 f"least {MIN_TRIAL_SAMPLES} samples in every trial.")
            task = [fs.task_trials[k]] if fs.task_trials is not None else None
            out.append(dataclasses.replace(fs, trials=[X], task_trials=task))
            out_names.append(f"{nm}|trial{k + 1}")
            of.append((r, k))
    return out, out_names, list(names), of


def run_pipeline(feature_sets, names, cfg: PIDConfig, progress=None, cancel=None, log=None, networks_ready=None):
    """Run PID -> threshold -> rank -> JMI-normalise -> factorise for all participants.

    ``networks_ready(res)`` is called once the networks are computed and thresholded, before rank
    selection and factorisation: a caller can keep them if a later step is cancelled or fails.
    """
    prog = _Progress(progress)
    lines = []

    def say(msg):
        lines.append(msg)
        if log:
            log(msg)

    def check():
        if cancel and cancel():
            raise InterruptedError("Cancelled by user")

    t0 = time.time()
    recordings = trial_of = None
    if cfg.per_trial:
        if cfg.domain != "spatial":
            raise ValueError("One network per trial is available for the spatial model only.")
        feature_sets, names, recordings, trial_of = split_trials(feature_sets, names)
        say(f"One network per trial: {len(recordings)} recording(s) split into {len(names)} trial(s) "
            f"({min(len(fs.trials[0]) for fs in feature_sets)}-{max(len(fs.trials[0]) for fs in feature_sets)} "
            "samples each); every trial is estimated on its own samples.")
    unknown = [k for k in cfg.models if k not in MODEL_KEYS]
    if unknown:
        raise ValueError(f"Unknown interaction type(s) {unknown}; choose from {list(MODEL_KEYS)}")
    if not cfg.models:
        raise ValueError("Select at least one interaction type (PID: R, S, UYZ; or CMI)")
    channels = sorted({a for k in cfg.models for a in ATOM_INDEX[k]})
    fs0 = feature_sets[0]
    networks, layout = build_networks(fs0.nodes, cfg.pair_types, cfg.features, cfg.cross_band,
                                      cfg.within_channel, cfg.domain)
    sig = [(nd.muscle_name, nd.feature) for nd in fs0.nodes]
    for nm, fs in zip(names, feature_sets):
        if [(nd.muscle_name, nd.feature) for nd in fs.nodes] != sig:
            raise ValueError(f"Participant {nm} has a different channel/feature layout")
    n_tasks = len(fs0.task_names or [])
    task_idx = list(cfg.task_columns) if cfg.task_columns else list(range(n_tasks))
    task_names = [fs0.task_names[i] for i in task_idx]
    node_labels = networks[0].labels
    kind = "undirected, both node orders" if layout.directed else "undirected"
    if layout.within:
        kind += ", incl. within-channel"
    say(f"{len(networks)} network(s) x {len(task_idx)} task parameter(s) x {len(names)} participant(s); "
        f"{layout.n} channels, {layout.E} edges per network ({kind}); domain={cfg.domain}")
    say("Networks: " + "; ".join(nt.name for nt in networks))
    say("Measures: " + " + ".join(m for m, on in (("PID", needs_pid(cfg.models)),
                                                  ("task-irrelevant CMI", needs_cmi(cfg.models))) if on))
    disc = [i for i in task_idx if fs0.task_discrete(i)] if needs_cmi(cfg.models) else []
    if any([fs.task_discrete(i) for i in task_idx] != [fs0.task_discrete(i) for i in task_idx]
           for fs in feature_sets):
        raise ValueError("Participants differ in which task parameters are discrete: load them together.")
    if needs_cmi(cfg.models):
        kinds = [f"{fs0.task_names[i]}: {'gccmi_ccd (discrete)' if i in disc else 'gccmi_ccc'}" for i in task_idx]
        say("CMI (gcmi): " + "; ".join(kinds))
    n_vars = 2 * max(nd.dim for nd in fs0.nodes)
    repeated = False

    res = PipelineResult(cfg, list(names), networks, node_labels, task_names, layers=[], layout=layout,
                         recordings=recordings, trial_of=trial_of)
    G, C = len(networks), len(task_idx)

    # ---------------- 1-2: PID + thresholding per participant ----------------
    T_len = None
    for p, (nm, fs) in enumerate(zip(names, feature_sets)):
        check()
        _check_discrete(fs, disc, cfg.domain, n_vars, nm)
        say(f"[{nm}] computing {'PID' if needs_pid(cfg.models) else 'CMI'} ...")
        sub = lambda d, tot, p=p: prog(f"PID: {nm}", (p + d / max(tot, 1)) / len(names) * 0.6)
        if cfg.domain == "spatial":
            raw, jmi, pr = spatial_pid_participant(fs, networks, layout, task_idx, cfg, sub, cancel, say)
            say(f"[{nm}] percolation thresholding ...")
            thr, _ = threshold_spatial(raw, layout, channels)
        else:
            T_len = fs.tensor()[0].shape[0]
            if res.n_time is None:
                res.n_time = T_len
            elif res.n_time != T_len:
                raise ValueError("All participants need the same trial length for space-time analysis")
            raw, jmi, pr = spacetime_pid_participant(fs, networks, layout, task_idx, cfg, sub, cancel, say)
            say(f"[{nm}] spatial/temporal percolation thresholding + space-time heuristic ...")
            thr, sp_thr, tm_thr = threshold_spacetime(raw, layout, T_len, cfg.matlab_compat, cancel, channels)
            res.raw.append({"raw": raw, "sp_thr": sp_thr, "tm_thr": tm_thr})
        if cfg.domain == "spatial":
            res.raw.append(raw)
        res.jmi.append(jmi)
        res.thr.append(thr)
        repeated = repeated or getattr(pr, "cmi_repeated", False)
        prog(f"PID: {nm}", (p + 1) / len(names) * 0.6)

    for g in range(G):
        for c in range(C):
            for p in range(len(names)):
                res.layers.append((p, c, g))
    res.timings["pid"] = time.time() - t0
    if repeated:
        say("Note (gcmi): some sources or continuous task parameters have more than 10% repeated values; "
            "gcmi's copula normalisation orders tied values by position.")

    res.log_lines = lines
    if networks_ready:
        networks_ready(res)
    _components(res, cfg, prog, say, check, cancel, 0.6, 0.4)
    res.timings["total"] = time.time() - t0
    res.log_lines = lines
    prog("Done", 1.0)
    return res


def _components(res, cfg, prog, say, check, cancel, f0, fspan):
    """Steps 3-5 on the thresholded networks in ``res``: rank, normalise, factorise (fills res.models)."""
    layout = res.layout
    # ---------------- 3-5: per model: rank, normalise, factorise ----------------
    if not cfg.community_detection and not cfg.factorise:
        say("Community detection and dimensionality reduction are off: networks are thresholded only.")
    if cfg.factorise and not cfg.community_detection:
        missing = missing_ranks(cfg)
        if missing:
            raise ValueError("Dimensionality reduction without community detection needs a manual rank for "
                             + ", ".join(missing))
    for mi, key in enumerate(cfg.models if (cfg.community_detection or cfg.factorise) else ()):
        check()
        atoms = ATOM_INDEX[key]
        frac0 = f0 + fspan * mi / len(cfg.models)
        span = fspan / len(cfg.models)
        prog(f"{key}: rank selection", frac0)

        def rank_prog(f, part=(0.0, 1.0), key=key, frac0=frac0, span=span):
            prog(f"{key}: rank selection", frac0 + 0.6 * span * (part[0] + (part[1] - part[0]) * f))
        if cfg.domain == "spatial":
            # 3. rank by link consensus on unnormalised thresholded layers
            # every layer of a participant in one stack (the co-membership is a sum over layers)
            parts = sorted({p for p, _, _ in res.layers})
            layers = (layout.community_stack(np.asarray(res.thr[p])[..., atoms].swapaxes(-1, -2)
                                             .reshape(-1, layout.E)) for p in parts)
            override = cfg.rank_override.get(key) if cfg.factorise else None
            rank, Q, Vs, src = (int(override) if override else 0), np.nan, None, "manual"
            if cfg.community_detection:
                cd_rank, Vs, Q = link_consensus(layers, cfg.link_min_nodes, rng=cfg.seed, return_vs=True,
                                                progress=rank_prog, cancel=cancel,
                                                n_layers=len(res.layers) * len(atoms))
                if not cfg.factorise:
                    say(f"{key}: rank {cd_rank} (link-community consensus)")
                if not override:
                    rank, src = cd_rank, "link consensus"
            if not cfg.factorise:
                res.models[key] = ModelResult(key, rank, src, None, consensus_Q=Q, consensus_matrix=Vs)
                continue
            # 4. JMI normalisation of thresholded PID values (CMI: bits)
            X = nan_to_zero(_spatial_input(res, key), say, f"{key} factorisation input")
            rank = max(1, min(rank, min(X.shape), int((X.mean(axis=1) > 0).sum()) or 1))
            say(f"{key}: rank {rank} ({src}); OPNMF on {X.shape[0]} x {X.shape[1]}")
            prog(f"{key}: OPNMF", frac0 + 0.6 * span)
            if not np.any(X > 0):
                say(f"{key}: all values are zero after thresholding; skipped")
                continue
            W, H, info = opnmf(X, rank, max_iter=cfg.opnmf_max_iter, rng=cfg.seed, progress=lambda *_: check())
            res.models[key] = ModelResult(key, rank, src, X, W=W, H=H, VAF=info["VAF"],
                                          consensus_Q=Q, consensus_matrix=Vs)
        else:
            T = res.n_time
            ntp = len(time_pairs(T))
            # Spatial multiplex: one channel x channel network per (participant, task,
            # network, time pair). Temporal multiplex: one T x T network per
            # (participant, task, network, spatial edge). Community detection is
            # applied to each multiplex separately (EMG2Task Consensus.m, Type 1).
            sp_layers = (layout.community_stack(res.raw[p]["sp_thr"][g, c, :, :, a])
                         for (p, c, g) in res.layers for a in atoms)
            n_sp = len(res.layers) * len(atoms) * ntp
            tm_list = [(p, c, g, a, i) for (p, c, g) in res.layers for a in atoms
                       for i in res.networks[g].compute[:, 0]]

            def tm_gen():
                for j, (p, c, g, a, i) in enumerate(tm_list):
                    if j % 200 == 0:
                        check()
                        rank_prog(j / max(len(tm_list), 1), (0.7, 1.0))
                    yield temporal_square(res.raw[p]["tm_thr"][g, c, :, i, a], T)
            tm_layers = tm_gen()
            override = cfg.rank_override.get(key) if cfg.factorise else None
            Qt, Vt, Q, Vs = np.nan, None, np.nan, None
            P_rank, N_rank = override if override else (0, 0)
            P_man, N_man = bool(P_rank), bool(N_rank)      # each rank is set manually or chosen on its own
            src = "manual"
            if cfg.community_detection:
                sp_method = "louvain" if cfg.matlab_compat else cfg.st_spatial_consensus
                if sp_method == "louvain":
                    def sp_flat_gen():
                        for j, A in enumerate(A for X in sp_layers for A in X):
                            if j % 200 == 0:
                                check()
                                rank_prog(j / max(n_sp, 1), (0.0, 0.7))
                            yield A
                    sp_flat = sp_flat_gen()
                    cd_N, Vs, Q = louvain_consensus(sp_flat, rng=cfg.seed, return_vs=True)
                elif sp_method == "link":
                    cd_N, Vs, Q = link_consensus(sp_layers, cfg.link_min_nodes, rng=cfg.seed, return_vs=True,
                                                 progress=lambda f: rank_prog(f, (0.0, 0.7)), cancel=cancel,
                                                 n_layers=n_sp)
                else:
                    raise ValueError(f"unknown spatial consensus {sp_method!r} (use 'link' or 'louvain')")
                check()
                cd_P, Vt, Qt = louvain_consensus(tm_layers, rng=cfg.seed, return_vs=True)
                if cfg.matlab_compat:
                    cd_N, cd_P = cd_P, cd_N            # original EMG2Task argument order
                if not cfg.factorise:
                    say(f"{key}: ranks P={cd_P} temporal, N={cd_N} spatial (consensus)")
                if not N_man:
                    N_rank = cd_N
                if not P_man:
                    P_rank = cd_P
                if not (P_man and N_man):
                    sp_src = "manual" if N_man else f"{'link-community' if sp_method == 'link' else 'Louvain'} consensus"
                    src = f"{sp_src} (spatial), {'manual' if P_man else 'Louvain consensus'} (temporal)"
            if not cfg.factorise:
                res.models[key] = ModelResult(key, (P_rank, N_rank), src, None, consensus_Q=Q, consensus_matrix=Vs,
                                              consensus_Q_t=Qt, consensus_matrix_t=Vt)
                continue
            blocks = []
            for (p, c, g) in res.layers:
                vals = _factorisation_values(res.thr[p][g, c], res.jmi[p][g, c], key)  # [ntp, nsp, n_ch]
                # UYZ: the UY and UZ networks side by side along the spatial dimension (2 x nsp columns)
                blocks.append(np.hstack([vals[:, :, i] for i in range(vals.shape[2])]))
            Mb = nan_to_zero(np.vstack(blocks), say, f"{key} factorisation input")
            Mb[Mb < 0] = 0
            S = len(res.layers)
            rows_t = Mb.shape[0] // S
            P_rank = max(1, min(int(P_rank), rows_t))
            N_rank = max(1, min(int(N_rank), Mb.shape[1]))
            how = "manual" if (P_man and N_man) else "consensus" if not (P_man or N_man) else "manual + consensus"
            say(f"{key}: ranks P={P_rank} temporal, N={N_rank} spatial ({how}); sNM3F on {Mb.shape[0]} x "
                f"{Mb.shape[1]}")
            if not np.any(Mb > 0):
                say(f"{key}: all values are zero after thresholding; skipped")
                continue
            best = None
            for r in range(cfg.snm3f_reps):
                check()
                prog(f"{key}: sNM3F" + (f" run {r + 1}/{cfg.snm3f_reps}" if cfg.snm3f_reps > 1 else ""), frac0 + span * (0.6 + 0.4 * r / cfg.snm3f_reps))
                o = snm3f(Mb, P_rank, N_rank, S, max_iter=cfg.snm3f_max_iter,
                          orthogonalize=True, rng=cfg.seed + r, progress=lambda *_: check())
                if best is None or o["E2"][-1] < best["E2"][-1]:
                    best = o
            res.models[key] = ModelResult(key, (P_rank, N_rank), src, Mb, Wi=best["Wi"], Wb=best["Wb"],
                                          Acal=best["Acal"], VAF=best["VAF"], consensus_Q=Q, consensus_matrix=Vs,
                                          consensus_Q_t=Qt, consensus_matrix_t=Vt)


COMPONENT_FIELDS = ("community_detection", "factorise", "models", "rank_override", "seed", "st_spatial_consensus",
                    "link_min_nodes", "opnmf_max_iter", "snm3f_reps", "snm3f_max_iter")


def run_components(res, cfg: PIDConfig, progress=None, cancel=None, log=None):
    """Community detection and dimensionality reduction on networks already computed (or reloaded).

    The network settings (domain, features, tasks, ...) stay those of ``res.config``; only the
    settings in COMPONENT_FIELDS are taken from ``cfg``. Returns a new PipelineResult that shares the
    networks of ``res``; ``res`` itself is left unchanged.
    """
    import copy
    prog = _Progress(progress)
    lines = list(res.log_lines or [])

    def say(msg):
        lines.append(msg)
        if log:
            log(msg)

    def check():
        if cancel and cancel():
            raise InterruptedError("Cancelled by user")

    if not res.thr:
        raise ValueError("No networks to work on: run the functional network analysis or reload its results.")
    t0 = time.time()
    new = copy.copy(res.config)
    for k in COMPONENT_FIELDS:
        setattr(new, k, copy.deepcopy(getattr(cfg, k)))
    if not new.models:
        raise ValueError("Select at least one interaction type to extract.")
    lost = [k for k in new.models if k not in res.config.models]
    if lost:
        raise ValueError(f"The networks were computed without {', '.join(lost)}: choose from "
                         f"{', '.join(res.config.models)}, or compute the networks again.")
    out = copy.copy(res)
    out.config, out.models, out.timings = new, {}, dict(res.timings)
    if new.domain == "spacetime" and new.community_detection and not (res.raw and all("sp_thr" in r for r in res.raw)):
        if not res.raw or not all("raw" in r for r in res.raw):
            # EMG2Task Consensus.m is given the spatial and temporal multiplexes as percolation-thresholded
            # on their own, before the space-time heuristic. Without the estimates before thresholding
            # these cannot be rebuilt, so the sparsified networks (after the heuristic) stand in for both.
            out.raw = [{"sp_thr": t, "tm_thr": t} for t in res.thr]
            say("Community detection on the sparsified networks (the networks before the space-time "
                "heuristic were not saved).")
            f0 = 0.0
        else:
            out.raw = None
    else:
        out.raw = res.raw
        f0 = 0.0
    if out.raw is None:
        channels = sorted({a for k in res.config.models for a in ATOM_INDEX[k]})
        out.raw = []
        for p, (nm, r) in enumerate(zip(res.participants, res.raw)):
            check()
            prog(f"Thresholding: {nm}", 0.3 * p / len(res.participants))
            _, sp_thr, tm_thr = threshold_spacetime(r["raw"], res.layout, res.n_time, res.config.matlab_compat,
                                                    cancel, channels)
            out.raw.append({"raw": r["raw"], "sp_thr": sp_thr, "tm_thr": tm_thr})
        res.raw[:] = out.raw                 # keep the per-stage layers for the next run
        f0 = 0.3
    if new.domain == "spacetime" and new.community_detection and any(n.compute is None for n in res.networks):
        raise ValueError("These networks (both node orders) were exported by an earlier version that did not record which "
                         "edges were computed. Untick community detection and set the ranks by hand, or compute "
                         "the networks again.")
    if new.factorise and not new.community_detection:
        missing = missing_ranks(new)
        if missing:
            raise ValueError("Dimensionality reduction without community detection needs a manual rank for "
                             + ", ".join(missing))
    _components(out, new, prog, say, check, cancel, f0, 1.0 - f0)
    out.timings["components"] = out.timings["total"] = time.time() - t0
    out.log_lines = lines
    prog("Done", 1.0)
    return out
