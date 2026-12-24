"""Export pipeline and NICF results to .mat / .npz / CSV."""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import numpy as np


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_]", "_", name)[:60]


def participant_keys(prefix, names):
    """Array name of every participant; names that become equal once made safe get a number."""
    out, seen = [], set()
    for n in names:
        key, k = _safe(prefix + n), 2
        while key.lower() in seen:
            key, k = f"{_safe(prefix + n)[:55]}_{k}", k + 1
        seen.add(key.lower())
        out.append(key)
    return out


def _dump(folder, stem, arrays: dict, tables: dict):
    from scipy.io import savemat
    import pandas as pd

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    clean = {_safe(k): np.asarray(v) for k, v in arrays.items() if v is not None}
    np.savez_compressed(folder / f"{stem}.npz", **clean)
    savemat(folder / f"{stem}.mat", clean, do_compression=True, long_field_names=True)
    for name, df in tables.items():
        df.to_csv(folder / f"{stem}_{_safe(name)}.csv", index=True)
    return folder


def export_pipeline(res, folder, settings=None, network_options=None):
    """Arrays, tables and metadata of a functional network analysis; ``settings`` (from
    :mod:`nif_toolbox.settings`) is written to nif_pid_settings.json."""
    import pandas as pd
    from . import __version__

    arrays, tables = {}, {}
    pairs = res.layout.edge_labels(res.node_labels)
    layer_names = [f"{res.participants[p]}|{res.task_names[c]}|{res.networks[g].name}" for p, c, g in res.layers]
    for key, m in res.models.items():
        arrays[f"{key}_rank"] = np.atleast_1d(np.array(m.rank))
        if m.consensus_matrix is not None:
            arrays[f"{key}_consensus_comembership"] = m.consensus_matrix
        if m.consensus_matrix_t is not None:
            arrays[f"{key}_consensus_comembership_temporal"] = m.consensus_matrix_t
        if not m.factorised:              # community detection only
            continue
        arrays[f"{key}_input"] = m.X
        if res.config.domain == "spatial":
            arrays[f"{key}_W"] = m.W
            arrays[f"{key}_H"] = np.asarray(m.H).T          # layers (participant, task, network) x components
            rows = pairs if key != "UYZ" else [f"UY:{p}" for p in pairs] + [f"UZ:{p}" for p in pairs]
            tables[f"{key}_W"] = pd.DataFrame(m.W, index=rows[:m.W.shape[0]],
                                              columns=[f"C{k + 1}" for k in range(m.W.shape[1])])
            H = pd.DataFrame(np.asarray(m.H).T, columns=[f"C{k + 1}" for k in range(m.H.shape[0])])
            H.insert(0, "participant", [res.participants[p] for p, _, _ in res.layers])
            H.insert(1, "task", [res.task_names[c] for _, c, _ in res.layers])
            H.insert(2, "network", [res.networks[g].name for _, _, g in res.layers])
            tables[f"{key}_H"] = H.set_index(["participant", "task", "network"])   # row per layer, column per component
            for t, M in res.component_networks(key):
                arrays[f"{key}_adj_{t}"] = M
        else:
            arrays[f"{key}_Wi_temporal"] = m.Wi
            arrays[f"{key}_Wb_spatial"] = m.Wb
            arrays[f"{key}_Acal"] = m.Acal
            rows = (pairs if key != "UYZ" or m.Wb.shape[1] != 2 * len(pairs)
                    else [f"UY:{p}" for p in pairs] + [f"UZ:{p}" for p in pairs])
            tables[f"{key}_Wb_spatial"] = pd.DataFrame(m.Wb.T, index=rows[:m.Wb.shape[1]],
                                                       columns=[f"S{j + 1}" for j in range(m.Wb.shape[0])])
            cn = res.component_networks(key)
            for t, M in cn["spatial"] + cn["temporal"]:
                arrays[f"{key}_adj_{t}"] = M
        arrays[f"{key}_VAF"] = np.array(m.VAF)
    F, fn = res.activation_features()
    af = pd.DataFrame(F, index=res.participants, columns=fn)
    if res.trial_of:                      # one network per trial: rows = recording x trial
        af.index = pd.MultiIndex.from_tuples([(res.recordings[r], k + 1) for r, k in res.trial_of],
                                             names=["recording", "trial"])
    tables["activation_features"] = af
    arrays["activation_features"] = F
    for p, (kj, kt) in enumerate(zip(participant_keys("jmi_", res.participants),
                                     participant_keys("thresholded_", res.participants))):
        arrays[kj] = res.jmi[p]
        arrays[kt] = res.thr[p]
    folder = _dump(folder, "nif_pid", arrays, tables)
    unsp = Path(folder) / "nif_pid_unsparsified.npz"      # estimates before thresholding, to reload the results
    if res.raw:
        np.savez_compressed(unsp, **{f"p{i}": (r["raw"] if isinstance(r, dict) else r) for i, r in enumerate(res.raw)})
    elif unsp.exists():
        unsp.unlink()                                     # belongs to an earlier export into this folder
    meta = {"toolbox_version": __version__, "participants": res.participants, "task_names": res.task_names,
            "node_labels": res.node_labels, "networks": [n.name for n in res.networks],
            "network_edges_computed": [None if n.compute is None else n.compute[:, 0].tolist()
                                       for n in res.networks],
            "layers": layer_names, "domain": res.config.domain,
            "pair_types": list(res.config.pair_types), "cross_band": res.config.cross_band,
            "within_channel": res.layout.within, "directed": res.layout.directed, "edges": pairs, "log": res.log_lines,
            "community_detection": res.config.community_detection,
            "dimensionality_reduction": res.config.factorise,
            "models": {k: {"rank": np.atleast_1d(m.rank).tolist(), "rank_source": m.rank_source,
                           "factorised": m.factorised, "VAF": float(m.VAF), "consensus_Q": float(m.consensus_Q),
                           "consensus_Q_temporal": float(m.consensus_Q_t)} for k, m in res.models.items()},
            "H_layout": "layers x components (rows in the order of 'layers')",
            "per_trial": bool(res.trial_of),
            "recordings": res.recordings, "trial_of": [list(t) for t in res.trial_of] if res.trial_of else None}
    (Path(folder) / "nif_pid_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if settings is not None:
        from .settings import write
        write(Path(folder) / "nif_pid_settings.json", settings)
    export_networks(res, folder, **(network_options or NETWORK_EXPORT_DEFAULTS))
    export_components(res, folder)
    return folder


def _network_axes(res):
    """How the networks map onto band and combination axes.

    Returns (axes, labels, index): axis names, their labels, and the index tuple of every network.
    Band axes (band of the feature on channel i, band on channel j) and the combination axis
    (amplitude-amplitude, amplitude-phase ...) are kept only when they have more than one entry.
    Falls back to one 'network' axis when the networks do not fit that grid (reloaded results,
    or phase split into cos and sin).
    """
    from .pipelines.common import PAIR_TYPES, PAIR_TYPE_LABELS
    nets = res.networks
    names = [n.name for n in nets]
    if any(n.feat_a is None or n.feat_b is None or n.pair_type is None for n in nets):
        return ["network"], [names], [(g,) for g in range(len(nets))]
    bands = list(dict.fromkeys(b for n in nets for b in (n.feat_a[0], n.feat_b[0])))
    types = [t for t in PAIR_TYPES if any(n.pair_type == t for n in nets)]
    keys = [(bands.index(n.feat_a[0]), bands.index(n.feat_b[0]), types.index(n.pair_type)) for n in nets]
    if len(set(keys)) != len(keys):
        return ["network"], [names], [(g,) for g in range(len(nets))]
    axes, labels, keep = [], [], []
    if len(bands) > 1:
        axes += ["band (channel i)", "band (channel j)"]
        labels += [bands, bands]
        keep += [0, 1]
    if len(types) > 1:
        axes.append("combination")
        labels.append([PAIR_TYPE_LABELS[t] for t in types])
        keep.append(2)
    return axes, labels, [tuple(k[i] for i in keep) for k in keys]


def component_tensors(res, models=None, W=True):
    """W and H of every factorised model as tensors with labelled axes.

    Returns (arrays, axes): arrays maps names such as 'R_W', 'R_H' to numpy arrays, and axes maps
    each name to its list of (axis name, labels). H holds NaN for band/combination cells that were
    not estimated. See export_components for the layout.
    """
    from .pipelines.spacetime_pid import temporal_square
    L = res.layout
    P, C = len(res.participants), len(res.task_names)
    net_axes, net_labels, net_index = _network_axes(res)
    net_shape = tuple(len(x) for x in net_labels)
    lay = np.asarray(res.layers, dtype=np.int64).reshape(-1, 3)
    if res.trial_of:                      # one network per trial: participant -> recording x trial
        n_tr = max(k for _, k in res.trial_of) + 1
        lead = [("participant", list(res.recordings)), ("trial", list(range(1, n_tr + 1)))]
        where = [tuple(t) for t in res.trial_of]
    else:
        lead, where = [("participant", list(res.participants))], [(p,) for p in range(P)]
    where_a, net_a = np.asarray(where, dtype=np.int64), np.asarray(net_index, dtype=np.int64).reshape(len(net_index), -1)
    pos = tuple(np.column_stack([where_a[lay[:, 0]], lay[:, 1], net_a[lay[:, 2]]]).T) if len(lay) else None
    head = lead + [("task", list(res.task_names))] + list(zip(net_axes, net_labels))
    lead_shape = tuple(len(x) for _, x in lead)
    chans = [("channel", list(res.node_labels)), ("channel", list(res.node_labels))]
    arrays, axes = {}, {}

    def square_stack(V):                                   # [E, k] -> [n, n, k]
        V = np.asarray(V, dtype=float)
        return np.stack([L.to_square(V[:, k]) for k in range(V.shape[1])], axis=-1)

    def spatial_w(key, V, mod):                            # V [E or 2E, k]
        if key == "UYZ" and V.shape[0] == 2 * L.E:
            return (np.stack([square_stack(V[:L.E]), square_stack(V[L.E:])], axis=-1),
                    chans + [mod, ("part", ["UY", "UZ"])])
        return square_stack(V), chans + [mod]

    for key, m in res.models.items():
        if not m.factorised or (models is not None and key not in models):
            continue
        if res.config.domain == "spatial":
            K = m.H.shape[0]
            mod = ("module", [f"{key}{k + 1}" for k in range(K)])
            if W:
                arrays[f"{key}_W"], axes[f"{key}_W"] = spatial_w(key, m.W, mod)
            H = np.full(lead_shape + (C,) + net_shape + (K,), np.nan)
            if pos is not None:
                H[pos] = np.asarray(m.H).T
            arrays[f"{key}_H"], axes[f"{key}_H"] = H, head + [mod]
        else:
            A = np.asarray(m.Acal, dtype=float)            # [layers, P temporal, N spatial]
            Pm, Nm = A.shape[1], A.shape[2]
            tmod = ("temporal module", [f"{key}-T{i + 1}" for i in range(Pm)])
            smod = ("spatial module", [f"{key}-S{j + 1}" for j in range(Nm)])
            if W:
                arrays[f"{key}_Wb"], axes[f"{key}_Wb"] = spatial_w(key, np.asarray(m.Wb).T, smod)
                T = res.n_time
                Wi = np.stack([temporal_square(m.Wi[:, i], T) for i in range(Pm)], axis=-1)
                arrays[f"{key}_Wi"] = Wi
                axes[f"{key}_Wi"] = [("time", list(range(1, T + 1))), ("time", list(range(1, T + 1))), tmod]
            H = np.full(lead_shape + (C,) + net_shape + (Pm, Nm), np.nan)
            if pos is not None:
                H[pos] = A
            arrays[f"{key}_H"], axes[f"{key}_H"] = H, head + [tmod, smod]
    return arrays, axes


def export_components(res, folder):
    """nif_components.npz / .mat (+ _metadata.json): W and H of every factorised model as tensors.

    Spatial models: <Q>_W [channel x channel x module] (symmetric, diagonal = within-channel;
    UYZ adds a last axis UY/UZ) and <Q>_H [participant x task x (band i x band j) x (combination) x
    module] (one network per trial: participant x trial x ...). Space-by-time: <Q>_Wb [channel x channel x spatial module], <Q>_Wi [time x time x
    temporal module], <Q>_H [participant x task x (bands) x (combination) x temporal x spatial
    module]. Band and combination axes appear only when the analysis has more than one; cells not
    estimated are NaN. Each array's axes and labels are in the metadata and in the files
    (<name>_axes, <name>_labels_<axis number>, 1-based).
    """
    from scipy.io import savemat
    arrays, axes = component_tensors(res)
    if not arrays:
        return None
    folder = Path(folder)
    npz, mat = {}, {}
    for name, a in arrays.items():
        k = _safe(name)
        npz[k] = mat[k] = a
        names = [ax for ax, _ in axes[name]]
        npz[f"{k}_axes"] = np.array(names)
        mat[f"{k}_axes"] = np.array(names, dtype=object)
        for i, (_, lab) in enumerate(axes[name], start=1):
            npz[f"{k}_labels_{i}"] = np.array([str(x) for x in lab])
            mat[f"{k}_labels_{i}"] = np.array([str(x) for x in lab], dtype=object)
    np.savez_compressed(folder / "nif_components.npz", **npz)
    savemat(folder / "nif_components.mat", mat, do_compression=True, long_field_names=True)
    meta = {"domain": res.config.domain,
            "arrays": {name: {"shape": list(arrays[name].shape),
                              "axes": [{"name": ax, "labels": [str(x) for x in lab]} for ax, lab in axes[name]]}
                       for name in arrays},
            "notes": ["W: one matrix per module; networks are symmetric and the diagonal holds "
                      "within-channel interactions when included.",
                      "H: activation coefficients of every participant, task parameter and network; "
                      "NaN where a band/combination cell was not estimated.",
                      "In the .mat file the axis names and labels are cell arrays; MATLAB indices are 1-based."]}
    (folder / "nif_components_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


NETWORK_EXPORT_DEFAULTS = {"sparsified": True, "unsparsified": False, "unnormalised": True, "normalised": True}


def export_networks(res, folder, sparsified=True, unsparsified=False, unnormalised=True, normalised=True):
    """The functional networks before dimensionality reduction, for every computed quantity
    (PID atoms R, UY, UZ, S and/or the task-irrelevant CMI).

    Stages (one or both):
      sparsified   : after percolation thresholding (space-time: and the space-time heuristic); the
                     unnormalised values are what spatial community detection uses (space-time community
                     detection uses the spatial and temporal networks thresholded on their own, before the
                     heuristic, which are rebuilt from the unsparsified estimates)
      unsparsified : the estimates before any thresholding
    Scales (one or both):
      unnormalised : bits
      normalised   : PID atoms divided by the joint MI of the same edge (the factorisation input for the
                     sparsified stage). CMI has no normalised version: it is factorised in bits.

    nif_networks.npz / .mat, array names <Q>_<view>[_unsparsified][_normalised]:
        spatial    : <Q>_networks [participants, tasks, networks, channels, channels]
        space-time : <Q>_spatial_networks  [participants, tasks, networks, time pairs, channels, channels]
                     <Q>_temporal_networks [participants, tasks, networks, edges, T, T]
        A[i, j] = value of the edge channel i -> channel j (row -> column).
    nif_networks_edges.csv: one row per non-zero edge, with stage, [t1, t2,] bits and/or normalised.
    nif_networks_metadata.json: what was exported, axis order and labels.
    """
    import pandas as pd
    from .pipelines.common import CMI_INDEX, QUANTITY_KEYS, needs_cmi, needs_pid
    from .pipelines.spacetime_pid import temporal_square, time_pairs

    stages = [st for st, on in (("sparsified", sparsified), ("unsparsified", unsparsified)) if on]
    if not stages or not (unnormalised or normalised):
        raise ValueError("Choose at least one stage (sparsified / not sparsified) and one scale "
                         "(unnormalised / normalised).")
    if unsparsified and not res.raw:
        raise ValueError("These results were reloaded without the estimates before thresholding, so only the "
                         "sparsified networks can be exported.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    L = res.layout
    P, C, G, n = len(res.participants), len(res.task_names), len(res.networks), L.n
    chans = (list(range(4)) if needs_pid(res.config.models) else []) + \
            ([CMI_INDEX] if needs_cmi(res.config.models) else [])
    edges = L.edges
    edge_names = L.edge_labels(res.node_labels)
    spacetime = res.config.domain == "spacetime"
    arrays, rows = {}, []

    def values(p, stage):
        """[G, C, (ntp,) E, Q] of one participant at one stage."""
        if stage == "sparsified":
            return res.thr[p]
        return res.raw[p]["raw"] if spacetime else res.raw[p]

    def scaled(v, jmi, a):
        """(bits, normalised or None); sparsified values are already >= 0."""
        v = np.nan_to_num(np.asarray(v, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if a == CMI_INDEX:
            return v, None
        with np.errstate(divide="ignore", invalid="ignore"):
            vn = v / jmi
        vn[~np.isfinite(vn)] = 0.0
        return v, vn

    def name(base, stage, norm):
        return base + ("_unsparsified" if stage == "unsparsified" else "") + ("_normalised" if norm else "")

    T = res.n_time if spacetime else None
    tp = time_pairs(T) if spacetime else None
    for stage in stages:
        for a in chans:
            q = QUANTITY_KEYS[a]
            want_norm = normalised and a != CMI_INDEX
            if not spacetime:
                A = np.zeros((P, C, G, n, n))
                An = np.zeros_like(A)
                for p in range(P):
                    V = values(p, stage)
                    for c in range(C):
                        for g in range(G):
                            v, vn = scaled(V[g, c, :, a], res.jmi[p][g, c], a)
                            A[p, c, g] = L.to_square(v)
                            if vn is not None:
                                An[p, c, g] = L.to_square(vn)
                            for e in np.flatnonzero(v):
                                rows.append((stage, res.participants[p], res.task_names[c], res.networks[g].name,
                                             q, edge_names[e], res.node_labels[edges[e, 0]],
                                             res.node_labels[edges[e, 1]], np.nan, np.nan, v[e],
                                             vn[e] if vn is not None else np.nan))
                if unnormalised:
                    arrays[name(f"{q}_networks", stage, False)] = A
                if want_norm:
                    arrays[name(f"{q}_networks", stage, True)] = An
            else:
                ntp, E = len(tp), L.E
                Sp = np.zeros((P, C, G, ntp, n, n))
                Tm = np.zeros((P, C, G, E, T, T))
                Spn, Tmn = np.zeros_like(Sp), np.zeros_like(Tm)
                for p in range(P):
                    V = values(p, stage)
                    for c in range(C):
                        for g in range(G):
                            st, stn = scaled(V[g, c, :, :, a], res.jmi[p][g, c], a)      # [ntp, E]
                            for k in range(ntp):
                                Sp[p, c, g, k] = L.to_square(st[k])
                                if stn is not None:
                                    Spn[p, c, g, k] = L.to_square(stn[k])
                            for e in range(E):
                                Tm[p, c, g, e] = temporal_square(st[:, e], T)
                                if stn is not None:
                                    Tmn[p, c, g, e] = temporal_square(stn[:, e], T)
                            for k, e in zip(*np.nonzero(st)):
                                rows.append((stage, res.participants[p], res.task_names[c], res.networks[g].name,
                                             q, edge_names[e], res.node_labels[edges[e, 0]],
                                             res.node_labels[edges[e, 1]], int(tp[k, 0]) + 1, int(tp[k, 1]) + 1,
                                             st[k, e], stn[k, e] if stn is not None else np.nan))
                if unnormalised:
                    arrays[name(f"{q}_spatial_networks", stage, False)] = Sp
                    arrays[name(f"{q}_temporal_networks", stage, False)] = Tm
                if want_norm:
                    arrays[name(f"{q}_spatial_networks", stage, True)] = Spn
                    arrays[name(f"{q}_temporal_networks", stage, True)] = Tmn
    if spacetime:
        arrays["time_pairs"] = tp + 1
    _dump(folder, "nif_networks", arrays, {})
    cols = ["stage", "participant", "task", "network", "quantity", "edge", "from", "to", "t1", "t2",
            "bits", "normalised"]
    df = pd.DataFrame(rows, columns=cols)
    if not spacetime:
        df = df.drop(columns=["t1", "t2"])
    if not unnormalised:
        df = df.drop(columns=["bits"])
    if not normalised:
        df = df.drop(columns=["normalised"])
    df.to_csv(folder / "nif_networks_edges.csv", index=False)
    meta = {
        "stages": {"sparsified": "after percolation thresholding" + (" and the space-time heuristic" if spacetime
                                                                      else "") + ", before dimensionality reduction",
                   "unsparsified": "estimates before any thresholding"},
        "exported": {"stages": stages, "unnormalised (bits)": bool(unnormalised),
                     "normalised (PID / joint MI)": bool(normalised)},
        "quantities": [QUANTITY_KEYS[a] for a in chans],
        "array_names": "<Q>_<view>[_unsparsified][_normalised]; CMI has no normalised version (factorised in bits)",
        "community_detection_input": ("sparsified, unnormalised" if not spacetime else
                                      "unnormalised spatial and temporal networks, each percolation-thresholded "
                                      "on its own, before the space-time heuristic (not exported)"),
        "factorisation_input": "sparsified; PID normalised by the joint MI, CMI in bits",
        "axes": (["participant", "task", "network", "channel (from)", "channel (to)"] if not spacetime else
                 {"spatial_networks": ["participant", "task", "network", "time pair", "channel (from)", "channel (to)"],
                  "temporal_networks": ["participant", "task", "network", "edge", "time (from channel)",
                                        "time (to channel)"]}),
        "participants": res.participants, "tasks": res.task_names,
        "networks": [nt.name for nt in res.networks], "channels": res.node_labels, "edges": edge_names,
        "directed": L.directed,
        "time_pairs": "1-based (t1, t2): t1 < t2 first, then same-time pairs. Each value couples the edge's "
                      "'from' channel at t1 with its 'to' channel at t2. Temporal matrices are symmetric "
                      "([t1, t2] = [t2, t1] = that value), diagonal = same time" if spacetime else None,
    }
    (folder / "nif_networks_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def export_nicf(res, folder, settings=None):
    """Tables, arrays and metadata of an NICF run; ``settings`` is written to nicf_settings.json."""
    import pandas as pd
    from . import __version__

    tables = {
        "clusters": pd.DataFrame({
            "clinical": res.clinical,
            "cluster_first_level": res.labels_first + 1,
            "cluster_final": res.labels_final + 1,
            "certainty_first_level": res.certainty_first,
            "certainty_deepest_split": res.certainty,
        }, index=res.participant_names),
        "features": pd.DataFrame({
            "relevance_bits": res.mrmr.relevance,
            "selected": res.mrmr.mask,
            "selection_order": [res.mrmr.selected.index(i) + 1 if i in res.mrmr.selected else 0
                                for i in range(len(res.feature_names))],
        }, index=res.feature_names),
        "cluster_comparison_first_level": pd.DataFrame(res.stats_first.get("rows", [])),
        "cluster_comparison_final": pd.DataFrame(res.stats_final.get("rows", [])),
    }
    arrays = {"layers": res.layers, "selected": np.array(res.mrmr.selected),
              "labels_first": res.labels_first, "labels_final": res.labels_final,
              "certainty": res.certainty, "certainty_first": res.certainty_first,
              "clinical": res.clinical, "relevance": res.mrmr.relevance,
              "forward_order": np.array(res.mrmr.forward_order, dtype=int), "mrmr_pid_pairs": res.mrmr.pid_pairs,
              "layer_pairs": np.array(res.layer_pairs, dtype=int).reshape(-1, 2)}
    tree = []                                    # every split, parents first, so the results can be reloaded

    def walk(nd, parent):
        i = len(tree)
        tree.append({"parent": parent, "depth": int(nd.depth),
                     "quality": float(nd.quality) if np.isfinite(nd.quality) else None})
        arrays.update({f"tree{i}_members": nd.members, f"tree{i}_labels": nd.labels, f"tree{i}_Vs": nd.Vs,
                       f"tree{i}_certainty": nd.certainty})
        for c in nd.children:
            walk(c, i)

    walk(res.tree, None)
    if res.tree.Vs is not None:
        arrays["comembership_first_level"] = res.tree.Vs
    folder = _dump(folder, "nicf", arrays, tables)

    def depth(nd):
        return max([depth(c) for c in nd.children], default=nd.depth)

    meta = {"toolbox_version": __version__, "participants": list(res.participant_names),
            "n_participants": len(res.participant_names), "features": list(res.feature_names),
            "selected_features": [res.feature_names[i] for i in res.mrmr.selected],
            "n_clusters_first_level": int(len(np.unique(res.labels_first))),
            "n_clusters_final": int(len(np.unique(res.labels_final))),
            "deepest_level": int(depth(res.tree)),
            "kernel_layers": [[res.feature_names[i] for i in pair] for pair in res.layer_pairs],
            "criterion": res.mrmr.criterion, "tree": tree,
            "cluster_labels": "1-based in the CSV tables, 0-based in nicf.mat / nicf.npz"}
    (Path(folder) / "nicf_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if settings is not None:
        from .settings import write
        write(Path(folder) / "nicf_settings.json", settings)
    return folder


# ---------------------------------------------------------------------------
# preprocessed data, written back in each input file's own format
def processed_name(src, participant=None, taken=None):
    """<input stem>_processed<same extension>; a file shared by several participants gets the
    participant's name too, so nothing is overwritten."""
    p = Path(src)
    name = f"{p.stem}_processed{p.suffix}"
    if taken is not None and name.lower() in taken and participant:
        name = f"{p.stem}_{_safe(participant)}_processed{p.suffix}"
    return name


def _write_like(path, arr, names, layout):
    """Write ``arr`` with the same file type, variable name and header style as the input."""
    import pandas as pd
    path = Path(path)
    ext = layout["ext"]
    if ext in (".csv", ".tsv", ".txt"):
        if arr.ndim != 2:
            raise ValueError(f"{path.name}: a {arr.ndim}-D array cannot be written as {ext}")
        pd.DataFrame(arr).to_csv(path, sep="," if ext == ".csv" else "\t", index=False,
                                 header=list(names) if layout.get("names") and names else False,
                                 float_format="%.10g")
    elif ext == ".npy":
        np.save(path, arr)
    elif ext == ".npz":
        extra = {"names": np.array(names, dtype=str)} if names else {}
        np.savez_compressed(path, **{layout.get("variable") or "data": arr}, **extra)
    elif ext == ".mat":
        from scipy.io import savemat
        extra = {"names": np.array(names, dtype=object)} if names else {}
        savemat(path, {layout.get("variable") or "data": arr, **extra}, do_compression=True)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _shape_like(trials, layout, names, kind):
    """Arrange processed trials like the input: 3-D [time x columns x trials], one row per trial,
    or stacked rows (with the trial-ID column put back where it was). Returns (array, names, note)."""
    lengths = {len(t) for t in trials}
    rows = layout.get("rows")
    if layout["ndim"] == 3 or rows == "3d":
        if len(lengths) == 1:
            return np.stack(trials, axis=2), names, None
        layout = dict(layout, ndim=2, trial_mode="id_column", id_column=None, trial_ids=None)
        note = "trial lengths differ, so written as stacked rows with a trial column (1-based) instead of 3-D"
    else:
        note = None
    if kind == "task" and rows == "per_trial":
        return np.vstack([t[:1] for t in trials]), names, None
    X = np.vstack(trials)
    if kind == "signals" and layout.get("trial_mode") == "id_column":
        ids = layout.get("trial_ids") or list(range(1, len(trials) + 1))
        col = np.concatenate([np.full(len(t), i, dtype=float) for t, i in zip(trials, ids)])
        c = layout.get("id_column")
        c = X.shape[1] if c is None else min(int(c), X.shape[1])
        X = np.insert(X, c, col, axis=1)
        if names:
            names = list(names[:c]) + [layout.get("id_name") or "trial"] + list(names[c:])
    elif note and kind == "task":
        X = np.column_stack([X, np.concatenate([np.full(len(t), k + 1.0) for k, t in enumerate(trials)])])
        names = (list(names) + ["trial"]) if names else names
    return X, names, note


def feature_column_names(fs):
    """One name per output column: channel|feature (2-D phase as _cos / _sin)."""
    out = []
    for nd in fs.nodes:
        out += [nd.label] if nd.dim == 1 else [f"{nd.label}_cos", f"{nd.label}_sin"]
    return out


def export_preprocessed(participants, feature_sets, folder, settings=None, progress=None, cancel=None,
                        session=None):
    """Write every participant's preprocessed signals (and task parameters) to ``folder`` in the same
    format as the input files, named <input name>_processed<ext>, plus nit_preprocessed.json describing
    the columns, trial lengths and settings, and nit_preprocessed.npz (all trials at full precision).
    ``session`` (a full settings record) is written to nit_preprocessed_settings.json; loading that file
    in the GUI brings the preprocessed data back. Returns the list of files written."""
    from . import __version__
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    taken, written, info = set(), [], []
    for i, (p, fs) in enumerate(zip(participants, feature_sets)):
        if cancel and cancel():
            raise InterruptedError
        if progress:
            progress(f"Exporting {p.name}", i / max(1, len(participants)))
        entry = {"participant": p.name, "trials": len(fs.trials),
                 "samples_per_trial": sorted({len(t) for t in fs.trials})}
        names = feature_column_names(fs)
        lay = p.emg_layout or {"ext": Path(p.emg_path).suffix.lower(), "variable": p.emg_var, "names": None,
                               "ndim": 2, "trial_mode": "single"}
        arr, cols, note = _shape_like(fs.trials, lay, names, "signals")
        out = folder / processed_name(p.emg_path, p.name, taken)
        _write_like(out, arr, cols, lay)
        taken.add(out.name.lower())
        written.append(out)
        entry.update(signals_file=out.name, signals_from=Path(p.emg_path).name, signals_shape=list(arr.shape),
                     columns=cols)
        if note:
            entry["signals_note"] = note
        if fs.task_trials is not None and p.task_path:
            tlay = p.task_layout or {"ext": Path(p.task_path).suffix.lower(), "variable": p.task_var,
                                     "names": None, "ndim": 2, "rows": "per_sample"}
            tarr, tcols, tnote = _shape_like(fs.task_values(), tlay, list(fs.task_names or []), "task")
            tout = folder / processed_name(p.task_path, p.name, taken)
            _write_like(tout, tarr, tcols, tlay)
            taken.add(tout.name.lower())
            written.append(tout)
            entry.update(task_file=tout.name, task_from=Path(p.task_path).name, task_shape=list(tarr.shape),
                         task_parameters=tcols)
            if tnote:
                entry["task_note"] = tnote
        info.append(entry)
    fs0 = feature_sets[0]
    meta = {
        "software": f"NIT {__version__}",
        "what": "preprocessed signals (and task parameters), same file format and layout as the inputs",
        "sampling_rate_hz": None if (settings or {}).get("time_normalise") else fs0.fs,
        "columns": "one per feature: channel|feature; 2-D phase as _cos and _sin. The trial-ID column, when the "
                   "input had one, is put back in the same position. .mat/.npz also hold the column names "
                   "in 'names'.",
        "trial_layout": "3-D inputs stay [time x columns x trials]; stacked inputs stay stacked. Trial lengths "
                        "change when downsampling, time-normalising or binning: see samples_per_trial.",
        "task_categories": "discrete task parameters (2-10 distinct values) are held as codes 0 .. N-1 in "
                           "nit_preprocessed.npz; features.task_categories lists their original values (null: "
                           "continuous). The task files above hold the original values.",
        "settings": settings,
        "features": {"nodes": [dataclasses.asdict(nd) for nd in fs0.nodes], "channels": list(fs0.muscle_names),
                     "task_names": None if fs0.task_names is None else list(fs0.task_names),
                     "task_categories": fs0.task_categories,
                     "sampling_rate_hz": fs0.fs},
        "participants": info,
    }
    (folder / "nit_preprocessed.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    written.append(folder / "nit_preprocessed.json")
    arrays = {}
    for i, fs in enumerate(feature_sets):
        for kind, trials in (("signals", fs.trials), ("task", fs.task_trials)):
            if trials is not None:
                arrays[f"{kind}{i}"] = np.vstack(trials)
                arrays[f"{kind}{i}_lengths"] = np.array([len(t) for t in trials])
    np.savez_compressed(folder / "nit_preprocessed.npz", **arrays)
    written.append(folder / "nit_preprocessed.npz")
    if session is not None:
        from .settings import write
        written.append(write(folder / "nit_preprocessed_settings.json", session))
    return written
