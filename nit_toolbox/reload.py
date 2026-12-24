"""Read exported results back in (the reverse of :mod:`nit_toolbox.export`).

Three kinds of processed data can sit next to a settings file; each needs all of its files:

* ``preprocessed`` : preprocessed signals (Preprocessing page export)
* ``pipeline``     : high-dimensional networks, components and activations (Results page export)
* ``nicf``         : NICF feature selection, clusters and cluster comparison (NICF page export)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import settings as settings_io

ITEMS = {
    "preprocessed": ("Preprocessed signals",
                     ("nit_preprocessed.npz", "nit_preprocessed.json", "nit_preprocessed_settings.json")),
    "pipeline": ("High-dimensional networks and components",
                 ("nit_pid.npz", "nit_pid_metadata.json", "nit_pid_settings.json")),
    "nicf": ("Clustering results", ("nicf.npz", "nicf_metadata.json", "nicf_settings.json")),
}


def find(folder):
    """{key: (title, required files, missing files)} for every kind of processed data."""
    folder = Path(folder)
    return {k: (title, files, [f for f in files if not (folder / f).is_file()])
            for k, (title, files) in ITEMS.items()}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load(folder, keys, progress=None, cancel=None, log=None):
    """{key: (object, its settings record)} for the chosen kinds; ``folder``: one folder, or {key: folder}."""
    out = {}
    for k in keys:
        folder_k = folder[k] if isinstance(folder, dict) else folder
        if progress:
            progress(f"Loading {ITEMS[k][0].lower()}", None)
        if cancel and cancel():
            raise InterruptedError
        out[k] = LOADERS[k](Path(folder_k), cancel)
        if log:
            log(f"{ITEMS[k][0]} loaded from {folder_k}.")
    return out


# ---------------------------------------------------------------------------
def load_pipeline(folder, cancel=None):
    from .export import participant_keys
    from .pipelines.common import EdgeLayout, NetworkDef
    from .pipelines.run import ModelResult, PipelineResult

    folder = Path(folder)
    meta, settings = _json(folder / "nit_pid_metadata.json"), settings_io.read(folder / "nit_pid_settings.json")
    cfg = settings_io.pid_config(settings["functional_networks"])
    cfg.domain = meta["domain"]
    names, tasks, labels = meta["participants"], meta["task_names"], meta["node_labels"]
    layout = EdgeLayout(len(labels), directed=meta["directed"], within=meta["within_channel"])
    done = meta.get("network_edges_computed") or [None] * len(meta["networks"])
    nets = []
    for n, e in zip(meta["networks"], done):
        if e is None and not layout.directed:          # earlier exports: undirected networks compute every edge
            e = range(layout.E)
        comp = None if e is None else np.column_stack([np.asarray(list(e), dtype=np.int64),
                                                       -np.ones((len(e), 2), dtype=np.int64)])
        nets.append(NetworkDef(n, None, None, None, labels, [], [], compute=comp))
    layers = [(p, c, g) for g in range(len(nets)) for c in range(len(tasks)) for p in range(len(names))]
    res = PipelineResult(cfg, names, nets, labels, tasks, layers, layout, log_lines=meta.get("log", []),
                         recordings=meta.get("recordings"),
                         trial_of=[tuple(t) for t in meta["trial_of"]] if meta.get("trial_of") else None)
    spacetime = cfg.domain == "spacetime"
    want = (len(nets), len(tasks))

    with np.load(folder / "nit_pid.npz", allow_pickle=False) as z:
        have = set(z.files)

        def get(k):
            return z[k] if k in have else None

        jk, tk = participant_keys("jmi_", names), participant_keys("thresholded_", names)
        lost = [n for n, a, b in zip(names, jk, tk) if a not in have or b not in have]
        if lost:
            raise ValueError(f"nit_pid.npz does not hold the networks of: {', '.join(lost[:5])}"
                             + (" …" if len(lost) > 5 else ""))
        for a, b in zip(jk, tk):
            if cancel and cancel():
                raise InterruptedError
            res.jmi.append(z[a])
            res.thr.append(z[b])
            if res.thr[-1].shape[:2] != want or res.thr[-1].shape[-2] != layout.E:
                raise ValueError("nit_pid.npz and nit_pid_metadata.json do not describe the same analysis.")
        if spacetime:
            ntp = res.thr[0].shape[2]                           # T (T + 1) / 2 time pairs
            res.n_time = int(round((np.sqrt(8 * ntp + 1) - 1) / 2))
        h_by_layer = "H_layout" in meta                    # earlier versions stored H as components x layers
        for key, m in meta["models"].items():
            rank = tuple(m["rank"]) if len(m["rank"]) > 1 else int(m["rank"][0])
            Wb = get(f"{key}_Wb_spatial")
            H = get(f"{key}_H")
            if H is not None and h_by_layer:
                H = np.asarray(H).T
            res.models[key] = ModelResult(
                key, rank, m["rank_source"], get(f"{key}_input"), W=get(f"{key}_W"), H=H,
                Wi=get(f"{key}_Wi_temporal"), Wb=Wb, Acal=get(f"{key}_Acal"), VAF=float(m["VAF"]),
                consensus_Q=float(m.get("consensus_Q", np.nan)),
                consensus_matrix=get(f"{key}_consensus_comembership"),
                consensus_Q_t=float(m.get("consensus_Q_temporal", np.nan)),
                consensus_matrix_t=get(f"{key}_consensus_comembership_temporal"))
    raw = folder / "nit_pid_unsparsified.npz"                   # not in exports of earlier versions
    if raw.is_file():
        with np.load(raw, allow_pickle=False) as z:
            vals = [z[f"p{i}"] for i in range(len(names))] if len(z.files) == len(names) else []
        if vals and all(v.shape == t.shape for v, t in zip(vals, res.thr)):
            res.raw = [{"raw": v} for v in vals] if spacetime else vals
    return res, settings


def load_nicf(folder, cancel=None):
    from .nicf.clustering import ClusterNode
    from .nicf.mrmr import MRMRResult
    from .nicf.run import NICFResult
    from .nicf.stats import compare_clusters

    folder = Path(folder)
    meta, settings = _json(folder / "nicf_metadata.json"), settings_io.read(folder / "nicf_settings.json")
    if "tree" not in meta:
        raise ValueError("These clustering results were exported by an earlier version without the cluster tree. "
                         "Run the clustering again to restore them.")
    with np.load(folder / "nicf.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    nodes = []
    for i, t in enumerate(meta["tree"]):
        nodes.append(ClusterNode(d[f"tree{i}_members"], t["depth"], d.get(f"tree{i}_labels"), d.get(f"tree{i}_Vs"),
                                 d.get(f"tree{i}_certainty"), np.nan if t["quality"] is None else t["quality"]))
        if t["parent"] is not None:
            nodes[t["parent"]].children.append(nodes[i])
    pairs = d.get("mrmr_pid_pairs")
    m = MRMRResult([int(v) for v in d["selected"].ravel()], d["relevance"], [int(v) for v in d["forward_order"].ravel()],
                   pairs, meta.get("criterion", "pid"))
    y = d["clinical"]
    lf, lfin = d["labels_first"], d["labels_final"]
    return NICFResult(meta["features"], meta["participants"], y, m, [tuple(p) for p in d["layer_pairs"].tolist()],
                      d["layers"], nodes[0], lf, lfin, d["certainty"], d["certainty_first"],
                      compare_clusters(lf, y), compare_clusters(lfin, y)), settings


def load_preprocessed(folder, cancel=None):
    from .preprocessing.signals import FeatureSet, Node

    folder = Path(folder)
    meta, settings = _json(folder / "nit_preprocessed.json"), settings_io.read(folder / "nit_preprocessed_settings.json")
    f = meta["features"]
    files = (settings.get("data") or {}).get("participants") or []
    if [e["name"] for e in files] != [e["participant"] for e in meta["participants"]]:
        raise ValueError("nit_preprocessed_settings.json lists other participants than nit_preprocessed.json.")
    out = []
    with np.load(folder / "nit_preprocessed.npz", allow_pickle=False) as z:
        def trials(kind, i):
            if f"{kind}{i}" not in z.files:
                return None
            return np.split(z[f"{kind}{i}"], np.cumsum(z[f"{kind}{i}_lengths"])[:-1])
        for i in range(len(files)):
            if cancel and cancel():
                raise InterruptedError
            out.append(FeatureSet([Node(**n) for n in f["nodes"]], trials("signals", i), trials("task", i),
                                  f["task_names"], f["channels"], f["sampling_rate_hz"],
                                  f.get("task_categories")))
    return out, settings


LOADERS = {"preprocessed": load_preprocessed, "pipeline": load_pipeline, "nicf": load_nicf}
