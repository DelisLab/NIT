"""Matplotlib figures for the NIT GUI (also usable headless for export).

Colour roles follow a validated reference palette: categorical slots in a
fixed order, a single-hue sequential ramp for magnitudes (adjacency matrices,
co-membership), and recessive axes and gridlines. Cluster and series identity
is always labelled as well as coloured.
"""
from __future__ import annotations

import numpy as np
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

CATEGORICAL = []
OTHER = INK = INK2 = MUTED = GRID = AXIS = SURFACE = HIGHLIGHT = BASE = ""
SEQ_STEPS = []
SEQ = None
THEME = "light"


# colour schemes offered for matrix figures; None: the theme's own blue ramp
COLOUR_SCHEMES = {"Theme blue": None, "Viridis": "viridis", "Cividis": "cividis", "Magma": "magma",
                  "Inferno": "inferno", "Plasma": "plasma", "Greys": "Greys", "Blues": "Blues",
                  "Greens": "Greens", "Oranges": "Oranges", "Purples": "Purples", "Yellow-orange-red": "YlOrRd"}


class colour_scheme:
    """``with colour_scheme("Viridis"):`` matrices drawn inside use that colour map (SEQ) instead of the
    theme's blue ramp; ``reverse`` flips it. The theme's ramp is back afterwards."""

    def __init__(self, name=None, reverse=False):
        self.name, self.reverse = name, reverse

    def __enter__(self):
        import matplotlib as mpl
        g = globals()
        self._old = g["SEQ"]
        cm = mpl.colormaps[COLOUR_SCHEMES[self.name]] if COLOUR_SCHEMES.get(self.name) else self._old
        g["SEQ"] = cm.reversed() if self.reverse else cm
        return self

    def __exit__(self, *exc):
        globals()["SEQ"] = self._old
        return False


def set_theme(name):
    """Switch the plot colours to the 'light' or 'dark' set in theme.PLOT."""
    from .theme import PLOT
    g = globals()
    g.update({k: (list(v) if isinstance(v, list) else v) for k, v in PLOT[name].items()})
    g["SEQ"] = LinearSegmentedColormap.from_list("nif_seq_" + name, g["SEQ_STEPS"])
    g["HIGHLIGHT"] = g["CATEGORICAL"][1]   # selected features
    g["THEME"] = name
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "figure.edgecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.edgecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID,
        "legend.facecolor": SURFACE, "legend.edgecolor": AXIS, "legend.labelcolor": INK2,
        "legend.framealpha": 0.9,
    })


set_theme("light")


def cat(i):
    return CATEGORICAL[i] if i < len(CATEGORICAL) else OTHER


def style_axes(ax, grid=False):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=3, color=AXIS)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    if grid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _grid_shape(n, max_cols=4):
    cols = min(max_cols, max(1, n))
    rows = int(np.ceil(n / cols))
    return rows, cols


def plot_message(fig, text):
    _message(fig, text)


def _message(fig, text):
    fig.clear()
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", color=INK2, fontsize=10, wrap=True)


# ---------------------------------------------------------------------------
# Data / preprocessing previews
# ---------------------------------------------------------------------------
def plot_trial_preview(fig, emg_trial, channel_names, task_trial=None, task_names=None, fs=None,
                       max_channels=8, title="Trial 1"):
    fig.clear()
    n_ch = min(emg_trial.shape[1], max_channels)
    n_rows = n_ch + (1 if task_trial is not None else 0)
    t = np.arange(len(emg_trial)) / fs if fs else np.arange(len(emg_trial))
    axes = fig.subplots(n_rows, 1, sharex=True, squeeze=False)[:, 0]
    for i in range(n_ch):
        ax = axes[i]
        ax.plot(t, emg_trial[:, i], color=CATEGORICAL[0], linewidth=0.8)
        ax.set_ylabel(channel_names[i], rotation=0, ha="right", va="center", fontsize=8)
        style_axes(ax)
        ax.set_yticks([])
    if task_trial is not None:
        ax = axes[-1]
        # task rows may be per sample, time-normalised (e.g. 101 points) or one per trial: span the trial
        tt = t if len(task_trial) == len(t) else np.linspace(t[0], t[-1], len(task_trial))
        for j in range(task_trial.shape[1]):
            ax.plot(tt, task_trial[:, j], color=cat(j + 1), linewidth=1.2,
                    label=(task_names or [f"Task{j + 1}"])[j])
        ax.set_ylabel("Task", rotation=0, ha="right", va="center", fontsize=8)
        style_axes(ax)
        if task_trial.shape[1] > 1:
            ax.legend(fontsize=7, frameon=False)
    axes[-1].set_xlabel("Time (s)" if fs else "Sample")
    axes[0].set_title(title, fontsize=10, loc="left")
    fig.tight_layout()


def plot_features_preview(fig, fset, trial=0, muscle=0, max_nodes=10):
    fig.clear()
    nodes = [(i, nd) for i, nd in enumerate(fset.nodes) if nd.muscle == muscle][:max_nodes]
    if not nodes:
        _message(fig, "No features for this channel")
        return
    sl = fset.slices
    X = fset.trials[trial]
    axes = fig.subplots(len(nodes), 1, sharex=True, squeeze=False)[:, 0]
    for ax, (i, nd) in zip(axes, nodes):
        s, e = sl[i]
        if nd.kind == "phase":
            ax.plot(np.arctan2(X[:, s + 1], X[:, s]), color=CATEGORICAL[6], linewidth=0.6)
            ax.set_ylim(-np.pi, np.pi)
        elif nd.is_phase:                                  # cos or sin of the phase (split)
            ax.plot(X[:, s], color=CATEGORICAL[6], linewidth=0.6)
            ax.set_ylim(-1.05, 1.05)
        else:
            ax.plot(X[:, s], color=CATEGORICAL[0], linewidth=0.8)
        ax.set_ylabel(nd.feature_label, rotation=0, ha="right", va="center", fontsize=8)
        style_axes(ax)
    axes[0].set_title(f"{fset.muscle_names[muscle]}: features, trial {trial + 1} "
                      f"(phase shown as angle of z/|z|)", fontsize=10, loc="left")
    axes[-1].set_xlabel("Sample")
    fig.tight_layout()


# ---------------------------------------------------------------------------
# Dimensionality-reduction outputs
# ---------------------------------------------------------------------------
def _annotate(ax, M, vmax, fmt=None, max_cells=144):
    """Write each cell's value when the matrix is small enough to read (more decimals for small values),
    in dark or light text, whichever stands out on the cell."""
    if M.size > max_cells:
        return
    if fmt is None:
        fmt = "{:.2f}" if vmax >= 0.1 else "{:.3f}" if vmax >= 0.01 else "{:.1e}"
    for (i, j), v in np.ndenumerate(M):
        if np.isfinite(v) and abs(v) > 1e-12:
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                    color="#10131a" if np.dot(SEQ(v / vmax if vmax > 0 else 0.0)[:3], (0.299, 0.587, 0.114)) > 0.5
                    else "#f4f6fa")


def plot_adjacency_grid(fig, mats, labels=None, max_cols=4, tick_labels=True, suptitle=None, annotate=True):
    """mats: list of (title, square matrix). Matrices are square, centred in their cells, with a
    colour bar each and (small matrices) their values written in the cells."""
    fig.clear()
    if not mats:
        _message(fig, "Nothing to show")
        return
    fig.set_layout_engine("constrained")
    rows, cols = _grid_shape(len(mats), max_cols)
    for k, (title, M) in enumerate(mats):
        ax = fig.add_subplot(rows, cols, k + 1)
        M = np.asarray(M, dtype=float)
        mx = float(np.nanmax(M)) if np.size(M) else 0.0
        empty = not np.isfinite(mx) or mx <= 1e-9
        im = ax.imshow(np.zeros_like(M) if empty else M, cmap=SEQ, vmin=0, vmax=1.0 if empty else mx,
                       interpolation="nearest")
        ax.set_anchor("C")
        ax.set_title(title, fontsize=10, color=INK)
        if empty:
            ax.text(0.5, 0.5, "no non-zero weights", transform=ax.transAxes, ha="center", va="center",
                    fontsize=8, color=INK2)
        elif annotate:
            _annotate(ax, M, mx)
        n = M.shape[0]
        if tick_labels and labels is not None and len(labels) == n and n <= 30:
            fs = 8 if n <= 16 else 6
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(labels, rotation=90, fontsize=fs)
            ax.set_yticklabels(labels, fontsize=fs)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(AXIS)
        # the colour bar sits right beside the matrix (an inset of its axes), so the matrix stays centred
        cax = ax.inset_axes([1.04, 0.075, 0.045, 0.85])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=7, colors=INK2)
        cb.outline.set_edgecolor(AXIS)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, color=INK)


def plot_temporal_modules(fig, mats, max_cols=4, suptitle=None):
    """Temporal modules as T x T (time-pair) matrices; diagonal = same-timepoint couplings."""
    plot_adjacency_grid(fig, mats, labels=None, max_cols=max_cols, tick_labels=False, suptitle=suptitle,
                        annotate=False)
    for ax in [a for a in fig.axes if a.get_label() != "<colorbar>" and a.get_images()]:
        ax.set_xlabel("Timepoint", fontsize=8, color=INK2)
        ax.set_ylabel("Timepoint", fontsize=8, color=INK2)


def plot_network_graphs(fig, mats, labels, max_cols=4, prune=True):
    """Circular network plots: node size = communicability centrality,
    colour = Louvain sub-module, edge width = weight."""
    from ..networks.centrality import communicability_centrality, remove_below_mean_communicability
    from ..networks.louvain import community_louvain

    fig.clear()
    if not mats:
        _message(fig, "Nothing to show")
        return
    rows, cols = _grid_shape(len(mats), max_cols)
    for k, (title, M) in enumerate(mats):
        ax = fig.add_subplot(rows, cols, k + 1)
        ax.set_aspect("equal")
        ax.axis("off")
        M = np.nan_to_num(np.asarray(M, dtype=float))
        np.fill_diagonal(M, 0)
        n = M.shape[0]
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
        xy = np.column_stack([np.cos(ang), np.sin(ang)])
        A = remove_below_mean_communicability(M) if (prune and M.any()) else M
        mods, _ = community_louvain(M, rng=0) if M.any() else (np.zeros(n, dtype=int), 0)
        eta = communicability_centrality(M) if M.any() else np.ones(n)
        size = 40 + 260 * (eta - eta.min()) / (np.ptp(eta) + 1e-12)
        wmax = A.max() if A.max() > 0 else 1
        iu, ju = np.nonzero(np.triu(A, 1))
        for i, j in zip(iu, ju):
            ax.plot(*xy[[i, j]].T, color=INK2, alpha=0.25 + 0.6 * A[i, j] / wmax,
                    linewidth=0.5 + 2.5 * A[i, j] / wmax, zorder=1)
        ax.scatter(xy[:, 0], xy[:, 1], s=size, c=[cat(int(m)) for m in mods],
                   edgecolors=SURFACE, linewidths=2, zorder=2)
        if n <= 30:
            for i in range(n):
                ax.text(1.18 * xy[i, 0], 1.18 * xy[i, 1], labels[i] if labels else str(i + 1),
                        ha="center", va="center", fontsize=6, color=INK)
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.45, 1.45)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
    fig.text(0.01, 0.005, "Node size: communicability centrality.  Colour: Louvain sub-module.  "
             "Edges below mean communicability hidden.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))


def activation_table(values, layers, participants, task_names, net_names, comp_labels):
    """Participants x (task | network | component) table of activation coefficients.

    values : [layers, components]; layers : (participant, task, network) per row of values.
    Returns (M, column groups [(label, first col, last col + 1)], column labels)."""
    groups = sorted({(c, g) for _, c, g in layers})
    K = len(comp_labels)
    M = np.full((len(participants), len(groups) * K), np.nan)
    for i, (p, c, g) in enumerate(layers):
        j = groups.index((c, g)) * K
        M[p, j:j + K] = values[i]
    spans = [(f"{task_names[c]} | {net_names[g]}", k * K, (k + 1) * K) for k, (c, g) in enumerate(groups)]
    return M, spans, list(comp_labels) * len(groups)


def _activation_heatmap(fig, M, spans, col_labels, participants, title, xlabel):
    fig.clear()
    fig.set_layout_engine("constrained")
    ax = fig.add_subplot(111)
    vmax = float(np.nanmax(M)) if np.isfinite(M).any() else 1.0
    im = ax.imshow(M, aspect="auto", cmap=SEQ, vmin=0, vmax=max(vmax, 1e-12), interpolation="nearest")
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(participants, fontsize=8 if M.shape[0] <= 40 else 5)
    if M.shape[1] <= 80:
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels(col_labels, rotation=90 if M.shape[1] > 12 else 0, fontsize=8)
    else:
        ax.set_xticks([])
    _annotate(ax, M, vmax, max_cells=300)
    if len(spans) > 1:
        for _, a, _b in spans[1:]:
            ax.axvline(a - 0.5, color=SURFACE, linewidth=3)
        for lab, a, b in spans:
            ax.text((a + b - 1) / 2, 1.01, lab, ha="center", va="bottom", fontsize=8, color=INK2,
                    transform=ax.get_xaxis_transform())
    elif spans:
        title = f"{title}: {spans[0][0]}"
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel("Participant", fontsize=9, color=INK2)
    for sp in ax.spines.values():
        sp.set_color(AXIS)
    ax.set_title(title, fontsize=11, color=INK, pad=18 if len(spans) > 1 else 6)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_edgecolor(AXIS)


def plot_activation_heatmap(fig, H, layers, participants, task_names, net_names, title):
    """Spatial: H [components x layers] as a participants x components heatmap."""
    comps = [f"C{k + 1}" for k in range(H.shape[0])]
    M, spans, cols = activation_table(H.T, layers, participants, task_names, net_names, comps)
    _activation_heatmap(fig, M, spans, cols, participants, title, "Component")


def plot_spacetime_activations(fig, Acal, layers, participants, title, task_names=None, net_names=None):
    """Space-time: Acal [layers x P temporal x N spatial] as a participants x (temporal, spatial) heatmap."""
    _, P, N = Acal.shape
    comps = [f"T{p + 1}·S{n + 1}" for p in range(P) for n in range(N)]
    tn = task_names or [f"Task {i + 1}" for i in range(max(l[1] for l in layers) + 1)]
    nn = net_names or [f"Network {i + 1}" for i in range(max(l[2] for l in layers) + 1)]
    M, spans, cols = activation_table(Acal.reshape(len(layers), P * N), layers, participants, tn, nn, comps)
    _activation_heatmap(fig, M, spans, cols, participants, title,
                        "Component pair (temporal module T · spatial module S)")


# ---------------------------------------------------------------------------
# NICF
# ---------------------------------------------------------------------------
def plot_feature_relevance(fig, relevance, names, selected, max_features=60):
    """Bar chart of MI(feature; clinical) with mRMR-selected features highlighted."""
    fig.clear()
    ax = fig.add_subplot(111)
    rel = np.asarray(relevance)
    order = np.argsort(-rel)[:max_features]
    sel = set(selected)
    rank = {f: i + 1 for i, f in enumerate(selected)}
    colors = [HIGHLIGHT if f in sel else BASE for f in order]
    x = np.arange(len(order))
    ax.bar(x, rel[order], color=colors, width=0.7, edgecolor=SURFACE, linewidth=1)
    for xi, f in zip(x, order):
        if f in sel:
            ax.text(xi, rel[f], f"#{rank[f]}", ha="center", va="bottom", fontsize=7, color=INK,
                    fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([names[f] for f in order], rotation=90, fontsize=6)
    for lbl, f in zip(ax.get_xticklabels(), order):
        if f in sel:
            lbl.set_fontweight("bold")
            lbl.set_color(INK)
    ax.set_ylabel("MI with clinical measure (bits)")
    ax.set_title(f"mRMR feature selection: {len(selected)} selected (highlighted, #selection order)",
                 fontsize=10, loc="left")
    ax.legend(handles=[Patch(color=HIGHLIGHT, label="Selected"), Patch(color=BASE, label="Not selected")],
              fontsize=7, frameon=False, loc="upper right")
    style_axes(ax, grid=True)
    fig.tight_layout()


def plot_comembership(fig, Vs, labels, certainty, names, title="Aggregated co-membership"):
    """Block-ordered co-membership matrix with an aligned certainty bar chart on top."""
    fig.clear()
    labels = np.asarray(labels)
    order = np.lexsort((-np.nan_to_num(certainty), labels))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 4], width_ratios=[40, 1], hspace=0.05, wspace=0.03,
                           figure=fig)
    axb = fig.add_subplot(gs[0, 0])
    axm = fig.add_subplot(gs[1, 0], sharex=axb)
    axc = fig.add_subplot(gs[1, 1])
    n = len(order)
    cert = np.nan_to_num(np.asarray(certainty)[order])
    axb.bar(np.arange(n), cert, width=0.8, color=[cat(int(l)) for l in labels[order]],
            edgecolor=SURFACE, linewidth=1)
    axb.set_ylim(0, 1)
    axb.set_ylabel("Certainty", fontsize=8)
    axb.format_coord = lambda x, y: f"Certainty = {y:.3f}"     # hover readout: the y value only
    axb.axhline(0.5, color=MUTED, linewidth=0.6, linestyle=":")
    style_axes(axb, grid=True)
    plt_hide = axb.get_xticklabels()
    for l in plt_hide:
        l.set_visible(False)
    V = np.asarray(Vs)[np.ix_(order, order)]
    im = axm.imshow(V, cmap=SEQ, aspect="auto", interpolation="nearest")
    lo = labels[order]
    bounds = [i for i in range(1, n) if lo[i] != lo[i - 1]]
    for b in bounds:
        axm.axhline(b - 0.5, color=INK, linewidth=1)
        axm.axvline(b - 0.5, color=INK, linewidth=1)
        axb.axvline(b - 0.5, color=INK, linewidth=0.8)
    starts = [0] + bounds + [n]
    for a, b in zip(starts[:-1], starts[1:]):
        axb.text((a + b - 1) / 2, 1.02, f"Cluster {int(lo[a]) + 1}", ha="center", va="bottom", fontsize=8,
                 color=INK)
    if n <= 60:
        axm.set_xticks(range(n))
        axm.set_xticklabels([names[i] for i in order], rotation=90, fontsize=6)
        axm.set_yticks(range(n))
        axm.set_yticklabels([names[i] for i in order], fontsize=6)
    fig.colorbar(im, cax=axc)
    axc.tick_params(labelsize=7)
    axb.set_title(title, fontsize=10, loc="left", pad=14)
    fig.subplots_adjust(left=0.1, right=0.93, top=0.9, bottom=0.15)


def plot_dendrogram(fig, root, names, final_labels, certainty=None, title="Divisive clustering"):
    """Top-down dendrogram: root (all participants) at top, splits descending,
    participants as leaves at the bottom coloured by final cluster."""
    from ..nicf.clustering import tree_layout

    fig.clear()
    order, segs, leaf_y, pts = tree_layout(root)
    gs = gridspec.GridSpec(2, 1, height_ratios=[5, 1], hspace=0.05, figure=fig)
    ax = fig.add_subplot(gs[0])
    for (x0, y0), (x1, y1) in segs:
        ax.plot([x0, x1], [y0, y1], color=INK2, linewidth=1.2, solid_capstyle="round")
    for x, y, nd in pts:
        if nd.is_split:
            ax.scatter([x], [y], s=60, color=INK, zorder=3)
            ax.text(x + 0.15, y + 0.08, f"k={nd.n_clusters}", fontsize=7, color=INK2)
        else:
            ax.scatter([x], [y], s=40, color=SURFACE, edgecolors=INK2, zorder=3)
    labs = np.asarray(final_labels)
    for i, p in enumerate(order):
        k = int(labs[p])
        ax.scatter([i], [leaf_y], s=70, color=cat(k), edgecolors=SURFACE, linewidths=1.5, zorder=4)
        if k >= len(CATEGORICAL):            # beyond the palette: grey marker carries its number
            ax.text(i, leaf_y - 0.32, str(k + 1), ha="center", va="top", fontsize=6, color=INK2)
    max_depth = int(-leaf_y) - 1
    ax.set_yticks([-d for d in range(max_depth + 1)])
    ax.set_yticklabels([f"Level {d}" for d in range(max_depth + 1)], fontsize=7)
    ax.set_xticks([])
    ax.set_xlim(-0.8, len(order) - 0.2)
    style_axes(ax)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title + " (top-down)", fontsize=10, loc="left")
    axl = fig.add_subplot(gs[1], sharex=ax)
    if certainty is not None:
        cert = np.nan_to_num(np.asarray(certainty)[order])
        axl.bar(range(len(order)), cert, color=[cat(int(labs[p])) for p in order], width=0.8,
                edgecolor=SURFACE)
        axl.set_ylim(0, 1)
        axl.set_ylabel("Certainty", fontsize=7)
    axl.set_xticks(range(len(order)))
    axl.set_xticklabels([names[p] for p in order], rotation=90, fontsize=6)
    style_axes(axl)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)  # names shown once, under the bars
    ks = sorted(set(labs.tolist()))
    handles = [Patch(color=cat(k), label=f"Cluster {k + 1}") for k in ks if k < len(CATEGORICAL)]
    extra = [k + 1 for k in ks if k >= len(CATEGORICAL)]
    if extra:
        rng = f"{extra[0]}" if len(extra) == 1 else f"{extra[0]}–{extra[-1]}"
        handles.append(Patch(color=OTHER, label=f"Cluster {rng} (numbered)"))
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.005, 1.0))
    fig.subplots_adjust(left=0.08, right=0.88, top=0.92, bottom=0.18)


def plot_cluster_comparison(fig, labels, clinical, stats, title):
    """Box + individual points of the clinical measure per cluster, with the cluster comparison test."""
    fig.clear()
    ax = fig.add_subplot(111)
    labels = np.asarray(labels)
    groups = sorted(set(labels.tolist()))
    data = [clinical[labels == g] for g in groups]
    bp = ax.boxplot(data, positions=range(len(groups)), widths=0.5, patch_artist=True, showfliers=False)
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(cat(g))
        patch.set_alpha(0.35)
        patch.set_edgecolor(cat(g))
    for k in ("medians", "whiskers", "caps"):
        for l in bp[k]:
            l.set_color(INK2)
    rng = np.random.default_rng(0)
    for i, (g, d) in enumerate(zip(groups, data)):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=28, color=cat(g), edgecolors=SURFACE,
                   linewidths=1.5, zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"Cluster {g + 1}\n(n={len(d)})" for g, d in zip(groups, data)], fontsize=8)
    ax.set_ylabel("Clinical measure")
    style_axes(ax, grid=True)
    sub = "One cluster: nothing to compare"
    for r in stats.get("rows", []):             # one test: Mann-Whitney U (2 clusters) or Kruskal-Wallis (> 2)
        ymax, ymin = np.nanmax(clinical), np.nanmin(clinical)
        h = 0.06 * ((ymax - ymin) or 1)
        y = ymax + 1.5 * h
        last = len(groups) - 1
        ax.plot([0, 0, last, last], [y - h * 0.4, y, y, y - h * 0.4], color=INK2, linewidth=0.8)
        p = r["p"]
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        stat = f"U={r['U']:.0f}" if "U" in r else f"H({r['df']})={r['H']:.2f}"
        ax.text(last / 2, y, f"{stat}, p={p:.3g} {stars}", ha="center", va="bottom", fontsize=7, color=INK)
        sub = f"{r['test']} ({'two-sided' if 'U' in r else 'all clusters'})"
    ax.set_title(f"{title}\n{sub}", fontsize=9, loc="left")
    fig.tight_layout()
