"""Divisive clustering of participants (NICF, Leiden version).

Port of ``Divisive_clustering_Leiden.ipynb`` with the recursion of
``recursive_Divisive_Clustering.m`` and ``cluster_certainty.m``:

1. Leiden on every kernel layer.
2. Co-membership: for each layer, same-cluster pairs get net[i,j] + net[j,i].
   These are summed across layers into the aggregated co-membership matrix Vs.
3. Leiden on Vs gives the clusters at this level.
4. Certainty: softmax of [mean intra-cluster, mean inter-cluster]
   co-membership per participant (Ghalmane et al. 2019).
5. Optionally recurse into every cluster with more than ``min_size``
   members, up to ``max_depth`` levels (top-down, divisive).
"""
from __future__ import annotations

import warnings

from dataclasses import dataclass, field

import numpy as np

from ..networks.leiden import leiden_partition


@dataclass
class ClusterNode:
    members: np.ndarray                 # global participant indices
    depth: int
    labels: np.ndarray | None = None    # local labels of members at this split
    Vs: np.ndarray | None = None        # aggregated co-membership (members x members)
    certainty: np.ndarray | None = None # (members, 2): [intra prob, inter prob]
    quality: float = np.nan
    children: list = field(default_factory=list)

    @property
    def n_clusters(self):
        return 0 if self.labels is None else int(len(np.unique(self.labels)))

    @property
    def is_split(self):
        return self.n_clusters > 1


def cluster_certainty(Vs, labels):
    Vs = np.asarray(Vs, dtype=float)
    labels = np.asarray(labels)
    n = len(labels)
    same = labels[:, None] == labels[None, :]
    off = ~np.eye(n, dtype=bool)
    intra = np.where(same & off, Vs, np.nan)
    inter = np.where(~same & off, Vs, np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # singleton cluster: empty intra slice
        mi = np.nanmean(intra, axis=1)
        me = np.nanmean(inter, axis=1)
    C = np.column_stack([mi, me])
    C = np.nan_to_num(C)  # NaN (e.g. singleton cluster) -> 0, as elsewhere
    C = C - C.max(axis=1, keepdims=True)
    E = np.exp(C)
    return E / E.sum(axis=1, keepdims=True)


def divisive_level(X, seed=None, cancel=None):
    """One divisive step on a [n x n x L] multiplex. Returns (labels, Vs, Q)."""
    n, _, L = X.shape
    Vs = np.zeros((n, n))
    for l in range(L):
        if cancel and cancel():
            raise InterruptedError("Cancelled by user")
        net = (X[:, :, l] + X[:, :, l].T) / 2.0
        M, _ = leiden_partition(net, seed=seed)
        same = M[:, None] == M[None, :]
        co = np.where(same, net + net.T, 0.0)
        np.fill_diagonal(co, 0.0)
        Vs += co
    labels, Q = leiden_partition(Vs, seed=seed)
    return labels, Vs, Q


def divisive_clustering(X, recursive=True, max_depth=8, min_size=3, seed=0, cancel=None):
    """Return the root ClusterNode of the (possibly recursive) divisive tree."""
    X = np.nan_to_num(np.asarray(X, dtype=float))
    n = X.shape[0]

    def recurse(members, depth):
        node = ClusterNode(members=members, depth=depth)
        if len(members) < 2 or depth >= max_depth:
            return node
        sub = X[np.ix_(members, members, np.arange(X.shape[2]))]
        labels, Vs, Q = divisive_level(sub, seed, cancel)
        node.labels, node.Vs, node.quality = labels, Vs, Q
        if len(np.unique(labels)) <= 1:
            return node
        node.certainty = cluster_certainty(Vs, labels)
        for lab in np.unique(labels):
            idx = members[labels == lab]
            if recursive and len(idx) >= min_size:
                node.children.append(recurse(idx, depth + 1))
            else:
                node.children.append(ClusterNode(members=idx, depth=depth + 1))
        return node

    return recurse(np.arange(n), 0)


def leaves(node):
    if not node.children:
        return [node]
    out = []
    for c in node.children:
        out.extend(leaves(c))
    return out


def final_labels(root, n):
    lab = np.zeros(n, dtype=int)
    for k, lf in enumerate(leaves(root)):
        lab[lf.members] = k
    return lab


def first_level_labels(root, n):
    lab = np.zeros(n, dtype=int)
    if root.labels is not None:
        lab[root.members] = root.labels
    return lab


def participant_certainty(root, n):
    """Certainty of each participant's affiliation at its deepest split."""
    cert = np.full(n, np.nan)

    def walk(nd):
        if nd.certainty is not None:
            cert[nd.members] = nd.certainty[:, 0]
        for c in nd.children:
            walk(c)

    walk(root)
    return cert


def tree_layout(root):
    """Top-down dendrogram layout.

    Returns (leaf_order, segments, leaf_x, node_points). Segments are line
    segments ((x0, y0), (x1, y1)) with y = -depth, so the root is at the top
    and the tree divides downward. Participants are leaves at the bottom.
    """
    order = []
    for lf in leaves(root):
        order.extend(lf.members.tolist())
    xpos = {p: i for i, p in enumerate(order)}
    max_depth = max(lf.depth for lf in leaves(root))
    leaf_y = -(max_depth + 1)
    segs, pts = [], []

    def place(nd):
        y = -nd.depth
        if not nd.children:
            xs = [xpos[p] for p in nd.members]
            xc = float(np.mean(xs))
            # cluster bar down to the participants
            segs.append(((xc, y), (xc, leaf_y + 0.5)))
            if len(xs) > 1:
                segs.append(((min(xs), leaf_y + 0.5), (max(xs), leaf_y + 0.5)))
            for x in xs:
                segs.append(((x, leaf_y + 0.5), (x, leaf_y)))
            pts.append((xc, y, nd))
            return xc
        cx = [place(c) for c in nd.children]
        xc = float(np.mean(cx))
        segs.append(((min(cx), y - 0.5), (max(cx), y - 0.5)))
        segs.append(((xc, y), (xc, y - 0.5)))
        for c, x in zip(nd.children, cx):
            segs.append(((x, y - 0.5), (x, -c.depth)))
        pts.append((xc, y, nd))
        return xc

    place(root)
    return order, segs, leaf_y, pts
