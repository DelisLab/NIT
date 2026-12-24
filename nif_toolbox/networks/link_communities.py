"""Link communities and link-based consensus rank.

Uses the user's ``Link_Consensus_large.py`` (copied unchanged to
``link_consensus_large.py``): weighted-Jaccard link similarity, single-linkage
clustering of links via a maximum spanning forest (nothing of size
links x links is built), partition-density level selection, and Leiden
(ModularityVertexPartition, diagonal kept) on the summed co-membership matrix.

This module adapts it to the toolbox's calls. Space-by-time analyses give one
small network per (participant, task, network, time pair): millions of layers
of a few nodes each. For those (n <= ``FAST_MAX_NODES``) the same algorithm
runs on stacks of layers:

* the link-similarity preparation (``_prepare``) is done for a whole stack at
  once with the same numpy operations (bit-identical results);
* the clustering of each layer runs on plain Python floats with the same
  operation order, tie rules and float32 similarities as the original, without
  building scipy sparse matrices;
* co-membership is summed as it goes (no stacking of all layers in memory);
* large jobs are spread over worker processes.

The summed co-membership is identical to the original's (checked in the tests).
Larger graphs use the original per-layer code.
"""
from __future__ import annotations

import contextlib
import io
import os

import numpy as np

from .link_consensus_large import (_popcount, _process_single_layer, community_leiden,
                                   link_communities as _link_communities)

__all__ = ["link_communities", "link_consensus", "comembership_sum", "community_leiden"]

FAST_MAX_NODES = 64          # stacked fast path up to this many nodes
PARALLEL_MIN_LAYERS = 40000  # use worker processes above this many layers


def link_communities(W_in, min_nodes=3):
    """Communities x nodes (0/1) membership of the optimal link partition.

    Communities with fewer than ``min_nodes`` nodes are dropped (MATLAB keeps
    those with more than 2 nodes, i.e. ``min_nodes=3``).
    """
    return _link_communities(W_in, type_clustering="single", min_nodes=min_nodes)


# --------------------------------------------------------------------------- #
#  Stacked fast path (same results as link_consensus_large.link_communities)
# --------------------------------------------------------------------------- #
def _prepare_batch(X):
    """``_prepare`` for a stack (B, n, n): same operations, vectorised."""
    W = np.array(X, dtype=float)
    n = W.shape[1]
    di = np.arange(n)
    W[:, di, di] = 0
    mx = W.max(axis=(1, 2))
    pos = mx > 0
    W[pos] /= mx[pos, None, None]
    row_nz = np.count_nonzero(W, axis=2)
    col_nz = np.count_nonzero(W, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_mean = np.where(row_nz > 0, W.sum(axis=2) / row_nz, 0)
        c_mean = np.where(col_nz > 0, W.sum(axis=1) / col_nz, 0)
    W[:, di, di] = (r_mean + c_mean) / 2.0
    W2 = W ** 2
    No = W2.sum(axis=2)
    Ni = W2.sum(axis=1)
    Do = W @ W.transpose(0, 2, 1)
    den = No[:, :, None] + No[:, None, :] - Do
    with np.errstate(divide="ignore", invalid="ignore"):
        Jo = np.where(den != 0, Do / den, 0.0)
    Di = W.transpose(0, 2, 1) @ W
    den = Ni[:, :, None] + Ni[:, None, :] - Di
    with np.errstate(divide="ignore", invalid="ignore"):
        Ji = np.where(den != 0, Di / den, 0.0)
    return W, Jo, Ji


def _similarity_batch(W, Jo, Ji):
    """S[b, k, i, j]: similarity of links (k,i) and (k,j), float32 as in the original."""
    wi = W.transpose(0, 2, 1)
    S = ((W[:, :, :, None] * W[:, :, None, :]) * Ji[:, None]
         + (wi[:, :, :, None] * wi[:, :, None, :]) * Jo[:, None]) / 2.0
    return S.astype(np.float32)


def _layer_communities(W, S, min_nodes):
    """Node lists of the optimal link communities of one prepared layer (nested lists)."""
    n = len(W)
    A, B, Lw = [], [], []
    L_id = {}
    nbrs = [[] for _ in range(n)]
    for a in range(n):
        Wa = W[a]
        for b in range(a + 1, n):
            if Wa[b] != 0 or W[b][a] != 0:
                L_id[(a, b)] = L_id[(b, a)] = len(A)
                nbrs[a].append(b)
                nbrs[b].append(a)
                A.append(a)
                B.append(b)
                Lw.append((Wa[b] + W[b][a]) / 2.0)
    m = len(A)
    if m == 0:
        return ()

    # per-node maximum spanning forests (dense Prim; np.argmax = first maximum)
    cand = []
    for k in range(n):
        nb = sorted(nbrs[k])
        d = len(nb)
        if d < 2:
            continue
        Sk = S[k]
        row0 = Sk[nb[0]]
        best = [-np.inf] + [row0[nb[q]] for q in range(1, d)]
        in_tree = [True] + [False] * (d - 1)
        parent = [0] * d
        for _ in range(d - 1):
            j = max(range(d), key=best.__getitem__)
            if best[j] > 0:
                cand.append((Sk[nb[parent[j]]][nb[j]], L_id[(k, nb[parent[j]])], L_id[(k, nb[j])]))
            in_tree[j] = True
            best[j] = -np.inf
            rowj = Sk[nb[j]]
            for q in range(d):
                if not in_tree[q]:
                    v = rowj[nb[q]]
                    if v > best[q]:
                        best[q] = v
                        parent[q] = j
    cand.sort(key=lambda c: -c[0])                  # stable, like argsort(-es, kind="stable")
    E = len(cand)
    group_ends = [e + 1 for e in range(E - 1) if cand[e + 1][0] != cand[e][0]] + ([E] if E else [])

    parent = list(range(m))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    # Kruskal with incremental partition density
    bits = [(1 << a) | (1 << b) for a, b in zip(A, B)]
    mc = Lw[:]
    small = [None] * m
    size = [1] * m
    term = [0.0] * m
    cap = n - 1
    total = 0.0
    n_clusters = m
    best_obj, best_pos = 0.0, 0
    pos = 0
    for end in group_ends:
        for e in range(pos, end):
            ra, rb = find(cand[e][1]), find(cand[e][2])
            if ra == rb:
                continue
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            sa = small[ra] if small[ra] is not None else [Lw[ra]]
            sb = small[rb] if small[rb] is not None else [Lw[rb]]
            sm = sorted(sa + sb)[:cap]
            nodes = bits[ra] | bits[rb]
            nc = _popcount(nodes)
            mcn = mc[ra] + mc[rb]
            min_mc = 0.0
            for v in sm[: nc - 1]:
                min_mc += v
            denom = nc * (nc - 1) / 2.0 - min_mc
            dc = (mcn - min_mc) / denom if denom != 0 else 0.0
            t = dc * mcn
            total += t - term[ra] - term[rb]
            parent[rb] = ra
            size[ra] += size[rb]
            bits[ra] = nodes
            mc[ra] = mcn
            small[ra] = sm
            term[ra] = t
            bits[rb] = 0
            small[rb] = None
            n_clusters -= 1
        pos = end
        if n_clusters == 1:
            break
        if total > best_obj:
            best_obj, best_pos = total, pos

    # partition at the best level
    parent = list(range(m))
    for e in range(best_pos):
        ra, rb = find(cand[e][1]), find(cand[e][2])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    for li in range(m):
        r = find(li)
        groups[r] = groups.get(r, 0) | (1 << A[li]) | (1 << B[li])
    out = []
    for g in groups.values():
        c = [i for i in range(n) if g >> i & 1]
        if len(c) >= min_nodes:
            out.append(c)
    return out


def comembership_sum(X, min_nodes=3):
    """Sum over layers and their link communities of outer(m, m) for a stack (B, n, n).

    Same result as summing ``M.T @ M`` from ``link_consensus_large``; float array (n, n).
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    V = np.zeros((n, n))
    if len(X) == 0:
        return V
    if n > FAST_MAX_NODES:
        for x in X:
            v, _ = _process_single_layer(x, min_nodes)
            if v is not None:
                V += v
        return V
    counts = {}
    step = max(1, min(20000, 4_000_000 // n ** 3))
    for s in range(0, len(X), step):
        W, Jo, Ji = _prepare_batch(X[s:s + step])
        Wl = W.tolist()
        Sl = _similarity_batch(W, Jo, Ji).tolist()
        for b in range(len(Wl)):
            for c in _layer_communities(Wl[b], Sl[b], min_nodes):
                key = tuple(c)
                counts[key] = counts.get(key, 0) + 1
    for c, k in counts.items():
        idx = np.array(c)
        V[np.ix_(idx, idx)] += k
    return V


def _n_workers(n_jobs):
    if n_jobs is not None:
        return max(1, int(n_jobs))
    return max(1, min(16, (os.cpu_count() or 1) - 1))


STACK_SIZE = 5000            # layers per batch handed to a worker


def _as_stacks(layers, size=STACK_SIZE):
    """Yield (B, n, n) stacks of about ``size`` layers from an iterable of 2-D layers and/or 3-D stacks.

    Small stacks are gathered into one batch: one batch per layer would make sending the work cost
    far more than doing it (a per-trial analysis has millions of layers).
    """
    buf, count = [], 0
    for L in layers:
        L = np.asarray(L, dtype=float)
        if L.ndim == 2:
            L = L[None]
        if not len(L):
            continue
        if len(L) >= size:
            if buf:
                yield np.concatenate(buf)
                buf, count = [], 0
            yield L
            continue
        buf.append(L)
        count += len(L)
        if count >= size:
            yield np.concatenate(buf)
            buf, count = [], 0
    if buf:
        yield np.concatenate(buf)


def link_consensus(layers, min_nodes=3, rng=None, return_vs=False, progress=None, cancel=None,
                   n_layers=None, n_jobs=None):
    """Link_Consensus (Type 1): rank = number of Leiden communities of the summed
    link-community co-membership across all layers.

    layers   : iterable of (n x n) non-negative adjacency matrices (thresholded,
               unnormalised PID) and/or stacks of them (B x n x n)
    rng      : integer seed for Leiden
    progress : optional callback(fraction done), needs ``n_layers``
    cancel   : optional callable; True stops with InterruptedError
    n_jobs   : worker processes for large jobs (default: CPU cores - 1, at most 16)
    """
    def check():
        if cancel and cancel():
            raise InterruptedError("Cancelled by user")

    done = 0

    def tick(k):
        nonlocal done
        done += k
        if progress and n_layers:
            progress(min(1.0, done / n_layers))

    Vs = None
    stacks = _as_stacks(layers)
    workers = _n_workers(n_jobs)
    pool = None
    if workers > 1 and (n_layers or 0) >= PARALLEL_MIN_LAYERS:
        try:
            from concurrent.futures import ProcessPoolExecutor
            pool = ProcessPoolExecutor(max_workers=workers)
        except Exception:  # noqa: BLE001 - fall back to this process
            pool = None
    try:
        if pool is not None:
            pending = []
            for X in stacks:
                check()
                pending.append((pool.submit(comembership_sum, X, min_nodes), len(X)))
                while len(pending) >= 3 * workers:
                    f, k = pending.pop(0)
                    v = f.result()
                    Vs = v if Vs is None else Vs + v
                    tick(k)
                    check()
            for f, k in pending:
                v = f.result()
                Vs = v if Vs is None else Vs + v
                tick(k)
                check()
        else:
            for X in stacks:
                check()
                v = comembership_sum(X, min_nodes)
                Vs = v if Vs is None else Vs + v
                tick(len(X))
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    if Vs is None or not np.any(Vs):
        n = 0 if Vs is None else len(Vs)
        Vs = np.zeros((n, n)) if Vs is None else Vs
        return (1, Vs, 0.0) if return_vs else 1     # no link communities in any layer
    seed = None if rng is None else int(rng)
    with contextlib.redirect_stdout(io.StringIO()):
        M, Q = community_leiden(Vs, seed=seed, keep_diagonal=True)
    rank = len(np.unique(M))
    return (int(rank), Vs, float(Q)) if return_vs else int(rank)
