"""
Link-community consensus for large graphs (e.g. 40 graphs of 965 x 965).

Same algorithm as the original link_communities / link_consensus code
(weighted Jaccard link similarity, single-linkage hierarchical clustering of
links, partition-density level selection, community detection on the co-assignment sum),
but rewritten so that nothing of size (#links x #links) is ever built.

Why the original cannot scale
-----------------------------
A dense 965-node graph has m ~ 465,000 links. The original allocates
ES, C, Nc, Mc, Dc as m x m matrices (~0.9-1.7 TB each) and stacks one
n x n matrix per community into Vs. None of that fits in memory.

What changed
------------
1. Single-linkage clustering == maximum spanning forest of the link-similarity
   graph. Two links are only similar if they share a node, so the similarity
   graph is a union of edge-disjoint cliques (one per node). The global max
   spanning forest is contained in the union of the per-node max spanning
   forests, so we run a dense Prim on each node's clique (deg x deg) and
   Kruskal on the ~n^2 surviving candidate edges.
2. The partition-density objective sum(Dc * Mc) is updated incrementally at
   every merge (node sets as Python-int bitsets, the n-1 smallest link weights
   kept per cluster), and evaluated once per distinct similarity threshold,
   exactly like the original's "merge all ties at max_val, then score" loop.
3. sum_k outer(m_k, m_k) is computed as M.T @ M with a sparse M, so the
   per-community n x n matrices are never materialised.
4. The final clustering of Vs_sum uses Leiden (leidenalg) instead of Louvain,
   with the diagonal treated as in the original, so it optimises the same
   modularity.

Only type_clustering="single" is supported (it is what link_consensus uses).
"""
import numpy as np
from functools import partial
from multiprocessing import Pool, cpu_count
from scipy import sparse

try:
    _popcount = int.bit_count  # Python >= 3.10
except AttributeError:  # pragma: no cover
    def _popcount(x):
        return bin(x).count("1")


# --------------------------------------------------------------------------- #
#  Link similarity + single-linkage via maximum spanning forest
# --------------------------------------------------------------------------- #
def _prepare(W_in):
    W = np.asarray(W_in, dtype=float).copy()
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"Each graph must be a square 2-D matrix, got shape {W.shape}.")
    if np.any(W < 0):
        raise ValueError(
            "Negative weights found. This method assumes non-negative weights "
            "(e.g. take abs() or threshold negatives to 0 first)."
        )
    n = W.shape[0]
    np.fill_diagonal(W, 0)
    max_val = W.max()
    if max_val > 0:
        W /= max_val

    row_nz = np.count_nonzero(W, axis=1)
    col_nz = np.count_nonzero(W, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_mean = np.where(row_nz > 0, W.sum(axis=1) / row_nz, 0)
        c_mean = np.where(col_nz > 0, W.sum(axis=0) / col_nz, 0)
    np.fill_diagonal(W, (r_mean + c_mean) / 2.0)

    W2 = W ** 2
    No = W2.sum(axis=1)
    Ni = W2.sum(axis=0)
    Do = W @ W.T
    den = No[:, None] + No[None, :] - Do
    with np.errstate(divide="ignore", invalid="ignore"):
        Jo = np.where(den != 0, Do / den, 0.0)
    Di = W.T @ W
    den = Ni[:, None] + Ni[None, :] - Di
    with np.errstate(divide="ignore", invalid="ignore"):
        Ji = np.where(den != 0, Di / den, 0.0)
    return W, Jo, Ji, n


def _max_spanning_forest(S):
    """Dense Prim on a symmetric similarity matrix; edges with S <= 0 are absent.
    Returns (i, j, s) arrays of forest edges in local indices."""
    d = S.shape[0]
    if d < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, S.dtype)
    in_tree = np.zeros(d, bool)
    in_tree[0] = True
    best = S[0].astype(np.float64)
    best[0] = -np.inf
    parent = np.zeros(d, np.int64)
    ei, ej, es = [], [], []
    for _ in range(d - 1):
        j = int(np.argmax(best))
        if best[j] > 0:
            ei.append(parent[j]); ej.append(j); es.append(S[parent[j], j])
        in_tree[j] = True
        best[j] = -np.inf
        row = S[j]
        upd = (row > best) & ~in_tree
        best[upd] = row[upd]
        parent[upd] = j
    return np.array(ei, np.int64), np.array(ej, np.int64), np.array(es, S.dtype)


def link_communities(W_in, type_clustering="single", return_sparse=False, min_nodes=2):
    """Optimal overlapping community structure via link clustering.

    min_nodes: drop communities with fewer nodes. 2 keeps everything (original
    behaviour). 3 drops the 'communities' that are just one unmerged link; they
    have partition density 0, so they never influence which level is chosen.

    Returns M (communities x nodes, 0/1). With return_sparse=True, M is a
    scipy.sparse CSR matrix (recommended for large graphs).
    """
    if type_clustering != "single":
        raise NotImplementedError(
            "Only single linkage scales to large graphs (it reduces to a "
            "maximum spanning forest). link_consensus uses single linkage."
        )

    W, Jo, Ji, n = _prepare(W_in)

    adj = (W != 0) | (W.T != 0)
    np.fill_diagonal(adj, False)
    A_idx, B_idx = np.where(np.triu(adj, 1))
    m = len(A_idx)
    if m == 0:
        M = np.zeros((0, n))
        return sparse.csr_matrix(M) if return_sparse else M

    Lw = (W[A_idx, B_idx] + W[B_idx, A_idx]) / 2.0
    L_id = np.full((n, n), -1, dtype=np.int64)
    L_id[A_idx, B_idx] = np.arange(m)
    L_id[B_idx, A_idx] = np.arange(m)

    # --- candidate edges: per-node max spanning forests of link cliques ---
    cand_i, cand_j, cand_s = [], [], []
    for k in range(n):
        nb = np.flatnonzero(adj[k])
        if len(nb) < 2:
            continue
        wo = W[k, nb]
        wi = W[nb, k]
        # same formula as original ES, float32 like the original ES matrix
        S = ((np.outer(wo, wo) * Ji[np.ix_(nb, nb)]
              + np.outer(wi, wi) * Jo[np.ix_(nb, nb)]) / 2.0).astype(np.float32)
        np.fill_diagonal(S, 0)
        i_loc, j_loc, s = _max_spanning_forest(S)
        if len(s):
            ids = L_id[k, nb]
            cand_i.append(ids[i_loc]); cand_j.append(ids[j_loc]); cand_s.append(s)

    if cand_s:
        ei = np.concatenate(cand_i); ej = np.concatenate(cand_j)
        es = np.concatenate(cand_s)
        order = np.argsort(-es, kind="stable")
        ei, ej, es = ei[order], ej[order], es[order]
    else:
        ei = ej = np.empty(0, np.int64); es = np.empty(0, np.float32)
    E = len(es)
    # end positions of groups of equal similarity (ties merge simultaneously)
    group_ends = np.append(np.flatnonzero(np.diff(es) != 0) + 1, E).tolist() if E else []

    # --- Kruskal with incremental partition density ---
    parent = list(range(m))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    A_l = A_idx.tolist(); B_l = B_idx.tolist(); Lw_l = Lw.tolist()
    bits = [(1 << a) | (1 << b) for a, b in zip(A_l, B_l)]
    mc = Lw_l[:]
    small = [None] * m          # sorted n-1 smallest link weights (lazy)
    size = [1] * m
    term = [0.0] * m            # Dc * Mc of each cluster (0 for single links)
    cap = n - 1
    total = 0.0
    n_clusters = m
    best_obj, best_pos = 0.0, 0   # level 0 = every link its own cluster
    ei_l = ei.tolist(); ej_l = ej.tolist()

    pos = 0
    for end in group_ends:
        for e in range(pos, end):
            ra, rb = find(ei_l[e]), find(ej_l[e])
            if ra == rb:
                continue
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            sa = small[ra] if small[ra] is not None else np.array([Lw_l[ra]])
            sb = small[rb] if small[rb] is not None else np.array([Lw_l[rb]])
            sm = np.sort(np.concatenate((sa, sb)))[:cap]
            nodes = bits[ra] | bits[rb]
            nc = _popcount(nodes)
            mcn = mc[ra] + mc[rb]
            min_mc = float(sm[: nc - 1].sum())
            denom = nc * (nc - 1) / 2.0 - min_mc
            dc = (mcn - min_mc) / denom if denom != 0 else 0.0
            t = dc * mcn
            total += t - term[ra] - term[rb]
            parent[rb] = ra
            size[ra] += size[rb]
            bits[ra] = nodes; mc[ra] = mcn; small[ra] = sm; term[ra] = t
            bits[rb] = 0; small[rb] = None
            n_clusters -= 1
        pos = end
        if n_clusters == 1:   # original never scores the single-cluster level
            break
        if total > best_obj:
            best_obj, best_pos = total, pos

    # --- rebuild partition at the best level ---
    parent = list(range(m))
    for e in range(best_pos):
        ra, rb = find(ei_l[e]), find(ej_l[e])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.fromiter((find(l) for l in range(m)), dtype=np.int64, count=m)
    _, lab = np.unique(roots, return_inverse=True)
    K = lab.max() + 1
    rows = np.concatenate((lab, lab))
    cols = np.concatenate((A_idx, B_idx))
    M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(K, n))
    M.sum_duplicates()
    M.data[:] = 1.0   # a node shared by several links counts once
    if min_nodes > 2:
        M = M[np.flatnonzero(np.diff(M.indptr) >= min_nodes)]
    return M if return_sparse else M.toarray()


# --------------------------------------------------------------------------- #
#  Leiden on the aggregated co-membership matrix
# --------------------------------------------------------------------------- #
def community_leiden(W_in, seed=None, n_iterations=-1, keep_diagonal=True):
    """Leiden (leidenalg, ModularityVertexPartition) on a symmetric weighted matrix.
    Returns (membership array, modularity Q).

    keep_diagonal=True treats the diagonal exactly like the original
    community_louvain did (it counts toward node strength and within-module
    weight), so Q is the same modularity the original optimised.
    keep_diagonal=False ignores self-loops (as in the Leiden notebook).
    n_iterations=-1 iterates until the partition stops improving."""
    import igraph as ig
    import leidenalg
    W = np.asarray(W_in, dtype=float).copy()
    W = (W + W.T) / 2.0
    diag = np.diag(W).copy()
    np.fill_diagonal(W, 0)
    n = W.shape[0]
    if not np.any(W) and not (keep_diagonal and np.any(diag)):
        return np.arange(n), 0.0
    iu, ju = np.nonzero(np.triu(W, 1))
    edges = list(zip(iu.tolist(), ju.tolist()))
    weights = W[iu, ju].tolist()
    if keep_diagonal:
        # igraph counts an undirected loop of weight w as 2w in the adjacency
        # matrix, so weight d/2 reproduces a diagonal entry of d.
        loops = np.flatnonzero(diag)
        edges += [(int(i), int(i)) for i in loops]
        weights += (diag[loops] / 2.0).tolist()
    G = ig.Graph(n=n, edges=edges, directed=False)
    G.es["weight"] = weights
    part = leidenalg.find_partition(G, leidenalg.ModularityVertexPartition,
                                    weights="weight", n_iterations=n_iterations,
                                    seed=seed)
    M = np.asarray(part.membership)
    # Report Q with the same formula as the original community_louvain
    # (igraph's .q counts self-loops differently).
    Wq = W.copy()
    if keep_diagonal:
        np.fill_diagonal(Wq, diag)
    s = Wq.sum()
    k = Wq.sum(axis=1)
    same = M[:, None] == M[None, :]
    Q = float(((Wq - np.outer(k, k) / s) / s)[same].sum())
    return M, Q


# --------------------------------------------------------------------------- #
#  Consensus across graphs
# --------------------------------------------------------------------------- #
def _process_single_layer(net, min_nodes=2):
    """Returns (sum_k outer(m_k, m_k) as dense n x n, sparse membership M)."""
    try:
        M = link_communities(net, type_clustering="single", return_sparse=True,
                             min_nodes=min_nodes)
        n = np.asarray(net).shape[-1]
        if M.shape[0] == 0:
            return np.zeros((n, n)), M
        return (M.T @ M).toarray(), M
    except Exception as e:
        import traceback
        print(f"Error in layer processing: {e}")
        traceback.print_exc()
        return None, None


def link_consensus(X, n_jobs=None, return_memberships=False, seed=None,
                   min_nodes=2, layers_last=None, keep_diagonal=True):
    """Link consensus across graphs.

    X: (n_graphs, n, n), e.g. (40, 965, 965), or (n, n, n_graphs) like the
       .mat files in the Leiden notebook. The layout is detected automatically;
       set layers_last=True/False to force it.

    Returns (Opt_rank, Vs_sum, Q, M[, memberships]).
      Opt_rank    : number of communities found by Leiden
      Vs_sum      : n x n sum over all communities of all graphs of outer(m, m)
                    (== np.sum(Vs, axis=2) of the original code)
      Q           : modularity of the Leiden partition
      M           : community label of each node (0-based)
      keep_diagonal=True (default) uses the diagonal of Vs_sum like the
      original Louvain step; False ignores it.
      memberships : list of sparse (communities x n) matrices, one per graph.
    """
    if n_jobs is None:
        n_jobs = max(1, cpu_count() - 1)
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 3:
        raise ValueError(f"Expected a 3-D array of graphs, got shape {X_arr.shape}.")
    if layers_last is None:
        layers_last = X_arr.shape[0] == X_arr.shape[1] and X_arr.shape[1] != X_arr.shape[2]
    if layers_last:
        X_arr = np.moveaxis(X_arr, 2, 0)
    if X_arr.shape[1] != X_arr.shape[2]:
        raise ValueError(f"Graphs are not square: got shape {X_arr.shape}.")
    graphs = [X_arr[i] for i in range(X_arr.shape[0])]
    n = X_arr.shape[1]

    print(f"Running link consensus across {len(graphs)} graphs "
          f"({n}x{n}) using {n_jobs} processes...")
    if n_jobs == 1:
        results = [_process_single_layer(g, min_nodes) for g in graphs]
    else:
        with Pool(processes=n_jobs) as pool:
            results = pool.map(partial(_process_single_layer, min_nodes=min_nodes),
                               graphs, chunksize=1)

    ok = [r for r in results if r[0] is not None]
    if len(ok) < len(results):
        print(f"Warning: {len(results) - len(ok)} graph(s) failed; see traces above.")
    if not ok:
        empty = (0, np.zeros((n, n)), 0.0, np.arange(n))
        return empty + (([],) if return_memberships else ())

    Vs_sum = np.sum([r[0] for r in ok], axis=0)
    M, Q = community_leiden(Vs_sum, seed=seed, keep_diagonal=keep_diagonal)
    Opt_rank = len(np.unique(M))
    out = (Opt_rank, Vs_sum, Q, M)
    if return_memberships:
        out += ([r[1] for r in ok],)
    return out


if __name__ == "__main__":
    # Limit BLAS threads per worker to avoid oversubscription, e.g. run with:
    #   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python this.py
    X = np.load("your_graphs.npy")          # shape (40, 965, 965)
    opt_rank, Vs_sum, Q, M = link_consensus(X, min_nodes=3, seed=0)
    print("Communities:", opt_rank, " Q:", Q)