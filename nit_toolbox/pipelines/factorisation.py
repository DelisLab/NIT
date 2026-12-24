"""Dimensionality reduction.

* OPNMF  - orthogonal projective NMF (Yang & Oja 2010; Sotiras et al. 2015),
           adapted from the user's ``opnmf.py`` (brainparts), spatial models.
* sNM3F  - sample-based non-negative matrix tri-factorisation
           (Delis et al. 2014), port of ``sNM3F_basic.m``, space-by-time models.
           Run with ORTHOGONALIZE = on.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse.linalg import svds


def _clean(X, name="input"):
    X = np.asarray(X, dtype=np.float64)
    bad = ~np.isfinite(X)
    if bad.any():
        X = np.where(bad, 0.0, X)
    neg = X < 0
    if neg.any():
        X = np.where(neg, 0.0, X)
    return X, int(bad.sum())


# ---------------------------------------------------------------------------
def nndsvd(A, k, flag=0, rng=None):
    """Non-negative double SVD initialisation (Boutsidis & Gallopoulos 2008)."""
    rng = np.random.default_rng(rng)
    m, n = A.shape
    W = np.zeros((m, k))
    H = np.zeros((k, n))
    if k < min(m, n):
        U, S, Vt = svds(A, k=k, random_state=0)
        idx = np.argsort(S)[::-1]
        U, S, V = U[:, idx], S[idx], Vt[idx, :].T
    else:
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        U, S, V = U[:, :k], S[:k], Vt[:k, :].T
    W[:, 0] = np.sqrt(S[0]) * np.abs(U[:, 0])
    H[0, :] = np.sqrt(S[0]) * np.abs(V[:, 0])
    for j in range(1, k):
        uu, vv = U[:, j], V[:, j]
        uup, uun = np.maximum(uu, 0), np.maximum(-uu, 0)
        vvp, vvn = np.maximum(vv, 0), np.maximum(-vv, 0)
        nup, nvp = np.linalg.norm(uup), np.linalg.norm(vvp)
        nun, nvn = np.linalg.norm(uun), np.linalg.norm(vvn)
        tp, tn = nup * nvp, nun * nvn
        if tp >= tn:
            if nup > 0 and nvp > 0:
                W[:, j] = np.sqrt(S[j] * tp) * uup / nup
                H[j, :] = np.sqrt(S[j] * tp) * vvp / nvp
        else:
            if nun > 0 and nvn > 0:
                W[:, j] = np.sqrt(S[j] * tn) * uun / nun
                H[j, :] = np.sqrt(S[j] * tn) * vvn / nvn
    W[W < 1e-10] = 0
    H[H < 1e-10] = 0
    avg = A.mean()
    if flag == 1:
        W[W == 0] = avg
        H[H == 0] = avg
    elif flag == 2:
        W[W == 0] = avg * rng.random(np.sum(W == 0)) / 100
        H[H == 0] = avg * rng.random(np.sum(H == 0)) / 100
    return W, H


def opnmf(X, K, w0=None, init=1, max_iter=50000, tol=1e-5, rng=None, progress=None):
    """OPNMF. X is [D x N] non-negative. Returns (W [D x K], H [K x N], info)."""
    X, n_bad = _clean(X)
    Dinit, N = X.shape
    K = int(K)
    if K < 1 or K > min(Dinit, N):
        raise ValueError(f"OPNMF rank K={K} must be between 1 and min(D, N)={min(Dinit, N)}")
    mean_im = X.mean(axis=1)
    nz = mean_im > 0
    Xn = X[nz]
    if Xn.shape[0] < K:
        raise ValueError(f"Only {Xn.shape[0]} non-zero rows; cannot extract {K} components")
    if w0 is not None:
        W = np.asarray(w0, dtype=float)[nz] if w0.shape[0] == Dinit else np.asarray(w0, dtype=float)
    elif init == 0:
        W = np.random.default_rng(rng).random((Xn.shape[0], K))
    else:
        W, _ = nndsvd(Xn, K, flag={1: 0, 2: 1, 3: 2}.get(init, 0), rng=rng)
        W[W == 0] = 1e-16
    it = 0
    for it in range(1, max_iter + 1):
        W_old = W
        XtW = Xn.T @ W
        num = Xn @ XtW
        den = W @ (W.T @ num)
        den[den < 1e-16] = 1e-16
        W = W * (num / den)
        W[W < 1e-16] = 1e-16
        W = W / np.linalg.norm(W, 2)  # MATLAB norm(W) is the spectral norm
        diff = np.linalg.norm(W_old - W, "fro") / np.linalg.norm(W_old, "fro")
        if progress and it % 100 == 0:
            progress(it, max_iter)
        if diff < tol:
            break
    H = W.T @ Xn
    hlen = np.sqrt((H ** 2).sum(axis=1))
    if np.any(hlen == 0):
        warnings.warn("OPNMF: rank-deficient factorisation")
        hlen[hlen == 0] = 1
    order = np.argsort(-((W * hlen[None, :]) ** 2).sum(axis=0), kind="stable")
    W = W[:, order]
    H = W.T @ Xn
    WW = np.zeros((Dinit, K))
    WW[nz] = W
    rec = WW @ H
    sst = np.sum((X - X.mean()) ** 2)
    vaf = 1 - np.sum((X - rec) ** 2) / sst if sst > 0 else np.nan
    return WW, H, {"iterations": it, "VAF": vaf, "n_nonfinite_zeroed": n_bad}


# ---------------------------------------------------------------------------
def block_transpose(M, kind, S):
    if kind == "r":  # [T*S, M] -> [T, M*S]
        r, c = M.shape
        D = r // S
        return np.hstack([M[D * s:D * (s + 1), :] for s in range(S)])
    if kind == "c":  # [T, M*S] -> [T*S, M]
        r, c = M.shape
        D = c // S
        return np.vstack([M[:, D * s:D * (s + 1)] for s in range(S)])
    raise ValueError("Unknown option. It is either 'r' or 'c'.")


def _normalize_output(A, Wi, Wb, N, P, S):
    sP = np.linalg.norm(Wi, axis=0)
    sP[sP == 0] = 1
    Wi = Wi / sP
    sN = np.linalg.norm(Wb, axis=1)
    sN[sN == 0] = 1
    Wb = Wb / sN[:, None]
    scale = np.tile(np.outer(sP, sN), (1, S))
    return A * scale, Wi, Wb


def _rescale_output(A, Wi, Wb):
    sPm = np.max(Wi.T @ Wi)
    sNm = np.max(Wb @ Wb.T)
    Wi = Wi / np.sqrt(sPm)
    Wb = Wb / np.sqrt(sNm)
    return A * np.sqrt(sPm) * np.sqrt(sNm), Wi, Wb


def _order_output(A, Wi, Wb, P, N, S):
    idxP = np.argsort(np.argmax(Wi, axis=0), kind="stable")
    idxN = np.argsort(np.argmax(Wb, axis=1), kind="stable")
    Wi = Wi[:, idxP]
    Wb = Wb[idxN, :]
    Anew = A.reshape(A.shape[0], S, N)[:, :, idxN].reshape(A.shape[0], S * N)
    return Anew[idxP, :], Wi, Wb


def snm3f(Mb, P, N, S, max_iter=1000, err_tol=1e-8, orthogonalize=True, clean_output=True,
          n_stops=5, rng=None, progress=None):
    """Space-by-time NMF (sNM3F_basic.m).

    Mb : [T*S x M] vertical concatenation of S samples (each [T x M])
    P  : number of temporal (row) modules;  N : number of spatial (column) modules
    Returns dict(Wi [T x P], Wb [N x M], Acal [S x P x N], VAF, E2).
    """
    Mb, n_bad = _clean(Mb)
    if Mb.shape[0] % S:
        raise ValueError("Input must be [T*S, M] with T time steps, S samples, M spatial dims")
    T = Mb.shape[0] // S
    M = Mb.shape[1]
    P, N = int(P), int(N)
    rng = np.random.default_rng(rng)
    Mi = block_transpose(Mb, "r", S)
    Wb = rng.random((N, M))
    Wi = rng.random((T, P))
    A = rng.random((P, N * S))
    eps = np.finfo(float).eps
    err = []
    count, it = 0, 0
    while count < n_stops and it < max_iter:
        it += 1
        if clean_output:
            A, Wi, Wb = _normalize_output(A, Wi, Wb, N, P, S)
            if orthogonalize:
                A, Wi, Wb = _rescale_output(A, Wi, Wb)
            A, Wi, Wb = _order_output(A, Wi, Wb, P, N, S)
        # update Wb (products grouped so nothing of size T x T or rows x rows is formed)
        Cbb = block_transpose(Wi @ A, "c", S)
        numer = Cbb.T @ Mb
        denom = (numer @ (Wb.T @ Wb)) if orthogonalize else ((Cbb.T @ Cbb) @ Wb)
        Wb = Wb * numer / (denom + eps * np.abs(numer) + 1e-300)
        # update Wi
        Atil = block_transpose(A, "c", S)
        Cii = block_transpose(Atil @ Wb, "r", S)
        numer = Mi @ Cii.T
        denom = (Wi @ (Wi.T @ numer)) if orthogonalize else (Wi @ (Cii @ Cii.T))
        Wi = Wi * numer / (denom + eps * np.abs(numer) + 1e-300)
        # update A for all samples at once (each sample's update is independent) and error
        WtW = Wi.T @ Wi
        WbWbt = Wb @ Wb.T
        A3 = A.reshape(P, S, N)
        num = np.einsum("psm,nm->psn", (Wi.T @ Mi).reshape(P, S, M), Wb, optimize=True)
        den = np.einsum("pq,qsn,nk->psk", WtW, A3, WbWbt, optimize=True)
        A = (A3 * (num / (den + eps * np.abs(num) + 1e-300))).reshape(P, S * N)
        rec = Wi @ (A.reshape(P, S, N) @ Wb).reshape(P, S * M)
        e = float(np.sum((Mi - rec) ** 2))
        err.append(e)
        if progress and it % 10 == 0:
            progress(it, max_iter)
        if it > 2:
            if abs(err[-1] - err[-2]) < err_tol:
                count += 1
            elif err[-1] > err[-2]:
                break
            else:
                count = 0
    Mi3 = Mi.reshape(T, S, M)
    SST = float(np.sum((Mi3 - Mi3.mean(axis=1, keepdims=True)) ** 2))
    vaf = 1 - err[-1] / SST if SST > 0 else np.nan
    if clean_output:
        A, Wi, Wb = _normalize_output(A, Wi, Wb, N, P, S)
        if orthogonalize:
            A, Wi, Wb = _rescale_output(A, Wi, Wb)
        A, Wi, Wb = _order_output(A, Wi, Wb, P, N, S)
    Acal = np.stack([A[:, N * s:N * (s + 1)] for s in range(S)])
    return {"Wi": Wi, "Wb": Wb, "Acal": Acal, "VAF": vaf, "E2": np.array(err),
            "iterations": it, "n_nonfinite_zeroed": n_bad}
