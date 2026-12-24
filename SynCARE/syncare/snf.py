"""
Subtype discovery for SynCARE Stage 1 (training split only).

  cox_screen      univariate Cox proportional-hazards screen: keeps covariates
                  associated with survival (Wald p < cutoff, at least min_keep),
                  so the subtypes are prognostic
  make_views      partitions the kept covariates into modules of correlated
                  covariates; each module is one "view" of the patients
  snf_subtypes    Similarity Network Fusion (Wang et al., Nature Methods 2014)
                  over the views, then a spectral embedding of the fused patient
                  network: K subtypes (k-means on the embedding) and every
                  patient's position on the subtype manifold

All functions are NumPy / SciPy / scikit-learn only.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans


# --------------------------------------------------------------------------- #
#  survival-informed covariate screen                                          #
# --------------------------------------------------------------------------- #
def _tie_last(sorted_desc_time: np.ndarray) -> np.ndarray:
    """For times sorted in descending order: index of the last row of each tie
    group, so that the risk set of row i is rows 0..last[i] (Breslow)."""
    _, inv, counts = np.unique(-sorted_desc_time, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - 1)[inv]


def cox_screen(X: np.ndarray, time: np.ndarray, event: np.ndarray, cutoff: float = 0.10,
               min_keep: int = 20, max_iter: int = 25):
    """Univariate Cox model per column (standardised), fitted for all columns at
    once by Newton-Raphson.  Returns (kept column indices, Wald p-values)."""
    X = np.asarray(X, float)
    n, p = X.shape
    sd = X.std(axis=0)
    ok = sd > 1e-8
    Z = np.zeros_like(X)
    Z[:, ok] = (X[:, ok] - X[:, ok].mean(axis=0)) / sd[ok]
    order = np.argsort(-np.asarray(time, float), kind="stable")
    Z, d = Z[order], np.asarray(event, float)[order]
    last = _tie_last(np.asarray(time, float)[order])
    beta = np.zeros(p)
    info = np.ones(p)
    if d.sum() > 0:
        for _ in range(max_iter):
            w = np.exp(np.clip(Z * beta, -30, 30))
            s0 = np.cumsum(w, axis=0)[last]
            s1 = np.cumsum(w * Z, axis=0)[last]
            s2 = np.cumsum(w * Z * Z, axis=0)[last]
            m1 = s1 / s0
            grad = (d[:, None] * (Z - m1)).sum(axis=0)
            info = (d[:, None] * (s2 / s0 - m1 ** 2)).sum(axis=0)
            step = np.where(info > 1e-12, grad / np.maximum(info, 1e-12), 0.0)
            beta = np.clip(beta + step, -20, 20)
            if np.max(np.abs(step)) < 1e-6:
                break
    z = beta * np.sqrt(np.maximum(info, 1e-12))
    pv = np.where(ok & (info > 1e-12), 2 * stats.norm.sf(np.abs(z)), 1.0)
    keep = np.where(pv < cutoff)[0]
    if len(keep) < min_keep:
        keep = np.argsort(pv, kind="stable")[:min(min_keep, p)]
    return np.sort(keep), pv


# --------------------------------------------------------------------------- #
#  Similarity Network Fusion                                                   #
# --------------------------------------------------------------------------- #
def affinity(D: np.ndarray, K: int = 20, mu: float = 0.5) -> np.ndarray:
    """Scaled exponential similarity with local scaling (SNF, eq. 1)."""
    n = D.shape[0]
    K = min(K, n - 1)
    D = D.copy()
    np.fill_diagonal(D, 0.0)
    nn = np.sort(D, axis=1)[:, 1:K + 1].mean(axis=1)          # mean distance to K neighbours
    eps = (nn[:, None] + nn[None, :] + D) / 3.0 + 1e-10
    W = np.exp(-(D ** 2) / (mu * eps))
    W = (W + W.T) / 2.0
    np.fill_diagonal(W, 1.0)
    return W


def _full_kernel(W: np.ndarray) -> np.ndarray:
    """P(i, j) = W(i, j) / (2 sum_k!=i W(i, k)) off the diagonal, P(i, i) = 1/2."""
    W = W.copy()
    np.fill_diagonal(W, 0.0)
    P = W / (2.0 * W.sum(axis=1, keepdims=True) + 1e-10)
    np.fill_diagonal(P, 0.5)
    return P


def _local_kernel(W: np.ndarray, K: int = 20) -> np.ndarray:
    """S keeps each patient's K most similar patients, rows sum to 1 (SNF, eq. 3)."""
    n = W.shape[0]
    K = min(K, n - 1)
    W0 = W.copy()
    np.fill_diagonal(W0, -np.inf)
    idx = np.argsort(-W0, axis=1)[:, :K]
    rows = np.arange(n)[:, None]
    S = np.zeros_like(W)
    vals = W[rows, idx]
    S[rows, idx] = vals / (vals.sum(axis=1, keepdims=True) + 1e-10)
    return S


def fuse(Ws: list, K: int = 20, t: int = 20) -> np.ndarray:
    """Cross-diffusion of the view networks (SNF, eq. 4); returns the fused network."""
    if len(Ws) == 1:
        return _full_kernel(Ws[0])
    P = [_full_kernel(W) for W in Ws]
    S = [_local_kernel(W, K) for W in Ws]
    m = len(Ws)
    for _ in range(t):
        P = [_full_kernel(S[v] @ (sum(P[u] for u in range(m) if u != v) / (m - 1)) @ S[v].T)
             for v in range(m)]
    F = sum(P) / m
    return (F + F.T) / 2.0


def make_views(X: np.ndarray, n_views: int = 3, seed: int = 0) -> list:
    """Modules of correlated covariates (k-means on standardised covariate profiles);
    one view per module with at least 3 covariates.  At most p // 5 views."""
    p = X.shape[1]
    n_views = max(1, min(n_views, p // 5))
    if n_views == 1:
        return [X]
    G = X.T
    G = (G - G.mean(axis=1, keepdims=True)) / (G.std(axis=1, keepdims=True) + 1e-8)
    lab = KMeans(n_clusters=n_views, n_init=4, random_state=seed).fit_predict(G)
    views = [X[:, lab == k] for k in range(n_views) if (lab == k).sum() >= 3]
    return views or [X]


def spectral_embedding(F: np.ndarray, dim: int = 16) -> np.ndarray:
    """Eigenvectors 2..dim+1 of the normalised Laplacian of F, rows scaled to unit length."""
    n = F.shape[0]
    W = (F + F.T) / 2.0
    np.fill_diagonal(W, 0.0)
    r = 1.0 / np.sqrt(W.sum(axis=1) + 1e-10)
    L = np.eye(n) - r[:, None] * W * r[None, :]
    _, vecs = eigh(L)
    E = vecs[:, 1:min(dim, n - 1) + 1]
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-10)


def snf_subtypes(X: np.ndarray, k_subtypes: int = 3, K: int = 20, t: int = 20, n_views: int = 3,
                 emb_dim: int = 16, seed: int = 0) -> dict:
    """Fused network -> subtypes (k-means on the first max(k, 4) spectral coordinates)
    and the emb_dim-dimensional manifold position of every patient."""
    views = make_views(X, n_views=n_views, seed=seed)
    F = fuse([affinity(squareform(pdist(V)), K=K) for V in views], K=K, t=t)
    emb = spectral_embedding(F, dim=emb_dim)
    lab = KMeans(n_clusters=k_subtypes, n_init=10, random_state=seed) \
        .fit_predict(spectral_embedding(F, dim=max(k_subtypes, 4)))
    return {"fused": F, "embedding": emb, "labels": lab, "n_views": len(views)}
