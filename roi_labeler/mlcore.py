"""Small machine-learning toolbox: uses scikit-learn when installed, plain numpy otherwise.

The numpy versions are simpler (no HDBSCAN, no t-SNE) but let the app propose classes
and run every check even when scikit-learn is missing.
"""
from __future__ import annotations

import numpy as np

try:
    import sklearn  # noqa: F401
    HAVE_SKLEARN = True
except Exception:
    HAVE_SKLEARN = False


# ------------------------------------------------------------------- PCA
def pca(X: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if HAVE_SKLEARN:
        from sklearn.decomposition import PCA
        return PCA(n_components=n, random_state=seed).fit_transform(X)
    Xc = X - X.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :n] * S[:n]


# ---------------------------------------------------------------- k-means
def kmeans(Z: np.ndarray, k: int, seed: int = 0, n_init: int = 6, iters: int = 100) -> np.ndarray:
    if HAVE_SKLEARN:
        from sklearn.cluster import KMeans
        return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(Z)
    rng = np.random.default_rng(seed)
    n = len(Z)
    best, best_inertia = None, np.inf
    sq = (Z ** 2).sum(1)
    for _ in range(n_init):
        # k-means++ initialisation
        cent = [Z[rng.integers(n)]]
        d2 = ((Z - cent[0]) ** 2).sum(1)
        for _ in range(1, k):
            p = d2 / d2.sum() if d2.sum() > 0 else None
            cent.append(Z[rng.choice(n, p=p)])
            d2 = np.minimum(d2, ((Z - cent[-1]) ** 2).sum(1))
        C = np.array(cent)
        lab = np.zeros(n, int)
        for it in range(iters):
            D = sq[:, None] - 2 * Z @ C.T + (C ** 2).sum(1)[None]
            new = D.argmin(1)
            if it and (new == lab).all():
                break
            lab = new
            for c in range(k):
                m = lab == c
                C[c] = Z[m].mean(0) if m.any() else Z[rng.integers(n)]
        inertia = D[np.arange(n), lab].sum()
        if inertia < best_inertia:
            best, best_inertia = lab.copy(), inertia
    return best


def _pairwise(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d = (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)[None]
    return np.sqrt(np.maximum(d, 0))


def silhouette(Z: np.ndarray, lab: np.ndarray) -> float:
    if HAVE_SKLEARN:
        from sklearn.metrics import silhouette_score
        return float(silhouette_score(Z, lab))
    D = _pairwise(Z, Z)
    labs, inv = np.unique(lab, return_inverse=True)
    onehot = np.eye(len(labs))[inv]                   # n x k
    sizes = onehot.sum(0)
    sums = D @ onehot                                  # distance sums to every cluster
    own = sizes[inv]
    a = sums[np.arange(len(Z)), inv] / np.maximum(own - 1, 1)
    mean_other = sums / sizes[None]
    mean_other[np.arange(len(Z)), inv] = np.inf
    b = mean_other.min(1)
    s = np.where(own > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0.0)
    return float(s.mean())


def two_or_more_groups(Z: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Hierarchical (ward) clustering when available, k-means otherwise."""
    if HAVE_SKLEARN:
        from sklearn.cluster import AgglomerativeClustering
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    return kmeans(Z, k, seed=seed)


# --------------------------------------------------------- neighbours, LOF
def knn(X: np.ndarray, k: int):
    """Distances and indices of the k nearest neighbours of every row (itself excluded)."""
    if HAVE_SKLEARN:
        from sklearn.neighbors import NearestNeighbors
        d, i = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
        return d[:, 1:], i[:, 1:]
    n = len(X)
    dist = np.zeros((n, k))
    idx = np.zeros((n, k), int)
    for s in range(0, n, 512):
        D = _pairwise(X[s:s + 512], X)
        for r in range(D.shape[0]):
            D[r, s + r] = np.inf
        part = np.argpartition(D, k, axis=1)[:, :k]
        pd = np.take_along_axis(D, part, 1)
        order = np.argsort(pd, 1)
        idx[s:s + 512] = np.take_along_axis(part, order, 1)
        dist[s:s + 512] = np.take_along_axis(pd, order, 1)
    return dist, idx


def lof(X: np.ndarray, k: int) -> np.ndarray:
    """Local outlier factor per row (about 1 = normal, clearly above 1 = outlier)."""
    if HAVE_SKLEARN:
        from sklearn.neighbors import LocalOutlierFactor
        return -LocalOutlierFactor(n_neighbors=k).fit(X).negative_outlier_factor_
    d, i = knn(X, k)
    kdist = d[:, -1]
    reach = np.maximum(d, kdist[i])
    lrd = 1.0 / (reach.mean(1) + 1e-10)
    return lrd[i].mean(1) / lrd


# ------------------------------------------------------------- clustering
def hdbscan(Z: np.ndarray, min_cluster_size: int):
    """HDBSCAN labels (-1 = noise), or None when scikit-learn (>= 1.3) is not available."""
    try:
        from sklearn.cluster import HDBSCAN
    except Exception:
        return None
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=max(2, min_cluster_size // 2)).fit_predict(Z)


def tsne(Z: np.ndarray, seed: int = 0):
    if not HAVE_SKLEARN or len(Z) > 5000:
        return None
    from sklearn.manifold import TSNE
    return TSNE(n_components=2, perplexity=max(2.0, min(30.0, (len(Z) - 1) / 3)), init="pca",
                random_state=seed).fit_transform(Z)
