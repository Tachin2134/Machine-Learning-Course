from typing import Optional

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans


class KMeansScratch:
    """K-Means Clustering implemented from scratch using NumPy."""

    def __init__(
        self,
        n_clusters: int = 5,
        init: str = "k-means++",
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: Optional[int] = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: float = 0.0
        self.n_iter_: int = 0

    def _init_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_samples = X.shape[0]
        if self.init == "random":
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        # k-means++ initialization
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=X.dtype)
        first_idx = rng.integers(0, n_samples)
        centroids[0] = X[first_idx]
        closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)

        for c in range(1, self.n_clusters):
            total = closest_dist_sq.sum()
            if total == 0:
                idx = rng.integers(0, n_samples)
            else:
                probs = closest_dist_sq / total
                idx = rng.choice(n_samples, p=probs)
            centroids[c] = X[idx]
            new_dist_sq = np.sum((X - centroids[c]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

        return centroids

    @staticmethod
    def _compute_distances_sq(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        # Efficient squared Euclidean distance: ||x - c||^2
        x_sq = np.sum(X ** 2, axis=1, keepdims=True)
        c_sq = np.sum(centroids ** 2, axis=1, keepdims=True).T
        dist_sq = x_sq + c_sq - 2.0 * np.dot(X, centroids.T)
        return np.maximum(dist_sq, 0.0)

    def fit(self, X: np.ndarray) -> "KMeansScratch":
        rng = np.random.default_rng(self.random_state)
        centroids = self._init_centroids(X, rng)
        labels = np.zeros(X.shape[0], dtype=np.int64)

        for iteration in range(1, self.max_iter + 1):
            dist_sq = self._compute_distances_sq(X, centroids)
            labels = np.argmin(dist_sq, axis=1)

            new_centroids = np.empty_like(centroids)
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    new_centroids[k] = members.mean(axis=0)
                else:
                    new_centroids[k] = X[rng.integers(0, X.shape[0])]

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            self.n_iter_ = iteration
            if shift <= self.tol:
                break

        final_dist_sq = self._compute_distances_sq(X, centroids)
        self.labels_ = np.argmin(final_dist_sq, axis=1)
        self.cluster_centers_ = centroids
        self.inertia_ = float(np.sum(final_dist_sq[np.arange(X.shape[0]), self.labels_]))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        dist_sq = self._compute_distances_sq(X, self.cluster_centers_)
        return np.argmin(dist_sq, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels_


def build_kmeans_model(
    n_clusters: int,
    use_scratch: bool = True,
    max_iter: int = 300,
    random_state: int = 42,
):
    """Return either KMeansScratch or scikit-learn KMeans."""
    if use_scratch:
        return KMeansScratch(
            n_clusters=n_clusters,
            init="k-means++",
            max_iter=max_iter,
            random_state=random_state,
        )
    return SklearnKMeans(
        n_clusters=n_clusters,
        init="k-means++",
        max_iter=max_iter,
        n_init=10,
        random_state=random_state,
    )
