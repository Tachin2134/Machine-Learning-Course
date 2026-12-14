import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def compute_cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute clustering purity given ground-truth labels."""
    contingency = pd.crosstab(y_pred, y_true)
    return float(contingency.max(axis=1).sum() / len(y_true))


def evaluate_clustering(
    X: np.ndarray,
    labels_pred: np.ndarray,
    inertia: float,
    labels_true: Optional[np.ndarray] = None,
    silhouette_sample_size: int = 5000,
    random_state: int = 42,
) -> Dict[str, float]:
    """Evaluate clustering quality using internal and external metrics."""
    n_unique = len(np.unique(labels_pred))
    metrics: Dict[str, float] = {
        "n_clusters": int(n_unique),
        "inertia": float(inertia),
    }

    if n_unique > 1 and n_unique < len(X):
        sample_size = min(silhouette_sample_size, len(X))
        metrics["silhouette_score"] = float(
            silhouette_score(X, labels_pred, sample_size=sample_size, random_state=random_state)
        )
        metrics["davies_bouldin_index"] = float(davies_bouldin_score(X, labels_pred))
        metrics["calinski_harabasz_index"] = float(calinski_harabasz_score(X, labels_pred))
    else:
        metrics["silhouette_score"] = float("nan")
        metrics["davies_bouldin_index"] = float("nan")
        metrics["calinski_harabasz_index"] = float("nan")

    if labels_true is not None:
        metrics["adjusted_rand_index"] = float(adjusted_rand_score(labels_true, labels_pred))
        metrics["normalized_mutual_info"] = float(normalized_mutual_info_score(labels_true, labels_pred))
        metrics["purity"] = compute_cluster_purity(labels_true, labels_pred)

    return metrics


def save_evaluation_results(
    metrics: Dict[str, float],
    output_dir: str = "results",
    filename: str = "evaluation_metrics.json",
) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / filename
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    return file_path
