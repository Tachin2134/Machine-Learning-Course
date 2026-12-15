import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    silhouette_score,
)


def compute_cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute clustering purity given ground-truth labels."""
    contingency = pd.crosstab(y_pred, y_true)
    return float(contingency.max(axis=1).sum() / len(y_true))


def map_clusters_to_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Map each predicted cluster ID to its majority ground-truth class label."""
    mapped = np.empty_like(y_true)
    for cluster_id in np.unique(y_pred):
        mask = y_pred == cluster_id
        values, counts = np.unique(y_true[mask], return_counts=True)
        majority_label = values[np.argmax(counts)]
        mapped[mask] = majority_label
    return mapped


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
        mapped_pred = map_clusters_to_labels(labels_true, labels_pred)
        metrics["adjusted_rand_index"] = float(adjusted_rand_score(labels_true, labels_pred))
        metrics["normalized_mutual_info"] = float(normalized_mutual_info_score(labels_true, labels_pred))
        metrics["purity"] = compute_cluster_purity(labels_true, labels_pred)
        metrics["accuracy"] = float(accuracy_score(labels_true, mapped_pred))
        metrics["precision"] = float(precision_score(labels_true, mapped_pred, average="weighted", zero_division=0))
        metrics["recall"] = float(recall_score(labels_true, mapped_pred, average="weighted", zero_division=0))
        metrics["f1_score"] = float(f1_score(labels_true, mapped_pred, average="weighted", zero_division=0))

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