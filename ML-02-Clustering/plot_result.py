from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_tuning_curves(
    tuning_df: pd.DataFrame,
    figures_dir: str = "figures",
) -> Path:
    """Plot Elbow (Inertia) and Silhouette Score vs. K."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(tuning_df["k"], tuning_df["inertia"], marker="o", linewidth=2, color="#1f77b4")
    axes[0].set_title("Elbow Method (Inertia vs. K)")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(tuning_df["k"], tuning_df["silhouette_score"], marker="s", linewidth=2, color="#2ca02c")
    axes[1].set_title("Silhouette Score vs. K")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = out_dir / "tuning_curves.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pca_clusters(
    X_pca_2d: np.ndarray,
    labels_pred: np.ndarray,
    labels_true: np.ndarray,
    class_names: Dict[int, str],
    figures_dir: str = "figures",
    max_points: int = 5000,
    random_state: int = 42,
) -> Path:
    """Plot 2D PCA scatter of predicted clusters vs. ground-truth classes."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(X_pca_2d) > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_pca_2d), size=max_points, replace=False)
        X_plot = X_pca_2d[idx]
        pred_plot = labels_pred[idx]
        true_plot = labels_true[idx]
    else:
        X_plot, pred_plot, true_plot = X_pca_2d, labels_pred, labels_true

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    scatter1 = axes[0].scatter(
        X_plot[:, 0], X_plot[:, 1], c=pred_plot, cmap="tab10", s=10, alpha=0.65
    )
    axes[0].set_title("K-Means Predicted Clusters (PCA 2D)")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend(*scatter1.legend_elements(), title="Cluster", loc="best", fontsize=8)

    true_labels_named = [class_names.get(int(lbl), str(lbl)) for lbl in true_plot]
    sns.scatterplot(
        x=X_plot[:, 0],
        y=X_plot[:, 1],
        hue=true_labels_named,
        s=14,
        alpha=0.65,
        ax=axes[1],
        palette="Set2",
    )
    axes[1].set_title("Ground-Truth Heartbeat Classes (PCA 2D)")
    axes[1].set_xlabel("PC 1")
    axes[1].set_ylabel("PC 2")
    axes[1].legend(title="Class", loc="best", fontsize=8)

    plt.tight_layout()
    out_path = out_dir / "clusters_pca_2d.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ecg_centroids(
    X_raw: np.ndarray,
    labels_pred: np.ndarray,
    figures_dir: str = "figures",
) -> Path:
    """Plot mean ECG heartbeat waveform for each cluster in original signal space."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_clusters = np.sort(np.unique(labels_pred))
    fig, ax = plt.subplots(figsize=(10, 5))

    for cluster_id in unique_clusters:
        mean_wave = X_raw[labels_pred == cluster_id].mean(axis=0)
        count = int(np.sum(labels_pred == cluster_id))
        ax.plot(mean_wave, linewidth=1.8, label=f"Cluster {cluster_id} (n={count})")

    ax.set_title("Mean ECG Heartbeat Waveform per Cluster")
    ax.set_xlabel("Time Step (125 Hz, 187 samples)")
    ax.set_ylabel("Normalized Amplitude")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = out_dir / "cluster_centroids_ecg.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cluster_class_heatmap(
    labels_pred: np.ndarray,
    labels_true: np.ndarray,
    class_names: Dict[int, str],
    figures_dir: str = "figures",
) -> Path:
    """Plot cross-tabulation heatmap between predicted clusters and true classes."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ct = pd.crosstab(
        pd.Series(labels_pred, name="Predicted Cluster"),
        pd.Series([class_names.get(int(c), str(c)) for c in labels_true], name="True Class"),
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Predicted Cluster vs. True Heartbeat Class")

    plt.tight_layout()
    out_path = out_dir / "cluster_class_heatmap.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
