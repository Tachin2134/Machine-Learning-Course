from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import silhouette_samples


def plot_tuning_curves(
    tuning_df: pd.DataFrame,
    figures_dir: str = "figures",
) -> Path:
    """1. Plot Elbow (Inertia) and Silhouette Score vs. K."""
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
    out_path = out_dir / "1_tuning_curves.png"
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
    """2. Plot 2D PCA scatter of predicted clusters vs. ground-truth classes."""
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
    out_path = out_dir / "2_clusters_pca_2d.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ecg_centroids(
    X_raw: np.ndarray,
    labels_pred: np.ndarray,
    figures_dir: str = "figures",
) -> Path:
    """3. Plot mean ECG heartbeat waveform for each cluster in one figure."""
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
    out_path = out_dir / "3_cluster_centroids_ecg.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cluster_class_heatmap(
    labels_pred: np.ndarray,
    labels_true: np.ndarray,
    class_names: Dict[int, str],
    figures_dir: str = "figures",
) -> Path:
    """4. Plot cross-tabulation heatmap between predicted clusters and true classes."""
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
    out_path = out_dir / "4_cluster_class_heatmap.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cluster_sizes(
    labels_pred: np.ndarray,
    figures_dir: str = "figures",
) -> Path:
    """5. Plot bar chart of sample counts per cluster."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_clusters, counts = np.unique(labels_pred, return_counts=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar([f"Cluster {c}" for c in unique_clusters], counts, color="#4c72b0")
    ax.bar_label(bars, fmt="%d", padding=3)
    ax.set_title("Number of Samples per Cluster")
    ax.set_ylabel("Sample Count")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = out_dir / "5_cluster_sizes.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ecg_waveform_grid(
    X_raw: np.ndarray,
    labels_pred: np.ndarray,
    figures_dir: str = "figures",
) -> Path:
    """6. Plot separate subplots of mean +/- std ECG waveform for each cluster."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_clusters = np.sort(np.unique(labels_pred))
    n_clusters = len(unique_clusters)
    cols = min(3, n_clusters)
    rows = int(np.ceil(n_clusters / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.5 * rows), squeeze=False)
    for idx, cluster_id in enumerate(unique_clusters):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        members = X_raw[labels_pred == cluster_id]
        mean_w = members.mean(axis=0)
        std_w = members.std(axis=0)
        x_axis = np.arange(len(mean_w))

        ax.plot(x_axis, mean_w, color="#1f77b4", linewidth=1.8)
        ax.fill_between(x_axis, mean_w - std_w, mean_w + std_w, color="#1f77b4", alpha=0.2)
        ax.set_title(f"Cluster {cluster_id} (n={len(members)})")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Amplitude")
        ax.grid(True, linestyle="--", alpha=0.3)

    for idx in range(n_clusters, rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    plt.tight_layout()
    out_path = out_dir / "6_ecg_waveform_grid.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_dbi_calinski_curves(
    tuning_df: pd.DataFrame,
    figures_dir: str = "figures",
) -> Path:
    """7. Plot Davies-Bouldin Index and Calinski-Harabasz Index vs. K."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(tuning_df["k"], tuning_df["davies_bouldin_index"], marker="o", linewidth=2, color="#d62728")
    axes[0].set_title("Davies-Bouldin Index vs. K (Lower is Better)")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Davies-Bouldin Index")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(tuning_df["k"], tuning_df["calinski_harabasz_index"], marker="^", linewidth=2, color="#9467bd")
    axes[1].set_title("Calinski-Harabasz Index vs. K (Higher is Better)")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Calinski-Harabasz Index")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = out_dir / "7_dbi_calinski_curves.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_silhouette_per_cluster(
    X_processed: np.ndarray,
    labels_pred: np.ndarray,
    figures_dir: str = "figures",
    max_points: int = 5000,
    random_state: int = 42,
) -> Path:
    """8. Plot silhouette coefficient distribution for each cluster."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(X_processed) > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_processed), size=max_points, replace=False)
        X_sub = X_processed[idx]
        labels_sub = labels_pred[idx]
    else:
        X_sub, labels_sub = X_processed, labels_pred

    sample_vals = silhouette_samples(X_sub, labels_sub)
    avg_score = float(sample_vals.mean())

    fig, ax = plt.subplots(figsize=(9, 5))
    y_lower = 10
    unique_clusters = np.sort(np.unique(labels_sub))

    for cluster_id in unique_clusters:
        ith_vals = np.sort(sample_vals[labels_sub == cluster_id])
        size_i = len(ith_vals)
        y_upper = y_lower + size_i
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_vals, alpha=0.75)
        ax.text(-0.05, y_lower + 0.5 * size_i, f"C{cluster_id}")
        y_lower = y_upper + 10

    ax.axvline(x=avg_score, color="red", linestyle="--", label=f"Mean = {avg_score:.3f}")
    ax.set_title("Silhouette Plot per Cluster")
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Cluster")
    ax.set_yticks([])
    ax.legend(loc="best")

    plt.tight_layout()
    out_path = out_dir / "8_silhouette_per_cluster.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path