from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree


def plot_class_distribution(
    y_train: np.ndarray,
    y_test: np.ndarray,
    class_names: Dict[int, str],
    figures_dir: str = "figures",
) -> Path:
    """1. Plot class distribution of train and test sets."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = sorted(class_names.keys())
    names = [class_names[i] for i in labels]
    train_counts = [int(np.sum(y_train == i)) for i in labels]
    test_counts = [int(np.sum(y_test == i)) for i in labels]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    bars1 = axes[0].bar(names, train_counts, color="#4c72b0")
    axes[0].bar_label(bars1, fmt="%d", padding=2, fontsize=8)
    axes[0].set_title("Training Set Class Distribution")
    axes[0].set_ylabel("Sample Count")
    axes[0].tick_params(axis="x", rotation=15)

    bars2 = axes[1].bar(names, test_counts, color="#dd8452")
    axes[1].bar_label(bars2, fmt="%d", padding=2, fontsize=8)
    axes[1].set_title("Test Set Class Distribution")
    axes[1].set_ylabel("Sample Count")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    out_path = out_dir / "1_class_distribution.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tuning_curve(
    tuning_df: pd.DataFrame,
    figures_dir: str = "figures",
) -> Path:
    """2. Plot Train vs Test Accuracy and Test Macro F1 across max_depth."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_labels = tuning_df["max_depth"].astype(str).tolist()
    x_pos = np.arange(len(x_labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(x_pos, tuning_df["train_accuracy"], marker="o", linewidth=2, label="Train Accuracy")
    axes[0].plot(x_pos, tuning_df["test_accuracy"], marker="s", linewidth=2, label="Test Accuracy")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_title("Train vs. Test Accuracy by max_depth")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(x_pos, tuning_df["test_f1_weighted"], marker="o", linewidth=2, label="Weighted F1")
    axes[1].plot(x_pos, tuning_df["test_f1_macro"], marker="^", linewidth=2, label="Macro F1")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_title("Test F1-score by max_depth")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("F1-score")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = out_dir / "2_tuning_depth_curve.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrices(
    cm: np.ndarray,
    class_names: Dict[int, str],
    figures_dir: str = "figures",
) -> Path:
    """3. Plot raw count and normalized confusion matrices."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    names = [class_names[i] for i in sorted(class_names.keys())]
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("Confusion Matrix (Counts)")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens", xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title("Confusion Matrix (Normalized Recall)")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("True Class")

    plt.tight_layout()
    out_path = out_dir / "3_confusion_matrix.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tree_structure(
    model: DecisionTreeClassifier,
    class_names: Dict[int, str],
    figures_dir: str = "figures",
    max_depth_show: int = 2,
) -> Path:
    """4. Visualize top levels of the trained Decision Tree cleanly."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ใช้ชื่อย่อ N, S, V, F, Q เพื่อไม่ให้กล่องข้อความล้น
    short_names = [class_names[i].split()[0] for i in sorted(class_names.keys())]
    feature_names = [f"t_{i}" for i in range(model.n_features_in_)]

    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(
        model,
        max_depth=max_depth_show,
        feature_names=feature_names,
        class_names=short_names,
        filled=True,
        rounded=True,
        proportion=True,
        precision=2,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(f"Decision Tree Structure (Top {max_depth_show} Levels)", fontsize=14, pad=12)

    plt.tight_layout()
    out_path = out_dir / "4_decision_tree_structure.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_feature_importance(
    model: DecisionTreeClassifier,
    X_train: np.ndarray,
    figures_dir: str = "figures",
) -> Path:
    """5. Plot feature importance across ECG time steps with mean waveform."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    importances = model.feature_importances_
    mean_ecg = X_train.mean(axis=0)
    t = np.arange(len(importances))

    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    ax1.bar(t, importances, color="#e07a5f", alpha=0.75, label="Feature Importance")
    ax1.set_xlabel("Time Step (125 Hz, 187 samples)")
    ax1.set_ylabel("Importance", color="#e07a5f")
    ax1.tick_params(axis="y", labelcolor="#e07a5f")

    ax2 = ax1.twinx()
    ax2.plot(t, mean_ecg, color="#1d3557", linewidth=1.8, label="Mean ECG Signal")
    ax2.set_ylabel("Normalized Amplitude", color="#1d3557")
    ax2.tick_params(axis="y", labelcolor="#1d3557")

    plt.title("ECG Feature Importance vs. Mean Heartbeat Waveform")
    plt.tight_layout()
    out_path = out_dir / "5_feature_importance.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_per_class_metrics(
    report_df: pd.DataFrame,
    class_names: Dict[int, str],
    figures_dir: str = "figures",
) -> Path:
    """6. Plot bar chart of Precision, Recall, and F1-score for each class."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    names = [class_names[i] for i in sorted(class_names.keys())]
    sub = report_df.loc[names, ["precision", "recall", "f1-score"]]

    ax = sub.plot(kind="bar", figsize=(10, 5), width=0.75)
    ax.set_title("Per-Class Precision, Recall, and F1-score")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="best")

    plt.tight_layout()
    out_path = out_dir / "6_per_class_metrics.png"
    plt.savefig(out_path, dpi=150)
    plt.close(ax.figure)
    return out_path

def _save_table_image(df: pd.DataFrame, title: str, out_path: Path, figsize=(9, 3.2)) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.55)

    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f1f5f9")
        else:
            cell.set_facecolor("#ffffff")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def export_results_as_images(results_dir: str = "results") -> None:
    """Export evaluation_metrics.json, tuning_results.csv, and classification_report.csv as PNG tables."""
    import json

    r_dir = Path(results_dir)

    metrics_path = r_dir / "evaluation_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        df_metrics = pd.DataFrame([{"Metric": k, "Value": f"{v:.4f}"} for k, v in metrics.items()])
        _save_table_image(df_metrics, "Decision Tree Evaluation Metrics", r_dir / "evaluation_metrics.png", figsize=(6.5, 4.0))

    tune_path = r_dir / "tuning_results.csv"
    if tune_path.exists():
        df_tune = pd.read_csv(tune_path)
        for col in ["train_accuracy", "test_accuracy", "test_f1_weighted", "test_f1_macro"]:
            if col in df_tune.columns:
                df_tune[col] = df_tune[col].map(lambda x: f"{x:.4f}")
        _save_table_image(df_tune.astype(str), "Hyperparameter Tuning Results (max_depth)", r_dir / "tuning_results.png", figsize=(11, 3.8))

    rep_path = r_dir / "classification_report.csv"
    if rep_path.exists():
        df_rep = pd.read_csv(rep_path, index_col=0).reset_index()
        df_rep.rename(columns={"index": "Class"}, inplace=True)
        for col in ["precision", "recall", "f1-score"]:
            if col in df_rep.columns:
                df_rep[col] = df_rep[col].map(lambda x: f"{float(x):.4f}")
        if "support" in df_rep.columns:
            df_rep["support"] = df_rep["support"].map(lambda x: f"{float(x):.0f}")
        _save_table_image(df_rep.astype(str), "Classification Report (Per-Class Metrics)", r_dir / "classification_report.png", figsize=(9.5, 4.2))