import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Dict[int, str],
    results_dir: str = "results",
) -> Tuple[Dict[str, float], pd.DataFrame, np.ndarray]:
    """Compute overall metrics, per-class report, and confusion matrix."""
    labels = sorted(class_names.keys())
    target_names = [class_names[i] for i in labels]

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    report_dict = classification_report(
        y_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).T
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    report_df.to_csv(out_dir / "classification_report.csv")

    return metrics, report_df, cm
