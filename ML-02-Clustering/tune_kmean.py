from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from evaluation import evaluate_clustering
from k_mean import build_kmeans_model


def tune_k_values(
    X: np.ndarray,
    k_range: Iterable[int] = range(2, 11),
    labels_true: Optional[np.ndarray] = None,
    use_scratch: bool = True,
    random_state: int = 42,
    output_dir: str = "results",
) -> pd.DataFrame:
    """Run K-Means across a range of K values and record clustering metrics."""
    records = []
    for k in k_range:
        model = build_kmeans_model(
            n_clusters=k,
            use_scratch=use_scratch,
            random_state=random_state,
        )
        labels_pred = model.fit_predict(X)
        metrics = evaluate_clustering(
            X=X,
            labels_pred=labels_pred,
            inertia=model.inertia_,
            labels_true=labels_true,
            random_state=random_state,
        )
        metrics["k"] = k
        records.append(metrics)
        print(
            f"[Tune k={k}] Inertia={metrics['inertia']:.2f} | "
            f"Silhouette={metrics['silhouette_score']:.4f} | "
            f"DBI={metrics['davies_bouldin_index']:.4f}"
        )

    df_results = pd.DataFrame(records)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(out_path / "tuning_results.csv", index=False)
    return df_results
