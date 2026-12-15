import argparse
import os
from pathlib import Path

import pandas as pd

os.chdir(Path(__file__).resolve().parent)

from evaluation import evaluate_clustering, save_evaluation_results
from k_mean import build_kmeans_model
from load_data import load_heartbeat_data
from plot_result import (
    plot_cluster_class_heatmap,
    plot_cluster_sizes,
    plot_dbi_calinski_curves,
    plot_ecg_centroids,
    plot_ecg_waveform_grid,
    plot_pca_clusters,
    plot_silhouette_per_cluster,
    plot_tuning_curves,
)
from preprocess import clean_data, preprocess_features
from tune_kmean import tune_k_values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ML-02-Clustering: ECG Heartbeat K-Means")
    parser.add_argument("--dataset", type=str, default="mitbih", choices=["mitbih", "ptb"])
    parser.add_argument("--data-dir", type=str, default="heartbeat-dataset")
    parser.add_argument("--full-data", action="store_true", help="Use both train+test for MIT-BIH")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional subsample size")
    parser.add_argument("--scaler", type=str, default="standard", choices=["standard", "minmax", "none"])
    parser.add_argument("--pca-components", type=int, default=None, help="Optional PCA components before clustering")
    parser.add_argument("--k", type=int, default=5, help="Number of clusters")
    parser.add_argument("--use-scratch", action="store_true", help="Use NumPy KMeansScratch instead of sklearn")
    parser.add_argument("--no-tune", action="store_true", help="Skip K tuning from k=2 to 10")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading {args.dataset.upper()} dataset from '{args.data_dir}'...")
    X_raw, y_true, class_names = load_heartbeat_data(
        dataset_type=args.dataset,
        data_dir=args.data_dir,
        use_test_only=not args.full_data,
        sample_size=args.sample_size,
        random_state=args.random_state,
    )
    X_raw, y_true = clean_data(X_raw, y_true)
    print(f"Loaded {X_raw.shape[0]} samples with {X_raw.shape[1]} features.")

    X_processed, X_pca_2d, _ = preprocess_features(
        X_raw,
        scaler_type=args.scaler,
        pca_components=args.pca_components,
        random_state=args.random_state,
    )

    if not args.no_tune:
        print("Tuning K from 2 to 10...")
        tuning_df = tune_k_values(
            X_processed,
            k_range=range(2, 11),
            labels_true=y_true,
            use_scratch=args.use_scratch,
            random_state=args.random_state,
        )
        plot_tuning_curves(tuning_df)
        plot_dbi_calinski_curves(tuning_df)

    print(f"Running K-Means (k={args.k}, scratch={args.use_scratch})...")
    model = build_kmeans_model(
        n_clusters=args.k,
        use_scratch=args.use_scratch,
        random_state=args.random_state,
    )
    labels_pred = model.fit_predict(X_processed)

    metrics = evaluate_clustering(
        X=X_processed,
        labels_pred=labels_pred,
        inertia=model.inertia_,
        labels_true=y_true,
        random_state=args.random_state,
    )
    save_evaluation_results(metrics)
    print("Evaluation Metrics:")
    for key, val in metrics.items():
        print(f"  - {key}: {val:.4f}" if isinstance(val, float) else f"  - {key}: {val}")

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"true_label": y_true, "cluster": labels_pred}).to_csv(
        results_dir / "cluster_assignments.csv", index=False
    )

    plot_pca_clusters(X_pca_2d, labels_pred, y_true, class_names, random_state=args.random_state)
    plot_ecg_centroids(X_raw, labels_pred)
    plot_cluster_class_heatmap(labels_pred, y_true, class_names)
    plot_cluster_sizes(labels_pred)
    plot_ecg_waveform_grid(X_raw, labels_pred)
    plot_silhouette_per_cluster(X_processed, labels_pred, random_state=args.random_state)
    print("Saved 8 plots to 'figures/' and metrics to 'results/'.")


if __name__ == "__main__":
    main()