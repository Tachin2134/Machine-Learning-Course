import argparse
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)

from decision_tree_model import build_decision_tree, tune_max_depth
from evaluation import evaluate_model
from load_data import load_heartbeat_train_test
from plot_result import (
    export_results_as_images,
    plot_class_distribution,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_per_class_metrics,
    plot_tree_structure,
    plot_tuning_curve,
)
from preprocess import clean_data, preprocess_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ML-03-Classification: ECG Heartbeat Decision Tree")
    parser.add_argument("--dataset", type=str, default="mitbih", choices=["mitbih", "ptb"])
    parser.add_argument("--data-dir", type=str, default="heartbeat-dataset")
    parser.add_argument("--criterion", type=str, default="gini", choices=["gini", "entropy", "log_loss"])
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--class-weight", type=str, default="balanced", choices=["balanced", "none"])
    parser.add_argument("--use-scaling", action="store_true", help="Optional StandardScaler")
    parser.add_argument("--no-tune", action="store_true", help="Skip max_depth tuning")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_weight = None if args.class_weight == "none" else args.class_weight

    print(f"Loading {args.dataset.upper()} dataset from '{args.data_dir}'...")
    X_train, X_test, y_train, y_test, class_names = load_heartbeat_train_test(
        dataset_type=args.dataset,
        data_dir=args.data_dir,
        random_state=args.random_state,
    )
    X_train, y_train = clean_data(X_train, y_train)
    X_test, y_test = clean_data(X_test, y_test)
    print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples | Features: {X_train.shape[1]}")

    X_train, X_test = preprocess_data(X_train, X_test, use_scaling=args.use_scaling)
    plot_class_distribution(y_train, y_test, class_names)

    selected_depth = args.max_depth
    if not args.no_tune:
        print("Tuning Decision Tree max_depth...")
        tuning_df, best_depth = tune_max_depth(
            X_train,
            y_train,
            X_test,
            y_test,
            depths=(5, 10, 15, 20, 25, 30, None),
            criterion=args.criterion,
            class_weight=class_weight,
            random_state=args.random_state,
        )
        plot_tuning_curve(tuning_df)
        selected_depth = best_depth
        print(f"Best max_depth by Macro F1: {selected_depth}")

    print(f"Training final Decision Tree (criterion={args.criterion}, max_depth={selected_depth}, class_weight={class_weight})...")
    model = build_decision_tree(
        criterion=args.criterion,
        max_depth=selected_depth,
        class_weight=class_weight,
        random_state=args.random_state,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics, report_df, cm = evaluate_model(y_test, y_pred, class_names)
    print("Evaluation Metrics:")
    for key, val in metrics.items():
        print(f"  - {key}: {val:.4f}")

    plot_confusion_matrices(cm, class_names)
    plot_tree_structure(model, class_names, max_depth_show=2)
    plot_feature_importance(model, X_train)
    plot_per_class_metrics(report_df, class_names)
    export_results_as_images()
    print("Saved 6 plots to 'figures/' and results (CSV/JSON/PNG) to 'results/'.")


if __name__ == "__main__":
    main()
