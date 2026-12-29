from pathlib import Path
from typing import Iterable, Optional, Tuple

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier


def build_decision_tree(
    criterion: str = "gini",
    max_depth: Optional[int] = 15,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
) -> DecisionTreeClassifier:
    """Create a Decision Tree Classifier model."""
    return DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )


def tune_max_depth(
    X_train,
    y_train,
    X_test,
    y_test,
    depths: Iterable[Optional[int]] = (5, 10, 15, 20, 25, 30, None),
    criterion: str = "gini",
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
    results_dir: str = "results",
) -> Tuple[pd.DataFrame, Optional[int]]:
    """Train Decision Trees across multiple max_depth values and pick the best by test macro F1."""
    records = []
    best_f1 = -1.0
    best_depth: Optional[int] = None

    for depth in depths:
        model = build_decision_tree(
            criterion=criterion,
            max_depth=depth,
            class_weight=class_weight,
            random_state=random_state,
        )
        model.fit(X_train, y_train)
        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)

        train_acc = float(accuracy_score(y_train, pred_train))
        test_acc = float(accuracy_score(y_test, pred_test))
        test_f1_weighted = float(f1_score(y_test, pred_test, average="weighted", zero_division=0))
        test_f1_macro = float(f1_score(y_test, pred_test, average="macro", zero_division=0))

        records.append({
            "max_depth": "None" if depth is None else int(depth),
            "tree_depth_actual": int(model.get_depth()),
            "n_leaves": int(model.get_n_leaves()),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "test_f1_weighted": test_f1_weighted,
            "test_f1_macro": test_f1_macro,
        })

        print(
            f"[Tune max_depth={depth}] Train Acc={train_acc:.4f} | "
            f"Test Acc={test_acc:.4f} | Macro F1={test_f1_macro:.4f}"
        )

        if test_f1_macro > best_f1:
            best_f1 = test_f1_macro
            best_depth = depth

    df_results = pd.DataFrame(records)
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(out_dir / "tuning_results.csv", index=False)

    return df_results, best_depth
