from typing import Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler


def clean_data(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Remove rows containing NaN or Inf values."""
    valid_mask = np.isfinite(X).all(axis=1)
    return X[valid_mask], y[valid_mask]


def preprocess_data(
    X_train: np.ndarray,
    X_test: np.ndarray,
    use_scaling: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare ECG features for Decision Tree.
    Decision Tree is scale-invariant, so use_scaling defaults to False.
    Set use_scaling=True to apply StandardScaler (fit on train set only).
    """
    if not use_scaling:
        return X_train.copy(), X_test.copy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled
