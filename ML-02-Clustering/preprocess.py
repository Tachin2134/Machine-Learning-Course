from typing import Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def clean_data(X: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Remove rows containing NaN or Inf values."""
    valid_mask = np.isfinite(X).all(axis=1)
    X_clean = X[valid_mask]
    y_clean = y[valid_mask] if y is not None else None
    return X_clean, y_clean


def preprocess_features(
    X: np.ndarray,
    scaler_type: str = "standard",
    pca_components: Optional[int] = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, object]:
    """
    Scale ECG features and compute a 2D PCA projection for visualization.

    Returns:
        X_processed: Scaled features (or PCA-reduced if pca_components is set)
        X_pca_2d: 2D PCA projection for plotting
        scaler: Fitted scaler object
    """
    scaler_type = scaler_type.lower().strip()
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    elif scaler_type == "none":
        scaler = None
    else:
        raise ValueError("scaler_type must be 'standard', 'minmax', or 'none'")

    X_scaled = scaler.fit_transform(X) if scaler is not None else X.copy()

    if pca_components is not None and pca_components < X_scaled.shape[1]:
        pca = PCA(n_components=pca_components, random_state=random_state)
        X_processed = pca.fit_transform(X_scaled)
    else:
        X_processed = X_scaled

    pca_2d = PCA(n_components=2, random_state=random_state)
    X_pca_2d = pca_2d.fit_transform(X_scaled)

    return X_processed, X_pca_2d, scaler
