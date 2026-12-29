from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


MITBIH_CLASSES: Dict[int, str] = {
    0: "N (Normal)",
    1: "S (Supraventricular)",
    2: "V (Ventricular)",
    3: "F (Fusion)",
    4: "Q (Unknown)",
}

PTB_CLASSES: Dict[int, str] = {
    0: "Normal",
    1: "Abnormal",
}


def load_heartbeat_train_test(
    dataset_type: str = "mitbih",
    data_dir: str = "heartbeat-dataset",
    test_size: float = 0.2,
    sample_train: Optional[int] = None,
    sample_test: Optional[int] = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """
    Load ECG Heartbeat dataset and return (X_train, X_test, y_train, y_test, class_names).
    Each row has 188 columns without header:
      - Columns 0..186: ECG signal (187 time steps at 125 Hz)
      - Column 187: Class label
    """
    base_path = Path(data_dir)
    dataset_type = dataset_type.lower().strip()

    if dataset_type == "mitbih":
        train_path = base_path / "mitbih_train.csv"
        test_path = base_path / "mitbih_test.csv"
        if not train_path.exists() or not test_path.exists():
            raise FileNotFoundError(
                f"Both {train_path} and {test_path} are required for MIT-BIH classification."
            )
        df_train = pd.read_csv(train_path, header=None)
        df_test = pd.read_csv(test_path, header=None)

        if sample_train is not None and 0 < sample_train < len(df_train):
            df_train = df_train.sample(n=sample_train, random_state=random_state).reset_index(drop=True)
        if sample_test is not None and 0 < sample_test < len(df_test):
            df_test = df_test.sample(n=sample_test, random_state=random_state).reset_index(drop=True)

        X_train = df_train.iloc[:, :-1].to_numpy(dtype=np.float64)
        y_train = df_train.iloc[:, -1].to_numpy(dtype=np.int64)
        X_test = df_test.iloc[:, :-1].to_numpy(dtype=np.float64)
        y_test = df_test.iloc[:, -1].to_numpy(dtype=np.int64)
        class_names = MITBIH_CLASSES

    elif dataset_type == "ptb":
        normal_path = base_path / "ptbdb_normal.csv"
        abnormal_path = base_path / "ptbdb_abnormal.csv"
        if not normal_path.exists() or not abnormal_path.exists():
            raise FileNotFoundError(
                f"Both {normal_path} and {abnormal_path} are required for PTB dataset."
            )
        df_normal = pd.read_csv(normal_path, header=None)
        df_abnormal = pd.read_csv(abnormal_path, header=None)
        df = pd.concat([df_normal, df_abnormal], axis=0, ignore_index=True)

        X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
        y = df.iloc[:, -1].to_numpy(dtype=np.int64)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        class_names = PTB_CLASSES

    else:
        raise ValueError("dataset_type must be 'mitbih' or 'ptb'")

    return X_train, X_test, y_train, y_test, class_names
