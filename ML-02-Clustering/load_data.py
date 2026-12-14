from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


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


def load_heartbeat_data(
    dataset_type: str = "mitbih",
    data_dir: str = "heartbeat-dataset",
    use_test_only: bool = True,
    sample_size: Optional[int] = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, str]]:
    """
    Load Kaggle ECG Heartbeat Categorization Dataset (shayanfazeli/heartbeat).

    Each row has 188 columns without header:
      - Columns 0..186: ECG signal values (187 time steps at 125 Hz)
      - Column 187: Class label
    """
    base_path = Path(data_dir)
    dataset_type = dataset_type.lower().strip()

    if dataset_type == "mitbih":
        test_path = base_path / "mitbih_test.csv"
        train_path = base_path / "mitbih_train.csv"

        if use_test_only:
            if not test_path.exists():
                raise FileNotFoundError(f"Dataset file not found: {test_path}")
            df = pd.read_csv(test_path, header=None)
        else:
            if not train_path.exists() or not test_path.exists():
                raise FileNotFoundError(
                    f"Both {train_path} and {test_path} are required when use_test_only=False"
                )
            df_train = pd.read_csv(train_path, header=None)
            df_test = pd.read_csv(test_path, header=None)
            df = pd.concat([df_train, df_test], axis=0, ignore_index=True)

        class_names = MITBIH_CLASSES

    elif dataset_type == "ptb":
        normal_path = base_path / "ptbdb_normal.csv"
        abnormal_path = base_path / "ptbdb_abnormal.csv"
        if not normal_path.exists() or not abnormal_path.exists():
            raise FileNotFoundError(
                f"Both {normal_path} and {abnormal_path} are required for PTB dataset"
            )
        df_normal = pd.read_csv(normal_path, header=None)
        df_abnormal = pd.read_csv(abnormal_path, header=None)
        df = pd.concat([df_normal, df_abnormal], axis=0, ignore_index=True)
        class_names = PTB_CLASSES

    else:
        raise ValueError("dataset_type must be 'mitbih' or 'ptb'")

    if sample_size is not None and 0 < sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df.iloc[:, -1].to_numpy(dtype=np.int64)

    return X, y, class_names
