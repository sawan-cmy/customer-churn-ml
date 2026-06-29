from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH


def load_raw_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw data from CSV file."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    return pd.read_csv(data_path)
