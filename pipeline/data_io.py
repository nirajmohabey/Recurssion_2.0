"""Load heart-disease tabular data and validate schema."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS and c != "patient_id"]
    if extra:
        raise ValueError(f"Unexpected columns (not allowed): {extra}")


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path.resolve()}")
    df = pd.read_csv(path)
    validate_schema(df)
    if "patient_id" not in df.columns:
        df = df.copy()
        df.insert(0, "patient_id", range(len(df)))
    return df


def feature_matrix(df: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    feature_cols = [c for c in df.columns if c not in (target_column, "patient_id")]
    X = df[feature_cols].copy()
    y = df[target_column].astype(int)
    return X, y
