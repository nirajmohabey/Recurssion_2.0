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


def load_dataset(path: str | Path, healthy_label: int = 1) -> pd.DataFrame:
    """Return the rows with target = 1 for heart disease and 0 for none.

    The bundled heart.csv is the 303-row Kaggle copy of the Cleveland data. In that copy the
    label is reversed: 1 marks patients WITHOUT significant narrowing. Pass healthy_label=0 for a
    file that already uses 1 for disease.
    """
    if healthy_label not in (0, 1):
        raise ValueError("healthy_label must be 0 or 1")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path.resolve()}")
    df = pd.read_csv(path)
    validate_schema(df)
    if not df["target"].isin([0, 1]).all():
        raise ValueError("target must contain only 0 and 1")
    df["target"] = (df["target"] != healthy_label).astype(int)
    if "patient_id" not in df.columns:
        df.insert(0, "patient_id", range(len(df)))
    return df


def feature_matrix(df: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    feature_cols = [c for c in df.columns if c not in (target_column, "patient_id")]
    X = df[feature_cols].copy()
    y = df[target_column].astype(int)
    return X, y
