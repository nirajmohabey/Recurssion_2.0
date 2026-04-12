"""Scaling fit on training data only (no leakage)."""

from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class Preprocessor:
    """Standardizes numeric features; fit only on training split."""

    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self.feature_names_: list[str] | None = None

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self.feature_names_ = list(X.columns)
        self._scaler.fit(X.to_numpy(dtype=np.float64))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.feature_names_ is None:
            raise RuntimeError("Preprocessor must be fit before transform.")
        if list(X.columns) != self.feature_names_:
            raise ValueError("Feature columns must match fit-time columns.")
        return self._scaler.transform(X.to_numpy(dtype=np.float64))

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self._scaler, "feature_names": self.feature_names_}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        blob = joblib.load(path)
        p = cls()
        p._scaler = blob["scaler"]
        p.feature_names_ = blob["feature_names"]
        return p
