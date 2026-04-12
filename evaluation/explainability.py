"""Simple global explainability: RF feature importance or LR coefficient magnitude."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from models.train import ModelBundle


def build_feature_importance_report(bundle: ModelBundle) -> dict[str, Any]:
    names = bundle.feature_names
    if bundle.model_name == "random_forest":
        values = bundle.classifier.feature_importances_
        pairs = sorted(zip(names, values), key=lambda x: float(x[1]), reverse=True)
        return {
            "method": "random_forest_feature_importance",
            "features": [{"feature": n, "importance": float(v)} for n, v in pairs],
        }
    coef = np.abs(bundle.classifier.coef_.ravel())
    pairs = sorted(zip(names, coef), key=lambda x: float(x[1]), reverse=True)
    return {
        "method": "logistic_regression_abs_coefficients",
        "features": [{"feature": n, "abs_coefficient": float(v)} for n, v in pairs],
    }


def save_feature_importance(report: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
