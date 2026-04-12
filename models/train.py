"""Train baseline (logistic regression) and primary (random forest); select by validation ROC-AUC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


ModelName = Literal["logistic_regression", "random_forest"]


@dataclass
class ModelBundle:
    model_name: ModelName
    classifier: LogisticRegression | RandomForestClassifier
    feature_names: list[str]

    def predict_proba_positive(self, X: np.ndarray) -> np.ndarray:
        return self.classifier.predict_proba(X)[:, 1]

    def save(self, path: str | Path, preprocessor_path: str | Path | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_name": self.model_name,
            "classifier": self.classifier,
            "feature_names": self.feature_names,
            "preprocessor_path": str(preprocessor_path) if preprocessor_path else None,
        }
        joblib.dump(payload, path)


def _make_lr(cfg: dict[str, Any], random_seed: int) -> LogisticRegression:
    m = cfg["models"]["logistic_regression"]
    return LogisticRegression(
        max_iter=m["max_iter"],
        C=m["C"],
        solver=m["solver"],
        random_state=random_seed,
    )


def _make_rf(cfg: dict[str, Any], random_seed: int) -> RandomForestClassifier:
    m = cfg["models"]["random_forest"]
    return RandomForestClassifier(
        n_estimators=m["n_estimators"],
        max_depth=m["max_depth"],
        min_samples_leaf=m["min_samples_leaf"],
        criterion=m["criterion"],
        random_state=random_seed,
        n_jobs=-1,
    )


def train_and_select(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    cfg: dict[str, Any],
) -> tuple[ModelBundle, dict[str, float]]:
    """
    Fit LR and RF on training data; choose higher validation ROC-AUC.
    Returns selected bundle (still trained only on train) and val scores for both.
    """
    rs = cfg["random_seed"]
    lr = _make_lr(cfg, rs)
    rf = _make_rf(cfg, rs)
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    lr_auc = roc_auc_score(y_val, lr.predict_proba(X_val)[:, 1])
    rf_auc = roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1])

    scores = {"logistic_regression_val_roc_auc": float(lr_auc), "random_forest_val_roc_auc": float(rf_auc)}

    if rf_auc > lr_auc:
        chosen: ModelName = "random_forest"
        clf = rf
    else:
        chosen = "logistic_regression"
        clf = lr

    bundle = ModelBundle(model_name=chosen, classifier=clf, feature_names=list(feature_names))
    return bundle, scores


def refit_on_train_val(
    bundle: ModelBundle,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    cfg: dict[str, Any],
) -> ModelBundle:
    """Refit the same model family on train+val for final artifact."""
    rs = cfg["random_seed"]
    if bundle.model_name == "logistic_regression":
        clf = _make_lr(cfg, rs)
    else:
        clf = _make_rf(cfg, rs)
    clf.fit(X_train_val, y_train_val)
    return ModelBundle(
        model_name=bundle.model_name,
        classifier=clf,
        feature_names=bundle.feature_names,
    )
