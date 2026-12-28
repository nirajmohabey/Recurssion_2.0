"""Train baseline (logistic regression) and primary (random forest); select by validation ROC-AUC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from pipeline.preprocess import Preprocessor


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


def _make(model_name: ModelName, cfg: dict[str, Any]) -> LogisticRegression | RandomForestClassifier:
    make = _make_lr if model_name == "logistic_regression" else _make_rf
    return make(cfg, cfg["random_seed"])


def out_of_fold_probabilities(
    model_name: ModelName,
    X: pd.DataFrame,
    y: pd.Series,
    cfg: dict[str, Any],
    n_splits: int = 5,
) -> np.ndarray:
    """
    Score every train+val row with a model that did not see it. Scaling is refitted in
    each fold, and identical feature rows always share a fold.
    """
    groups = X.groupby(list(X.columns), sort=False, dropna=False).ngroup().to_numpy()
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg["random_seed"])
    proba = np.full(len(X), np.nan)
    for fit_idx, score_idx in folds.split(X, y, groups):
        prep = Preprocessor().fit(X.iloc[fit_idx])
        clf = _make(model_name, cfg).fit(prep.transform(X.iloc[fit_idx]), y.iloc[fit_idx])
        proba[score_idx] = clf.predict_proba(prep.transform(X.iloc[score_idx]))[:, 1]
    return proba


def refit_on_train_val(
    bundle: ModelBundle,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    cfg: dict[str, Any],
) -> ModelBundle:
    """Refit the same model family on train+val for final artifact."""
    clf = _make(bundle.model_name, cfg)
    clf.fit(X_train_val, y_train_val)
    return ModelBundle(
        model_name=bundle.model_name,
        classifier=clf,
        feature_names=bundle.feature_names,
    )
