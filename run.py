#!/usr/bin/env python3
"""
End-to-end: load data → split → preprocess → train → evaluate → decisions → artifacts.

Run from repository root: python run.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_engine.risk_tiers import DecisionThresholds, apply_decisions, decision_distribution
from evaluation.explainability import build_feature_importance_report, save_feature_importance
from evaluation.metrics import build_metrics_report, optimize_classification_threshold
from models.train import out_of_fold_probabilities, refit_on_train_val, train_and_select
from pipeline.data_io import feature_matrix, load_dataset
from pipeline.preprocess import Preprocessor
from pipeline.split import stratified_train_val_test


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config(ROOT / "configs" / "default.yaml")
    rs = cfg["random_seed"]
    data_path = ROOT / cfg["data"]["path"]
    target_col = cfg["data"]["target_column"]

    df = load_dataset(data_path, healthy_label=int(cfg["data"].get("healthy_label", 1)))
    train_df, val_df, test_df = stratified_train_val_test(
        df,
        target_column=target_col,
        test_size=cfg["split"]["test_size"],
        val_size=cfg["split"]["val_size"],
        random_state=rs,
    )

    X_train, y_train = feature_matrix(train_df, target_col)
    X_val, y_val = feature_matrix(val_df, target_col)
    X_test, y_test = feature_matrix(test_df, target_col)
    test_patient_ids = test_df["patient_id"].to_numpy()

    preprocessor = Preprocessor()
    preprocessor.fit(X_train)
    X_train_s = preprocessor.transform(X_train)
    X_val_s = preprocessor.transform(X_val)

    bundle, val_scores = train_and_select(
        X_train_s,
        y_train.to_numpy(),
        X_val_s,
        y_val.to_numpy(),
        feature_names=list(X_train.columns),
        cfg=cfg,
    )

    X_tv = pd.concat([X_train, X_val], axis=0)
    y_tv = pd.concat([y_train, y_val], axis=0)
    preprocessor_final = Preprocessor()
    preprocessor_final.fit(X_tv)
    X_tv_s = preprocessor_final.transform(X_tv)
    bundle_final = refit_on_train_val(
        bundle,
        X_tv_s,
        y_tv.to_numpy(),
        cfg=cfg,
    )

    # Freeze the classification threshold on development rows before scoring the test set.
    ev = cfg.get("evaluation", {})
    grid = ev.get("threshold_grid", {})
    cost_fn = float(ev.get("cost_false_negative", 5.0))
    cost_fp = float(ev.get("cost_false_positive", 1.0))
    threshold_selection = optimize_classification_threshold(
        y_tv.to_numpy(),
        out_of_fold_probabilities(bundle.model_name, X_tv, y_tv, cfg),
        cost_fn,
        cost_fp,
        ev.get("threshold_objective", "minimize_cost"),
        float(grid.get("start", 0.05)),
        float(grid.get("end", 0.95)),
        int(grid.get("steps", 91)),
    )
    threshold_selection["selected_on"] = "out-of-fold predictions for train and validation rows"

    X_test_final = preprocessor_final.transform(X_test)
    y_proba = bundle_final.predict_proba_positive(X_test_final)

    thresholds = DecisionThresholds(
        low_risk_max_probability=cfg["decision"]["low_risk_max_probability"],
        medium_risk_max_probability=cfg["decision"]["medium_risk_max_probability"],
    )
    decisions_full = apply_decisions(test_patient_ids, y_proba, thresholds)
    dist = decision_distribution(decisions_full)

    report = build_metrics_report(
        y_true=y_test.to_numpy(),
        y_proba=y_proba,
        decisions=decisions_full,
        decision_distribution={k: int(v) for k, v in dist.items()},
        val_model_selection=val_scores,
        selected_model=bundle_final.model_name,
        threshold_selection=threshold_selection,
        cost_false_negative=cost_fn,
        cost_false_positive=cost_fp,
        default_threshold=float(ev.get("default_threshold", 0.5)),
        calibration_bins=int(ev.get("calibration_bins", 10)),
    )

    out = cfg["output"]
    pred_path = ROOT / out["predictions_csv"]
    metrics_path = ROOT / out["metrics_json"]
    fi_path = ROOT / out["feature_importance_json"]
    bundle_path = ROOT / out["model_bundle"]

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    decisions_full[["patient_id", "probability", "risk_segment", "recommended_action"]].to_csv(
        pred_path,
        index=False,
    )

    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fi_report = build_feature_importance_report(bundle_final)
    save_feature_importance(fi_report, fi_path)

    joblib.dump(
        {
            "model_name": bundle_final.model_name,
            "classifier": bundle_final.classifier,
            "preprocessor": preprocessor_final,
            "feature_names": bundle_final.feature_names,
            "decision_thresholds": {
                "low_risk_max_probability": thresholds.low_risk_max_probability,
                "medium_risk_max_probability": thresholds.medium_risk_max_probability,
            },
            "primary_classification_threshold": report["primary_classification_threshold"],
        },
        bundle_path,
    )

    print(f"Wrote predictions: {pred_path}")
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote feature importance: {fi_path}")
    print(f"Wrote model bundle: {bundle_path}")
    print(f"Selected model: {bundle_final.model_name}")
    print(f"Test ROC-AUC: {report['model_performance']['roc_auc']:.4f}")
    print(f"Optimized classification threshold: {report['primary_classification_threshold']:.4f}")
    print(f"Test FN rate (at frozen t): {report['clinical_risk_metrics']['false_negative_rate']:.4f}")
    print(f"Test cost (at frozen t): {report['clinical_cost_metrics']['total_cost']:.2f}")
    return report


if __name__ == "__main__":
    main()
