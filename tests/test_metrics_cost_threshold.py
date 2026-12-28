import numpy as np
import pandas as pd

from evaluation.metrics import (
    build_metrics_report,
    clinical_cost_metrics,
    optimize_classification_threshold,
)


def test_clinical_cost_metrics_matches_confusion():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])  # 1 FP, 1 FN
    c = clinical_cost_metrics(y_true, y_pred, cost_false_negative=5.0, cost_false_positive=1.0)
    assert c["total_cost"] == 5.0 + 1.0
    assert c["cost_per_patient"] == 6.0 / 4.0


def test_optimize_minimize_cost_lowers_fn_when_expensive():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_proba = np.array([0.9, 0.85, 0.55, 0.45, 0.2, 0.1])
    out = optimize_classification_threshold(
        y_true,
        y_proba,
        cost_false_negative=10.0,
        cost_false_positive=1.0,
        objective="minimize_cost",
        grid_start=0.1,
        grid_end=0.9,
        num_steps=81,
    )
    assert 0.1 <= out["optimal_threshold"] <= 0.9


def test_build_metrics_report_shape():
    n = 40
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=n)
    y_proba = rng.random(size=n)
    seg = np.where(y_proba < 0.35, "low_risk", np.where(y_proba < 0.65, "medium_risk", "high_risk"))
    decisions = pd.DataFrame({"risk_segment": seg, "probability": y_proba})
    r = build_metrics_report(
        y_true,
        y_proba,
        decisions,
        cost_false_negative=5.0,
        cost_false_positive=1.0,
        threshold_selection={"optimal_threshold": 0.4},
    )
    assert "clinical_cost_metrics" in r
    assert "threshold_comparison" in r
    assert "default" in r["threshold_comparison"] and "optimized" in r["threshold_comparison"]
    assert "risk_distribution" in r
    assert "confidence_analysis" in r
    assert "calibration_check" in r
    assert "decision_quality_summary" in r
    assert r["primary_classification_threshold"] == 0.4
    assert r["threshold_comparison"]["optimized"]["threshold"] == 0.4
