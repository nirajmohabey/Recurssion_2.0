"""Model, cost-sensitive, and threshold-aware evaluation."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from decision_engine.risk_tiers import SEGMENT_HIGH

POS_LABEL = 1

Objective = Literal["minimize_cost", "minimize_false_negatives"]


def clinical_risk_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """
    Focus on the positive class (target=1) as 'high clinical risk' proxy.
    false_negative_rate: among actual positives, fraction missed (1 - recall).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall_pos = recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
    precision_pos = precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "recall_positive_class": float(recall_pos),
        "precision_positive_class": float(precision_pos),
        "false_negative_rate": fnr,
        "false_positive_rate": fpr,
        "true_positives": int(tp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "false_positives": int(fp),
    }


def clinical_cost_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_false_negative: float,
    cost_false_positive: float,
) -> dict[str, float]:
    """Linear cost model: each FN and FP weighted; TN/TP cost zero."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = float(fn * cost_false_negative + fp * cost_false_positive)
    n = len(y_true)
    return {
        "cost_false_negative": float(cost_false_negative),
        "cost_false_positive": float(cost_false_positive),
        "total_cost": total,
        "cost_per_patient": float(total / n) if n else 0.0,
    }


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def optimize_classification_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_false_negative: float,
    cost_false_positive: float,
    objective: Objective,
    grid_start: float,
    grid_end: float,
    num_steps: int,
) -> dict[str, Any]:
    """
    Scan probability thresholds for y_pred = (proba >= t).
    - minimize_cost: minimize FN*c_FN + FP*c_FP (tie-break: |t - 0.5|)
    - minimize_false_negatives: lexicographic (FN, FP, |t - 0.5|)
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    thresholds = np.linspace(grid_start, grid_end, int(num_steps))

    best_t = float(thresholds[0])
    best_key: tuple[float, ...] | None = None

    for t in thresholds:
        y_pred = (y_proba >= float(t)).astype(int)
        _, fp, fn, _ = _confusion_counts(y_true, y_pred)
        cost = fn * cost_false_negative + fp * cost_false_positive
        tie = abs(float(t) - 0.5)
        if objective == "minimize_cost":
            key = (cost, tie)
        else:
            key = (float(fn), float(fp), tie)
        if best_key is None or key < best_key:
            best_key = key
            best_t = float(t)

    return {
        "optimal_threshold": best_t,
        "objective": objective,
        "grid": {"start": grid_start, "end": grid_end, "num_steps": num_steps},
    }


def metrics_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    cost_false_negative: float,
    cost_false_positive: float,
) -> dict[str, Any]:
    y_pred = (np.asarray(y_proba, dtype=float) >= threshold).astype(int)
    y_true = np.asarray(y_true).astype(int)
    return {
        "threshold": float(threshold),
        "model_performance": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_positive_class": float(
                precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
            ),
            "recall_positive_class": float(recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)),
            "f1_positive_class": float(f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_proba)),
        },
        "clinical_risk_metrics": clinical_risk_metrics(y_true, y_pred),
        "clinical_cost_metrics": clinical_cost_metrics(
            y_true, y_pred, cost_false_negative, cost_false_positive
        ),
    }


def risk_distribution_analysis(decisions: pd.DataFrame) -> dict[str, Any]:
    """Segment mix and average predicted probability per operational segment."""
    n = len(decisions)
    if n == 0:
        return {
            "percent_by_segment": {},
            "mean_probability_by_segment": {},
            "count_by_segment": {},
        }
    counts = decisions["risk_segment"].value_counts()
    pct = (counts / n * 100.0).to_dict()
    mean_p = decisions.groupby("risk_segment", observed=True)["probability"].mean().to_dict()
    return {
        "percent_by_segment": {k: round(float(v), 2) for k, v in pct.items()},
        "mean_probability_by_segment": {k: float(v) for k, v in mean_p.items()},
        "count_by_segment": {k: int(v) for k, v in counts.items()},
    }


def confidence_analysis(y_proba: np.ndarray) -> dict[str, Any]:
    p = np.asarray(y_proba, dtype=float)
    high = (p > 0.8) | (p < 0.2)
    low = ~high
    n = len(p)
    return {
        "high_confidence_definition": "probability > 0.8 or < 0.2",
        "low_confidence_definition": "0.2 <= probability <= 0.8",
        "high_confidence_count": int(high.sum()),
        "low_confidence_count": int(low.sum()),
        "high_confidence_fraction": float(high.mean()) if n else 0.0,
        "low_confidence_fraction": float(low.mean()) if n else 0.0,
    }


def calibration_check(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Mean predicted probability vs mean observed positive rate per probability bin."""
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(y_proba, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            rows.append(
                {
                    "bin_low": lo,
                    "bin_high": hi,
                    "n": 0,
                    "mean_predicted_probability": None,
                    "mean_observed_rate": None,
                }
            )
            continue
        rows.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "n": int(mask.sum()),
                "mean_predicted_probability": float(p[mask].mean()),
                "mean_observed_rate": float(y_true[mask].mean()),
            }
        )
    return {"n_bins": n_bins, "bins": rows}


def decision_quality_summary(
    y_true: np.ndarray,
    decisions: pd.DataFrame,
) -> dict[str, Any]:
    """
    Operational view tied to high_risk segment (immediate_attention bucket).
    - recall_high_risk_segment: fraction of true positives assigned high_risk
    - false_negatives_missing_high_risk: true positives not in high_risk
    - false_positives_in_high_risk: predicted high_risk but true negative
    """
    y_true = np.asarray(y_true).astype(int)
    seg = decisions["risk_segment"].astype(str).to_numpy()
    pos = y_true == 1
    in_high = seg == SEGMENT_HIGH
    n_pos = int(pos.sum())
    recall_high = float((in_high & pos).sum() / n_pos) if n_pos else 0.0
    fn_missing_high = int((pos & ~in_high).sum())
    fp_in_high = int((in_high & ~pos).sum())
    return {
        "recall_positives_in_high_risk_segment": recall_high,
        "false_negatives_missing_high_risk_segment": fn_missing_high,
        "false_positives_in_high_risk_segment": fp_in_high,
        "n_true_positives": n_pos,
    }


def build_metrics_report(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    decisions: pd.DataFrame,
    decision_distribution: dict[str, int] | None = None,
    val_model_selection: dict[str, float] | None = None,
    selected_model: str | None = None,
    cost_false_negative: float = 5.0,
    cost_false_positive: float = 1.0,
    default_threshold: float = 0.5,
    threshold_objective: Objective = "minimize_cost",
    threshold_grid_start: float = 0.05,
    threshold_grid_end: float = 0.95,
    threshold_grid_steps: int = 91,
    calibration_bins: int = 10,
) -> dict[str, Any]:
    """
    Full report: optimized classification threshold (primary), comparison to 0.5,
    cost metrics, risk mix, confidence bands, calibration, decision-quality view.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)

    opt = optimize_classification_threshold(
        y_true,
        y_proba,
        cost_false_negative,
        cost_false_positive,
        threshold_objective,
        threshold_grid_start,
        threshold_grid_end,
        threshold_grid_steps,
    )
    t_star = round(float(opt["optimal_threshold"]), 6)
    opt = {**opt, "optimal_threshold": t_star}

    y_pred_primary = (y_proba >= t_star).astype(int)

    report: dict[str, Any] = {
        "primary_classification_threshold": t_star,
        "threshold_optimization": opt,
        "model_performance": {
            "accuracy": float(accuracy_score(y_true, y_pred_primary)),
            "precision_macro": float(precision_score(y_true, y_pred_primary, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred_primary, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred_primary, average="macro", zero_division=0)),
            "precision_positive_class": float(
                precision_score(y_true, y_pred_primary, pos_label=POS_LABEL, zero_division=0)
            ),
            "recall_positive_class": float(
                recall_score(y_true, y_pred_primary, pos_label=POS_LABEL, zero_division=0)
            ),
            "f1_positive_class": float(f1_score(y_true, y_pred_primary, pos_label=POS_LABEL, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_proba)),
        },
        "clinical_risk_metrics": clinical_risk_metrics(y_true, y_pred_primary),
        "clinical_cost_metrics": clinical_cost_metrics(
            y_true, y_pred_primary, cost_false_negative, cost_false_positive
        ),
        "threshold_comparison": {
            "default": metrics_at_threshold(
                y_true, y_proba, default_threshold, cost_false_negative, cost_false_positive
            ),
            "optimized": metrics_at_threshold(
                y_true, y_proba, t_star, cost_false_negative, cost_false_positive
            ),
        },
        "risk_distribution": risk_distribution_analysis(decisions),
        "confidence_analysis": confidence_analysis(y_proba),
        "calibration_check": calibration_check(y_true, y_proba, n_bins=calibration_bins),
        "decision_quality_summary": decision_quality_summary(y_true, decisions),
    }

    if decision_distribution is not None:
        report["decision_distribution"] = decision_distribution
    if val_model_selection is not None:
        report["validation_model_selection"] = val_model_selection
    if selected_model is not None:
        report["selected_model"] = selected_model

    return report


def default_threshold_predictions(y_proba: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (np.asarray(y_proba, dtype=float) >= threshold).astype(int)
