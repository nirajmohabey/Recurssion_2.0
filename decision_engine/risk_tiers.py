"""Map predicted probability to risk segments and recommended actions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEGMENT_LOW = "low_risk"
SEGMENT_MEDIUM = "medium_risk"
SEGMENT_HIGH = "high_risk"

ACTION_NONE = "no_action"
ACTION_MONITOR = "monitor"
ACTION_URGENT = "immediate_attention"


@dataclass(frozen=True)
class DecisionThresholds:
    low_risk_max_probability: float
    medium_risk_max_probability: float

    def __post_init__(self) -> None:
        if not 0 <= self.low_risk_max_probability <= 1:
            raise ValueError("low_risk_max_probability must be in [0, 1]")
        if not 0 <= self.medium_risk_max_probability <= 1:
            raise ValueError("medium_risk_max_probability must be in [0, 1]")
        if self.low_risk_max_probability >= self.medium_risk_max_probability:
            raise ValueError("low_max must be < medium_max")


def probability_to_risk_score(probability: float) -> float:
    """0–100 risk score (same ordering as probability for positive class)."""
    return round(float(probability) * 100.0, 4)


def segment_for_probability(p: float, t: DecisionThresholds) -> str:
    if p < t.low_risk_max_probability:
        return SEGMENT_LOW
    if p < t.medium_risk_max_probability:
        return SEGMENT_MEDIUM
    return SEGMENT_HIGH


def segment_to_action(segment: str) -> str:
    if segment == SEGMENT_LOW:
        return ACTION_NONE
    if segment == SEGMENT_MEDIUM:
        return ACTION_MONITOR
    if segment == SEGMENT_HIGH:
        return ACTION_URGENT
    raise ValueError(f"Unknown segment: {segment}")


def apply_decisions(
    patient_ids: np.ndarray | pd.Series,
    probabilities: np.ndarray,
    thresholds: DecisionThresholds,
) -> pd.DataFrame:
    probs = np.asarray(probabilities, dtype=float)
    ids = np.asarray(patient_ids)
    segments = [segment_for_probability(float(p), thresholds) for p in probs]
    actions = [segment_to_action(s) for s in segments]
    risk_scores = [probability_to_risk_score(float(p)) for p in probs]
    return pd.DataFrame(
        {
            "patient_id": ids,
            "probability": probs,
            "risk_score": risk_scores,
            "risk_segment": segments,
            "recommended_action": actions,
        }
    )


def decision_distribution(decisions: pd.DataFrame) -> dict[str, int]:
    return decisions["risk_segment"].value_counts().to_dict()
