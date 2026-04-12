import numpy as np
import pytest

from decision_engine.risk_tiers import (
    DecisionThresholds,
    apply_decisions,
    segment_for_probability,
    segment_to_action,
)


def test_threshold_order_enforced():
    with pytest.raises(ValueError):
        DecisionThresholds(0.7, 0.3)


def test_segments_and_actions():
    t = DecisionThresholds(0.35, 0.65)
    assert segment_for_probability(0.2, t) == "low_risk"
    assert segment_for_probability(0.5, t) == "medium_risk"
    assert segment_for_probability(0.9, t) == "high_risk"
    assert segment_to_action("low_risk") == "no_action"
    assert segment_to_action("medium_risk") == "monitor"
    assert segment_to_action("high_risk") == "immediate_attention"


def test_apply_decisions_shape():
    t = DecisionThresholds(0.35, 0.65)
    out = apply_decisions(np.array([1, 2]), np.array([0.1, 0.8]), t)
    assert len(out) == 2
    assert set(out.columns) >= {"patient_id", "probability", "risk_segment", "recommended_action"}
