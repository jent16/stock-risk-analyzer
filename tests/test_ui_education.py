"""Tests for UI classification and education helpers."""

import pandas as pd

from ui import (
    CHART_GUIDE,
    METRIC_GUIDE,
    average_pairwise_correlation,
    classify_diversification,
    classify_overall_risk,
    generate_portfolio_insight,
)


def test_classify_overall_risk_low():
    assert classify_overall_risk(1.2, -0.10) == "Low"


def test_classify_overall_risk_high():
    assert classify_overall_risk(0.3, -0.35) == "High"


def test_classify_diversification():
    assert classify_diversification(0.3) == "Good"
    assert classify_diversification(0.8) == "Concentrated"


def test_average_pairwise_correlation():
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.01, 0.02]})
    assert average_pairwise_correlation(returns) == 1.0


def test_generate_portfolio_insight():
    text = generate_portfolio_insight(1.2, -0.20, -0.02)
    assert "Sharpe" in text
    assert "drawdown" in text


def test_guides_not_empty():
    assert len(METRIC_GUIDE) >= 4
    assert len(CHART_GUIDE) >= 3
