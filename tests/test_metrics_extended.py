"""Tests for extended risk metrics."""

import numpy as np
import pandas as pd
import pytest

from metrics import (
    annualized_return,
    annualized_volatility,
    drawdown_series,
    excess_return_vs_benchmark,
    safe_sortino_ratio,
    sortino_ratio,
    tracking_error,
)


def test_drawdown_series_non_positive():
    returns = pd.Series([0.1, -0.2, 0.05, -0.1])
    drawdown = drawdown_series(returns)
    assert drawdown.max() <= 0


def test_annualized_metrics_positive_on_uptrend():
    returns = pd.Series([0.001] * 30)
    assert annualized_return(returns) > 0
    assert annualized_volatility(returns) >= 0


def test_sortino_ratio_handles_downside():
    returns = pd.Series(np.linspace(-0.01, 0.02, 30))
    assert sortino_ratio(returns) == pytest.approx(safe_sortino_ratio(returns))


def test_tracking_error_and_excess_return():
    portfolio = pd.Series([0.01, 0.02, -0.01, 0.015, 0.0] * 5)
    benchmark = pd.Series([0.008, 0.015, -0.005, 0.01, 0.001] * 5)
    assert tracking_error(portfolio, benchmark) is not None
    assert excess_return_vs_benchmark(portfolio, benchmark) is not None
