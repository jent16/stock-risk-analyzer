"""Tests for risk metrics."""

import numpy as np
import pandas as pd
import pytest

from metrics import max_drawdown, portfolio_returns, safe_sharpe_ratio, var_95


def test_var_95_negative_on_losses():
    returns = pd.Series([-0.05, -0.02, 0.01, 0.02, -0.03])
    assert var_95(returns) < 0


def test_max_drawdown_negative():
    returns = pd.Series([0.1, -0.2, 0.05, -0.1, 0.02])
    assert max_drawdown(returns) <= 0


def test_portfolio_returns_weighted():
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.02, 0.0]})
    weights = {"A": 50, "B": 50}
    port = portfolio_returns(returns, weights)
    assert len(port) == 2
    assert port.iloc[0] == pytest.approx(0.015)


def test_safe_sharpe_zero_volatility():
    flat = pd.Series([0.0] * 20)
    assert safe_sharpe_ratio(flat) is None
