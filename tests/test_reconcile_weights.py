"""Tests for reconciling requested weights against tickers that have data."""

import pandas as pd
import pytest

from metrics import portfolio_returns
from portfolio import reconcile_weights


def test_no_drops_leaves_weights_untouched():
    weights = {"AAPL": 50.0, "SPY": 50.0}
    kept, dropped, covered = reconcile_weights(weights, ["AAPL", "SPY"])

    assert kept == weights
    assert dropped == {}
    assert covered == pytest.approx(100.0)


def test_dropped_ticker_is_reported_and_survivors_rescaled():
    weights = {"AAPL": 50.0, "BOGUS": 20.0, "SPY": 30.0}
    kept, dropped, covered = reconcile_weights(weights, ["AAPL", "SPY"])

    assert dropped == {"BOGUS": 20.0}
    assert covered == pytest.approx(80.0)
    assert sum(kept.values()) == pytest.approx(100.0)
    assert kept["AAPL"] == pytest.approx(62.5)
    assert kept["SPY"] == pytest.approx(37.5)


def test_rescaling_preserves_relative_proportions():
    weights = {"A": 60.0, "B": 20.0, "GONE": 20.0}
    kept, _, _ = reconcile_weights(weights, ["A", "B"])

    assert kept["A"] / kept["B"] == pytest.approx(3.0)


def test_extra_available_tickers_are_not_added():
    """A benchmark present in the returns frame must not become a holding."""
    kept, dropped, _ = reconcile_weights({"AAPL": 100.0}, ["AAPL", "SPY"])

    assert kept == {"AAPL": 100.0}
    assert dropped == {}


def test_everything_dropped_yields_no_weights():
    kept, dropped, covered = reconcile_weights({"A": 100.0}, [])

    assert kept == {}
    assert dropped == {"A": 100.0}
    assert covered == 0.0


def test_reconciled_weights_give_full_exposure():
    """The regression: unrescaled survivors left the gap as phantom cash.

    With every holding returning 1% on the day, the portfolio must return 1% —
    not 0.8% because a fifth of the book had no data.
    """
    returns = pd.DataFrame({"AAPL": [0.01] * 5, "SPY": [0.01] * 5})
    requested = {"AAPL": 50.0, "BOGUS": 20.0, "SPY": 30.0}

    unrescaled = {t: w for t, w in requested.items() if t in returns.columns}
    assert portfolio_returns(returns, unrescaled).iloc[0] == pytest.approx(0.008)

    kept, _, _ = reconcile_weights(requested, returns.columns)
    assert portfolio_returns(returns, kept).iloc[0] == pytest.approx(0.01)


def test_reconciled_weights_do_not_understate_volatility():
    """Phantom cash damped every risk metric, not just returns."""
    returns = pd.DataFrame(
        {
            "AAPL": [0.02, -0.03, 0.01, -0.02, 0.04],
            "SPY": [0.01, -0.01, 0.02, -0.01, 0.02],
        }
    )
    requested = {"AAPL": 40.0, "BOGUS": 30.0, "SPY": 30.0}

    unrescaled = {t: w for t, w in requested.items() if t in returns.columns}
    kept, _, _ = reconcile_weights(requested, returns.columns)

    assert portfolio_returns(returns, kept).std() > portfolio_returns(
        returns, unrescaled
    ).std()
