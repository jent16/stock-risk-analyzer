"""Regression tests for metric estimator correctness.

Each test here pins a metric against an independently computed value rather
than a range, so a change in estimator (ddof, denominator, annualization)
fails loudly instead of drifting.
"""

import numpy as np
import pandas as pd
import pytest

from metrics import (
    DEFAULT_RISK_FREE_RATE,
    beta,
    downside_deviation,
    safe_beta,
    safe_sortino_ratio,
    sortino_ratio,
)


def _sample_returns(seed: int = 0, n: int = 250) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    market = pd.Series(rng.normal(0.0004, 0.01, n))
    ticker = pd.Series(1.5 * market.to_numpy() + rng.normal(0, 0.005, n))
    return ticker, market


def test_beta_uses_consistent_estimators():
    """Covariance and variance must share ddof, or beta scales by (n-1)/n."""
    ticker, market = _sample_returns()
    cov = np.cov(ticker, market, ddof=1)[0][1]
    expected = cov / np.var(market, ddof=1)

    assert beta(ticker, market) == pytest.approx(expected)


def test_beta_not_inflated_by_population_variance():
    """Guard the specific regression: np.var default ddof=0 in the denominator."""
    ticker, market = _sample_returns()
    inflated = np.cov(ticker, market, ddof=1)[0][1] / np.var(market, ddof=0)

    assert beta(ticker, market) < inflated


def test_beta_of_market_against_itself_is_one():
    _, market = _sample_returns()
    assert beta(market, market) == pytest.approx(1.0)


def test_beta_scales_linearly():
    _, market = _sample_returns()
    assert beta(market * 2, market) == pytest.approx(2.0)


def test_downside_deviation_averages_over_all_periods():
    """Denominator is the full period count, not just the losing days."""
    returns = pd.Series([-0.02, 0.0, 0.03, -0.01, 0.05])
    losses = returns.clip(upper=0)
    expected = np.sqrt((losses**2).mean()) * np.sqrt(252)

    assert downside_deviation(returns) == pytest.approx(expected)


def test_downside_deviation_ignores_spread_of_gains():
    """Adding a flat gain day lowers the deviation; it must not raise it."""
    base = pd.Series([-0.02, -0.01, 0.01])
    with_gain = pd.Series([-0.02, -0.01, 0.01, 0.40])

    assert downside_deviation(with_gain) < downside_deviation(base)


def test_downside_deviation_zero_without_losses():
    assert downside_deviation(pd.Series([0.01, 0.02, 0.0])) == 0.0


def test_sortino_matches_manual_downside_deviation():
    returns = pd.Series(np.linspace(-0.01, 0.02, 60))
    expected = (
        returns.mean() * 252 - DEFAULT_RISK_FREE_RATE
    ) / downside_deviation(returns)

    assert sortino_ratio(returns) == pytest.approx(expected)


def test_downside_deviation_exceeds_std_of_losses_only():
    """The regression: the old denominator was losses.std().

    That divided by the count of losing days instead of all days, and measured
    spread about the mean loss instead of about zero. Both shrink the
    denominator, so the corrected one must come out larger.
    """
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.002, 0.012, 250))
    old_denominator = float(returns[returns < 0].std() * np.sqrt(252))

    assert downside_deviation(returns) > old_denominator


def test_sortino_not_inflated_by_std_of_losses_only():
    """With a positive excess return, the old formula reported a higher ratio."""
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.002, 0.012, 250))
    excess = returns.mean() * 252 - DEFAULT_RISK_FREE_RATE
    assert excess > 0, "fixture must have positive excess return to compare"

    old_denominator = float(returns[returns < 0].std() * np.sqrt(252))
    old_value = excess / old_denominator

    assert sortino_ratio(returns) < old_value


def test_sortino_nan_without_losses():
    assert np.isnan(sortino_ratio(pd.Series([0.01] * 20)))
    assert safe_sortino_ratio(pd.Series([0.01] * 20)) is None


def test_safe_beta_aligns_on_shared_dates():
    index = pd.date_range("2025-01-01", periods=40, freq="D")
    ticker, market = _sample_returns(n=40)
    ticker.index = index
    market.index = index

    overlapping = safe_beta(ticker, market.iloc[5:])
    assert overlapping == pytest.approx(beta(ticker.iloc[5:], market.iloc[5:]))
