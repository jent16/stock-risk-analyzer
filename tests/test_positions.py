"""Tests for per-holding position analysis."""

import numpy as np
import pandas as pd
import pytest

from positions import (
    Position,
    PositionPnL,
    build_positions,
    classify_risk_share,
    position_pnl,
    price_levels,
    risk_contributions,
)


def _returns_frame(spec, periods=60):
    """Build a returns frame from {ticker: (mean, scale, seed)}."""
    index = pd.date_range("2025-01-01", periods=periods, freq="B")
    data = {}
    for ticker, (mean, scale, seed) in spec.items():
        rng = np.random.default_rng(seed)
        data[ticker] = rng.normal(mean, scale, periods)
    return pd.DataFrame(data, index=index)


def _close_frame(spec, periods=60):
    index = pd.date_range("2025-01-01", periods=periods, freq="B")
    return pd.DataFrame(
        {t: np.linspace(start, end, periods) for t, (start, end) in spec.items()},
        index=index,
    )


# --- risk contributions --------------------------------------------------


def test_risk_contributions_sum_to_one_hundred():
    returns = _returns_frame({"A": (0.0, 0.02, 1), "B": (0.0, 0.01, 2)})
    contributions = risk_contributions(returns, {"A": 50.0, "B": 50.0})

    assert sum(contributions.values()) == pytest.approx(100.0)


def test_volatile_holding_contributes_more_risk_than_its_weight():
    """The point of the metric: equal weights, unequal risk."""
    returns = _returns_frame({"CALM": (0.0, 0.004, 3), "WILD": (0.0, 0.04, 4)})
    contributions = risk_contributions(returns, {"CALM": 50.0, "WILD": 50.0})

    assert contributions["WILD"] > 90.0
    assert contributions["CALM"] < 10.0


def test_single_holding_carries_all_risk():
    returns = _returns_frame({"A": (0.0, 0.02, 5)})
    assert risk_contributions(returns, {"A": 100.0})["A"] == pytest.approx(100.0)


def test_zero_weight_holding_contributes_no_risk():
    returns = _returns_frame({"A": (0.0, 0.02, 6), "B": (0.0, 0.02, 7)})
    contributions = risk_contributions(returns, {"A": 100.0, "B": 0.0})

    assert contributions["B"] == pytest.approx(0.0)


def test_risk_contributions_ignore_tickers_without_returns():
    returns = _returns_frame({"A": (0.0, 0.02, 8)})
    contributions = risk_contributions(returns, {"A": 60.0, "MISSING": 40.0})

    assert set(contributions) == {"A"}


def test_flat_returns_fall_back_to_weights():
    """A degenerate covariance carries no signal; do not invent one."""
    flat = pd.DataFrame({"A": [0.0] * 20, "B": [0.0] * 20})
    contributions = risk_contributions(flat, {"A": 70.0, "B": 30.0})

    assert contributions["A"] == pytest.approx(70.0)
    assert contributions["B"] == pytest.approx(30.0)


def test_risk_contributions_empty_without_weights():
    returns = _returns_frame({"A": (0.0, 0.02, 9)})
    assert risk_contributions(returns, {}) == {}


# --- risk share classification -------------------------------------------


def test_risk_share_flags_disproportionate_risk():
    assert classify_risk_share(40.0, 20.0) == "bad"


def test_risk_share_credits_low_risk_holdings():
    assert classify_risk_share(5.0, 20.0) == "good"


def test_risk_share_neutral_when_proportional():
    assert classify_risk_share(20.0, 20.0) == "neutral"


def test_risk_share_neutral_without_a_risk_figure():
    assert classify_risk_share(None, 20.0) == "neutral"


def test_risk_share_neutral_at_zero_weight():
    assert classify_risk_share(0.0, 0.0) == "neutral"


# --- price levels --------------------------------------------------------


def test_price_levels_from_rising_series():
    close = pd.Series([100.0, 110.0, 90.0, 120.0])
    levels = price_levels(close)

    assert levels.current == 120.0
    assert levels.period_high == 120.0
    assert levels.period_low == 90.0
    assert levels.range_position == pytest.approx(1.0)
    assert levels.pct_from_high == pytest.approx(0.0)
    assert levels.pct_above_low == pytest.approx(120 / 90 - 1)


def test_price_levels_midrange_position():
    levels = price_levels(pd.Series([100.0, 200.0, 150.0]))
    assert levels.range_position == pytest.approx(0.5)


def test_moving_averages_need_enough_history():
    short = price_levels(pd.Series(np.linspace(100, 120, 30)))
    assert short.ma_short is None
    assert short.ma_long is None

    long = price_levels(pd.Series(np.linspace(100, 120, 250)))
    assert long.ma_short is not None
    assert long.ma_long is not None


def test_price_levels_none_for_empty_series():
    assert price_levels(pd.Series(dtype=float)) is None
    assert price_levels(pd.Series([np.nan, np.nan])) is None


def test_flat_series_sits_at_top_of_its_range():
    levels = price_levels(pd.Series([50.0, 50.0, 50.0]))
    assert levels.range_position == 1.0


# --- position P&L --------------------------------------------------------


def test_pnl_gain():
    pnl = position_pnl(current_price=150.0, shares=10.0, avg_cost=100.0)

    assert pnl.known
    assert pnl.cost_basis == pytest.approx(1000.0)
    assert pnl.market_value == pytest.approx(1500.0)
    assert pnl.gain_amount == pytest.approx(500.0)
    assert pnl.gain_pct == pytest.approx(0.5)


def test_pnl_loss_is_negative():
    pnl = position_pnl(current_price=80.0, shares=5.0, avg_cost=100.0)

    assert pnl.gain_amount == pytest.approx(-100.0)
    assert pnl.gain_pct == pytest.approx(-0.2)


def test_pnl_unknown_without_cost_basis():
    """Missing input must read as unknown, never as a zero gain."""
    assert not position_pnl(150.0, None, None).known
    assert not position_pnl(150.0, 10.0, None).known
    assert not position_pnl(150.0, None, 100.0).known
    assert position_pnl(150.0, 10.0, None).gain_amount is None


def test_pnl_unknown_for_nonpositive_inputs():
    assert not position_pnl(150.0, 0.0, 100.0).known
    assert not position_pnl(150.0, 10.0, 0.0).known
    assert not position_pnl(None, 10.0, 100.0).known


def test_pnl_retains_inputs_even_when_unknown():
    pnl = position_pnl(None, 10.0, 100.0)
    assert pnl.shares == 10.0
    assert pnl.avg_cost == 100.0


# --- build_positions -----------------------------------------------------


def test_positions_are_ordered_by_weight():
    returns = _returns_frame(
        {"A": (0.0, 0.02, 10), "B": (0.0, 0.02, 11), "C": (0.0, 0.02, 12)}
    )
    close = _close_frame({"A": (100, 110), "B": (50, 55), "C": (20, 25)})

    positions = build_positions(
        returns, close, {"A": 20.0, "B": 50.0, "C": 30.0}, "SPY"
    )

    assert [p.ticker for p in positions] == ["B", "C", "A"]


def test_position_carries_price_weight_and_risk():
    returns = _returns_frame({"A": (0.0, 0.02, 13), "B": (0.0, 0.02, 14)})
    close = _close_frame({"A": (100, 150), "B": (40, 60)})

    positions = build_positions(returns, close, {"A": 60.0, "B": 40.0}, "SPY")
    a = next(p for p in positions if p.ticker == "A")

    assert a.weight_pct == 60.0
    assert a.levels.current == pytest.approx(150.0)
    assert a.risk_pct is not None
    assert a.metrics["var"] is not None


def test_position_pnl_uses_supplied_cost_basis():
    returns = _returns_frame({"A": (0.0, 0.02, 15)})
    close = _close_frame({"A": (100, 200)})

    positions = build_positions(
        returns,
        close,
        {"A": 100.0},
        "SPY",
        cost_basis={"A": {"shares": 3.0, "avg_cost": 100.0}},
    )

    assert positions[0].pnl.gain_pct == pytest.approx(1.0)
    assert positions[0].pnl.gain_amount == pytest.approx(300.0)


def test_position_pnl_unknown_without_cost_basis_entry():
    returns = _returns_frame({"A": (0.0, 0.02, 16)})
    close = _close_frame({"A": (100, 200)})

    positions = build_positions(returns, close, {"A": 100.0}, "SPY")

    assert not positions[0].pnl.known


def test_benchmark_holding_gets_no_self_beta():
    """Beta of SPY against SPY is 1.0 by construction and not worth showing."""
    returns = _returns_frame({"SPY": (0.0, 0.01, 17), "A": (0.0, 0.02, 18)})
    close = _close_frame({"SPY": (400, 420), "A": (100, 110)})

    positions = build_positions(
        returns, close, {"SPY": 50.0, "A": 50.0}, "SPY"
    )
    spy = next(p for p in positions if p.ticker == "SPY")
    other = next(p for p in positions if p.ticker == "A")

    assert spy.metrics["beta"] is None
    assert other.metrics["beta"] is not None


def test_holding_without_returns_is_skipped():
    returns = _returns_frame({"A": (0.0, 0.02, 19)})
    close = _close_frame({"A": (100, 110)})

    positions = build_positions(
        returns, close, {"A": 50.0, "GHOST": 50.0}, "SPY"
    )

    assert [p.ticker for p in positions] == ["A"]


def test_metrics_are_none_with_too_little_history():
    returns = _returns_frame({"A": (0.0, 0.02, 20)}, periods=5)
    close = _close_frame({"A": (100, 110)}, periods=5)

    positions = build_positions(returns, close, {"A": 100.0}, "SPY")

    assert positions[0].metrics["sharpe"] is None
    assert positions[0].metrics["var"] is None


def test_risk_share_reflects_contribution_versus_weight():
    returns = _returns_frame({"CALM": (0.0, 0.004, 21), "WILD": (0.0, 0.04, 22)})
    close = _close_frame({"CALM": (100, 101), "WILD": (100, 130)})

    positions = build_positions(
        returns, close, {"CALM": 50.0, "WILD": 50.0}, "SPY"
    )

    assert next(p for p in positions if p.ticker == "WILD").risk_share == "bad"
    assert next(p for p in positions if p.ticker == "CALM").risk_share == "good"
