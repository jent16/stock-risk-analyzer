"""Tests for concentration warning helpers."""

from ui import concentration_warnings


def test_concentration_warnings_single_holding():
    warnings = concentration_warnings({"AAPL": 60.0, "MSFT": 40.0})
    assert any("AAPL" in message for message in warnings)


def test_concentration_warnings_top_three():
    warnings = concentration_warnings(
        {"A": 30.0, "B": 30.0, "C": 20.0, "D": 20.0},
        top3_threshold=70.0,
    )
    assert any("Top 3" in message for message in warnings)


def test_concentration_warnings_balanced_portfolio():
    warnings = concentration_warnings(
        {"A": 25.0, "B": 25.0, "C": 25.0, "D": 25.0}
    )
    assert warnings == []
