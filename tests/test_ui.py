"""Tests for UI classification helpers."""

from ui import classify_metric, format_metric_value


def test_classify_sharpe_good():
    assert classify_metric("sharpe", 1.5) == "good"


def test_classify_sharpe_bad():
    assert classify_metric("sharpe", 0.2) == "bad"


def test_classify_var_good():
    assert classify_metric("var", -0.01) == "good"


def test_classify_var_bad():
    assert classify_metric("var", -0.05) == "bad"


def test_format_var_percent():
    assert format_metric_value("var", -0.03) == "-3.00%"
