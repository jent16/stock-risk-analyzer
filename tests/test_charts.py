"""Tests for chart builders."""

import pandas as pd

from charts import (
    COMPARISON_BENCHMARKS,
    allocation_pie_chart,
    comparison_legend_label,
    cumulative_returns_chart,
    drawdown_chart,
)


def test_comparison_legend_label():
    assert comparison_legend_label("XLK") == "XLK — Technology"
    assert comparison_legend_label("SPY") == "SPY — S&P 500"


def test_cumulative_returns_chart_primary_only():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    returns = pd.DataFrame(
        {
            "AAPL": [0.01, -0.02, 0.01, 0.0, 0.02],
            "Portfolio": [0.005, -0.01, 0.008, 0.001, 0.015],
        },
        index=dates,
    )

    fig = cumulative_returns_chart(returns)
    assert len(fig.data) == 2

    portfolio_trace = next(t for t in fig.data if t.name == "Portfolio")
    aapl_trace = next(t for t in fig.data if t.name == "AAPL")

    assert portfolio_trace.line.width == 3
    assert portfolio_trace.line.dash == "dash"
    assert aapl_trace.line.width == 1.5
    assert aapl_trace.line.dash != "dash"


def test_cumulative_returns_chart_with_comparisons():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    returns = pd.DataFrame(
        {"AAPL": [0.01, -0.02, 0.01, 0.0, 0.02]},
        index=dates,
    )
    comparisons = pd.DataFrame(
        {
            "SPY": [0.008, -0.015, 0.005, 0.002, 0.01],
            "XLK": [0.012, -0.01, 0.006, -0.001, 0.012],
        },
        index=dates,
    )

    fig = cumulative_returns_chart(returns, comparisons)
    assert len(fig.data) == 3

    primary = fig.data[0]
    assert primary.name == "AAPL"
    assert primary.line.width == 1.5

    comparison_names = {trace.name for trace in fig.data[1:]}
    assert comparison_names == {
        comparison_legend_label("SPY"),
        comparison_legend_label("XLK"),
    }

    for trace in fig.data[1:]:
        assert trace.line.width == 1
        assert trace.line.dash == "dash"
        assert trace.opacity == 0.65


def test_comparison_benchmark_color_assignment():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    returns = pd.DataFrame({"AAPL": [0.01, 0.02, -0.01]}, index=dates)
    comparisons = pd.DataFrame(
        {ticker: [0.005, 0.01, -0.005] for ticker in COMPARISON_BENCHMARKS},
        index=dates,
    )

    fig = cumulative_returns_chart(returns, comparisons)
    benchmark_traces = [
        trace
        for trace in fig.data
        if trace.name.startswith("SPY")
        or trace.name.startswith("QQQ")
        or trace.name.startswith("DIA")
        or trace.name.startswith("IWM")
    ]
    assert len(benchmark_traces) == len(COMPARISON_BENCHMARKS)


def test_allocation_pie_chart():
    fig = allocation_pie_chart({"AAPL": 60.0, "MSFT": 40.0})
    assert fig is not None
    assert len(fig.data) == 1


def test_drawdown_chart_portfolio_and_benchmark():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    portfolio = pd.Series([0.01, -0.02, 0.01, 0.0, 0.02, -0.01, 0.01, 0.0, -0.02, 0.01], index=dates)
    benchmark = pd.Series([0.005, -0.01, 0.005, 0.0, 0.01, -0.005, 0.005, 0.0, -0.01, 0.005], index=dates)
    fig = drawdown_chart(
        pd.DataFrame({"Portfolio": portfolio}),
        benchmark_returns=benchmark,
        benchmark_label="SPY",
    )
    assert fig is not None
    assert len(fig.data) == 2
