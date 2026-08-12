"""Tests for chart styling: dash patterns, series colors, and scales.

The existing dash test used two series, which is the one case where the bug
was invisible — px only hands out a second pattern once a third series exists.
These use four.
"""

import pandas as pd
import pytest

from charts import (
    HEATMAP_SCALE,
    allocation_pie_chart,
    contrast_ratio,
    correlation_heatmap,
    cumulative_returns_chart,
    position_price_chart,
    readable_text_color,
    rolling_volatility_chart,
    sector_exposure_chart,
    series_color_map,
)
from positions import price_levels
from theme import CHART_HOLDING_COLORS, CHART_PORTFOLIO, SURFACE_PAGE


def _returns(tickers, periods=40):
    index = pd.date_range("2024-01-01", periods=periods, freq="D")
    return pd.DataFrame(
        {
            ticker: [0.01, -0.02, 0.015, 0.0] * (periods // 4)
            for ticker in tickers
        },
        index=index,
    )


# --- dash patterns -------------------------------------------------------


def test_only_portfolio_is_dashed_with_many_series():
    """The regression: px assigned every ticker its own dash pattern."""
    returns = _returns(["AAPL", "SPY", "TSLA"])
    returns["Portfolio"] = 0.005

    fig = cumulative_returns_chart(returns)
    dashes = {trace.name: trace.line.dash for trace in fig.data}

    assert dashes["Portfolio"] == "dash"
    assert dashes["AAPL"] == "solid"
    assert dashes["SPY"] == "solid"
    assert dashes["TSLA"] == "solid"


def test_holdings_stay_solid_without_a_portfolio_series():
    fig = cumulative_returns_chart(_returns(["AAPL", "SPY", "TSLA", "NVDA"]))

    assert all(trace.line.dash == "solid" for trace in fig.data)


def test_portfolio_is_the_only_heavy_line():
    returns = _returns(["AAPL", "SPY", "TSLA"])
    returns["Portfolio"] = 0.005

    fig = cumulative_returns_chart(returns)
    widths = {trace.name: trace.line.width for trace in fig.data}

    assert widths["Portfolio"] == 3
    assert {widths[t] for t in ("AAPL", "SPY", "TSLA")} == {1.5}


# --- series colors -------------------------------------------------------


def test_series_colors_are_distinct():
    """The regression: five shades of one blue made series indistinguishable."""
    mapping = series_color_map(["AAPL", "SPY", "TSLA", "NVDA", "GOOGL"])

    assert len(set(mapping.values())) == 5


def test_portfolio_keeps_its_reserved_color():
    mapping = series_color_map(["AAPL", "Portfolio", "SPY"])

    assert mapping["Portfolio"] == CHART_PORTFOLIO
    assert CHART_PORTFOLIO not in (mapping["AAPL"], mapping["SPY"])


def test_portfolio_does_not_consume_a_holding_color():
    """Holdings must get the same colors whether or not a portfolio is present."""
    without = series_color_map(["AAPL", "SPY"])
    with_portfolio = series_color_map(["AAPL", "Portfolio", "SPY"])

    assert without["AAPL"] == with_portfolio["AAPL"]
    assert without["SPY"] == with_portfolio["SPY"]


def test_arbitrary_tickers_get_palette_colors():
    """Any symbol gets a color, not just ones that had hardcoded entries."""
    mapping = series_color_map(["ZZZZ", "QQQQ"])

    assert set(mapping.values()) <= set(CHART_HOLDING_COLORS)
    assert mapping["ZZZZ"] != mapping["QQQQ"]


def test_palette_wraps_beyond_its_length():
    names = [f"T{i}" for i in range(len(CHART_HOLDING_COLORS) + 2)]
    mapping = series_color_map(names)

    assert len(mapping) == len(names)
    assert mapping[names[0]] == mapping[names[len(CHART_HOLDING_COLORS)]]


def test_cumulative_chart_uses_distinct_colors():
    returns = _returns(["AAPL", "SPY", "TSLA"])
    returns["Portfolio"] = 0.005

    fig = cumulative_returns_chart(returns)
    colors = [trace.line.color for trace in fig.data]

    assert len(set(colors)) == len(colors)


def test_volatility_chart_uses_distinct_colors():
    fig = rolling_volatility_chart(_returns(["AAPL", "SPY", "TSLA"], 60), window=10)
    colors = [trace.line.color for trace in fig.data]

    assert len(set(colors)) == 3


# --- scales and layout ---------------------------------------------------


def test_heatmap_endpoints_are_distinct_hues():
    """The regression: both ends were blue, so the sign was unreadable."""
    low, mid, high = (stop[1] for stop in HEATMAP_SCALE)

    assert low != high
    assert mid not in (low, high)


def test_heatmap_midpoint_is_not_the_page_background():
    """Zero correlation must not vanish into the page."""
    _, mid, _ = (stop[1] for stop in HEATMAP_SCALE)

    assert mid.upper() != SURFACE_PAGE.upper()


def test_heatmap_spans_the_full_correlation_range():
    fig = correlation_heatmap(_returns(["AAPL", "SPY"]))

    assert fig.layout.coloraxis.cmin == -1
    assert fig.layout.coloraxis.cmax == 1


def test_sector_chart_leaves_room_for_outside_labels():
    """The regression: the widest bar's percentage clipped at the plot edge."""
    fig = sector_exposure_chart({"Technology": 60.0, "Bonds": 40.0})

    assert fig.layout.xaxis.range[1] > 60.0


def test_sector_chart_handles_a_single_sector():
    fig = sector_exposure_chart({"Technology": 100.0})

    assert fig is not None
    assert fig.layout.xaxis.range[1] > 100.0


# --- label contrast ------------------------------------------------------


def test_contrast_ratio_bounds():
    assert contrast_ratio("#FFFFFF", "#000000") == pytest.approx(21.0, abs=0.01)
    assert contrast_ratio("#4B8BF4", "#4B8BF4") == pytest.approx(1.0)


@pytest.mark.parametrize("color", CHART_HOLDING_COLORS + [CHART_PORTFOLIO])
def test_every_palette_color_gets_a_legible_label(color):
    """A brighter palette must not leave labels washed out on light slices."""
    ratio = contrast_ratio(readable_text_color(color), color)

    assert ratio >= 3.0, f"{color} label contrast is only {ratio:.2f}:1"


def test_pie_labels_are_colored_per_slice():
    fig = allocation_pie_chart({"AAPL": 25.0, "GOOGL": 25.0, "NVDA": 50.0})
    label_colors = fig.data[0].textfont.color

    assert isinstance(label_colors, (list, tuple))
    assert len(label_colors) == 3


# --- position price chart ------------------------------------------------


def test_position_price_chart_draws_reference_levels():
    close = pd.Series(
        [100.0, 120.0, 90.0, 110.0],
        index=pd.date_range("2025-01-01", periods=4, freq="B"),
    )
    fig = position_price_chart(close, price_levels(close))
    line_ys = {shape.y0 for shape in fig.layout.shapes}

    assert 120.0 in line_ys, "period high missing"
    assert 90.0 in line_ys, "period low missing"


def test_position_price_chart_marks_cost_basis():
    close = pd.Series(
        [100.0, 110.0],
        index=pd.date_range("2025-01-01", periods=2, freq="B"),
    )
    fig = position_price_chart(close, price_levels(close), avg_cost=95.0)

    assert 95.0 in {shape.y0 for shape in fig.layout.shapes}


def test_position_price_chart_omits_cost_basis_when_absent():
    close = pd.Series(
        [100.0, 110.0],
        index=pd.date_range("2025-01-01", periods=2, freq="B"),
    )
    with_cost = position_price_chart(close, price_levels(close), avg_cost=95.0)
    without = position_price_chart(close, price_levels(close))

    assert len(without.layout.shapes) == len(with_cost.layout.shapes) - 1


def test_position_price_chart_none_for_empty_series():
    assert position_price_chart(pd.Series(dtype=float), None) is None


def test_charts_omit_titles_duplicated_by_section_headers():
    """Section headers already name these; the figure repeating it is noise."""
    volatility = rolling_volatility_chart(_returns(["AAPL"], 60), window=10)
    heatmap = correlation_heatmap(_returns(["AAPL", "SPY"]))

    assert not volatility.layout.title.text
    assert not heatmap.layout.title.text
