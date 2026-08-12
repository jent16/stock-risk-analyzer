"""Plotly chart builders for stock return analysis."""

from collections.abc import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from theme import (
    BENCHMARK_COMPARISON_COLORS,
    CHART_HOLDING_COLORS,
    CHART_PORTFOLIO,
    HEATMAP_HIGH,
    HEATMAP_LOW,
    HEATMAP_MID,
    PORTFOLIO_SERIES,
    SECTOR_COMPARISON_COLORS,
    chart_layout_colors,
)
from metrics import drawdown_series
from positions import MA_LONG, MA_SHORT

_layout = chart_layout_colors()
PAGE_BG = _layout["page_bg"]
TEXT_COLOR = _layout["text_color"]
GRID_COLOR = _layout["grid_color"]
MUTED_TEXT = _layout["muted_text"]

# Labels drawn on top of a filled mark, not on the page.
LABEL_ON_DARK = TEXT_COLOR
LABEL_ON_LIGHT = PAGE_BG

# Cost basis is the one level the user supplied, so it gets its own color
# rather than blending into the derived reference lines.
COST_BASIS_LINE = "#E8B86A"

HEATMAP_SCALE = [
    [0.0, HEATMAP_LOW],
    [0.5, HEATMAP_MID],
    [1.0, HEATMAP_HIGH],
]

COMPARISON_SECTOR_ETFS: dict[str, str] = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLE": "Energy",
    "XLV": "Healthcare",
    "XLI": "Industrials",
    "XLC": "Communications",
    "XLP": "Consumer Staples",
    "XLY": "Consumer Discretionary",
    "XLRE": "Real Estate",
    "XLB": "Materials",
    "XLU": "Utilities",
}

COMPARISON_BENCHMARKS: dict[str, str] = {
    "SPY": "S&P 500",
    "QQQ": "Nasdaq 100",
    "DIA": "Dow Jones",
    "IWM": "Russell 2000",
}

COMPARISON_OPTIONS: dict[str, str] = {
    **COMPARISON_SECTOR_ETFS,
    **COMPARISON_BENCHMARKS,
}

__all__ = [
    "COMPARISON_BENCHMARKS",
    "COMPARISON_OPTIONS",
    "COMPARISON_SECTOR_ETFS",
    "HEATMAP_SCALE",
    "PAGE_BG",
    "comparison_legend_label",
    "position_price_chart",
    "readable_text_color",
    "series_color_map",
    "correlation_heatmap",
    "cumulative_returns_chart",
    "allocation_pie_chart",
    "drawdown_chart",
    "rolling_volatility_chart",
    "sector_exposure_chart",
]


def comparison_legend_label(ticker: str) -> str:
    """Return a legend label with ticker and full comparison name."""
    return f"{ticker} — {COMPARISON_OPTIONS[ticker]}"


def _comparison_color(ticker: str, index: int) -> str:
    """Return a muted comparison line color for benchmarks or sector ETFs."""
    if ticker in COMPARISON_BENCHMARKS:
        return BENCHMARK_COMPARISON_COLORS[
            index % len(BENCHMARK_COMPARISON_COLORS)
        ]
    return SECTOR_COMPARISON_COLORS[index % len(SECTOR_COMPARISON_COLORS)]


def _relative_luminance(color: str) -> float:
    """sRGB relative luminance, per the WCAG definition."""

    def channel(value: float) -> float:
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    r, g, b = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast_ratio(foreground: str, background: str) -> float:
    """WCAG contrast ratio between two hex colors, from 1:1 to 21:1."""
    a = _relative_luminance(foreground)
    b = _relative_luminance(background)
    lighter, darker = max(a, b), min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


def readable_text_color(background: str) -> str:
    """Pick the label color with the better contrast against `background`.

    The holding palette spans dark blues to light limes, so no single label
    color stays legible across it. Comparing measured contrast beats a
    luminance threshold, which mislabels midtones like cyan where white is
    only about 2:1.
    """
    if contrast_ratio(LABEL_ON_LIGHT, background) >= contrast_ratio(
        LABEL_ON_DARK, background
    ):
        return LABEL_ON_LIGHT
    return LABEL_ON_DARK


def series_color_map(names: Iterable[str]) -> dict[str, str]:
    """Assign each series a distinct palette color, in order.

    The portfolio aggregate takes a reserved color and is skipped when handing
    out holding colors, so adding or removing a holding never recolors it.
    Positional assignment means any ticker gets a usable color, not just the
    handful that once had hardcoded entries.
    """
    mapping: dict[str, str] = {}
    holding_index = 0
    for name in names:
        if name == PORTFOLIO_SERIES:
            mapping[name] = CHART_PORTFOLIO
            continue
        mapping[name] = CHART_HOLDING_COLORS[
            holding_index % len(CHART_HOLDING_COLORS)
        ]
        holding_index += 1
    return mapping


def _base_layout(
    fig: go.Figure, title: str, y_title: str, height: int = 400
) -> go.Figure:
    """Apply consistent layout styling to a figure."""
    top_margin = 30 if not title else 50
    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT_COLOR, size=16)),
        height=height,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=top_margin, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=MUTED_TEXT),
        ),
        paper_bgcolor=PAGE_BG,
        plot_bgcolor=PAGE_BG,
        font_color=TEXT_COLOR,
    )
    fig.update_yaxes(
        title_text=y_title,
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=MUTED_TEXT),
        title_font=dict(color=MUTED_TEXT),
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        tickfont=dict(color=MUTED_TEXT),
        title_font=dict(color=MUTED_TEXT),
    )
    return fig


def cumulative_returns_chart(
    returns: pd.DataFrame,
    comparison_returns: pd.DataFrame | None = None,
) -> go.Figure:
    """Build a line chart of cumulative returns over time."""
    cumulative = (1 + returns).cumprod()
    long_df = cumulative.reset_index()
    date_col = long_df.columns[0]
    long_df = long_df.melt(
        id_vars=date_col,
        var_name="ticker",
        value_name="growth",
    )

    # Dash is set per trace below, not via px's line_dash. Passing line_dash a
    # column makes px give *every* series its own pattern, so nothing renders
    # solid and the portfolio stops standing out.
    fig = px.line(
        long_df,
        x=date_col,
        y="growth",
        color="ticker",
        title="",
        color_discrete_map=series_color_map(cumulative.columns),
    )

    for trace in fig.data:
        if trace.name == PORTFOLIO_SERIES:
            trace.line.width = 3
            trace.line.dash = "dash"
            trace.opacity = 1.0
        else:
            trace.line.width = 1.5
            trace.line.dash = "solid"
            trace.opacity = 0.85

    if comparison_returns is not None and not comparison_returns.empty:
        comparison_cumulative = (1 + comparison_returns).cumprod()
        for i, ticker in enumerate(comparison_cumulative.columns):
            series = comparison_cumulative[ticker].dropna()
            if series.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=series.index,
                    y=series.values,
                    name=comparison_legend_label(ticker),
                    mode="lines",
                    line=dict(
                        width=1,
                        dash="dash",
                        color=_comparison_color(ticker, i),
                    ),
                    opacity=0.65,
                    hovertemplate=(
                        f"{comparison_legend_label(ticker)}<br>"
                        "%{x}<br>"
                        "Growth: %{y:.3f}<extra></extra>"
                    ),
                )
            )

    fig.update_xaxes(title_text="Date")
    return _base_layout(fig, "", "Growth of $1")


def rolling_volatility_chart(
    returns: pd.DataFrame, window: int = 30
) -> go.Figure | None:
    """Build a line chart of rolling annualized volatility."""
    if len(returns) < window:
        return None
    rolling_vol = returns.rolling(window).std() * np.sqrt(252)
    colors = series_color_map(rolling_vol.columns)
    fig = go.Figure()
    for col in rolling_vol.columns:
        is_portfolio = col == PORTFOLIO_SERIES
        fig.add_trace(
            go.Scatter(
                x=rolling_vol.index,
                y=rolling_vol[col],
                name=col,
                line=dict(
                    width=3 if is_portfolio else 1.5,
                    dash="dash" if is_portfolio else "solid",
                    color=colors[col],
                ),
                opacity=0.9,
            )
        )
    fig.update_xaxes(title_text="Date")
    return _base_layout(fig, "", "Volatility")


def correlation_heatmap(returns: pd.DataFrame) -> go.Figure:
    """Build a correlation heatmap across tickers."""
    corr = returns.corr()
    fig = px.imshow(
        corr,
        color_continuous_scale=HEATMAP_SCALE,
        zmin=-1,
        zmax=1,
        text_auto=".2f",
        aspect="auto",
    )
    fig.update_layout(
        height=400,
        margin=dict(l=40, r=20, t=30, b=40),
        xaxis=dict(side="bottom", tickfont=dict(color=MUTED_TEXT)),
        yaxis=dict(tickfont=dict(color=MUTED_TEXT)),
        paper_bgcolor=PAGE_BG,
        plot_bgcolor=PAGE_BG,
        font_color=TEXT_COLOR,
        coloraxis_colorbar=dict(
            tickfont=dict(color=MUTED_TEXT),
            title_font=dict(color=MUTED_TEXT),
        ),
    )
    return fig


def allocation_pie_chart(weights: dict[str, float]) -> go.Figure | None:
    """Build a pie chart of portfolio allocation by ticker."""
    if not weights:
        return None

    labels = list(weights.keys())
    values = [weights[label] for label in labels]
    color_map = series_color_map(labels)
    colors = [color_map[label] for label in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                marker=dict(colors=colors),
                textinfo="label+percent",
                textfont=dict(color=[readable_text_color(c) for c in colors]),
            )
        ]
    )
    fig.update_layout(
        height=360,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAGE_BG,
        plot_bgcolor=PAGE_BG,
        font_color=TEXT_COLOR,
        showlegend=False,
    )
    return fig


def sector_exposure_chart(sector_allocations: dict[str, float]) -> go.Figure | None:
    """Build a horizontal bar chart of sector allocation weights."""
    if not sector_allocations:
        return None

    sectors = list(sector_allocations.keys())
    values = [sector_allocations[sector] for sector in sectors]
    colors = [
        SECTOR_COMPARISON_COLORS[index % len(SECTOR_COMPARISON_COLORS)]
        for index in range(len(sectors))
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=sectors,
                orientation="h",
                marker=dict(color=colors),
                text=[f"{value:.1f}%" for value in values],
                textposition="outside",
            )
        ]
    )
    # Outside labels are drawn past the bar end, so the x-axis needs headroom
    # or the widest bar's percentage is clipped at the plot edge.
    axis_max = max(values) * 1.18 if values else 1.0

    fig.update_layout(
        height=max(280, 48 * len(sectors)),
        margin=dict(l=20, r=60, t=20, b=20),
        paper_bgcolor=PAGE_BG,
        plot_bgcolor=PAGE_BG,
        font_color=TEXT_COLOR,
        xaxis=dict(
            title="Weight %",
            range=[0, axis_max],
            gridcolor=GRID_COLOR,
            tickfont=dict(color=MUTED_TEXT),
            title_font=dict(color=MUTED_TEXT),
        ),
        yaxis=dict(tickfont=dict(color=MUTED_TEXT)),
    )
    return fig


def position_price_chart(
    close: pd.Series,
    levels,
    color: str = CHART_PORTFOLIO,
    avg_cost: float | None = None,
) -> go.Figure | None:
    """Price history for one holding with its reference levels drawn on top.

    Levels are horizontal lines rather than a legend entry each: the point is
    where price sits relative to them, which is read off the y-axis.
    """
    series = close.dropna()
    if series.empty:
        return None

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series.values,
            name="Price",
            mode="lines",
            line=dict(width=2, color=color),
            hovertemplate="%{x|%b %d, %Y}<br>$%{y:,.2f}<extra></extra>",
        )
    )

    if levels is not None:
        for value, label, dash in (
            (levels.period_high, "Period high", "dot"),
            (levels.period_low, "Period low", "dot"),
            (levels.ma_short, f"{MA_SHORT}-day avg", "dash"),
            (levels.ma_long, f"{MA_LONG}-day avg", "dash"),
        ):
            if value is None:
                continue
            fig.add_hline(
                y=value,
                line=dict(color=MUTED_TEXT, width=1, dash=dash),
                annotation_text=f"{label} ${value:,.2f}",
                annotation_position="top left",
                annotation_font=dict(color=MUTED_TEXT, size=10),
            )

    if avg_cost is not None and avg_cost > 0:
        fig.add_hline(
            y=avg_cost,
            line=dict(color=COST_BASIS_LINE, width=1.5, dash="solid"),
            annotation_text=f"Avg cost ${avg_cost:,.2f}",
            annotation_position="bottom left",
            annotation_font=dict(color=COST_BASIS_LINE, size=10),
        )

    fig.update_xaxes(title_text="Date")
    return _base_layout(fig, "", "Price ($)", height=320)


def drawdown_chart(
    returns: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
    benchmark_label: str = "Benchmark",
) -> go.Figure | None:
    """Build an underwater drawdown chart for portfolio and optional benchmark."""
    if returns.empty:
        return None

    fig = go.Figure()
    plotted = False

    if "Portfolio" in returns.columns:
        portfolio_dd = drawdown_series(returns["Portfolio"]) * 100
        fig.add_trace(
            go.Scatter(
                x=portfolio_dd.index,
                y=portfolio_dd.values,
                name="Portfolio",
                mode="lines",
                line=dict(width=2.5, color=CHART_PORTFOLIO),
            )
        )
        plotted = True

    if benchmark_returns is not None and not benchmark_returns.empty:
        benchmark_dd = drawdown_series(benchmark_returns.dropna()) * 100
        fig.add_trace(
            go.Scatter(
                x=benchmark_dd.index,
                y=benchmark_dd.values,
                name=benchmark_label,
                mode="lines",
                line=dict(width=1.5, dash="dash", color=MUTED_TEXT),
                opacity=0.8,
            )
        )
        plotted = True

    if not plotted:
        return None

    fig.update_xaxes(title_text="Date")
    return _base_layout(fig, "", "Drawdown %")
