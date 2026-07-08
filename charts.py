"""Plotly chart builders for stock return analysis."""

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
    SECTOR_COMPARISON_COLORS,
    TICKER_COLOR_MAP,
    chart_layout_colors,
)
from metrics import drawdown_series

_layout = chart_layout_colors()
PAGE_BG = _layout["page_bg"]
TEXT_COLOR = _layout["text_color"]
GRID_COLOR = _layout["grid_color"]
MUTED_TEXT = _layout["muted_text"]

TICKER_COLORS: dict[str, str] = TICKER_COLOR_MAP
CUMULATIVE_COLOR_MAP = TICKER_COLORS
FALLBACK_COLORS = CHART_HOLDING_COLORS + [CHART_PORTFOLIO]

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
    "CUMULATIVE_COLOR_MAP",
    "FALLBACK_COLORS",
    "HEATMAP_SCALE",
    "PAGE_BG",
    "TICKER_COLORS",
    "comparison_legend_label",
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


def _line_color(name: str, index: int) -> str:
    """Return palette color for a ticker, with fallback for unknown symbols."""
    if name in TICKER_COLORS:
        return TICKER_COLORS[name]
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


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

    fig = px.line(
        long_df,
        x=date_col,
        y="growth",
        color="ticker",
        title="",
        color_discrete_map=CUMULATIVE_COLOR_MAP,
        line_dash="ticker",
        line_dash_map={"Portfolio": "dash"},
    )

    for i, trace in enumerate(fig.data):
        name = trace.name
        if name == "Portfolio":
            trace.line.width = 3
            trace.opacity = 1.0
        else:
            trace.line.width = 1.5
            trace.opacity = 0.85
        if name not in CUMULATIVE_COLOR_MAP:
            trace.line.color = FALLBACK_COLORS[i % len(FALLBACK_COLORS)]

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
    fig = go.Figure()
    for i, col in enumerate(rolling_vol.columns):
        color = _line_color(col, i)
        line_width = 3 if col == "Portfolio" else 1.5
        line_dash = "dash" if col == "Portfolio" else "solid"
        fig.add_trace(
            go.Scatter(
                x=rolling_vol.index,
                y=rolling_vol[col],
                name=col,
                line=dict(width=line_width, dash=line_dash, color=color),
                opacity=0.9,
            )
        )
    fig.update_xaxes(title_text="Date")
    return _base_layout(
        fig, "Rolling 30-Day Volatility (Annualized)", "Volatility"
    )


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
        title=dict(
            text="How Your Holdings Move Together",
            font=dict(color=TEXT_COLOR, size=16),
        ),
        height=400,
        margin=dict(l=40, r=20, t=50, b=40),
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
    colors = [
        TICKER_COLORS.get(label, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])
        for index, label in enumerate(labels)
    ]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                marker=dict(colors=colors),
                textinfo="label+percent",
                textfont=dict(color=TEXT_COLOR),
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
    fig.update_layout(
        height=max(280, 48 * len(sectors)),
        margin=dict(l=20, r=40, t=20, b=20),
        paper_bgcolor=PAGE_BG,
        plot_bgcolor=PAGE_BG,
        font_color=TEXT_COLOR,
        xaxis=dict(
            title="Weight %",
            gridcolor=GRID_COLOR,
            tickfont=dict(color=MUTED_TEXT),
            title_font=dict(color=MUTED_TEXT),
        ),
        yaxis=dict(tickfont=dict(color=MUTED_TEXT)),
    )
    return fig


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
