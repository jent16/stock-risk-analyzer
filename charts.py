"""Plotly chart builders for stock return analysis."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def cumulative_returns_chart(returns: pd.DataFrame) -> go.Figure:
    """Build a line chart of cumulative returns over time.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily percentage returns with tickers as columns.

    Returns
    -------
    plotly.graph_objects.Figure
        Line chart of cumulative return paths.
    """
    cumulative = (1 + returns).cumprod()
    return px.line(cumulative)


def rolling_volatility_chart(
    returns: pd.DataFrame, window: int = 30
) -> go.Figure | None:
    """Build a line chart of rolling annualized volatility.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily percentage returns with tickers as columns.
    window : int, optional
        Rolling window in trading days (default 30).

    Returns
    -------
    plotly.graph_objects.Figure or None
        Line chart of rolling volatility, or None if insufficient data.
    """
    if len(returns) < window:
        return None
    rolling_vol = returns.rolling(window).std() * np.sqrt(252)
    return px.line(rolling_vol)


def correlation_heatmap(returns: pd.DataFrame) -> go.Figure:
    """Build a correlation heatmap across tickers.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily percentage returns with tickers as columns.

    Returns
    -------
    plotly.graph_objects.Figure
        Heatmap of pairwise return correlations.
    """
    corr = returns.corr()
    return px.imshow(
        corr, color_continuous_scale="RdBu", zmin=-1, zmax=1
    )
