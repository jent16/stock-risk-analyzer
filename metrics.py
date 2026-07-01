"""Risk metric calculations for stock return series."""

import numpy as np
import pandas as pd

MIN_TRADING_DAYS = 10
DEFAULT_RISK_FREE_RATE = 0.045


def var_95(ticker_returns: pd.Series) -> float:
    """Calculate historical Value at Risk at 95% confidence.

    Uses the historical simulation approach: the 5th percentile of daily
    returns represents the maximum expected daily loss at 95% confidence.

    Parameters
    ----------
    ticker_returns : pd.Series
        Daily percentage returns for a single ticker.

    Returns
    -------
    float
        VaR as a decimal (e.g., -0.03 for a 3% daily loss).
    """
    return np.percentile(ticker_returns, 5)


def max_drawdown(ticker_returns: pd.Series) -> float:
    """Calculate maximum drawdown from peak to trough.

    Tracks the cumulative return path and measures the largest percentage
    decline from any prior peak.

    Parameters
    ----------
    ticker_returns : pd.Series
        Daily percentage returns for a single ticker.

    Returns
    -------
    float
        Maximum drawdown as a decimal (negative value, e.g., -0.25 for 25%).
    """
    cumulative = (1 + ticker_returns).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    return drawdown.min()


def sharpe_ratio(
    ticker_returns: pd.Series, risk_free: float = DEFAULT_RISK_FREE_RATE
) -> float:
    """Calculate annualized Sharpe ratio.

    Measures excess return per unit of risk, annualized using 252 trading
    days per year.

    Parameters
    ----------
    ticker_returns : pd.Series
        Daily percentage returns for a single ticker.
    risk_free : float, optional
        Annual risk-free rate as a decimal (default 0.045 = 4.5%).

    Returns
    -------
    float
        Annualized Sharpe ratio.
    """
    excess = ticker_returns.mean() * 252 - risk_free
    return excess / (ticker_returns.std() * np.sqrt(252))


def beta(ticker_returns: pd.Series, market_returns: pd.Series) -> float:
    """Calculate beta relative to a market benchmark.

    Beta measures systematic risk as the ratio of covariance between the
    ticker and market returns to the variance of market returns. Both
    series should cover the same date range.

    Parameters
    ----------
    ticker_returns : pd.Series
        Daily percentage returns for a single ticker.
    market_returns : pd.Series
        Daily percentage returns for the market benchmark (e.g., SPY).

    Returns
    -------
    float
        Beta coefficient (1.0 means market-level volatility).
    """
    cov = np.cov(ticker_returns, market_returns)[0][1]
    var = np.var(market_returns)
    return cov / var


def safe_sharpe_ratio(
    ticker_returns: pd.Series, risk_free: float = DEFAULT_RISK_FREE_RATE
) -> float | None:
    """Calculate Sharpe ratio with guards against invalid inputs.

    Returns None when there is insufficient data or zero volatility.

    Parameters
    ----------
    ticker_returns : pd.Series
        Daily percentage returns for a single ticker.
    risk_free : float, optional
        Annual risk-free rate as a decimal.

    Returns
    -------
    float or None
        Annualized Sharpe ratio, or None if calculation is not possible.
    """
    if len(ticker_returns) < MIN_TRADING_DAYS:
        return None
    if ticker_returns.std() == 0:
        return None
    return sharpe_ratio(ticker_returns, risk_free)


def safe_beta(
    ticker_returns: pd.Series, market_returns: pd.Series
) -> float | None:
    """Calculate beta with guards against invalid inputs.

    Aligns return series on shared dates and returns None when there is
    insufficient overlap or zero market variance.

    Parameters
    ----------
    ticker_returns : pd.Series
        Daily percentage returns for a single ticker.
    market_returns : pd.Series
        Daily percentage returns for the market benchmark.

    Returns
    -------
    float or None
        Beta coefficient, or None if calculation is not possible.
    """
    aligned = pd.concat([ticker_returns, market_returns], axis=1).dropna()
    if len(aligned) < MIN_TRADING_DAYS:
        return None
    r = aligned.iloc[:, 0]
    market = aligned.iloc[:, 1]
    if np.var(market) == 0:
        return None
    return beta(r, market)


def portfolio_returns(
    returns: pd.DataFrame, weights: dict[str, float]
) -> pd.Series:
    """Compute daily weighted portfolio returns.

    Builds a single return series from per-ticker returns and allocation
    weights. Weights should be percentages that sum to 100.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily percentage returns with tickers as columns.
    weights : dict[str, float]
        Allocation per ticker as a percentage (e.g., {"AAPL": 40, "SPY": 60}).

    Returns
    -------
    pd.Series
        Daily portfolio percentage returns.
    """
    w = pd.Series({t: weights[t] / 100.0 for t in returns.columns if t in weights})
    w = w.reindex(returns.columns).fillna(0)
    return (returns * w).sum(axis=1)
