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

    Covariance and variance both use the sample estimator (ddof=1) so the
    ratio is unbiased; mixing estimators scales beta by (n-1)/n.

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
    var = np.var(market_returns, ddof=1)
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


def drawdown_series(ticker_returns: pd.Series) -> pd.Series:
    """Return the underwater drawdown path as a negative percentage series."""
    cumulative = (1 + ticker_returns).cumprod()
    peak = cumulative.cummax()
    return (cumulative - peak) / peak


def annualized_return(ticker_returns: pd.Series) -> float:
    """Annualize total return over the sample period."""
    if ticker_returns.empty:
        return 0.0
    cumulative = (1 + ticker_returns).cumprod()
    total_return = float(cumulative.iloc[-1] - 1)
    periods = len(ticker_returns)
    return float((1 + total_return) ** (252 / periods) - 1)


def annualized_volatility(ticker_returns: pd.Series) -> float:
    """Annualize daily return volatility."""
    if ticker_returns.empty:
        return 0.0
    return float(ticker_returns.std() * np.sqrt(252))


def downside_deviation(ticker_returns: pd.Series) -> float:
    """Annualized root-mean-square of returns below zero.

    Squares only the losing days but averages over *every* period, which is
    what makes this a deviation about zero rather than the standard deviation
    of the losses alone. Averaging over the losing days only would divide by a
    smaller count and measure spread around the mean loss, inflating Sortino.
    """
    if ticker_returns.empty:
        return 0.0
    losses = ticker_returns.clip(upper=0)
    return float(np.sqrt((losses**2).mean()) * np.sqrt(252))


def sortino_ratio(
    ticker_returns: pd.Series, risk_free: float = DEFAULT_RISK_FREE_RATE
) -> float:
    """Calculate annualized Sortino ratio using downside deviation."""
    deviation = downside_deviation(ticker_returns)
    if deviation == 0:
        return float("nan")
    excess = ticker_returns.mean() * 252 - risk_free
    return float(excess / deviation)


def safe_sortino_ratio(
    ticker_returns: pd.Series, risk_free: float = DEFAULT_RISK_FREE_RATE
) -> float | None:
    """Calculate Sortino ratio with guards against invalid inputs."""
    if len(ticker_returns) < MIN_TRADING_DAYS:
        return None
    value = sortino_ratio(ticker_returns, risk_free)
    if value is None or np.isnan(value):
        return None
    return value


def tracking_error(
    portfolio: pd.Series, benchmark: pd.Series
) -> float | None:
    """Annualized standard deviation of active returns."""
    aligned = pd.concat([portfolio, benchmark], axis=1).dropna()
    if len(aligned) < MIN_TRADING_DAYS:
        return None
    active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    if active.std() == 0:
        return 0.0
    return float(active.std() * np.sqrt(252))


def excess_return_vs_benchmark(
    portfolio: pd.Series, benchmark: pd.Series
) -> float | None:
    """Annualized return difference between portfolio and benchmark."""
    if len(portfolio) < MIN_TRADING_DAYS or len(benchmark) < MIN_TRADING_DAYS:
        return None
    return annualized_return(portfolio) - annualized_return(benchmark)
