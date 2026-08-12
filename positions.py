"""Per-holding analysis: price levels, risk contribution, and position P&L.

Nothing here imports Streamlit. A Position is built from data the app already
has (close prices, daily returns, weights) plus optional cost-basis input.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from metrics import (
    MIN_TRADING_DAYS,
    annualized_return,
    annualized_volatility,
    max_drawdown,
    safe_beta,
    safe_sharpe_ratio,
    safe_sortino_ratio,
    var_95,
)

RiskShare = Literal["good", "neutral", "bad"]

MA_SHORT = 50
MA_LONG = 200

# A holding is flagged when its share of portfolio risk runs well ahead of its
# share of capital, and credited when it runs well behind. The band around 1.0
# is wide enough that ordinary estimation noise does not trip it.
RISK_SHARE_HIGH = 1.25
RISK_SHARE_LOW = 0.80

__all__ = [
    "MA_LONG",
    "MA_SHORT",
    "Position",
    "PositionPnL",
    "PriceLevels",
    "build_positions",
    "classify_risk_share",
    "position_pnl",
    "price_levels",
    "risk_contributions",
]


@dataclass(frozen=True)
class PriceLevels:
    """Reference prices for a single holding over the analysis window."""

    current: float
    period_high: float
    period_low: float
    ma_short: float | None
    ma_long: float | None

    @property
    def pct_from_high(self) -> float:
        """Negative when below the period high."""
        if self.period_high <= 0:
            return 0.0
        return self.current / self.period_high - 1.0

    @property
    def pct_above_low(self) -> float:
        if self.period_low <= 0:
            return 0.0
        return self.current / self.period_low - 1.0

    @property
    def range_position(self) -> float:
        """Where the current price sits in the period range, 0.0 (low) to 1.0 (high)."""
        span = self.period_high - self.period_low
        if span <= 0:
            return 1.0
        return (self.current - self.period_low) / span


@dataclass(frozen=True)
class PositionPnL:
    """Unrealized gain or loss. All fields are None without a cost basis."""

    shares: float | None = None
    avg_cost: float | None = None
    market_value: float | None = None
    cost_basis: float | None = None
    gain_amount: float | None = None
    gain_pct: float | None = None

    @property
    def known(self) -> bool:
        return self.gain_pct is not None


@dataclass(frozen=True)
class Position:
    """Everything shown for one holding."""

    ticker: str
    weight_pct: float
    risk_pct: float | None
    levels: PriceLevels | None
    pnl: PositionPnL
    metrics: dict[str, float | None]

    @property
    def risk_share(self) -> RiskShare:
        return classify_risk_share(self.risk_pct, self.weight_pct)


def risk_contributions(
    returns: pd.DataFrame, weights: dict[str, float]
) -> dict[str, float]:
    """Each holding's share of total portfolio variance, as percentages.

    Weight alone says how much capital a holding uses, not how much risk it
    causes. A volatile holding correlated with the rest can drive far more of
    the portfolio's swings than its weight suggests. Decomposes portfolio
    variance into per-holding contributions, which sum to 100%.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns with tickers as columns.
    weights : dict[str, float]
        Allocation per ticker as a percentage.

    Returns
    -------
    dict[str, float]
        Risk contribution percentage per ticker, summing to 100.
    """
    tickers = [t for t in returns.columns if t in weights]
    if not tickers:
        return {}

    w = np.array([float(weights[t]) for t in tickers])
    total = w.sum()
    if total <= 0:
        return {}
    w = w / total

    cov = returns[tickers].cov().to_numpy()
    marginal = cov @ w
    portfolio_variance = float(w @ marginal)

    # A degenerate covariance (flat or single-day data) carries no risk signal;
    # fall back to weights rather than inventing a decomposition.
    if not np.isfinite(portfolio_variance) or portfolio_variance <= 0:
        return {t: float(weight * 100) for t, weight in zip(tickers, w)}

    contributions = w * marginal / portfolio_variance
    return {t: float(c * 100) for t, c in zip(tickers, contributions)}


def classify_risk_share(
    risk_pct: float | None, weight_pct: float
) -> RiskShare:
    """Compare a holding's risk share to its capital share."""
    if risk_pct is None or weight_pct <= 0:
        return "neutral"

    ratio = risk_pct / weight_pct
    if ratio >= RISK_SHARE_HIGH:
        return "bad"
    if ratio <= RISK_SHARE_LOW:
        return "good"
    return "neutral"


def price_levels(close: pd.Series) -> PriceLevels | None:
    """Extract reference price levels from a close-price series."""
    series = close.dropna()
    if series.empty:
        return None

    def moving_average(window: int) -> float | None:
        if len(series) < window:
            return None
        return float(series.rolling(window).mean().iloc[-1])

    return PriceLevels(
        current=float(series.iloc[-1]),
        period_high=float(series.max()),
        period_low=float(series.min()),
        ma_short=moving_average(MA_SHORT),
        ma_long=moving_average(MA_LONG),
    )


def position_pnl(
    current_price: float | None,
    shares: float | None,
    avg_cost: float | None,
) -> PositionPnL:
    """Compute unrealized P&L, or an empty result when cost basis is missing."""
    if (
        current_price is None
        or shares is None
        or avg_cost is None
        or current_price <= 0
        or shares <= 0
        or avg_cost <= 0
    ):
        return PositionPnL(shares=shares, avg_cost=avg_cost)

    cost_basis = shares * avg_cost
    market_value = shares * current_price
    return PositionPnL(
        shares=shares,
        avg_cost=avg_cost,
        market_value=market_value,
        cost_basis=cost_basis,
        gain_amount=market_value - cost_basis,
        gain_pct=market_value / cost_basis - 1.0,
    )


def _holding_metrics(
    ticker_returns: pd.Series,
    benchmark_returns: pd.Series | None,
) -> dict[str, float | None]:
    """Risk metrics for a single holding, None where they cannot be computed."""
    if len(ticker_returns) < MIN_TRADING_DAYS:
        return {
            key: None
            for key in (
                "var",
                "max_drawdown",
                "ann_return",
                "ann_volatility",
                "sharpe",
                "sortino",
                "beta",
            )
        }

    beta_value = (
        safe_beta(ticker_returns, benchmark_returns)
        if benchmark_returns is not None
        else None
    )

    return {
        "var": float(var_95(ticker_returns)),
        "max_drawdown": float(max_drawdown(ticker_returns)),
        "ann_return": annualized_return(ticker_returns),
        "ann_volatility": annualized_volatility(ticker_returns),
        "sharpe": safe_sharpe_ratio(ticker_returns),
        "sortino": safe_sortino_ratio(ticker_returns),
        "beta": beta_value,
    }


def build_positions(
    returns: pd.DataFrame,
    close: pd.DataFrame,
    weights: dict[str, float],
    benchmark: str,
    cost_basis: dict[str, dict[str, float]] | None = None,
) -> list[Position]:
    """Assemble a Position for each weighted holding, heaviest first.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns, tickers as columns (may include the benchmark).
    close : pd.DataFrame
        Close prices over the same window.
    weights : dict[str, float]
        Allocation per ticker as a percentage.
    benchmark : str
        Benchmark ticker, used for per-holding beta.
    cost_basis : dict[str, dict[str, float]], optional
        Per-ticker {"shares": float, "avg_cost": float}. Missing entries leave
        that holding's P&L unknown rather than assuming a purchase price.
    """
    contributions = risk_contributions(returns, weights)
    basis = cost_basis or {}
    benchmark_returns = (
        returns[benchmark] if benchmark in returns.columns else None
    )

    positions: list[Position] = []
    for ticker, weight in weights.items():
        if ticker not in returns.columns:
            continue

        ticker_returns = returns[ticker].dropna()
        levels = (
            price_levels(close[ticker]) if ticker in close.columns else None
        )
        entry = basis.get(ticker, {})

        positions.append(
            Position(
                ticker=ticker,
                weight_pct=float(weight),
                risk_pct=contributions.get(ticker),
                levels=levels,
                pnl=position_pnl(
                    levels.current if levels else None,
                    entry.get("shares"),
                    entry.get("avg_cost"),
                ),
                metrics=_holding_metrics(
                    ticker_returns,
                    benchmark_returns if ticker != benchmark else None,
                ),
            )
        )

    return sorted(positions, key=lambda p: -p.weight_pct)
