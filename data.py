"""Market data loading, decoupled from the UI layer.

Nothing here imports Streamlit. Fetching is injected as a `download` callable
so the app can supply a cached, retrying downloader while tests supply a fake
one, and so failures come back as values instead of halting the script.
"""

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from metrics import MIN_TRADING_DAYS

__all__ = [
    "KNOWN_FUND_SECTORS",
    "ComparisonResult",
    "ReturnsResult",
    "build_comparison_returns",
    "build_returns",
    "has_recent_price",
    "load_comparison_returns",
    "load_returns",
    "resolve_sectors",
    "with_retry",
]

Downloader = Callable[[tuple[str, ...], str], pd.DataFrame]

RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 0.5

REASON_UNKNOWN_TICKER = "invalid or unknown ticker"


def _insufficient_data_reason(days: int) -> str:
    return f"insufficient data ({days} trading days)"


@dataclass(frozen=True)
class ReturnsResult:
    """Outcome of a returns fetch.

    `error` is set only when nothing usable came back; the caller decides
    whether that halts the app. `dropped` maps a requested ticker to the reason
    it is absent from `returns`, and is never silently discarded.
    """

    returns: pd.DataFrame
    dropped: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    close: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class ComparisonResult:
    """Outcome of a comparison-overlay fetch. Never fatal — overlays are optional."""

    returns: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def with_retry(
    fn: Callable[[], Any],
    *,
    attempts: int = RETRY_ATTEMPTS,
    base_delay: float = RETRY_BASE_DELAY,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Call `fn`, retrying transient failures with exponential backoff.

    Yahoo Finance is an unofficial, rate-limited endpoint; a single timeout
    should not surface to the user as a dead app. The final failure is
    re-raised so the caller can report it.
    """
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            last_error = exc
            if attempt < attempts - 1:
                sleep(base_delay * (2**attempt))
    raise last_error  # type: ignore[misc]


def build_returns(
    close: pd.DataFrame, tickers: Sequence[str], benchmark: str
) -> ReturnsResult:
    """Turn a close-price frame into daily returns, reporting unusable tickers.

    The benchmark is carried through even when it is not a holding, and is not
    held to the minimum-history bar that holdings are.
    """
    all_tickers = list(dict.fromkeys([*tickers, benchmark]))
    holdings = set(tickers)

    valid: dict[str, pd.Series] = {}
    dropped: dict[str, str] = {}

    for ticker in all_tickers:
        if ticker not in close.columns:
            if ticker in holdings:
                dropped[ticker] = REASON_UNKNOWN_TICKER
            continue

        prices = close[ticker].dropna()
        if ticker in holdings and len(prices) < MIN_TRADING_DAYS:
            dropped[ticker] = _insufficient_data_reason(len(prices))
            continue

        if ticker in holdings or ticker == benchmark:
            valid[ticker] = prices

    if not any(t in valid for t in tickers):
        return ReturnsResult(
            pd.DataFrame(),
            dropped,
            error="No valid tickers with sufficient data.",
        )

    close_df = pd.DataFrame(valid)
    return ReturnsResult(
        close_df.pct_change().dropna(), dropped, close=close_df
    )


def load_returns(
    tickers: Sequence[str],
    period: str,
    benchmark: str,
    download: Downloader,
) -> ReturnsResult:
    """Download close prices and reduce them to daily returns."""
    all_tickers = list(dict.fromkeys([*tickers, benchmark]))
    cache_key = tuple(sorted(all_tickers))

    try:
        close = download(cache_key, period)
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        return ReturnsResult(
            pd.DataFrame(), {}, error=f"Failed to download data: {exc}"
        )

    if close.empty:
        return ReturnsResult(
            pd.DataFrame(),
            {},
            error="No data returned. Check tickers and try again.",
        )

    return build_returns(close, tickers, benchmark)


def build_comparison_returns(
    close: pd.DataFrame,
    tickers: Sequence[str],
    align_index: pd.Index,
) -> ComparisonResult:
    """Align comparison ticker returns to the main chart index."""
    comparison_returns = close.pct_change()
    valid_columns: dict[str, pd.Series] = {}
    warnings: list[str] = []

    for ticker in tickers:
        if ticker not in comparison_returns.columns:
            warnings.append(f"**{ticker}**: could not load comparison data")
            continue
        series = comparison_returns[ticker].reindex(align_index)
        if series.notna().sum() == 0:
            warnings.append(f"**{ticker}**: no overlapping comparison data")
            continue
        valid_columns[ticker] = series

    if not valid_columns:
        return ComparisonResult(pd.DataFrame(), warnings)

    return ComparisonResult(
        pd.DataFrame(valid_columns, index=align_index), warnings
    )


def load_comparison_returns(
    tickers: Sequence[str],
    period: str,
    align_index: pd.Index,
    download: Downloader,
) -> ComparisonResult:
    """Download and align optional comparison overlays."""
    if not tickers:
        return ComparisonResult(pd.DataFrame())

    try:
        close = download(tuple(sorted(tickers)), period)
    except Exception as exc:  # noqa: BLE001 - surfaced as a warning
        return ComparisonResult(
            pd.DataFrame(), [f"Could not load comparison data: {exc}"]
        )

    if close.empty:
        return ComparisonResult(
            pd.DataFrame(),
            ["No comparison data returned for the selected tickers."],
        )

    return build_comparison_returns(close, tickers, align_index)


def has_recent_price(symbol: str, download: Downloader) -> bool:
    """Return True when a recent close exists for the symbol."""
    from portfolio import latest_prices_from_close

    try:
        close = download((symbol,), "5d")
    except Exception:  # noqa: BLE001 - a lookup failure is just "not found"
        return False

    if close.empty:
        return False

    price = latest_prices_from_close(close, [symbol]).get(symbol)
    return price is not None and price > 0


# Funds have no single sector. Labelling them rather than leaving them
# "Unknown" keeps a broad-market ETF from reading as a data error, and skips
# a slow .info round trip for the tickers most likely to appear.
KNOWN_FUND_SECTORS: dict[str, str] = {
    "SPY": "Diversified fund",
    "VOO": "Diversified fund",
    "IVV": "Diversified fund",
    "VTI": "Diversified fund",
    "QQQ": "Diversified fund",
    "DIA": "Diversified fund",
    "IWM": "Diversified fund",
    "VT": "Diversified fund",
    "VEA": "Diversified fund",
    "VWO": "Diversified fund",
    "AGG": "Bonds",
    "BND": "Bonds",
    "IEF": "Bonds",
    "TLT": "Bonds",
    "SHY": "Bonds",
    "LQD": "Bonds",
    "HYG": "Bonds",
    "GLD": "Commodities",
    "SLV": "Commodities",
}


def resolve_sectors(
    tickers: Iterable[str],
    fetch_info: Callable[[str], dict],
) -> dict[str, str]:
    """Map tickers to sector labels, consulting the fund table before the network.

    `fetch_info` is called only for symbols not already known, since it is the
    slowest and most rate-limited endpoint available.
    """
    sectors: dict[str, str] = {}
    for ticker in tickers:
        known = KNOWN_FUND_SECTORS.get(ticker)
        if known is not None:
            sectors[ticker] = known
            continue

        try:
            info = fetch_info(ticker)
            sector = info.get("sector") or info.get("industry") or "Unknown"
            sectors[ticker] = str(sector)
        except Exception:  # noqa: BLE001 - a missing sector is not fatal
            sectors[ticker] = "Unknown"

    return sectors
