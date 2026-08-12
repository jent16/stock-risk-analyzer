"""Portfolio holdings parsing and weight utilities."""

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal

import pandas as pd
import yfinance as yf

_SYMBOL_RE = re.compile(r"^[A-Z0-9.\-^]+$")

WEIGHT_TOLERANCE = 0.5
ParseMode = Literal["weights", "shares"]
DEFAULT_PORTFOLIOS_PATH = Path.home() / ".risk-analyzer" / "portfolios.json"

__all__ = [
    "DEFAULT_PORTFOLIOS_PATH",
    "SAMPLE_PORTFOLIOS",
    "add_tickers",
    "apply_equal_weights",
    "clean_holdings",
    "clean_shares_holdings",
    "default_portfolio",
    "delete_portfolio",
    "df_to_weights",
    "equal_weights_list",
    "latest_prices_from_close",
    "list_portfolios",
    "load_portfolio",
    "load_sample_portfolio",
    "normalize_weights",
    "parse_csv",
    "reconcile_weights",
    "resolve_ticker_queries",
    "resolve_ticker_query",
    "save_portfolio",
    "sector_weights",
    "shares_from_weights",
    "weights_are_valid",
    "weights_from_shares",
    "weights_sum",
]

SAMPLE_PORTFOLIOS: dict[str, list[tuple[str, float]]] = {
    "Balanced": [("AAPL", 25), ("MSFT", 25), ("SPY", 50)],
    "Aggressive": [("NVDA", 30), ("TSLA", 30), ("QQQ", 40)],
    "Conservative": [("SPY", 50), ("VTI", 30), ("IEF", 20)],
}


def default_portfolio() -> pd.DataFrame:
    """Return the default starter portfolio with equal weights."""
    tickers = ["AAPL", "TSLA", "SPY"]
    weights = equal_weights_list(tickers)
    return pd.DataFrame({"ticker": tickers, "weight_pct": weights})


def equal_weights_list(ticker_list: list[str]) -> list[float]:
    """Split 100% evenly across tickers, assigning remainder to the last."""
    n = len(ticker_list)
    if n == 0:
        return []
    base = 100 // n
    weights = [float(base)] * n
    weights[-1] += 100 - base * n
    return weights


def clean_holdings(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ticker symbols and merge duplicate rows."""
    if df.empty:
        return pd.DataFrame(columns=["ticker", "weight_pct"])

    cleaned = df.copy()
    cleaned["ticker"] = (
        cleaned["ticker"].astype(str).str.strip().str.upper()
    )
    cleaned["weight_pct"] = pd.to_numeric(
        cleaned["weight_pct"], errors="coerce"
    ).fillna(0.0)
    cleaned = cleaned[cleaned["ticker"].str.len() > 0]
    cleaned = cleaned[cleaned["ticker"] != "NAN"]

    if cleaned.empty:
        return pd.DataFrame(columns=["ticker", "weight_pct"])

    merged = (
        cleaned.groupby("ticker", as_index=False)["weight_pct"]
        .sum()
        .sort_values("ticker")
        .reset_index(drop=True)
    )
    return merged


def clean_shares_holdings(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ticker symbols and merge duplicate share counts."""
    if df.empty:
        return pd.DataFrame(columns=["ticker", "shares"])

    cleaned = df.copy()
    cleaned["ticker"] = (
        cleaned["ticker"].astype(str).str.strip().str.upper()
    )
    cleaned["shares"] = pd.to_numeric(cleaned["shares"], errors="coerce").fillna(0.0)
    cleaned = cleaned[cleaned["ticker"].str.len() > 0]
    cleaned = cleaned[cleaned["ticker"] != "NAN"]
    cleaned = cleaned[cleaned["shares"] > 0]

    if cleaned.empty:
        return pd.DataFrame(columns=["ticker", "shares"])

    return (
        cleaned.groupby("ticker", as_index=False)["shares"]
        .sum()
        .sort_values("ticker")
        .reset_index(drop=True)
    )


def weights_from_shares(
    shares_df: pd.DataFrame, latest_prices: dict[str, float]
) -> pd.DataFrame:
    """Convert ticker + shares holdings to weight percentages using latest prices."""
    holdings = clean_shares_holdings(shares_df)
    if holdings.empty:
        raise ValueError("No valid share holdings found.")

    market_values: dict[str, float] = {}
    missing: list[str] = []
    for _, row in holdings.iterrows():
        ticker = row["ticker"]
        price = latest_prices.get(ticker)
        if price is None or price <= 0:
            missing.append(ticker)
            continue
        market_values[ticker] = float(row["shares"]) * float(price)

    if missing:
        raise ValueError(f"Could not get prices for: {', '.join(missing)}")
    if not market_values:
        raise ValueError("No holdings with valid prices.")

    total = sum(market_values.values())
    return clean_holdings(
        pd.DataFrame(
            {
                "ticker": list(market_values.keys()),
                "weight_pct": [v / total * 100 for v in market_values.values()],
            }
        )
    )


def normalize_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Scale weights proportionally so they sum to 100%."""
    cleaned = clean_holdings(df)
    total = cleaned["weight_pct"].sum()
    if total <= 0:
        cleaned["weight_pct"] = equal_weights_list(cleaned["ticker"].tolist())
        return cleaned

    cleaned["weight_pct"] = cleaned["weight_pct"] / total * 100
    return cleaned


def weights_sum(df: pd.DataFrame) -> float:
    """Return the total weight percentage for a holdings table."""
    return float(clean_holdings(df)["weight_pct"].sum())


def weights_are_valid(df: pd.DataFrame) -> bool:
    """Return True when weights sum to 100% within tolerance."""
    return abs(weights_sum(df) - 100.0) <= WEIGHT_TOLERANCE


def df_to_weights(df: pd.DataFrame) -> dict[str, float]:
    """Convert a holdings DataFrame to a ticker -> weight% mapping."""
    cleaned = clean_holdings(df)
    return dict(zip(cleaned["ticker"], cleaned["weight_pct"]))


def parse_csv(file) -> tuple[ParseMode, pd.DataFrame]:
    """Parse an uploaded CSV with weights or shares.

    Accepts ticker/symbol plus weight_pct/weight/allocation or shares/quantity/qty.
    """
    raw = pd.read_csv(file)
    raw.columns = [c.strip().lower() for c in raw.columns]

    ticker_col = next(
        (c for c in ("ticker", "symbol") if c in raw.columns), None
    )
    weight_col = next(
        (
            c
            for c in ("weight_pct", "weight", "weight%", "allocation")
            if c in raw.columns
        ),
        None,
    )
    shares_col = next(
        (c for c in ("shares", "quantity", "qty") if c in raw.columns),
        None,
    )

    if ticker_col is None:
        raise ValueError("CSV must include a 'ticker' or 'symbol' column.")

    if weight_col is not None:
        return "weights", clean_holdings(
            pd.DataFrame(
                {"ticker": raw[ticker_col], "weight_pct": raw[weight_col]}
            )
        )

    if shares_col is not None:
        return "shares", clean_shares_holdings(
            pd.DataFrame(
                {"ticker": raw[ticker_col], "shares": raw[shares_col]}
            )
        )

    raise ValueError(
        "CSV must include weight columns (weight_pct, weight, allocation) "
        "or share columns (shares, quantity, qty)."
    )


def latest_prices_from_close(close: pd.DataFrame, tickers: list[str]) -> dict[str, float]:
    """Extract the most recent close price for each ticker."""
    prices: dict[str, float] = {}
    for ticker in tickers:
        if ticker not in close.columns:
            continue
        series = close[ticker].dropna()
        if not series.empty:
            prices[ticker] = float(series.iloc[-1])
    return prices


def add_tickers(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Append new tickers with 0% weight if not already present."""
    cleaned = clean_holdings(df)
    existing = set(cleaned["ticker"].tolist())
    new_rows = [
        {"ticker": t, "weight_pct": 0.0}
        for t in tickers
        if t not in existing
    ]
    if not new_rows:
        return cleaned
    return clean_holdings(pd.concat([cleaned, pd.DataFrame(new_rows)], ignore_index=True))


def load_sample_portfolio(name: str) -> pd.DataFrame:
    """Load a predefined sample portfolio by name."""
    if name not in SAMPLE_PORTFOLIOS:
        raise ValueError(f"Unknown sample portfolio: {name}")
    holdings = SAMPLE_PORTFOLIOS[name]
    return clean_holdings(
        pd.DataFrame(
            {"ticker": [t for t, _ in holdings], "weight_pct": [w for _, w in holdings]}
        )
    )


def apply_equal_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Assign equal weight percentages across all holdings."""
    cleaned = clean_holdings(df)
    if cleaned.empty:
        return cleaned
    tickers = cleaned["ticker"].tolist()
    cleaned["weight_pct"] = equal_weights_list(tickers)
    return cleaned


def _should_try_direct_symbol(query: str) -> bool:
    """Treat input as a ticker symbol when it looks like one, not a company name."""
    if not _SYMBOL_RE.match(query.upper()):
        return False
    if query.islower() and query.isalpha() and len(query) > 4:
        return False
    return True


def _quote_symbol(quote: dict) -> str | None:
    symbol = quote.get("symbol")
    if symbol is None:
        return None
    symbol = str(symbol).strip().upper()
    return symbol or None


def _quote_display_name(quote: dict) -> str | None:
    for key in ("shortName", "shortname", "longname", "longName"):
        value = quote.get(key)
        if value:
            return str(value)
    return None


def _is_equity_quote(quote: dict) -> bool:
    quote_type = str(quote.get("quoteType") or quote.get("type") or "").upper()
    if not quote_type:
        return True
    return quote_type in {"EQUITY", "ETF"}


def _lookup_quotes(query: str) -> list[dict]:
    quotes: list[dict] = []
    try:
        stock = yf.Lookup(query).get_stock(count=5)
        if isinstance(stock, pd.DataFrame):
            if not stock.empty:
                for symbol, row in stock.iterrows():
                    quote = row.to_dict()
                    quote["symbol"] = str(symbol).strip().upper()
                    quotes.append(quote)
        elif isinstance(stock, list):
            quotes.extend(stock)
    except Exception:
        pass

    if not quotes:
        try:
            search_quotes = yf.Search(query, max_results=5).quotes
            if search_quotes:
                quotes.extend(search_quotes)
        except Exception:
            pass

    return quotes


def _pick_best_match(query: str, quotes: list[dict]) -> tuple[str, str | None] | None:
    normalized = query.strip()
    if not normalized:
        return None

    query_upper = normalized.upper()
    query_lower = normalized.lower()
    equities = [q for q in quotes if _is_equity_quote(q)]

    for quote in equities:
        symbol = _quote_symbol(quote)
        if symbol and symbol == query_upper:
            return symbol, _quote_display_name(quote)

    for quote in equities:
        symbol = _quote_symbol(quote)
        if symbol and symbol.startswith(query_upper):
            return symbol, _quote_display_name(quote)

    for quote in equities:
        symbol = _quote_symbol(quote)
        if symbol:
            return symbol, _quote_display_name(quote)

    for quote in quotes:
        for key in ("shortName", "shortname", "longname", "longName"):
            name = quote.get(key)
            if name and query_lower in str(name).lower():
                symbol = _quote_symbol(quote)
                if symbol:
                    return symbol, _quote_display_name(quote)

    return None


def resolve_ticker_query(
    query: str,
    *,
    validate: Callable[[str], bool] | None = None,
) -> str | None:
    """Resolve a ticker symbol or company name (case-insensitive) to a Yahoo symbol."""
    symbol, _ = _resolve_ticker_query(query, validate=validate)
    return symbol


def _resolve_ticker_query(
    query: str,
    *,
    validate: Callable[[str], bool] | None = None,
) -> tuple[str | None, str | None]:
    normalized = query.strip()
    if not normalized:
        return None, None

    candidates: list[str] = []
    labels: dict[str, str | None] = {}

    if _should_try_direct_symbol(normalized):
        candidates.append(normalized.upper())

    match = _pick_best_match(normalized, _lookup_quotes(normalized))
    if match is not None:
        symbol, display_name = match
        if symbol not in candidates:
            candidates.append(symbol)
        labels[symbol] = display_name

    if validate is not None:
        for symbol in candidates:
            if validate(symbol):
                return symbol, labels.get(symbol) or symbol
        return None, None

    if not candidates:
        return None, None

    symbol = candidates[0]
    return symbol, labels.get(symbol) or symbol


def resolve_ticker_queries(
    queries: list[str],
    *,
    validate: Callable[[str], bool] | None = None,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Resolve multiple queries; return (symbols, failed_queries, symbol_labels)."""
    resolved: list[str] = []
    failed: list[str] = []
    labels: dict[str, str] = {}
    seen: set[str] = set()

    for query in queries:
        token = query.strip()
        if not token:
            continue

        symbol, label = _resolve_ticker_query(token, validate=validate)
        if symbol is None:
            failed.append(token)
            continue

        if symbol not in seen:
            seen.add(symbol)
            resolved.append(symbol)
            labels[symbol] = label or symbol

    return resolved, failed, labels


def shares_from_weights(
    holdings: pd.DataFrame,
    latest_prices: dict[str, float],
    portfolio_value: float,
) -> pd.Series:
    """Estimate share counts from weight percentages and a reference portfolio value."""
    cleaned = clean_holdings(holdings)
    if cleaned.empty or portfolio_value <= 0:
        return pd.Series(dtype=float)

    values: list[float] = []
    for _, row in cleaned.iterrows():
        ticker = row["ticker"]
        weight = float(row["weight_pct"])
        price = latest_prices.get(ticker)
        if price is None or price <= 0 or weight <= 0:
            values.append(float("nan"))
        else:
            values.append((weight / 100.0) * portfolio_value / price)

    return pd.Series(values, index=cleaned.index)


def _portfolios_path(path: Path | None = None) -> Path:
    return path or DEFAULT_PORTFOLIOS_PATH


def _load_portfolios_store(path: Path | None = None) -> dict[str, list[dict[str, object]]]:
    store_path = _portfolios_path(path)
    if not store_path.exists():
        return {}
    with store_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _save_portfolios_store(
    store: dict[str, list[dict[str, object]]], path: Path | None = None
) -> None:
    store_path = _portfolios_path(path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with store_path.open("w", encoding="utf-8") as handle:
        json.dump(store, handle, indent=2)


def list_portfolios(path: Path | None = None) -> list[str]:
    """Return saved portfolio names sorted alphabetically."""
    return sorted(_load_portfolios_store(path).keys())


def save_portfolio(name: str, df: pd.DataFrame, path: Path | None = None) -> None:
    """Persist a holdings table under a named portfolio."""
    portfolio_name = name.strip()
    if not portfolio_name:
        raise ValueError("Portfolio name is required.")

    store = _load_portfolios_store(path)
    cleaned = clean_holdings(df)
    store[portfolio_name] = cleaned.to_dict(orient="records")
    _save_portfolios_store(store, path)


def load_portfolio(name: str, path: Path | None = None) -> pd.DataFrame:
    """Load a named portfolio from disk."""
    store = _load_portfolios_store(path)
    if name not in store:
        raise ValueError(f"Portfolio not found: {name}")
    return clean_holdings(pd.DataFrame(store[name]))


def delete_portfolio(name: str, path: Path | None = None) -> None:
    """Delete a named portfolio from disk."""
    store = _load_portfolios_store(path)
    if name not in store:
        raise ValueError(f"Portfolio not found: {name}")
    del store[name]
    _save_portfolios_store(store, path)


def reconcile_weights(
    weights: dict[str, float], available: Iterable[str]
) -> tuple[dict[str, float], dict[str, float], float]:
    """Split requested weights into the priced subset and the unpriced remainder.

    Tickers can drop out between input and analysis — an unknown symbol, or one
    with too little history. Weighting the survivors at their original
    percentages would leave the difference sitting as phantom cash and quietly
    understate every risk metric, so the survivors are rescaled to sum to 100%.
    The caller is expected to surface `dropped` rather than swallow it.

    Parameters
    ----------
    weights : dict[str, float]
        Requested allocation per ticker, as percentages.
    available : Iterable[str]
        Tickers that actually have return data.

    Returns
    -------
    tuple[dict[str, float], dict[str, float], float]
        Rescaled surviving weights, the dropped ticker weights, and the
        percentage of the original allocation that survived.
    """
    available_set = set(available)
    kept = {t: w for t, w in weights.items() if t in available_set}
    dropped = {t: w for t, w in weights.items() if t not in available_set}

    covered = float(sum(kept.values()))
    if covered <= 0:
        return {}, dropped, 0.0

    rescaled = {t: w / covered * 100.0 for t, w in kept.items()}
    return rescaled, dropped, covered


def sector_weights(
    weights: dict[str, float], sectors: dict[str, str]
) -> dict[str, float]:
    """Aggregate allocation percentages by sector label."""
    totals: dict[str, float] = {}
    for ticker, weight in weights.items():
        sector = sectors.get(ticker) or "Unknown"
        totals[sector] = totals.get(sector, 0.0) + float(weight)
    return dict(sorted(totals.items(), key=lambda item: -item[1]))
