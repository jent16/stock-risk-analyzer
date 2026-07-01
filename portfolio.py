"""Portfolio holdings parsing and weight utilities."""

from typing import Literal

import pandas as pd

WEIGHT_TOLERANCE = 0.5
ParseMode = Literal["weights", "shares"]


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
