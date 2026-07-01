"""Tests for portfolio utilities."""

import io

import pandas as pd
import pytest

from portfolio import (
    clean_holdings,
    clean_shares_holdings,
    normalize_weights,
    parse_csv,
    weights_are_valid,
    weights_from_shares,
    weights_sum,
)


def test_parse_csv_weights():
    csv = "ticker,weight_pct\nAAPL,60\nMSFT,40\n"
    mode, df = parse_csv(io.StringIO(csv))
    assert mode == "weights"
    assert weights_are_valid(df)


def test_parse_csv_shares():
    csv = "symbol,shares\nAAPL,10\nMSFT,5\n"
    mode, df = parse_csv(io.StringIO(csv))
    assert mode == "shares"
    assert list(df.columns) == ["ticker", "shares"]


def test_weights_from_shares():
    shares_df = pd.DataFrame({"ticker": ["AAPL", "MSFT"], "shares": [10.0, 5.0]})
    prices = {"AAPL": 100.0, "MSFT": 200.0}
    result = weights_from_shares(shares_df, prices)
    assert abs(weights_sum(result) - 100.0) < 0.01
    assert result.loc[result["ticker"] == "AAPL", "weight_pct"].iloc[0] == pytest.approx(
        50.0, rel=0.01
    )


def test_normalize_weights():
    df = pd.DataFrame({"ticker": ["A", "B"], "weight_pct": [30.0, 30.0]})
    result = normalize_weights(df)
    assert weights_are_valid(result)


def test_clean_holdings_merges_duplicates():
    df = pd.DataFrame({"ticker": ["aapl", "AAPL"], "weight_pct": [20.0, 30.0]})
    result = clean_holdings(df)
    assert len(result) == 1
    assert result["weight_pct"].iloc[0] == 50.0


def test_parse_csv_missing_columns():
    with pytest.raises(ValueError, match="ticker"):
        parse_csv(io.StringIO("shares,quantity\n10,5\n"))
