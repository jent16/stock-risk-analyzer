"""Tests for portfolio utilities."""

import io
from unittest.mock import patch

import pandas as pd
import pytest

from portfolio import (
    apply_equal_weights,
    clean_holdings,
    delete_portfolio,
    list_portfolios,
    load_portfolio,
    load_sample_portfolio,
    normalize_weights,
    parse_csv,
    resolve_ticker_queries,
    resolve_ticker_query,
    save_portfolio,
    sector_weights,
    shares_from_weights,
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


def test_load_sample_portfolio():
    df = load_sample_portfolio("Balanced")
    assert weights_are_valid(df)
    assert set(df["ticker"]) == {"AAPL", "MSFT", "SPY"}


def test_apply_equal_weights():
    df = pd.DataFrame(
        {"ticker": ["A", "B", "C", "D"], "weight_pct": [10.0, 20.0, 30.0, 40.0]}
    )
    result = apply_equal_weights(df)
    assert weights_are_valid(result)
    assert result["weight_pct"].iloc[0] == 25.0


def test_sample_portfolios_exist():
    for name in ("Balanced", "Aggressive", "Conservative"):
        assert weights_are_valid(load_sample_portfolio(name))


def test_resolve_ticker_query_symbol_pass_through():
    assert resolve_ticker_query("aapl") == "AAPL"


@patch("portfolio.yf.Search")
@patch("portfolio.yf.Lookup")
def test_resolve_ticker_query_company_name(mock_lookup, mock_search):
    mock_lookup.return_value.get_stock.return_value = [
        {"symbol": "AAPL", "shortName": "Apple Inc.", "quoteType": "EQUITY"}
    ]
    assert resolve_ticker_query("apple") == "AAPL"


@patch("portfolio.yf.Search")
@patch("portfolio.yf.Lookup")
def test_resolve_ticker_query_company_name_dataframe(mock_lookup, mock_search):
    mock_lookup.return_value.get_stock.return_value = pd.DataFrame(
        {
            "shortName": ["Apple Inc."],
            "quoteType": ["equity"],
        },
        index=["AAPL"],
    )
    assert resolve_ticker_query("apple") == "AAPL"


@patch("portfolio.yf.Search")
@patch("portfolio.yf.Lookup")
def test_resolve_ticker_query_unknown(mock_lookup, mock_search):
    mock_lookup.return_value.get_stock.return_value = []
    mock_search.return_value.quotes = []
    assert resolve_ticker_query("notarealcompanyxyz") is None


@patch("portfolio.yf.Search")
@patch("portfolio.yf.Lookup")
def test_resolve_ticker_queries_batch(mock_lookup, mock_search):
    mock_lookup.return_value.get_stock.side_effect = [
        [{"symbol": "MSFT", "shortName": "Microsoft Corporation", "quoteType": "EQUITY"}],
        [],
    ]
    mock_search.return_value.quotes = []
    resolved, failed, labels = resolve_ticker_queries(["microsoft", "MSFT", "missing"])
    assert resolved == ["MSFT"]
    assert failed == ["missing"]
    assert labels["MSFT"] == "Microsoft Corporation"


def test_resolve_ticker_query_with_validator():
    validate = lambda symbol: symbol == "AAPL"
    assert resolve_ticker_query("AAPL", validate=validate) == "AAPL"
    assert resolve_ticker_query("ZZZZ", validate=validate) is None


def test_shares_from_weights():
    holdings = pd.DataFrame({"ticker": ["AAPL", "MSFT"], "weight_pct": [50.0, 50.0]})
    prices = {"AAPL": 100.0, "MSFT": 200.0}
    shares = shares_from_weights(holdings, prices, 10_000.0)
    assert shares.iloc[0] == pytest.approx(50.0)
    assert shares.iloc[1] == pytest.approx(25.0)


def test_shares_from_weights_missing_price():
    holdings = pd.DataFrame({"ticker": ["AAPL"], "weight_pct": [100.0]})
    shares = shares_from_weights(holdings, {}, 10_000.0)
    assert pd.isna(shares.iloc[0])


def test_save_load_delete_portfolio(tmp_path):
    path = tmp_path / "portfolios.json"
    holdings = pd.DataFrame({"ticker": ["AAPL", "MSFT"], "weight_pct": [60.0, 40.0]})

    save_portfolio("Growth", holdings, path=path)
    assert list_portfolios(path=path) == ["Growth"]
    loaded = load_portfolio("Growth", path=path)
    assert set(loaded["ticker"]) == {"AAPL", "MSFT"}

    delete_portfolio("Growth", path=path)
    assert list_portfolios(path=path) == []


def test_sector_weights_aggregation():
    weights = {"AAPL": 40.0, "MSFT": 35.0, "GOOGL": 25.0}
    sectors = {"AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Communication Services"}
    result = sector_weights(weights, sectors)
    assert result["Technology"] == 75.0
    assert result["Communication Services"] == 25.0
