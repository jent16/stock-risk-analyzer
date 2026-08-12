"""Tests for the market data layer.

These exercise paths that previously lived inside app.py behind st.stop() and
so could not be tested at all: download failure, empty responses, partial
ticker availability, and retry behaviour.
"""

import numpy as np
import pandas as pd
import pytest

from data import (
    KNOWN_FUND_SECTORS,
    build_comparison_returns,
    build_returns,
    has_recent_price,
    load_comparison_returns,
    load_returns,
    resolve_sectors,
    with_retry,
)


def _close_frame(tickers, days=60, start=100.0):
    index = pd.date_range("2025-01-01", periods=days, freq="B")
    return pd.DataFrame(
        {t: np.linspace(start, start * 1.2, days) for t in tickers}, index=index
    )


def _downloader(frame):
    def download(tickers, period):
        available = [t for t in tickers if t in frame.columns]
        return frame[available]

    return download


def _failing_downloader(exc):
    def download(tickers, period):
        raise exc

    return download


# --- build_returns -------------------------------------------------------


def test_build_returns_keeps_holdings_and_benchmark():
    close = _close_frame(["AAPL", "SPY"])
    result = build_returns(close, ["AAPL"], "SPY")

    assert result.ok
    assert set(result.returns.columns) == {"AAPL", "SPY"}
    assert result.dropped == {}


def test_build_returns_carries_close_prices():
    """Position analysis needs prices, not just returns."""
    close = _close_frame(["AAPL", "SPY"])
    result = build_returns(close, ["AAPL"], "SPY")

    assert set(result.close.columns) == {"AAPL", "SPY"}
    assert result.close["AAPL"].iloc[-1] == pytest.approx(120.0)


def test_failed_load_has_empty_close():
    result = load_returns(["AAPL"], "1y", "SPY", lambda t, p: pd.DataFrame())

    assert result.close.empty


def test_build_returns_flags_unknown_ticker():
    close = _close_frame(["AAPL", "SPY"])
    result = build_returns(close, ["AAPL", "BOGUS"], "SPY")

    assert result.ok
    assert result.dropped == {"BOGUS": "invalid or unknown ticker"}
    assert "BOGUS" not in result.returns.columns


def test_build_returns_flags_insufficient_history():
    close = _close_frame(["AAPL", "SPY"])
    close.loc[close.index[:-4], "NEWCO"] = np.nan
    close.loc[close.index[-4:], "NEWCO"] = [10.0, 11.0, 12.0, 13.0]

    result = build_returns(close, ["AAPL", "NEWCO"], "SPY")

    assert "NEWCO" in result.dropped
    assert "trading days" in result.dropped["NEWCO"]


def test_build_returns_errors_when_no_holding_survives():
    close = _close_frame(["SPY"])
    result = build_returns(close, ["BOGUS"], "SPY")

    assert not result.ok
    assert result.error == "No valid tickers with sufficient data."
    assert result.dropped == {"BOGUS": "invalid or unknown ticker"}


def test_build_returns_does_not_hold_benchmark_to_history_minimum():
    """A short benchmark is carried through; only holdings must clear the bar."""
    close = _close_frame(["AAPL"], days=60)
    close["OBSCURE"] = np.nan
    close.loc[close.index[-3:], "OBSCURE"] = [50.0, 51.0, 52.0]

    result = build_returns(close, ["AAPL"], "OBSCURE")

    assert result.ok
    assert "OBSCURE" in result.returns.columns
    assert result.dropped == {}


def test_build_returns_benchmark_absent_is_not_reported_as_dropped():
    close = _close_frame(["AAPL"])
    result = build_returns(close, ["AAPL"], "SPY")

    assert result.ok
    assert result.dropped == {}
    assert "SPY" not in result.returns.columns


# --- load_returns --------------------------------------------------------


def test_load_returns_reports_download_failure_without_raising():
    result = load_returns(
        ["AAPL"], "1y", "SPY", _failing_downloader(RuntimeError("network down"))
    )

    assert not result.ok
    assert "network down" in result.error
    assert result.returns.empty


def test_load_returns_reports_empty_response():
    result = load_returns(["AAPL"], "1y", "SPY", lambda t, p: pd.DataFrame())

    assert not result.ok
    assert "No data returned" in result.error


def test_load_returns_requests_sorted_unique_tickers():
    seen = {}

    def download(tickers, period):
        seen["tickers"] = tickers
        return _close_frame(list(tickers))

    load_returns(["SPY", "AAPL", "SPY"], "1y", "SPY", download)

    assert seen["tickers"] == ("AAPL", "SPY")


# --- comparison overlays -------------------------------------------------


def test_build_comparison_returns_aligns_to_index():
    close = _close_frame(["XLK"], days=40)
    align_index = close.index[10:30]

    result = build_comparison_returns(close, ["XLK"], align_index)

    assert list(result.returns.index) == list(align_index)
    assert result.warnings == []


def test_build_comparison_returns_warns_on_missing_ticker():
    close = _close_frame(["XLK"], days=40)
    result = build_comparison_returns(close, ["XLK", "XLF"], close.index)

    assert "XLF" in result.warnings[0]
    assert list(result.returns.columns) == ["XLK"]


def test_build_comparison_returns_warns_on_no_overlap():
    close = _close_frame(["XLK"], days=40)
    disjoint = pd.date_range("2030-01-01", periods=5, freq="B")

    result = build_comparison_returns(close, ["XLK"], disjoint)

    assert result.returns.empty
    assert "no overlapping" in result.warnings[0]


def test_load_comparison_returns_is_never_fatal():
    result = load_comparison_returns(
        ["XLK"],
        "1y",
        pd.date_range("2025-01-01", periods=5, freq="B"),
        _failing_downloader(RuntimeError("boom")),
    )

    assert result.returns.empty
    assert "boom" in result.warnings[0]


def test_load_comparison_returns_skips_download_when_empty():
    called = False

    def download(tickers, period):
        nonlocal called
        called = True
        return pd.DataFrame()

    result = load_comparison_returns([], "1y", pd.Index([]), download)

    assert not called
    assert result.returns.empty


# --- retry ---------------------------------------------------------------


def test_with_retry_returns_first_success_without_sleeping():
    delays = []
    result = with_retry(lambda: "ok", sleep=delays.append)

    assert result == "ok"
    assert delays == []


def test_with_retry_recovers_from_transient_failure():
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("timeout")
        return "recovered"

    assert with_retry(flaky, sleep=lambda _: None) == "recovered"
    assert attempts["n"] == 3


def test_with_retry_backs_off_exponentially():
    delays = []

    def always_fails():
        raise RuntimeError("down")

    with pytest.raises(RuntimeError, match="down"):
        with_retry(always_fails, base_delay=1.0, sleep=delays.append)

    assert delays == [1.0, 2.0]


def test_with_retry_reraises_after_exhausting_attempts():
    def always_fails():
        raise ValueError("persistent")

    with pytest.raises(ValueError, match="persistent"):
        with_retry(always_fails, attempts=2, sleep=lambda _: None)


# --- price lookup and sectors -------------------------------------------


def test_has_recent_price_true_for_priced_symbol():
    assert has_recent_price("AAPL", _downloader(_close_frame(["AAPL"], days=5)))


def test_has_recent_price_false_on_download_failure():
    assert not has_recent_price("AAPL", _failing_downloader(RuntimeError("x")))


def test_has_recent_price_false_on_empty_response():
    assert not has_recent_price("AAPL", lambda t, p: pd.DataFrame())


def test_resolve_sectors_labels_funds_without_network():
    calls = []

    def fetch_info(ticker):
        calls.append(ticker)
        return {"sector": "Technology"}

    sectors = resolve_sectors(["SPY", "AAPL"], fetch_info)

    assert sectors["SPY"] == KNOWN_FUND_SECTORS["SPY"]
    assert sectors["AAPL"] == "Technology"
    assert calls == ["AAPL"], "known funds must not trigger a lookup"


def test_resolve_sectors_falls_back_to_industry():
    sectors = resolve_sectors(["XYZ"], lambda t: {"industry": "Biotech"})
    assert sectors["XYZ"] == "Biotech"


def test_resolve_sectors_survives_lookup_failure():
    def fetch_info(ticker):
        raise RuntimeError("rate limited")

    assert resolve_sectors(["XYZ"], fetch_info) == {"XYZ": "Unknown"}
