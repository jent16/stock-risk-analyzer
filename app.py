import streamlit as st
import yfinance as yf
import pandas as pd

from charts import (
    correlation_heatmap,
    cumulative_returns_chart,
    rolling_volatility_chart,
)
from metrics import (
    MIN_TRADING_DAYS,
    max_drawdown,
    portfolio_returns,
    safe_beta,
    safe_sharpe_ratio,
    var_95,
)
from portfolio import (
    add_tickers,
    clean_holdings,
    default_portfolio,
    df_to_weights,
    latest_prices_from_close,
    normalize_weights,
    parse_csv,
    weights_are_valid,
    weights_from_shares,
    weights_sum,
)
from ui import render_risk_metric, style_metrics_table

DEFAULT_TICKERS = ["AAPL", "TSLA", "SPY", "NVDA", "GOOGL"]
PERIOD_OPTIONS = ["6mo", "1y", "2y", "5y"]
BENCHMARK_OPTIONS = ["SPY", "QQQ", "IWM", "DIA"]
CACHE_TTL_SECONDS = 3600


def _reset_portfolio_editor_widget() -> None:
    """Clear widget state so data_editor re-initializes from portfolio_df."""
    if "portfolio_editor" in st.session_state:
        del st.session_state["portfolio_editor"]


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner="Fetching market data…")
def _download_close_prices(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    """Download adjusted close prices from yfinance (cached by tickers + period)."""
    raw = yf.download(
        list(tickers), period=period, progress=False, auto_adjust=True
    )
    if raw.empty:
        return pd.DataFrame()

    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    return close


def fetch_returns(
    tickers: list[str], period: str, benchmark: str
) -> pd.DataFrame:
    """Download price data, validate tickers, and return daily returns."""
    all_tickers = list(dict.fromkeys([*tickers, benchmark]))
    cache_key = tuple(sorted(all_tickers))

    try:
        close = _download_close_prices(cache_key, period)
    except Exception as exc:
        st.error(f"Failed to download data: {exc}")
        st.stop()

    if close.empty:
        st.error("No data returned. Check tickers and try again.")
        st.stop()

    valid: dict[str, pd.Series] = {}
    for ticker in all_tickers:
        if ticker not in close.columns:
            if ticker in tickers:
                st.warning(f"**{ticker}**: invalid or unknown ticker")
            continue

        prices = close[ticker].dropna()
        if ticker in tickers and len(prices) < MIN_TRADING_DAYS:
            st.warning(
                f"**{ticker}**: insufficient data ({len(prices)} trading days)"
            )
            continue

        if ticker in tickers or ticker == benchmark:
            valid[ticker] = prices

    portfolio_tickers = [t for t in tickers if t in valid]
    if not portfolio_tickers:
        st.error("No valid tickers with sufficient data.")
        st.stop()

    close_df = pd.DataFrame({t: valid[t] for t in valid})
    return close_df.pct_change().dropna()


def _holdings_from_csv(uploaded) -> pd.DataFrame:
    """Parse CSV as weights or shares; convert shares to weights via latest prices."""
    mode, df = parse_csv(uploaded)
    if mode == "weights":
        return df

    tickers = df["ticker"].tolist()
    close = _download_close_prices(tuple(sorted(tickers)), "5d")
    prices = latest_prices_from_close(close, tickers)
    return weights_from_shares(df, prices)


def render_portfolio_editor() -> pd.DataFrame:
    """Render the editable holdings table and return cleaned holdings."""
    if "portfolio_df" not in st.session_state:
        st.session_state.portfolio_df = default_portfolio()

    new_tickers_text = st.text_input(
        "Add tickers (comma-separated)",
        placeholder="MSFT, GOOGL, AMZN",
    )
    quick_add = st.multiselect(
        "Quick add",
        DEFAULT_TICKERS,
        placeholder="Pick tickers to add…",
    )
    add_clicked = st.button("Add tickers", width="stretch")

    if add_clicked:
        to_add = [
            t.strip().upper()
            for t in new_tickers_text.split(",")
            if t.strip()
        ]
        to_add.extend(quick_add)
        if to_add:
            st.session_state.portfolio_df = add_tickers(
                st.session_state.portfolio_df, to_add
            )
            _reset_portfolio_editor_widget()
            st.rerun()

    uploaded = st.file_uploader(
        "Import CSV (ticker + weight_pct or ticker + shares)",
        type=["csv"],
    )
    if uploaded is not None:
        import_key = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("last_imported_file") != import_key:
            try:
                st.session_state.portfolio_df = _holdings_from_csv(uploaded)
                _reset_portfolio_editor_widget()
                st.session_state.last_imported_file = import_key
                st.rerun()
            except (ValueError, pd.errors.ParserError) as exc:
                st.error(f"Could not parse CSV: {exc}")

    edited = st.data_editor(
        st.session_state.portfolio_df,
        num_rows="dynamic",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", required=True),
            "weight_pct": st.column_config.NumberColumn(
                "Weight %",
                min_value=0.0,
                max_value=100.0,
                step=0.1,
                format="%.1f",
            ),
        },
        hide_index=True,
        width="stretch",
        key="portfolio_editor",
    )

    holdings = clean_holdings(edited)
    st.session_state.portfolio_df = holdings

    total = weights_sum(holdings)
    if weights_are_valid(holdings):
        st.success(f"Total allocation: **{total:.1f}%**")
    else:
        st.warning(
            f"Total allocation: **{total:.1f}%** — weights must sum to 100%"
        )

    if st.button("Normalize to 100%", width="stretch"):
        st.session_state.portfolio_df = normalize_weights(holdings)
        _reset_portfolio_editor_widget()
        st.rerun()

    st.caption(
        "Edit rows directly or use + to add. CSV: ticker,weight_pct or ticker,shares."
    )
    return holdings


def render_individual_metrics(returns: pd.DataFrame, benchmark: str) -> None:
    """Display per-ticker risk metrics in a color-coded table."""
    beta_column = f"Beta vs {benchmark}"
    rows = []
    has_benchmark = benchmark in returns.columns

    for ticker in returns.columns:
        if ticker == benchmark:
            continue
        r = returns[ticker].dropna()
        sharpe = safe_sharpe_ratio(r)
        beta_value = float("nan")
        if has_benchmark:
            beta_value = safe_beta(r, returns[benchmark])
            if beta_value is None:
                beta_value = float("nan")

        rows.append(
            {
                "Ticker": ticker,
                "VaR (95%)": var_95(r),
                "Max Drawdown": max_drawdown(r),
                "Sharpe Ratio": sharpe if sharpe is not None else float("nan"),
                beta_column: beta_value,
            }
        )

    df = pd.DataFrame(rows)
    st.caption(
        "Green = lower risk or stronger risk-adjusted return; "
        "red = higher risk."
    )
    st.dataframe(
        style_metrics_table(df, beta_column=beta_column),
        hide_index=True,
        width="stretch",
    )


st.set_page_config(
    page_title="Stock Risk Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Stock Risk Analyzer")
st.caption(
    "Analyze portfolio risk using historical returns. "
    "Configure your holdings in the sidebar."
)

with st.sidebar:
    st.header("Portfolio Setup")
    period = st.selectbox("Time period", PERIOD_OPTIONS, index=1)
    benchmark_choice = st.selectbox(
        "Benchmark for Beta",
        [*BENCHMARK_OPTIONS, "Custom…"],
        index=0,
    )
    if benchmark_choice == "Custom…":
        benchmark = st.text_input(
            "Custom benchmark ticker",
            value="VTI",
            placeholder="e.g. VTI",
        ).strip().upper()
    else:
        benchmark = benchmark_choice
    if not benchmark:
        benchmark = "SPY"
    st.divider()
    st.subheader("Holdings & Weights")
    holdings = render_portfolio_editor()

if holdings.empty:
    st.warning("Add at least one ticker to your portfolio.")
    st.stop()

tickers = holdings["ticker"].tolist()
returns = fetch_returns(tickers, period, benchmark)

if returns.index.size > 0:
    start = returns.index.min().strftime("%b %d, %Y")
    end = returns.index.max().strftime("%b %d, %Y")
    st.caption(f"Analysis window: {start} – {end} ({len(returns)} trading days)")

weights = df_to_weights(holdings)
valid_weights = {t: weights[t] for t in returns.columns if t in weights}
beta_label = f"Beta vs {benchmark}"

st.subheader("Portfolio Risk Profile")
if weights_are_valid(holdings):
    portfolio_ret = portfolio_returns(returns, valid_weights)
    port_sharpe = safe_sharpe_ratio(portfolio_ret)
    port_beta = None
    show_beta = (
        benchmark in returns.columns
        and valid_weights.get(benchmark, 0) < 100
    )
    if show_beta:
        port_beta = safe_beta(portfolio_ret, returns[benchmark])

    n_cols = 4 if show_beta and port_beta is not None else 3
    port_cols = st.columns(n_cols)
    with port_cols[0]:
        render_risk_metric("VaR (95%)", var_95(portfolio_ret), "var")
    with port_cols[1]:
        render_risk_metric(
            "Max Drawdown", max_drawdown(portfolio_ret), "max_drawdown"
        )
    with port_cols[2]:
        render_risk_metric("Sharpe Ratio", port_sharpe, "sharpe")
    if n_cols == 4:
        with port_cols[3]:
            render_risk_metric(beta_label, port_beta, "beta")
else:
    st.info(
        "Adjust weights so they sum to 100%, or click **Normalize to 100%** "
        "in the sidebar, to view portfolio-level risk metrics."
    )
    portfolio_ret = None

st.divider()
st.subheader("Individual Ticker Metrics")
render_individual_metrics(returns, benchmark)

st.subheader("Cumulative Returns")
chart_returns = returns[[c for c in returns.columns if c in valid_weights]].copy()
if portfolio_ret is not None:
    chart_returns["Portfolio"] = portfolio_ret
st.plotly_chart(cumulative_returns_chart(chart_returns), width="stretch")

st.subheader("Rolling 30-Day Volatility")
rolling_fig = rolling_volatility_chart(returns)
if rolling_fig is None:
    st.info("Not enough data for rolling volatility chart.")
else:
    st.plotly_chart(rolling_fig, width="stretch")

st.subheader("Correlation Heatmap")
st.plotly_chart(correlation_heatmap(returns), width="stretch")

st.caption(
    "Historical risk metrics only — not financial advice. "
    "Past performance does not guarantee future results."
)
