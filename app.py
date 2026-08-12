import streamlit as st
import yfinance as yf
import pandas as pd

from charts import (
    COMPARISON_OPTIONS,
    allocation_pie_chart,
    comparison_legend_label,
    correlation_heatmap,
    cumulative_returns_chart,
    drawdown_chart,
    position_price_chart,
    rolling_volatility_chart,
    sector_exposure_chart,
    series_color_map,
)
from positions import build_positions
from metrics import (
    annualized_return,
    annualized_volatility,
    excess_return_vs_benchmark,
    max_drawdown,
    portfolio_returns,
    safe_beta,
    safe_sharpe_ratio,
    safe_sortino_ratio,
    tracking_error,
    var_95,
)
from data import (
    has_recent_price,
    load_comparison_returns,
    load_returns,
    resolve_sectors,
    with_retry,
)
from portfolio import (
    add_tickers,
    apply_equal_weights,
    clean_holdings,
    default_portfolio,
    delete_portfolio,
    df_to_weights,
    latest_prices_from_close,
    list_portfolios,
    load_portfolio,
    load_sample_portfolio,
    normalize_weights,
    parse_csv,
    reconcile_weights,
    resolve_ticker_queries,
    save_portfolio,
    sector_weights,
    shares_from_weights,
    weights_are_valid,
    weights_from_shares,
    weights_sum,
)
from theme import BRAND_ACCENT, BRAND_DEEP, BRAND_PRIMARY, css_variables
from ui import (
    CHART_GUIDE,
    SAMPLE_PORTFOLIO_LABELS,
    average_pairwise_correlation,
    generate_portfolio_insight,
    render_color_legend,
    render_concentration_warnings,
    render_health_summary,
    render_hero,
    render_learn_tab,
    render_position_header,
    render_price_levels,
    render_risk_metric,
    style_metrics_table,
)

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

    def fetch() -> pd.DataFrame:
        return yf.download(
            list(tickers), period=period, progress=False, auto_adjust=True
        )

    raw = with_retry(fetch)
    if raw.empty:
        return pd.DataFrame()

    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    return close


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_ticker_sectors(tickers: tuple[str, ...]) -> dict[str, str]:
    """Resolve sector labels, hitting the network only for unknown symbols."""
    return resolve_sectors(tickers, lambda ticker: yf.Ticker(ticker).info)


def _build_export_csv(
    holdings: pd.DataFrame,
    portfolio_ret: pd.Series | None,
    benchmark: str,
    returns: pd.DataFrame,
) -> str:
    """Build a CSV export with holdings and portfolio-level metrics."""
    export_df = clean_holdings(holdings).copy()
    if portfolio_ret is not None and not portfolio_ret.empty:
        metrics_row = {
            "ticker": "PORTFOLIO",
            "weight_pct": 100.0,
            "var_95": var_95(portfolio_ret),
            "max_drawdown": max_drawdown(portfolio_ret),
            "sharpe_ratio": safe_sharpe_ratio(portfolio_ret),
            "sortino_ratio": safe_sortino_ratio(portfolio_ret),
            "ann_return": annualized_return(portfolio_ret),
            "ann_volatility": annualized_volatility(portfolio_ret),
            "benchmark": benchmark,
        }
        if benchmark in returns.columns:
            metrics_row["beta_vs_benchmark"] = safe_beta(
                portfolio_ret, returns[benchmark]
            )
            metrics_row["excess_return_vs_benchmark"] = (
                excess_return_vs_benchmark(portfolio_ret, returns[benchmark])
            )
            metrics_row["tracking_error"] = tracking_error(
                portfolio_ret, returns[benchmark]
            )
        export_df = pd.concat(
            [export_df, pd.DataFrame([metrics_row])], ignore_index=True
        )
    return export_df.to_csv(index=False)


def _holdings_from_csv(uploaded) -> pd.DataFrame:
    """Parse CSV as weights or shares; convert shares to weights via latest prices."""
    mode, df = parse_csv(uploaded)
    if mode == "weights":
        return df

    tickers = df["ticker"].tolist()
    close = _download_close_prices(tuple(sorted(tickers)), "5d")
    prices = latest_prices_from_close(close, tickers)
    return weights_from_shares(df, prices)


def _ticker_has_price(symbol: str) -> bool:
    """Return True when Yahoo Finance returns a recent close for the symbol."""
    return has_recent_price(symbol, _download_close_prices)


def render_portfolio_editor() -> pd.DataFrame:
    """Render the editable holdings table and return cleaned holdings."""
    if "portfolio_df" not in st.session_state:
        st.session_state.portfolio_df = default_portfolio()

    st.markdown("**Quick start**")
    sample_name = st.selectbox(
        "Sample portfolio",
        SAMPLE_PORTFOLIO_LABELS,
        label_visibility="collapsed",
        placeholder="Choose a sample…",
    )
    if st.button("Load sample", type="primary", key="load_sample", width="stretch") and sample_name:
        st.session_state.portfolio_df = load_sample_portfolio(sample_name)
        _reset_portfolio_editor_widget()
        st.rerun()

    weight_cols = st.columns(2)
    holdings_snapshot = clean_holdings(st.session_state.portfolio_df)

    with weight_cols[0]:
        if st.button("Equal weight", type="secondary", key="equal_weight", width="stretch"):
            st.session_state.portfolio_df = apply_equal_weights(holdings_snapshot)
            _reset_portfolio_editor_widget()
            st.rerun()
    with weight_cols[1]:
        if st.button("Normalize to 100%", type="primary", key="normalize_weights", width="stretch"):
            st.session_state.portfolio_df = normalize_weights(holdings_snapshot)
            _reset_portfolio_editor_widget()
            st.rerun()

    with st.expander("Saved portfolios"):
        portfolio_name = st.text_input(
            "Portfolio name",
            placeholder="e.g. Retirement",
            key="saved_portfolio_name",
        )
        saved_names = list_portfolios()
        load_name = st.selectbox(
            "Load saved",
            [""] + saved_names,
            format_func=lambda name: "Select a saved portfolio…" if not name else name,
            key="saved_portfolio_select",
        )
        save_cols = st.columns(2)
        with save_cols[0]:
            if st.button("Save", type="secondary", width="stretch"):
                if not portfolio_name.strip():
                    st.error("Enter a name before saving.")
                else:
                    try:
                        save_portfolio(portfolio_name, holdings_snapshot)
                        st.session_state.saved_portfolio_feedback = (
                            f"Saved **{portfolio_name.strip()}**."
                        )
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        with save_cols[1]:
            if st.button("Delete", type="secondary", width="stretch"):
                target = load_name or portfolio_name.strip()
                if not target:
                    st.error("Select or enter a portfolio name to delete.")
                else:
                    try:
                        delete_portfolio(target)
                        st.session_state.saved_portfolio_feedback = (
                            f"Deleted **{target}**."
                        )
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        if load_name and st.button("Load saved", type="primary", width="stretch"):
            try:
                st.session_state.portfolio_df = load_portfolio(load_name)
                _reset_portfolio_editor_widget()
                st.session_state.saved_portfolio_feedback = f"Loaded **{load_name}**."
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if feedback := st.session_state.pop("saved_portfolio_feedback", None):
            st.success(feedback)

    with st.expander("Add tickers"):
        new_tickers_text = st.text_input(
            "Ticker or company name (comma-separated)",
            placeholder="AAPL, apple, Microsoft",
        )
        quick_add = st.multiselect(
            "Quick add",
            DEFAULT_TICKERS,
            placeholder="Pick tickers to add…",
        )
        if st.button("Add tickers", type="secondary", width="stretch"):
            text_queries = [t.strip() for t in new_tickers_text.split(",") if t.strip()]
            text_queries.extend(quick_add)
            if text_queries:
                resolved, failed, labels = resolve_ticker_queries(
                    text_queries,
                    validate=_ticker_has_price,
                )
                if resolved:
                    st.session_state.portfolio_df = add_tickers(
                        st.session_state.portfolio_df, resolved
                    )
                    added_labels = ", ".join(
                        f"**{symbol}** ({labels.get(symbol, symbol)})"
                        for symbol in resolved
                    )
                    st.session_state.add_tickers_success = f"Added: {added_labels}"
                    _reset_portfolio_editor_widget()
                if failed:
                    st.session_state.add_tickers_failed = (
                        f"Could not find: {', '.join(failed)}"
                    )
                if resolved or failed:
                    st.rerun()

        if success_msg := st.session_state.pop("add_tickers_success", None):
            st.success(success_msg)
        if failed_msg := st.session_state.pop("add_tickers_failed", None):
            st.warning(failed_msg)

        st.caption(
            "Names are case-insensitive. Ambiguous names use the top Yahoo Finance match."
        )

    with st.expander("Import CSV"):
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

    st.markdown("**Holdings & weights**")
    holdings_snapshot = clean_holdings(st.session_state.portfolio_df)
    show_shares = st.checkbox(
        "Show estimated shares",
        value=st.session_state.get("show_estimated_shares", False),
        key="show_estimated_shares",
    )

    editor_df = holdings_snapshot.copy()
    column_config = {
        "ticker": st.column_config.TextColumn("Ticker", required=True),
        "weight_pct": st.column_config.NumberColumn(
            "Weight %",
            min_value=0.0,
            max_value=100.0,
            step=0.1,
            format="%.1f",
        ),
    }

    if show_shares:
        ref_value = st.number_input(
            "Reference portfolio value ($)",
            min_value=1000,
            value=st.session_state.get("reference_portfolio_value", 10_000),
            step=1000,
            key="reference_portfolio_value",
        )
        tickers = holdings_snapshot["ticker"].tolist()
        missing_prices: list[str] = []
        if tickers:
            try:
                close = _download_close_prices(tuple(sorted(tickers)), "5d")
                prices = latest_prices_from_close(close, tickers)
                missing_prices = [t for t in tickers if t not in prices]
                editor_df["shares"] = shares_from_weights(
                    holdings_snapshot, prices, float(ref_value)
                )
            except Exception:
                editor_df["shares"] = float("nan")
                missing_prices = tickers
        column_config["shares"] = st.column_config.NumberColumn(
            "Est. shares",
            disabled=True,
            format="%.2f",
        )
        if missing_prices:
            st.caption(f"No price available for: {', '.join(missing_prices)}")

    edited = st.data_editor(
        editor_df,
        num_rows="dynamic",
        column_config=column_config,
        hide_index=True,
        width="stretch",
        key="portfolio_editor",
    )

    if "shares" in edited.columns:
        edited = edited.drop(columns=["shares"])

    holdings = clean_holdings(edited)
    st.session_state.portfolio_df = holdings

    total = weights_sum(holdings)
    if weights_are_valid(holdings):
        st.success(f"Total allocation: **{total:.1f}%**")
    else:
        st.warning(
            f"Total allocation: **{total:.1f}%** — weights must sum to 100%"
        )

    st.caption(
        "Edit weight % directly or use + to add rows. "
        "Estimated shares use your reference portfolio value and latest prices."
    )
    return holdings


def render_cost_basis_editor(tickers: list[str]) -> dict[str, dict[str, float]]:
    """Collect shares and average cost per holding, returning entered rows only.

    Cost basis is kept separate from the allocation table on purpose: weights
    describe the portfolio you want, cost basis records what you actually paid,
    and one is useful without the other.
    """
    stored = st.session_state.get("cost_basis", {})
    editor_df = pd.DataFrame(
        {
            "ticker": tickers,
            "shares": [stored.get(t, {}).get("shares") for t in tickers],
            "avg_cost": [stored.get(t, {}).get("avg_cost") for t in tickers],
        }
    )
    # Coerce to float: an all-empty column would otherwise be object dtype and
    # the editor parses typed values against the column's type. Empty cells
    # still display as "None" — that is the grid's own missing-number
    # rendering, which a NumberColumn gives no way to override.
    for column in ("shares", "avg_cost"):
        editor_df[column] = pd.to_numeric(editor_df[column], errors="coerce")

    edited = st.data_editor(
        editor_df,
        hide_index=True,
        width="stretch",
        key="cost_basis_editor",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", disabled=True),
            # step drives rounding on entry, not just the spinner increment:
            # a step of 1.0 silently turns 180.50 into 180. Fractional shares
            # and cent-level cost basis both have to survive being typed.
            "shares": st.column_config.NumberColumn(
                "Shares", min_value=0.0, step=0.0001, format="%.4f"
            ),
            "avg_cost": st.column_config.NumberColumn(
                "Avg cost / share ($)", min_value=0.0, step=0.01, format="%.2f"
            ),
        },
    )

    cost_basis: dict[str, dict[str, float]] = {}
    for _, row in edited.iterrows():
        shares = row["shares"]
        avg_cost = row["avg_cost"]
        if pd.isna(shares) or pd.isna(avg_cost):
            continue
        if shares <= 0 or avg_cost <= 0:
            continue
        cost_basis[row["ticker"]] = {
            "shares": float(shares),
            "avg_cost": float(avg_cost),
        }

    st.session_state.cost_basis = cost_basis
    return cost_basis


def render_position_metrics(position) -> None:
    """Render the risk metric cards for a single holding."""
    metric_defs = [
        ("VaR (95%)", position.metrics["var"], "var"),
        ("Max Drawdown", position.metrics["max_drawdown"], "max_drawdown"),
        ("Sharpe Ratio", position.metrics["sharpe"], "sharpe"),
        ("Sortino Ratio", position.metrics["sortino"], "sortino"),
    ]
    if position.metrics["beta"] is not None:
        metric_defs.append(("Beta", position.metrics["beta"], "beta"))

    cols = st.columns(len(metric_defs))
    for column, (label, value, metric_key) in zip(cols, metric_defs):
        with column:
            render_risk_metric(label, value, metric_key, show_learn_more=False)


def render_positions_tab(
    returns: pd.DataFrame,
    close: pd.DataFrame,
    valid_weights: dict[str, float],
    benchmark: str,
) -> None:
    """Render a full analysis section for every holding."""
    tickers = sorted(valid_weights)
    if not tickers:
        st.info("Add holdings with weights to see individual stock analysis.")
        return

    with st.expander("Cost basis — enter what you paid", expanded=False):
        st.caption(
            "Optional. Shares and average cost per share drive the gain/loss "
            "figures below. Rows left blank show “—” rather than a guess."
        )
        cost_basis = render_cost_basis_editor(tickers)

    positions = build_positions(
        returns, close, valid_weights, benchmark, cost_basis
    )

    if cost_basis:
        invested = sum(p.pnl.cost_basis or 0 for p in positions)
        current_value = sum(p.pnl.market_value or 0 for p in positions)
        if invested > 0:
            total_gain = current_value - invested
            st.metric(
                "Total value of priced positions",
                f"${current_value:,.2f}",
                delta=f"{total_gain:+,.2f} ({total_gain / invested:+.2%})",
            )
            st.caption(
                "Covers only holdings with a cost basis entered above, so it "
                "may not be your whole portfolio."
            )

    render_color_legend()
    colors = series_color_map(tickers)

    for position in positions:
        st.divider()
        render_position_header(
            position.ticker,
            position.weight_pct,
            position.risk_pct,
            position.risk_share,
            position.levels,
            position.pnl,
        )

        chart = (
            position_price_chart(
                close[position.ticker],
                position.levels,
                color=colors[position.ticker],
                avg_cost=position.pnl.avg_cost,
            )
            if position.ticker in close.columns
            else None
        )
        if chart is not None:
            st.plotly_chart(
                chart, width="stretch", key=f"price_{position.ticker}"
            )

        render_price_levels(position.levels)
        render_position_metrics(position)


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
        sortino = safe_sortino_ratio(r)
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
                "Ann. Return": annualized_return(r),
                "Ann. Volatility": annualized_volatility(r),
                "Sharpe Ratio": sharpe if sharpe is not None else float("nan"),
                "Sortino Ratio": sortino if sortino is not None else float("nan"),
                beta_column: beta_value,
            }
        )

    df = pd.DataFrame(rows)
    render_color_legend()
    st.dataframe(
        style_metrics_table(df, beta_column=beta_column),
        hide_index=True,
        width="stretch",
    )


def _benchmark_comparison_row(
    label: str,
    series: pd.Series,
    benchmark_series: pd.Series | None,
) -> dict[str, object]:
    row = {
        "Name": label,
        "Ann. Return": annualized_return(series),
        "Ann. Volatility": annualized_volatility(series),
        "Sharpe": safe_sharpe_ratio(series),
        "Sortino": safe_sortino_ratio(series),
        "Max Drawdown": max_drawdown(series),
    }
    if benchmark_series is not None:
        row["Excess Return"] = excess_return_vs_benchmark(series, benchmark_series)
        row["Tracking Error"] = tracking_error(series, benchmark_series)
    return row


def render_benchmark_comparison(
    portfolio_ret: pd.Series,
    benchmark: str,
    returns: pd.DataFrame,
) -> None:
    """Render a side-by-side portfolio vs benchmark metrics table."""
    if benchmark not in returns.columns:
        st.caption(f"Benchmark **{benchmark}** is not available for comparison.")
        return

    benchmark_ret = returns[benchmark].dropna()
    rows = [
        _benchmark_comparison_row("Portfolio", portfolio_ret, benchmark_ret),
        _benchmark_comparison_row(benchmark, benchmark_ret, None),
    ]

    # Formatted to strings here rather than left numeric with a Styler na_rep:
    # the grid renders missing numeric cells as "None" regardless of na_rep,
    # and "excess return vs itself" is genuinely not applicable for the
    # benchmark row rather than a missing value.
    percent_cols = frozenset(
        {
            "Ann. Return",
            "Ann. Volatility",
            "Max Drawdown",
            "Excess Return",
            "Tracking Error",
        }
    )
    column_order = (
        "Ann. Return",
        "Ann. Volatility",
        "Sharpe",
        "Sortino",
        "Max Drawdown",
        "Excess Return",
        "Tracking Error",
    )

    formatted = []
    for row in rows:
        display = {"Name": row["Name"]}
        for column in column_order:
            value = row.get(column)
            if value is None or (isinstance(value, float) and pd.isna(value)):
                display[column] = "—"
            elif column in percent_cols:
                display[column] = f"{value:.2%}"
            else:
                display[column] = f"{value:.2f}"
        formatted.append(display)

    st.dataframe(
        pd.DataFrame(formatted).set_index("Name"),
        width="stretch",
    )


def render_portfolio_metrics(
    portfolio_ret: pd.Series,
    benchmark: str,
    returns: pd.DataFrame,
    valid_weights: dict[str, float],
) -> None:
    """Render portfolio-level risk metric cards."""
    port_sharpe = safe_sharpe_ratio(portfolio_ret)
    port_sortino = safe_sortino_ratio(portfolio_ret)
    port_beta = None
    beta_label = f"Beta vs {benchmark}"
    show_beta = (
        benchmark in returns.columns
        and valid_weights.get(benchmark, 0) < 100
    )
    if show_beta:
        port_beta = safe_beta(portfolio_ret, returns[benchmark])

    metric_defs: list[tuple[str, float | None, str]] = [
        ("VaR (95%)", var_95(portfolio_ret), "var"),
        ("Max Drawdown", max_drawdown(portfolio_ret), "max_drawdown"),
        ("Sharpe Ratio", port_sharpe, "sharpe"),
        ("Sortino Ratio", port_sortino, "sortino"),
    ]
    if show_beta and port_beta is not None:
        metric_defs.append((beta_label, port_beta, "beta"))

    port_cols = st.columns(len(metric_defs))
    for column, (label, value, metric_key) in zip(port_cols, metric_defs):
        with column:
            render_risk_metric(label, value, metric_key)


st.set_page_config(
    page_title="Stock Risk Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    "<style>\n"
    + css_variables()
    + f"""
    .stApp {{
        background-color: var(--page-bg);
        color: var(--text);
        font-family: "Source Sans Pro", sans-serif;
    }}

    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > section,
    [data-testid="stMain"],
    [data-testid="block-container"] {{
        background-color: var(--page-bg);
    }}

    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        background-color: var(--sidebar-bg);
    }}

    [data-testid="stSidebar"] {{
        color: var(--text);
    }}

    h1, [data-testid="stMarkdownContainer"] h1 {{
        color: var(--text) !important;
        font-size: 2.4rem !important;
        font-weight: 700 !important;
    }}

    h2, [data-testid="stMarkdownContainer"] h2,
    [data-testid="stHeader"] {{
        color: var(--text) !important;
        font-size: 1.5rem !important;
        font-weight: 600 !important;
    }}

    h3, [data-testid="stMarkdownContainer"] h3 {{
        color: var(--text) !important;
        font-size: 1.15rem !important;
        font-weight: 600 !important;
    }}

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span {{
        color: var(--text);
    }}

    [data-testid="stCaptionContainer"] p,
    label, .stSelectbox label, .stTextInput label,
    .stMultiSelect label, .stFileUploader label {{
        color: var(--text-muted) !important;
    }}

    [data-testid="stMetricLabel"] {{
        color: var(--text-secondary) !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }}

    [data-testid="stMetricValue"] {{
        color: var(--metric-value) !important;
        font-size: 1.75rem !important;
        font-weight: 700 !important;
    }}

    div[data-testid="stMetric"] {{
        background-color: var(--card-bg);
        border: var(--card-border);
        border-radius: 12px;
        box-shadow: var(--card-glow);
        padding: 10px 14px;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: var(--card-bg) !important;
        border: var(--card-border) !important;
        border-radius: 12px !important;
        box-shadow: var(--card-glow) !important;
    }}

    .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, {BRAND_PRIMARY}, {BRAND_DEEP});
        color: #ffffff;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }}

    .stButton > button[kind="primary"]:hover {{
        background: linear-gradient(135deg, {BRAND_PRIMARY}, {BRAND_ACCENT});
        color: #ffffff;
        border: none;
    }}

    .stButton > button[kind="secondary"] {{
        background-color: transparent;
        color: var(--metric-value);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        font-weight: 500;
    }}

    .stButton > button[kind="secondary"]:hover {{
        background-color: rgba(59, 130, 246, 0.08);
        color: var(--metric-value);
        border-color: rgba(148, 163, 184, 0.25);
    }}

    [data-testid="stAlert"][data-basename="stWarning"] {{
        background-color: rgba(248, 113, 113, 0.1);
        border-left: 4px solid var(--warn);
        color: var(--text);
    }}

    [data-testid="stAlert"][data-basename="stInfo"] {{
        background-color: rgba(59, 130, 246, 0.1);
        border-left: 4px solid var(--primary);
        color: var(--text);
    }}

    [data-testid="stAlert"][data-basename="stSuccess"] {{
        background-color: rgba(45, 212, 168, 0.1);
        border-left: 4px solid var(--positive);
        color: var(--text);
    }}

    [data-testid="stAlert"][data-basename="stError"] {{
        background-color: rgba(248, 113, 113, 0.12);
        border-left: 4px solid var(--warn);
        color: var(--text);
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 4px;
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 8px 16px;
        color: var(--text-secondary);
        background-color: transparent;
        border-bottom: none !important;
    }}

    .stTabs [aria-selected="true"] {{
        color: var(--primary) !important;
        background-color: var(--nav-active-bg) !important;
        border-left: 3px solid var(--primary) !important;
        border-bottom: none !important;
    }}

    [data-testid="stDataEditor"] {{
        background-color: var(--card-bg);
        border-radius: 12px;
        border: var(--card-border);
        box-shadow: var(--card-glow);
    }}

    [data-testid="stDataEditor"] [data-testid="glideDataEditor"] {{
        background-color: var(--table-row-bg);
    }}

    [data-testid="stDataFrame"] {{
        background-color: var(--card-bg);
        border-radius: 12px;
        border: var(--card-border);
        box-shadow: var(--card-glow);
    }}

    [data-testid="stExpander"] details {{
        background-color: var(--card-bg);
        border: var(--card-border);
        border-radius: 12px;
        box-shadow: var(--card-glow);
    }}

    [data-testid="stExpander"] summary {{
        color: var(--text);
    }}

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {{
        background-color: var(--card-bg);
        border-color: var(--border-subtle);
        color: var(--text);
    }}

    hr {{
        border-color: var(--border-subtle);
    }}
    </style>
    """,
    unsafe_allow_html=True,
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
    holdings = render_portfolio_editor()

if holdings.empty:
    st.warning("Add at least one ticker to your portfolio.")
    st.stop()

tickers = holdings["ticker"].tolist()
returns_result = load_returns(tickers, period, benchmark, _download_close_prices)

for ticker, reason in returns_result.dropped.items():
    st.warning(f"**{ticker}**: {reason}")

if not returns_result.ok:
    st.error(returns_result.error)
    st.stop()

returns = returns_result.returns
close_prices = returns_result.close

date_range = ""
if returns.index.size > 0:
    start = returns.index.min().strftime("%b %d, %Y")
    end = returns.index.max().strftime("%b %d, %Y")
    date_range = f"{start} – {end} ({len(returns)} days)"

weights = df_to_weights(holdings)
valid_weights, dropped_weights, covered_pct = reconcile_weights(
    weights, returns.columns
)
weights_ok = weights_are_valid(holdings) and bool(valid_weights)

render_hero(period, len(valid_weights), date_range, weights_ok)

if dropped_weights:
    dropped_summary = ", ".join(
        f"**{ticker}** ({weight:.1f}%)"
        for ticker, weight in sorted(
            dropped_weights.items(), key=lambda item: -item[1]
        )
    )
    st.warning(
        f"No usable price data for {dropped_summary}. "
        f"Metrics below cover the remaining {covered_pct:.1f}% of your "
        "allocation, rescaled to 100%."
    )

portfolio_ret = None
port_sharpe = None
port_drawdown = None
port_var = None

if weights_ok:
    portfolio_ret = portfolio_returns(returns, valid_weights)
    port_sharpe = safe_sharpe_ratio(portfolio_ret)
    port_drawdown = max_drawdown(portfolio_ret)
    port_var = var_95(portfolio_ret)

holding_cols = [c for c in returns.columns if c in valid_weights]
avg_corr = average_pairwise_correlation(returns[holding_cols])

(
    tab_overview,
    tab_positions,
    tab_holdings,
    tab_charts,
    tab_learn,
) = st.tabs(["Overview", "Positions", "Holdings", "Charts", "Learn"])

with tab_overview:
    if weights_ok and portfolio_ret is not None:
        render_concentration_warnings(valid_weights)
        st.info(generate_portfolio_insight(port_sharpe, port_drawdown, port_var))
        render_health_summary(
            port_sharpe,
            port_drawdown,
            len(valid_weights),
            avg_corr,
            weights_ok,
        )

        alloc_cols = st.columns([1, 1])
        with alloc_cols[0]:
            st.subheader("Allocation")
            pie_fig = allocation_pie_chart(valid_weights)
            if pie_fig is not None:
                st.plotly_chart(pie_fig, width="stretch")
        with alloc_cols[1]:
            st.subheader("Sector Exposure")
            sector_map = _fetch_ticker_sectors(tuple(sorted(valid_weights.keys())))
            sector_alloc = sector_weights(valid_weights, sector_map)
            sector_fig = sector_exposure_chart(sector_alloc)
            if sector_fig is not None:
                st.plotly_chart(sector_fig, width="stretch")
            unknown = [t for t, sector in sector_map.items() if sector == "Unknown"]
            if unknown:
                st.caption(f"No sector data for: {', '.join(unknown)}")

        st.subheader("Portfolio Risk Profile")
        render_portfolio_metrics(
            portfolio_ret, benchmark, returns, valid_weights
        )
        st.subheader(f"Portfolio vs {benchmark}")
        render_benchmark_comparison(portfolio_ret, benchmark, returns)

        analyzed_holdings = pd.DataFrame(
            {
                "ticker": list(valid_weights.keys()),
                "weight_pct": list(valid_weights.values()),
            }
        )
        export_csv = _build_export_csv(
            analyzed_holdings, portfolio_ret, benchmark, returns
        )
        st.download_button(
            "Download report (CSV)",
            data=export_csv,
            file_name="portfolio_risk_report.csv",
            mime="text/csv",
            type="secondary",
        )
    else:
        st.info(
            "Adjust weights so they sum to 100%, or click **Normalize to 100%** "
            "in the sidebar, to view portfolio-level risk metrics."
        )

    st.subheader("Cumulative Returns")
    chart_returns = returns[[c for c in returns.columns if c in valid_weights]].copy()
    if portfolio_ret is not None:
        chart_returns["Portfolio"] = portfolio_ret
    comparison_choices = st.multiselect(
        "Compare against",
        options=list(COMPARISON_OPTIONS.keys()),
        default=["SPY"],
        format_func=comparison_legend_label,
        placeholder="Select benchmarks or sector ETFs…",
    )
    compare_tickers = [t for t in comparison_choices if t not in chart_returns.columns]
    comparison = load_comparison_returns(
        compare_tickers, period, chart_returns.index, _download_close_prices
    )
    for message in comparison.warnings:
        st.warning(message)
    st.plotly_chart(
        cumulative_returns_chart(chart_returns, comparison.returns),
        width="stretch",
    )
    st.caption(CHART_GUIDE["cumulative"])

with tab_positions:
    st.subheader("Individual Stock Analysis")
    st.caption(
        "One section per holding: current price and levels, its share of the "
        "portfolio, its share of the portfolio's risk, and gain/loss against "
        "your cost basis."
    )
    render_positions_tab(returns, close_prices, valid_weights, benchmark)

with tab_holdings:
    st.subheader("Individual Ticker Metrics")
    render_individual_metrics(returns, benchmark)

with tab_charts:
    st.subheader("Drawdown")
    drawdown_returns = pd.DataFrame({"Portfolio": portfolio_ret}) if portfolio_ret is not None else pd.DataFrame()
    benchmark_series = returns[benchmark] if benchmark in returns.columns else None
    drawdown_fig = drawdown_chart(
        drawdown_returns,
        benchmark_returns=benchmark_series,
        benchmark_label=benchmark,
    )
    if drawdown_fig is None:
        st.info("Not enough data for drawdown chart.")
    else:
        st.plotly_chart(drawdown_fig, width="stretch")
        st.caption("Underwater drawdown from prior peaks. Deeper valleys mean larger losses.")

    st.subheader("Rolling 30-Day Volatility (Annualized)")
    rolling_returns = returns[[c for c in returns.columns if c in valid_weights]]
    rolling_fig = rolling_volatility_chart(rolling_returns)
    if rolling_fig is None:
        st.info("Not enough data for rolling volatility chart.")
    else:
        st.plotly_chart(rolling_fig, width="stretch")
        st.caption(CHART_GUIDE["volatility"])

    st.subheader("Correlation Heatmap")
    st.plotly_chart(
        correlation_heatmap(rolling_returns), width="stretch"
    )
    st.caption(CHART_GUIDE["correlation"])

with tab_learn:
    render_learn_tab()

st.caption(
    "Historical risk metrics only — not financial advice. "
    "Past performance does not guarantee future results."
)
