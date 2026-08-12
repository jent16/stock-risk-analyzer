"""UI helpers for color-coded risk metrics and plain-English explanations."""

from typing import Literal

import numpy as np
import pandas as pd
import streamlit as st

from theme import cell_bg_colors, risk_colors, theme_dict

RiskLevel = Literal["good", "neutral", "bad"]

METRIC_COPY: dict[str, str] = {
    "var": (
        "On a typical bad day, you might lose about this much. "
        "More negative means higher risk."
    ),
    "max_drawdown": (
        "Largest peak-to-trough drop in the period. "
        "Shows your worst-case pain during the window."
    ),
    "sharpe": (
        "Return earned per unit of risk. Above 1 is generally good; "
        "below 0.5 is weak."
    ),
    "sortino": (
        "Like Sharpe, but only penalizes downside volatility. "
        "Higher is better."
    ),
    "beta": (
        "How much the holding moves with the market. "
        "1.0 is market-like; above 1 is more volatile."
    ),
}

METRIC_GUIDE: dict[str, str] = {
    "VaR (95%)": (
        "Value at Risk estimates the loss you might expect on a bad day. "
        "We use the 5th percentile of daily returns — meaning 95% of days "
        "were better than this. It is a historical snapshot, not a forecast."
    ),
    "Max Drawdown": (
        "Maximum drawdown is the largest peak-to-trough decline during the "
        "period. It answers: 'What was the worst slump before recovering?' "
        "Large drawdowns test how much loss you can tolerate emotionally."
    ),
    "Sharpe Ratio": (
        "The Sharpe ratio measures return per unit of risk, annualized. "
        "Higher is better — it means you earned more return for each unit "
        "of volatility. Compare it across portfolios or time periods, not "
        "in isolation."
    ),
    "Beta": (
        "Beta compares a holding's movement to a benchmark (e.g. SPY). "
        "Beta of 1.0 moves with the market; above 1 is more volatile; "
        "below 1 is more defensive. Beta does not measure total risk — only "
        "market-linked risk."
    ),
}

CHART_GUIDE: dict[str, str] = {
    "cumulative": (
        "Each line shows how $1 would have grown over time. The dashed "
        "Portfolio line is your weighted combination. Thin dashed lines are "
        "optional benchmark or sector comparisons. Steeper upward slopes "
        "mean stronger returns; deeper dips mean larger losses."
    ),
    "volatility": (
        "Rolling volatility shows how bumpy the ride has been. Spikes mean "
        "the market (or your holdings) were swinging more wildly during "
        "that window. Lower, stable volatility generally means calmer periods."
    ),
    "correlation": (
        "Correlation measures how similarly two holdings move. Values near 1 "
        "mean they rise and fall together; near -1 means they move opposite. "
        "Lower average correlation across holdings usually means better "
        "diversification."
    ),
}

SAMPLE_PORTFOLIO_LABELS = ["Balanced", "Aggressive", "Conservative"]

THEME = theme_dict()
COLORS = risk_colors()
CELL_BG_COLORS = cell_bg_colors()


def metric_border_color(metric_key: str, level: RiskLevel) -> str:
    """Return left-border color for a metric card."""
    if metric_key in ("var", "max_drawdown"):
        return COLORS["neutral"]
    if level == "good":
        return COLORS["good"]
    if level == "bad":
        return COLORS["bad"]
    return COLORS["neutral"]


def classify_metric(metric_key: str, value: float | None) -> RiskLevel:
    """Classify a raw metric value as good, neutral, or bad."""
    if value is None:
        return "neutral"

    if metric_key == "var":
        if value >= -0.02:
            return "good"
        if value < -0.04:
            return "bad"
        return "neutral"

    if metric_key == "max_drawdown":
        if value >= -0.15:
            return "good"
        if value < -0.30:
            return "bad"
        return "neutral"

    if metric_key == "sharpe":
        if value >= 1.0:
            return "good"
        if value < 0.5:
            return "bad"
        return "neutral"

    if metric_key == "sortino":
        if value >= 1.0:
            return "good"
        if value < 0.5:
            return "bad"
        return "neutral"

    if metric_key == "beta":
        if 0.8 <= value <= 1.2:
            return "good"
        if value > 1.3 or value < 0.5:
            return "bad"
        return "neutral"

    return "neutral"


def classify_overall_risk(
    sharpe: float | None, drawdown: float | None
) -> str:
    """Return overall risk label from Sharpe and max drawdown."""
    if sharpe is not None and sharpe < 0.5:
        return "High"
    if drawdown is not None and drawdown < -0.30:
        return "High"
    if (
        sharpe is not None
        and sharpe >= 1.0
        and drawdown is not None
        and drawdown >= -0.15
    ):
        return "Low"
    return "Moderate"


def classify_diversification(avg_corr: float | None) -> str:
    """Return diversification label from average pairwise correlation."""
    if avg_corr is None:
        return "N/A"
    if avg_corr < 0.5:
        return "Good"
    if avg_corr > 0.7:
        return "Concentrated"
    return "Moderate"


def average_pairwise_correlation(returns: pd.DataFrame) -> float | None:
    """Compute mean off-diagonal correlation across holdings."""
    if returns.shape[1] < 2:
        return None
    corr = returns.corr().values
    n = corr.shape[0]
    mask = ~np.eye(n, dtype=bool)
    values = corr[mask]
    if len(values) == 0:
        return None
    return float(np.mean(values))


def concentration_warnings(
    weights: dict[str, float],
    *,
    single_threshold: float = 25.0,
    top3_threshold: float = 75.0,
) -> list[str]:
    """Return concentration risk warnings for a weight allocation."""
    if not weights:
        return []

    warnings: list[str] = []
    ranked = sorted(weights.items(), key=lambda item: -item[1])

    for ticker, weight in ranked:
        if weight > single_threshold:
            warnings.append(
                f"**{ticker}** is {weight:.1f}% of the portfolio "
                f"(above {single_threshold:.0f}% threshold)."
            )

    if len(ranked) >= 3:
        top_three = sum(weight for _, weight in ranked[:3])
        if top_three > top3_threshold:
            warnings.append(
                f"Top 3 holdings total **{top_three:.1f}%** "
                f"(above {top3_threshold:.0f}% threshold)."
            )

    return warnings


def render_concentration_warnings(weights: dict[str, float]) -> None:
    """Display concentration warnings when allocations are heavily skewed."""
    for message in concentration_warnings(weights):
        st.warning(message)


def render_hero(
    period: str,
    n_holdings: int,
    date_range: str,
    weights_ok: bool,
) -> None:
    """Render branded header with status badges."""
    alloc_badge = "100% allocated" if weights_ok else "Weights incomplete"
    alloc_color = COLORS["good"] if weights_ok else COLORS["bad"]

    st.markdown(
        f"""
        <div style="margin-bottom: 1rem;">
            <h1 style="margin-bottom: 0.25rem; color: {THEME['text_primary']};
                font-size: 2.4rem; font-weight: 700;">
                Stock Risk Analyzer
            </h1>
            <p style="color: {THEME['text_muted']}; font-size: 0.95rem; margin-top: 0;">
                Understand your portfolio risk — in plain English.
            </p>
            <div style="display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px;">
                <span style="background: {THEME['badge_bg']}; color: {THEME['text_primary']};
                    padding: 4px 10px; border-radius: 12px; font-size: 0.8rem;
                    border: {THEME['card_border']};">{period}</span>
                <span style="background: {THEME['badge_bg']}; color: {THEME['text_primary']};
                    padding: 4px 10px; border-radius: 12px; font-size: 0.8rem;
                    border: {THEME['card_border']};">
                    {n_holdings} holdings
                </span>
                <span style="background: {THEME['badge_bg']}; color: {THEME['text_primary']};
                    padding: 4px 10px; border-radius: 12px; font-size: 0.8rem;
                    border: {THEME['card_border']};">{date_range}</span>
                <span style="background: {alloc_color}22; color: {alloc_color};
                    padding: 4px 10px; border-radius: 12px; font-size: 0.8rem;
                    font-weight: 600;">{alloc_badge}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_health_summary(
    port_sharpe: float | None,
    port_drawdown: float | None,
    n_holdings: int,
    avg_corr: float | None,
    weights_ok: bool,
) -> None:
    """Render portfolio health pills."""
    overall = classify_overall_risk(port_sharpe, port_drawdown)
    diversification = classify_diversification(avg_corr)
    allocation = "Complete" if weights_ok else "Incomplete"

    cols = st.columns(4)
    with cols[0]:
        with st.container(border=True):
            st.metric("Overall risk", overall)
    with cols[1]:
        with st.container(border=True):
            st.metric("Diversification", diversification)
    with cols[2]:
        with st.container(border=True):
            st.metric("Holdings", n_holdings)
    with cols[3]:
        with st.container(border=True):
            st.metric("Allocation", allocation)


def generate_portfolio_insight(
    port_sharpe: float | None,
    port_drawdown: float | None,
    port_var: float | None,
) -> str:
    """Build a one-sentence narrative summary of portfolio risk."""
    parts: list[str] = []

    if port_sharpe is not None:
        if port_sharpe >= 1.0:
            parts.append(
                f"a Sharpe ratio of {port_sharpe:.2f} suggests solid risk-adjusted returns"
            )
        elif port_sharpe < 0.5:
            parts.append(
                f"a Sharpe ratio of {port_sharpe:.2f} indicates weak return per unit of risk"
            )
        else:
            parts.append(
                f"a Sharpe ratio of {port_sharpe:.2f} is moderate by historical standards"
            )

    if port_drawdown is not None:
        if port_drawdown < -0.30:
            parts.append(
                f"a max drawdown of {port_drawdown:.1%} shows significant past swings"
            )
        elif port_drawdown >= -0.15:
            parts.append(
                f"a max drawdown of {port_drawdown:.1%} has been relatively contained"
            )
        else:
            parts.append(
                f"a max drawdown of {port_drawdown:.1%} reflects meaningful volatility"
            )

    if port_var is not None and not parts:
        parts.append(
            f"your typical bad-day loss (VaR) is about {port_var:.1%}"
        )

    if not parts:
        return "Add holdings and set weights to 100% to see a portfolio summary."

    return "Your portfolio shows " + ", and ".join(parts) + "."


RISK_SHARE_COPY: dict[str, str] = {
    "bad": "drives more of the portfolio's risk than its size suggests",
    "good": "contributes less risk than its size suggests",
    "neutral": "contributes risk roughly in line with its size",
}


def format_signed_currency(amount: float) -> str:
    """Format a gain or loss with an explicit sign."""
    sign = "+" if amount >= 0 else "−"
    return f"{sign}${abs(amount):,.2f}"


def format_signed_percent(fraction: float) -> str:
    """Format a gain or loss percentage with an explicit sign."""
    sign = "+" if fraction >= 0 else "−"
    return f"{sign}{abs(fraction):.2%}"


def render_position_header(
    ticker: str,
    weight_pct: float,
    risk_pct: float | None,
    risk_share: str,
    levels,
    pnl,
) -> None:
    """Render the headline row for one holding: price, P&L, weight, risk share."""
    risk_color = COLORS.get(risk_share, COLORS["neutral"])
    price = f"${levels.current:,.2f}" if levels is not None else "N/A"
    risk_display = "—" if risk_pct is None else f"{risk_pct:.1f}%"

    if pnl.known:
        change_color = COLORS["good"] if pnl.gain_amount >= 0 else COLORS["bad"]
        change = (
            f"{format_signed_percent(pnl.gain_pct)} "
            f"({format_signed_currency(pnl.gain_amount)})"
        )
        change_note = f"since purchase at ${pnl.avg_cost:,.2f}"
    else:
        change_color = THEME["text_muted"]
        change = "—"
        change_note = "add shares and avg cost to see gain/loss"

    st.markdown(
        f"""
        <div style="
            background: {THEME['card_bg']};
            border: {THEME['card_border']};
            border-left: 3px solid {risk_color};
            padding: 14px 18px;
            border-radius: 12px;
            margin-bottom: 10px;
            box-shadow: {THEME['card_glow']};
            display: flex; flex-wrap: wrap; gap: 28px; align-items: baseline;
        ">
            <div>
                <div style="font-size: 1.35rem; font-weight: 700;
                    color: {THEME['text_primary']};">{ticker}</div>
                <div style="font-size: 0.72rem; color: {THEME['text_muted']};
                    text-transform: uppercase; letter-spacing: 0.04em;">
                    current price
                </div>
                <div style="font-size: 1.5rem; font-weight: 700;
                    color: {THEME['metric_value']};">{price}</div>
            </div>
            <div>
                <div style="font-size: 0.72rem; color: {THEME['text_muted']};
                    text-transform: uppercase; letter-spacing: 0.04em;">
                    change since purchase
                </div>
                <div style="font-size: 1.25rem; font-weight: 700;
                    color: {change_color};">{change}</div>
                <div style="font-size: 0.7rem; color: {THEME['text_muted']};">
                    {change_note}
                </div>
            </div>
            <div>
                <div style="font-size: 0.72rem; color: {THEME['text_muted']};
                    text-transform: uppercase; letter-spacing: 0.04em;">
                    % of portfolio
                </div>
                <div style="font-size: 1.25rem; font-weight: 700;
                    color: {THEME['text_primary']};">{weight_pct:.1f}%</div>
            </div>
            <div>
                <div style="font-size: 0.72rem; color: {THEME['text_muted']};
                    text-transform: uppercase; letter-spacing: 0.04em;">
                    % of portfolio risk
                </div>
                <div style="font-size: 1.25rem; font-weight: 700;
                    color: {risk_color};">{risk_display}</div>
                <div style="font-size: 0.7rem; color: {THEME['text_muted']};">
                    {RISK_SHARE_COPY[risk_share]}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_price_levels(levels) -> None:
    """Render period high/low, moving averages, and position within the range."""
    if levels is None:
        st.caption("No price data available for this holding.")
        return

    cols = st.columns(4)
    with cols[0]:
        st.metric("Period high", f"${levels.period_high:,.2f}")
        st.caption(f"{levels.pct_from_high:.1%} from high")
    with cols[1]:
        st.metric("Period low", f"${levels.period_low:,.2f}")
        st.caption(f"{levels.pct_above_low:+.1%} above low")
    with cols[2]:
        st.metric(
            "50-day avg",
            f"${levels.ma_short:,.2f}" if levels.ma_short else "—",
        )
        if levels.ma_short:
            st.caption(
                "above" if levels.current >= levels.ma_short else "below"
            )
    with cols[3]:
        st.metric(
            "200-day avg",
            f"${levels.ma_long:,.2f}" if levels.ma_long else "—",
        )
        if levels.ma_long:
            st.caption(
                "above" if levels.current >= levels.ma_long else "below"
            )

    st.progress(
        min(max(levels.range_position, 0.0), 1.0),
        text=(
            f"Sits {levels.range_position:.0%} of the way up its "
            "range for the period"
        ),
    )


def render_color_legend() -> None:
    """Render green/gray/red color legend."""
    st.markdown(
        f"""
        <div style="font-size: 0.85rem; color: {THEME['text_muted']}; margin-bottom: 8px;">
            <span style="color: {COLORS['good']}; font-weight: 600;">Teal</span>
            — lower risk or stronger risk-adjusted return &nbsp;|&nbsp;
            <span style="color: {COLORS['neutral']}; font-weight: 600;">Gray</span>
            — neutral &nbsp;|&nbsp;
            <span style="color: {COLORS['bad']}; font-weight: 600;">Coral</span>
            — higher risk
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_metric_value(metric_key: str, value: float | None) -> str:
    """Format a metric value for display."""
    if value is None:
        return "N/A"
    if isinstance(value, float) and pd.isna(value):
        return "N/A"
    if metric_key in ("var", "max_drawdown"):
        return f"{value:.2%}"
    return f"{value:.2f}"


def render_risk_metric(
    label: str,
    value: float | None,
    metric_key: str,
    show_learn_more: bool = True,
) -> None:
    """Render a color-coded metric card with a plain-English explanation."""
    level = classify_metric(metric_key, value)
    border_color = metric_border_color(metric_key, level)
    display = format_metric_value(metric_key, value)
    explanation = METRIC_COPY[metric_key]
    card_bg = THEME["card_bg"]

    st.markdown(
        f"""
        <div style="
            background: {card_bg};
            border: {THEME['card_border']};
            border-left: 3px solid {border_color};
            padding: 14px 16px;
            border-radius: 12px;
            margin-bottom: 4px;
            box-shadow: {THEME['card_glow']};
        ">
            <div style="font-size: 0.8rem; color: {THEME['text_muted']}; font-weight: 600;
                text-transform: uppercase; letter-spacing: 0.03em;">
                {label}
            </div>
            <div style="font-size: 2.2rem; font-weight: 700; color: {THEME['metric_value']};
                line-height: 1.1; margin-top: 4px;">
                {display}
            </div>
            <div style="font-size: 0.72rem; color: {THEME['text_secondary']}; margin-top: 10px;
                line-height: 1.4;">
                {explanation}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if show_learn_more:
        guide_key = {
            "var": "VaR (95%)",
            "max_drawdown": "Max Drawdown",
            "sharpe": "Sharpe Ratio",
            "sortino": "Sortino Ratio",
            "beta": "Beta",
        }.get(metric_key)
        if guide_key and guide_key in METRIC_GUIDE:
            with st.expander("Learn more"):
                st.write(METRIC_GUIDE[guide_key])


def render_learn_tab() -> None:
    """Render educational glossary and usage guide."""
    st.markdown("### How to use this tool")
    st.markdown(
        """
        1. **Set up your portfolio** in the sidebar — load a sample, import a CSV,
           or add tickers manually.
        2. **Read the Overview tab** for your portfolio's risk profile and main chart.
        3. **Check Holdings** to compare individual stocks side by side.
        4. **Explore Charts** to see volatility and how your holdings move together.
        """
    )

    st.divider()
    st.markdown("### Metric glossary")

    for title, body in METRIC_GUIDE.items():
        with st.expander(title):
            st.write(body)

    st.divider()
    st.markdown("### Reading the charts")
    for title, body in CHART_GUIDE.items():
        st.markdown(f"**{title.title()}** — {body}")


def _cell_style(metric_key: str, value: float | None) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    level = classify_metric(metric_key, float(value))
    border_color = metric_border_color(metric_key, level)
    bg_level: RiskLevel = (
        "neutral" if metric_key in ("var", "max_drawdown") else level
    )
    return (
        f"background-color: {CELL_BG_COLORS[bg_level]}; "
        f"color: {THEME['metric_value']}; font-weight: 600; "
        f"border-left: 3px solid {border_color};"
    )


def style_metrics_table(
    df: pd.DataFrame, beta_column: str = "Beta vs SPY"
) -> pd.io.formats.style.Styler:
    """Apply risk color coding to individual ticker metric columns."""
    metric_cols = {
        "VaR (95%)": "var",
        "Max Drawdown": "max_drawdown",
        "Sharpe Ratio": "sharpe",
        "Sortino Ratio": "sortino",
        beta_column: "beta",
    }

    def style_row(row: pd.Series) -> list[str]:
        styles = [""] * len(row)
        for i, col in enumerate(row.index):
            if col in metric_cols and pd.notna(row[col]):
                styles[i] = _cell_style(metric_cols[col], float(row[col]))
        return styles

    formatters: dict[str, object] = {}
    if "VaR (95%)" in df.columns:
        formatters["VaR (95%)"] = "{:.2%}"
    if "Max Drawdown" in df.columns:
        formatters["Max Drawdown"] = "{:.2%}"
    if "Sharpe Ratio" in df.columns:
        formatters["Sharpe Ratio"] = lambda v: f"{v:.2f}" if pd.notna(v) else "N/A"
    if "Sortino Ratio" in df.columns:
        formatters["Sortino Ratio"] = lambda v: f"{v:.2f}" if pd.notna(v) else "N/A"
    if "Ann. Return" in df.columns:
        formatters["Ann. Return"] = "{:.2%}"
    if "Ann. Volatility" in df.columns:
        formatters["Ann. Volatility"] = "{:.2%}"
    if beta_column in df.columns:
        formatters[beta_column] = lambda v: "—" if pd.isna(v) else f"{v:.2f}"

    styler = df.style.apply(style_row, axis=1)
    if formatters:
        styler = styler.format(formatters)
    return styler
