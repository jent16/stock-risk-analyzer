"""UI helpers for color-coded risk metrics and plain-English explanations."""

from typing import Literal

import pandas as pd
import streamlit as st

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
    "beta": (
        "How much the holding moves with the market. "
        "1.0 is market-like; above 1 is more volatile."
    ),
}

COLORS: dict[RiskLevel, str] = {
    "good": "#16a34a",
    "neutral": "#6b7280",
    "bad": "#dc2626",
}

BG_COLORS: dict[RiskLevel, str] = {
    "good": "#dcfce7",
    "neutral": "#f3f4f6",
    "bad": "#fee2e2",
}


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

    if metric_key == "beta":
        if 0.8 <= value <= 1.2:
            return "good"
        if value > 1.3 or value < 0.5:
            return "bad"
        return "neutral"

    return "neutral"


def format_metric_value(metric_key: str, value: float | None) -> str:
    """Format a metric value for display."""
    if value is None:
        return "N/A"
    if metric_key in ("var", "max_drawdown"):
        return f"{value:.2%}"
    return f"{value:.2f}"


def render_risk_metric(
    label: str, value: float | None, metric_key: str
) -> None:
    """Render a color-coded metric card with a plain-English explanation."""
    level = classify_metric(metric_key, value)
    color = COLORS[level]
    display = format_metric_value(metric_key, value)
    explanation = METRIC_COPY[metric_key]

    st.markdown(
        f"""
        <div style="
            border-left: 4px solid {color};
            background: {BG_COLORS[level]};
            padding: 12px 14px;
            border-radius: 6px;
            margin-bottom: 4px;
        ">
            <div style="font-size: 0.85rem; color: #374151; font-weight: 600;">
                {label}
            </div>
            <div style="font-size: 1.6rem; font-weight: 700; color: {color};">
                {display}
            </div>
            <div style="font-size: 0.78rem; color: #6b7280; margin-top: 6px;">
                {explanation}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _cell_style(metric_key: str, value: float | None) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    level = classify_metric(metric_key, float(value))
    return f"background-color: {BG_COLORS[level]}; color: {COLORS[level]}; font-weight: 600;"


def style_metrics_table(
    df: pd.DataFrame, beta_column: str = "Beta vs SPY"
) -> pd.io.formats.style.Styler:
    """Apply risk color coding to individual ticker metric columns."""
    metric_cols = {
        "VaR (95%)": "var",
        "Max Drawdown": "max_drawdown",
        "Sharpe Ratio": "sharpe",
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
    if beta_column in df.columns:
        formatters[beta_column] = lambda v: "—" if pd.isna(v) else f"{v:.2f}"

    styler = df.style.apply(style_row, axis=1)
    if formatters:
        styler = styler.format(formatters)
    return styler
