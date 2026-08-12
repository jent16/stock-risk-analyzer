"""Centralized design tokens for the Stock Risk Analyzer UI."""

from typing import Literal

RiskLevel = Literal["good", "neutral", "bad"]

# Surfaces
SURFACE_PAGE = "#060A12"
SURFACE_SIDEBAR = "#0A101C"
SURFACE_CARD = "#111B2E"
SURFACE_TABLE_ROW = "#131F33"

# Text
TEXT_PRIMARY = "#E8EDF5"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

# Brand accent (interactive elements)
BRAND_PRIMARY = "#3B82F6"
BRAND_ACCENT = "#2563EB"
BRAND_DEEP = "#1D4ED8"
METRIC_VALUE = "#7CB8FF"

# Semantic (risk states)
SEMANTIC_GOOD = "#2DD4A8"
SEMANTIC_NEUTRAL = "#64748B"
SEMANTIC_BAD = "#F87171"

# Borders and depth
BORDER_SUBTLE = "rgba(148, 163, 184, 0.12)"
CARD_BORDER = f"1px solid {BORDER_SUBTLE}"
CARD_GLOW = "0 4px 20px rgba(0, 0, 0, 0.35)"
NAV_ACTIVE_BG = "#152238"

# Charts
# Distinct hues, not shades of one. Series are told apart by color alone, so a
# monochrome ramp makes any portfolio beyond a couple of holdings unreadable.
CHART_HOLDING_COLORS = [
    "#4B8BF4",  # blue
    "#E8B86A",  # amber
    "#A78BFA",  # violet
    "#38BDF8",  # cyan
    "#F472B6",  # pink
    "#FB923C",  # orange
    "#5EEAD4",  # aqua
    "#BEF264",  # lime
]
CHART_HIGHLIGHT = "#E8B86A"
CHART_PORTFOLIO = "#8B9CF6"
CHART_GRID = "rgba(148, 163, 184, 0.08)"

# The portfolio aggregate is not a holding; it keeps its own reserved color so
# adding or removing a holding never recolors it.
PORTFOLIO_SERIES = "Portfolio"

# Correlation is diverging data on [-1, 1]. Both ends need their own hue or the
# sign is unreadable, and the midpoint must not match the page background.
# Warm at +1 is deliberate: high correlation is the concentrated, riskier end.
HEATMAP_LOW = "#38BDF8"
HEATMAP_MID = "#334155"
HEATMAP_HIGH = "#F87171"

# Comparison overlays (muted secondary lines)
SECTOR_COMPARISON_COLORS = [
    "#475569",
    "#5B6B7A",
    "#6B7280",
    "#64748B",
    "#556B7D",
    "#4A5D6C",
    "#52616D",
    "#5C6A75",
    "#4E5F6E",
    "#596773",
    "#536270",
]

BENCHMARK_COMPARISON_COLORS = ["#94A3B8", "#CBD5E1", "#E2E8F0", "#64748B"]


def theme_dict() -> dict[str, str]:
    """Return UI theme tokens used by inline HTML in ui.py."""
    return {
        "page_bg": SURFACE_PAGE,
        "sidebar_bg": SURFACE_SIDEBAR,
        "card_bg": SURFACE_CARD,
        "table_row_bg": SURFACE_TABLE_ROW,
        "badge_bg": SURFACE_CARD,
        "text_primary": TEXT_PRIMARY,
        "text_secondary": TEXT_SECONDARY,
        "text_muted": TEXT_MUTED,
        "border_subtle": BORDER_SUBTLE,
        "brand_primary": BRAND_PRIMARY,
        "accent": BRAND_ACCENT,
        "metric_value": METRIC_VALUE,
        "positive": SEMANTIC_GOOD,
        "warn": SEMANTIC_BAD,
        "card_border": CARD_BORDER,
        "card_glow": CARD_GLOW,
        "nav_active_bg": NAV_ACTIVE_BG,
    }


def risk_colors() -> dict[RiskLevel, str]:
    """Return semantic colors for risk classification."""
    return {
        "good": SEMANTIC_GOOD,
        "neutral": SEMANTIC_NEUTRAL,
        "bad": SEMANTIC_BAD,
    }


def cell_bg_colors() -> dict[RiskLevel, str]:
    """Return table cell background tints for risk levels."""
    return {
        "good": "rgba(45, 212, 168, 0.1)",
        "neutral": "rgba(100, 116, 139, 0.1)",
        "bad": "rgba(248, 113, 113, 0.1)",
    }


def css_variables() -> str:
    """Return CSS custom properties for app.py styling."""
    return f"""
    :root {{
        --page-bg: {SURFACE_PAGE};
        --sidebar-bg: {SURFACE_SIDEBAR};
        --card-bg: {SURFACE_CARD};
        --table-row-bg: {SURFACE_TABLE_ROW};
        --primary: {BRAND_PRIMARY};
        --accent: {BRAND_ACCENT};
        --metric-value: {METRIC_VALUE};
        --text: {TEXT_PRIMARY};
        --text-secondary: {TEXT_SECONDARY};
        --text-muted: {TEXT_MUTED};
        --positive: {SEMANTIC_GOOD};
        --warn: {SEMANTIC_BAD};
        --card-border: {CARD_BORDER};
        --card-glow: {CARD_GLOW};
        --border-subtle: {BORDER_SUBTLE};
        --nav-active-bg: {NAV_ACTIVE_BG};
    }}
    """


def streamlit_theme() -> dict[str, str]:
    """Return Streamlit config.toml theme values."""
    return {
        "primaryColor": BRAND_PRIMARY,
        "backgroundColor": SURFACE_PAGE,
        "secondaryBackgroundColor": SURFACE_SIDEBAR,
        "textColor": TEXT_PRIMARY,
    }


def chart_layout_colors() -> dict[str, str]:
    """Return chart layout color tokens."""
    return {
        "page_bg": SURFACE_PAGE,
        "text_color": TEXT_PRIMARY,
        "muted_text": TEXT_MUTED,
        "grid_color": CHART_GRID,
    }
