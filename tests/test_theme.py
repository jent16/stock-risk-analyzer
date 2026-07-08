"""Tests for centralized theme tokens."""

from theme import (
    SURFACE_PAGE,
    chart_layout_colors,
    css_variables,
    risk_colors,
    streamlit_theme,
    theme_dict,
)


def test_theme_surfaces_aligned():
    layout = chart_layout_colors()
    theme = theme_dict()
    assert layout["page_bg"] == SURFACE_PAGE
    assert theme["page_bg"] == SURFACE_PAGE


def test_css_variables_include_page_bg():
    assert SURFACE_PAGE in css_variables()


def test_streamlit_theme_matches_surfaces():
    st_theme = streamlit_theme()
    assert st_theme["backgroundColor"] == SURFACE_PAGE
    assert st_theme["secondaryBackgroundColor"] == theme_dict()["sidebar_bg"]


def test_risk_colors_use_semantic_palette():
    colors = risk_colors()
    assert colors["good"] == "#2DD4A8"
    assert colors["bad"] == "#F87171"
    assert colors["neutral"] == "#64748B"
