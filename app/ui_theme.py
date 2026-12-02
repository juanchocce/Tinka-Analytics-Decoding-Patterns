"""Dual-Mode Visual Design System ("Tinka Fintech Light" + "Tinka Pizarra Pro").

Provides centralized design tokens (`get_theme_tokens`), dynamic CSS injection
controlled by a single sidebar toggle (`st.session_state["theme_mode"]`),
3D CSS Tinka balls (Green main balls + Gold Boliyapa), centered HTML tables
with mandatory legends and CSV exports (zero `st.dataframe`), `_flat_html()`
anti-escaping protection, and anti-collision dual-theme Plotly layouts.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

THEME_TOKENS: dict[str, dict[str, str]] = {
    "light": {
        "mode": "light",
        "bg_main": "#F3F5F8",
        "bg_card": "#FFFFFF",
        "bg_sidebar": "#FAFBFC",
        "bg_table_alt": "#F8FAFC",
        "bg_input": "#FFFFFF",
        "border": "#E2E8F0",
        "gridline": "#F1F5F9",
        "text_primary": "#111827",
        "text_secondary": "#4B5563",
        "tinka_green": "#008F39",
        "tinka_green_bg": "#E6F4EA",
        "tinka_green_soft": "#F0FDF4",
        "tinka_green_text": "#065F46",
        "tinka_gold": "#F5B800",
        "tinka_gold_bg": "#FEF9C3",
        "tinka_gold_text": "#854D0E",
        "tinka_red": "#D90429",
        "tinka_red_bg": "#FEE2E2",
        "tinka_red_soft": "#FEF2F2",
        "tinka_red_text": "#991B1B",
        "accent_blue": "#2563EB",
        "neutral_bar": "#64748B",
        "neutral_muted": "#94A3B8",
        "table_hdr_bg": "#0F172A",
        "table_hdr_text": "#FFFFFF",
        "shadow_card": "0 2px 8px rgba(15, 23, 42, 0.05)",
    },
    "dark": {
        "mode": "dark",
        "bg_main": "#0F1419",
        "bg_card": "#19212A",
        "bg_sidebar": "#141A21",
        "bg_table_alt": "#151C24",
        "bg_input": "#1E2936",
        "border": "#2A3644",
        "gridline": "#2A3644",
        "text_primary": "#F3F4F6",
        "text_secondary": "#9CA3AF",
        "tinka_green": "#009B3A",
        "tinka_green_bg": "rgba(0, 155, 58, 0.15)",
        "tinka_green_soft": "rgba(0, 155, 58, 0.12)",
        "tinka_green_text": "#4ADE80",
        "tinka_gold": "#FFDE00",
        "tinka_gold_bg": "rgba(255, 222, 0, 0.12)",
        "tinka_gold_text": "#FACC15",
        "tinka_red": "#E30613",
        "tinka_red_bg": "rgba(227, 6, 19, 0.14)",
        "tinka_red_soft": "rgba(227, 6, 19, 0.12)",
        "tinka_red_text": "#FF5A5F",
        "accent_blue": "#3B82F6",
        "neutral_bar": "#64748B",
        "neutral_muted": "#94A3B8",
        "table_hdr_bg": "#101820",
        "table_hdr_text": "#F3F4F6",
        "shadow_card": "0 4px 12px rgba(0, 0, 0, 0.28)",
    },
}


def get_theme_tokens(theme_mode: str = "light") -> dict[str, str]:
    """Return the centralized HEX color tokens for 'light' or 'dark' mode."""
    return THEME_TOKENS["dark"] if theme_mode == "dark" else THEME_TOKENS["light"]


def _flat_html(raw_html: str) -> str:
    """Strip leading indentation on every line so CommonMark never escapes HTML as code."""
    return "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())


def inject_global_css(theme_mode: str = "light") -> None:
    """Inject dual-mode CSS variables and component styles for La Tinka Light/Dark themes."""
    t = get_theme_tokens(theme_mode)
    is_dark = theme_mode == "dark"
    hover_row = "rgba(0, 155, 58, 0.12)" if is_dark else "rgba(0, 143, 57, 0.06)"
    pill_muted_bg = "#222D3A" if is_dark else "#F1F5F9"

    css = _flat_html(
        f"""
        <style>
        :root {{
            --bg-main: {t['bg_main']};
            --bg-card: {t['bg_card']};
            --bg-sidebar: {t['bg_sidebar']};
            --bg-table-alt: {t['bg_table_alt']};
            --bg-input: {t['bg_input']};
            --border-color: {t['border']};
            --text-primary: {t['text_primary']};
            --text-secondary: {t['text_secondary']};
            --tinka-green: {t['tinka_green']};
            --tinka-green-bg: {t['tinka_green_bg']};
            --tinka-green-soft: {t['tinka_green_soft']};
            --tinka-green-text: {t['tinka_green_text']};
            --tinka-gold: {t['tinka_gold']};
            --tinka-gold-bg: {t['tinka_gold_bg']};
            --tinka-gold-text: {t['tinka_gold_text']};
            --tinka-red: {t['tinka_red']};
            --tinka-red-bg: {t['tinka_red_bg']};
            --tinka-red-soft: {t['tinka_red_soft']};
            --tinka-red-text: {t['tinka_red_text']};
            --accent-blue: {t['accent_blue']};
        }}
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: var(--bg-main) !important;
            color: var(--text-primary) !important;
        }}
        [data-testid="stHeader"] {{
            background-color: var(--bg-main) !important;
            border-bottom: 1px solid var(--border-color);
        }}
        .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}
        h1, h2, h3, h4, h5, h6, p, li, label, span {{
            color: var(--text-primary);
        }}
        [data-testid="stCaptionContainer"], .stCaption {{
            color: var(--text-secondary) !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-color) !important;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label {{
            padding: 6px 10px;
            border-radius: 8px;
            border-left: 4px solid transparent;
            margin-bottom: 2px;
            transition: background-color 0.15s ease;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {{
            background-color: var(--tinka-green-bg) !important;
            border-left: 4px solid var(--tinka-green) !important;
            font-weight: 700;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {{
            color: var(--tinka-green-text) !important;
            font-weight: 700 !important;
        }}
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{
            background-color: var(--bg-input) !important;
            border-color: var(--border-color) !important;
            color: var(--text-primary) !important;
        }}
        .stButton > button, .stDownloadButton > button {{
            background-color: var(--bg-card) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: var(--tinka-green) !important;
            color: var(--tinka-green-text) !important;
            background-color: var(--tinka-green-soft) !important;
        }}
        button[data-baseweb="tab"] {{
            color: var(--text-secondary) !important;
            font-weight: 600 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--tinka-green) !important;
            border-bottom-color: var(--tinka-green) !important;
        }}
        .sidebar-brand {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-top: 4px solid var(--tinka-green);
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
            box-shadow: {t['shadow_card']};
        }}
        .sidebar-brand-title {{
            font-size: 1.06rem;
            font-weight: 900;
            letter-spacing: 0.05em;
            color: var(--text-primary);
            margin: 0;
        }}
        .brand-green {{
            color: var(--tinka-green);
        }}
        .sidebar-brand-sub {{
            font-size: 0.76rem;
            color: var(--tinka-gold-text);
            background-color: var(--tinka-gold-bg);
            display: inline-block;
            padding: 2px 8px;
            border-radius: 6px;
            margin-top: 6px;
            font-weight: 700;
            border-left: 3px solid var(--tinka-gold);
        }}
        .sidebar-author {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 12px 14px;
            margin-top: 14px;
            font-size: 0.79rem;
            color: var(--text-secondary);
            line-height: 1.5;
        }}
        .sidebar-author strong {{
            color: var(--text-primary);
            font-size: 0.85rem;
        }}
        .sidebar-author a {{
            color: var(--tinka-green);
            text-decoration: none;
            font-weight: 700;
        }}
        .hero-banner {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            overflow: hidden;
            margin-bottom: 18px;
            box-shadow: {t['shadow_card']};
        }}
        .hero-tricolor {{
            height: 5px;
            width: 100%;
            background: linear-gradient(90deg, var(--tinka-green) 0%, var(--tinka-gold) 52%, var(--tinka-red) 100%);
        }}
        .hero-inner {{
            padding: 20px 24px;
        }}
        .hero-title {{
            font-size: 1.62rem;
            font-weight: 800;
            color: var(--text-primary);
            margin: 6px 0 8px 0;
            line-height: 1.25;
        }}
        .hero-subtitle {{
            font-size: 0.94rem;
            color: var(--text-secondary);
            margin: 0;
            line-height: 1.55;
        }}
        .tech-pill {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            margin-right: 6px;
            margin-bottom: 4px;
            background-color: var(--tinka-green-bg);
            color: var(--tinka-green-text);
            border: 1px solid var(--tinka-green);
        }}
        .tech-pill-gold {{
            background-color: var(--tinka-gold-bg);
            color: var(--tinka-gold-text);
            border: 1px solid var(--tinka-gold);
        }}
        .tech-pill-red {{
            background-color: var(--tinka-red-bg);
            color: var(--tinka-red-text);
            border: 1px solid var(--tinka-red);
        }}
        .tech-pill-muted {{
            background-color: {pill_muted_bg};
            color: var(--text-secondary);
            border: 1px solid var(--border-color);
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 14px;
            margin: 10px 0 18px 0;
        }}
        .kpi-card {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-top: 4px solid var(--tinka-green);
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: {t['shadow_card']};
        }}
        .kpi-card.green, .kpi-card.royal {{ border-top-color: var(--tinka-green); }}
        .kpi-card.gold {{ border-top-color: var(--tinka-gold); }}
        .kpi-card.red, .kpi-card.crimson {{ border-top-color: var(--tinka-red); }}
        .kpi-card.blue {{ border-top-color: var(--accent-blue); }}
        .kpi-card.slate {{ border-top-color: #64748B; }}
        .kpi-label {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-secondary);
            font-weight: 700;
            margin-bottom: 4px;
        }}
        .kpi-value {{
            font-size: 1.50rem;
            font-weight: 800;
            color: var(--text-primary);
            line-height: 1.2;
        }}
        .kpi-delta {{
            font-size: 0.79rem;
            color: var(--text-secondary);
            margin-top: 5px;
        }}
        .balls-container {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 14px 18px;
            margin: 10px 0 16px 0;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 12px;
            box-shadow: {t['shadow_card']};
        }}
        .balls-label {{
            font-size: 0.86rem;
            font-weight: 700;
            color: var(--text-primary);
            margin-right: 6px;
        }}
        .tinka-ball {{
            width: 44px;
            height: 44px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 900;
            font-size: 1.02rem;
            color: #FFFFFF !important;
            background: radial-gradient(circle at 30% 28%, #22C55E 0%, #008F39 52%, #005C24 100%);
            border: 2px solid #006B2B;
            box-shadow: 0 4px 10px rgba(0, 143, 57, 0.30), inset 0 2px 4px rgba(255, 255, 255, 0.30);
        }}
        .yapa-ball {{
            width: 44px;
            height: 44px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 900;
            font-size: 1.02rem;
            color: #111827 !important;
            background: radial-gradient(circle at 30% 28%, #FFF066 0%, #FFD000 50%, #F5B800 100%);
            border: 2px solid #B45309;
            box-shadow: 0 4px 10px rgba(245, 184, 0, 0.35), inset 0 2px 4px rgba(255, 255, 255, 0.45);
        }}
        .yapa-tag {{
            font-size: 0.72rem;
            color: var(--tinka-gold-text);
            background-color: var(--tinka-gold-bg);
            padding: 3px 8px;
            border-radius: 6px;
            font-weight: 800;
            text-transform: uppercase;
            margin-left: 4px;
        }}
        .pedagogy-wrapper {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 16px 18px;
            margin: 10px 0 18px 0;
            box-shadow: {t['shadow_card']};
        }}
        .pedagogy-title {{
            font-size: 1.08rem;
            font-weight: 800;
            color: var(--text-primary);
            margin: 4px 0 12px 0;
        }}
        .pedagogy-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 12px;
            margin-bottom: 12px;
        }}
        .pedagogy-box {{
            background-color: var(--bg-table-alt);
            border: 1px solid var(--border-color);
            border-top: 3px solid var(--tinka-gold);
            border-radius: 8px;
            padding: 12px 14px;
            font-size: 0.85rem;
            color: var(--text-primary);
            line-height: 1.52;
        }}
        .pedagogy-box-hdr {{
            font-size: 0.76rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--tinka-gold-text);
            margin-bottom: 6px;
        }}
        .read-guide-box {{
            background-color: var(--tinka-green-soft);
            border-left: 4px solid var(--tinka-green);
            border-radius: 6px;
            padding: 10px 14px;
            font-size: 0.85rem;
            color: var(--text-primary);
            margin-bottom: 10px;
            line-height: 1.5;
        }}
        .read-guide-box strong {{
            color: var(--tinka-green-text);
        }}
        .honest-box {{
            background-color: var(--tinka-red-soft);
            border-left: 4px solid var(--tinka-red);
            border-radius: 6px;
            padding: 11px 14px;
            font-size: 0.86rem;
            color: var(--text-primary);
            line-height: 1.52;
        }}
        .honest-box strong {{
            color: var(--tinka-red-text);
        }}
        .academy-card {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-top: 3px solid var(--tinka-green);
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
            box-shadow: {t['shadow_card']};
        }}
        .academy-card-title {{
            font-size: 0.96rem;
            font-weight: 800;
            color: var(--text-primary);
            margin-bottom: 4px;
        }}
        .academy-card-sub {{
            font-size: 0.84rem;
            color: var(--text-secondary);
            line-height: 1.5;
        }}
        .finding-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
            gap: 14px;
            margin: 10px 0 20px 0;
        }}
        .finding-card {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-left: 5px solid var(--tinka-green);
            border-radius: 10px;
            padding: 15px 18px;
            box-shadow: {t['shadow_card']};
        }}
        .finding-card.accent-gold {{ border-left-color: var(--tinka-gold); }}
        .finding-card.accent-red {{ border-left-color: var(--tinka-red); }}
        .finding-card.accent-blue {{ border-left-color: {t['accent_blue']}; }}
        .finding-hdr {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 6px;
        }}
        .finding-title {{
            font-size: 0.96rem;
            font-weight: 800;
            color: var(--text-primary);
            margin: 0;
        }}
        .finding-metric {{
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 800;
            background-color: var(--tinka-green-bg);
            color: var(--tinka-green-text);
            border: 1px solid var(--tinka-green);
        }}
        .finding-metric.accent-gold {{
            background-color: var(--tinka-gold-bg);
            color: var(--tinka-gold-text);
            border-color: var(--tinka-gold);
        }}
        .finding-metric.accent-red {{
            background-color: var(--tinka-red-bg);
            color: var(--tinka-red-text);
            border-color: var(--tinka-red);
        }}
        .finding-metric.accent-blue {{
            background-color: {pill_muted_bg};
            color: var(--text-primary);
            border-color: {t['accent_blue']};
        }}
        .finding-headline {{
            font-size: 0.88rem;
            font-weight: 800;
            color: var(--tinka-green-text);
            margin-bottom: 5px;
        }}
        .finding-headline.accent-gold {{ color: var(--tinka-gold-text); }}
        .finding-headline.accent-red {{ color: var(--tinka-red-text); }}
        .finding-headline.accent-blue {{ color: {t['accent_blue']}; }}
        .finding-body {{
            font-size: 0.85rem;
            color: var(--text-secondary);
            line-height: 1.54;
            margin: 0;
        }}
        .myth-card {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 15px 18px;
            margin-bottom: 12px;
            box-shadow: {t['shadow_card']};
        }}
        .myth-q-row {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 8px;
        }}
        .myth-badge {{
            display: inline-block;
            padding: 2px 9px;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            background-color: var(--tinka-red-bg);
            color: var(--tinka-red-text);
            border: 1px solid var(--tinka-red);
        }}
        .myth-badge-gold {{
            background-color: var(--tinka-gold-bg);
            color: var(--tinka-gold-text);
            border: 1px solid var(--tinka-gold);
        }}
        .myth-question {{
            font-size: 0.96rem;
            font-weight: 800;
            color: var(--text-primary);
        }}
        .reality-row {{
            background-color: var(--tinka-green-soft);
            border-left: 4px solid var(--tinka-green);
            border-radius: 6px;
            padding: 10px 14px;
            font-size: 0.86rem;
            color: var(--text-primary);
            line-height: 1.54;
        }}
        .reality-tag {{
            font-weight: 800;
            color: var(--tinka-green-text);
            text-transform: uppercase;
            font-size: 0.76rem;
            letter-spacing: 0.03em;
            margin-right: 6px;
        }}
        .chart-hdr {{
            margin: 12px 0 4px 0;
        }}
        .chart-hdr-title {{
            font-size: 1.01rem;
            font-weight: 800;
            color: var(--text-primary);
            margin: 0;
        }}
        .chart-hdr-sub {{
            font-size: 0.82rem;
            color: var(--text-secondary);
            margin: 2px 0 0 0;
        }}
        .tinka-table-wrap {{
            overflow-x: auto;
            border: 1px solid var(--border-color);
            border-radius: 10px;
            margin: 8px 0 8px 0;
            background-color: var(--bg-card);
            box-shadow: {t['shadow_card']};
        }}
        table.tinka-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.83rem;
            color: var(--text-primary);
        }}
        table.tinka-table th {{
            background-color: {t['table_hdr_bg']};
            color: {t['table_hdr_text']} !important;
            font-weight: 700;
            padding: 10px 10px;
            border-bottom: 3px solid var(--tinka-green);
            text-align: center !important;
            white-space: nowrap;
        }}
        table.tinka-table td {{
            padding: 8px 10px;
            border-bottom: 1px solid var(--border-color);
            text-align: center !important;
            color: var(--text-primary);
        }}
        table.tinka-table tr:nth-child(even) td {{
            background-color: var(--bg-table-alt);
        }}
        table.tinka-table tr:hover td {{
            background-color: {hover_row};
        }}
        .cell-truncate {{
            display: inline-block;
            max-width: 260px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            vertical-align: middle;
        }}
        .cell-highlight {{
            color: var(--tinka-green-text);
            font-weight: 700;
        }}
        .table-legend {{
            background-color: var(--bg-table-alt);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 9px 14px;
            margin: 4px 0 12px 0;
            font-size: 0.80rem;
            color: var(--text-secondary);
            line-height: 1.55;
        }}
        .table-legend strong {{
            color: var(--text-primary);
        }}
        </style>
        """
    )
    st.markdown(css, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, badges: list[str] | None = None) -> None:
    """Render an executive header card with La Tinka tricolor top bar."""
    pills_html = ""
    if badges:
        pill_parts = []
        for idx, b in enumerate(badges):
            cls = "tech-pill" if idx == 0 else ("tech-pill tech-pill-gold" if idx == 1 else "tech-pill tech-pill-muted")
            pill_parts.append(f"<span class='{cls}'>{html.escape(b)}</span>")
        pills_html = f"<div style='margin-bottom: 6px;'>{''.join(pill_parts)}</div>"

    markup = _flat_html(
        f"""
        <div class="hero-banner">
        <div class="hero-tricolor"></div>
        <div class="hero-inner">
        {pills_html}
        <div class="hero-title">{html.escape(title)}</div>
        <div class="hero-subtitle">{html.escape(subtitle)}</div>
        </div>
        </div>
        """
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_kpi_row(items: list[dict[str, str]]) -> None:
    """Render a responsive grid of executive KPI cards."""
    cards = []
    for item in items:
        accent = item.get("accent", "green")
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "")))
        delta = html.escape(str(item.get("delta", "")))
        cards.append(
            f"<div class='kpi-card {accent}'>"
            f"<div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div>"
            f"<div class='kpi-delta'>{delta}</div>"
            f"</div>"
        )
    st.markdown(_flat_html(f"<div class='kpi-grid'>{''.join(cards)}</div>"), unsafe_allow_html=True)


def render_tinka_balls(
    bolillas: list[int],
    yapa: int | None = None,
    label: str | None = None,
) -> None:
    """Render CSS 3D lottery balls: Green Tinka main balls + Gold Tinka Boliyapa."""
    parts = []
    if label:
        parts.append(f"<span class='balls-label'>{html.escape(label)}</span>")
    for b in sorted(int(x) for x in bolillas):
        parts.append(f"<span class='tinka-ball'>{b:02d}</span>")
    if yapa is not None and not pd.isna(yapa):
        parts.append("<span class='yapa-tag'>+ Boliyapa</span>")
        parts.append(f"<span class='yapa-ball'>{int(yapa):02d}</span>")
    st.markdown(_flat_html(f"<div class='balls-container'>{''.join(parts)}</div>"), unsafe_allow_html=True)


def render_pedagogy_card(lesson: dict[str, str], expanded: bool = True) -> None:
    """Render one of the 19 structured handbook lessons from pedagogy_registry.py."""
    cap = html.escape(lesson.get("capitulo", ""))
    nivel = html.escape(lesson.get("nivel", ""))
    titulo = html.escape(lesson.get("titulo_didactico", ""))
    que_es = html.escape(lesson.get("que_es", ""))
    analogia = html.escape(lesson.get("analogia_negocio", ""))
    por_que = html.escape(lesson.get("por_que_este_metodo", ""))
    como_leer = html.escape(lesson.get("como_leer_grafica", ""))
    dinamica = html.escape(lesson.get("interpretacion_dinamica", ""))

    body_html = _flat_html(
        f"""
        <div class="pedagogy-wrapper">
        <div><span class="tech-pill">{cap}</span><span class="tech-pill tech-pill-gold">{nivel}</span></div>
        <div class="pedagogy-title">{titulo}</div>
        <div class="pedagogy-grid">
        <div class="pedagogy-box"><div class="pedagogy-box-hdr">1. ¿Qué es esta técnica?</div>{que_es}</div>
        <div class="pedagogy-box"><div class="pedagogy-box-hdr">2. Analogía real en empresas</div>{analogia}</div>
        <div class="pedagogy-box"><div class="pedagogy-box-hdr">3. ¿Por qué este método y no otro?</div>{por_que}</div>
        </div>
        <div class="read-guide-box"><strong>Cómo leer este gráfico:</strong> {como_leer}</div>
        <div class="honest-box"><strong>Veredicto Dinámico (Honestidad Brutal):</strong> {dinamica}</div>
        </div>
        """
    )
    if expanded:
        st.markdown(body_html, unsafe_allow_html=True)
    else:
        with st.expander(f"📘 {lesson.get('capitulo', '')} — {lesson.get('titulo_didactico', '')}", expanded=False):
            st.markdown(body_html, unsafe_allow_html=True)


def render_chart_header(title: str, subtitle: str) -> None:
    """Render anti-collision HTML chart title and subtitle above a Plotly figure."""
    st.markdown(
        _flat_html(
            f"""
            <div class="chart-hdr">
            <div class="chart-hdr-title">{html.escape(title)}</div>
            <div class="chart-hdr-sub">{html.escape(subtitle)}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def apply_tinka_plotly_layout(
    fig: go.Figure,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 410,
    show_legend: bool = True,
    theme_mode: str = "light",
) -> go.Figure:
    """Apply consistent dual-mode (Light/Dark) Plotly layout with zero title collision."""
    t = get_theme_tokens(theme_mode)
    fig.update_layout(
        title=None,
        height=height,
        paper_bgcolor=t["bg_card"],
        plot_bgcolor=t["bg_card"],
        font=dict(family="sans-serif", color=t["text_primary"], size=12),
        margin=dict(t=28, b=64, l=54, r=20),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=t["text_primary"]),
        ),
        hoverlabel=dict(
            bgcolor=t["table_hdr_bg"],
            font_color=t["table_hdr_text"],
            bordercolor=t["tinka_green"],
        ),
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        title_font=dict(color=t["text_secondary"], size=12),
        tickfont=dict(color=t["text_secondary"], size=11),
        gridcolor=t["gridline"],
        zerolinecolor=t["border"],
        linecolor=t["border"],
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        title_font=dict(color=t["text_secondary"], size=12),
        tickfont=dict(color=t["text_secondary"], size=11),
        gridcolor=t["gridline"],
        zerolinecolor=t["border"],
        linecolor=t["border"],
    )
    return fig


def _format_cell(val: Any) -> str:
    if pd.isna(val):
        return "—"
    if isinstance(val, bool):
        return "Sí" if val else "No"
    if isinstance(val, (int,)):
        return f"{val:,}"
    if isinstance(val, float):
        if abs(val) >= 1000:
            return f"{val:,.2f}"
        if abs(val) >= 1:
            return f"{val:.3f}" if abs(val) < 10 else f"{val:.2f}"
        return f"{val:.4f}"
    return str(val)


def render_centered_table(
    df: pd.DataFrame,
    max_rows: int = 30,
    highlight_cols: list[str] | None = None,
) -> None:
    """Render a 100% centered HTML table with hover tooltips (replaces st.dataframe)."""
    hl = set(highlight_cols or [])
    view_df = df.head(max_rows)
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in view_df.columns)
    rows_html = []
    for row in view_df.itertuples(index=False):
        tds = []
        for col_name, val in zip(view_df.columns, row):
            txt = _format_cell(val)
            esc = html.escape(txt)
            cls = "cell-truncate cell-highlight" if col_name in hl else "cell-truncate"
            tds.append(f"<td><span class='{cls}' title='{esc}'>{esc}</span></td>")
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    table_html = _flat_html(
        f"""
        <div class="tinka-table-wrap">
        <table class="tinka-table">
        <thead><tr>{headers}</tr></thead>
        <tbody>{''.join(rows_html)}</tbody>
        </table>
        </div>
        """
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_table_legend(legend_items: dict[str, str]) -> None:
    """Render an explanatory column legend immediately beneath every HTML table."""
    parts = [
        f"<strong>{html.escape(k)}:</strong> {html.escape(v)}"
        for k, v in legend_items.items()
    ]
    st.markdown(
        _flat_html(f"<div class='table-legend'>{' &nbsp;|&nbsp; '.join(parts)}</div>"),
        unsafe_allow_html=True,
    )


def render_csv_download(
    df: pd.DataFrame,
    filename: str,
    label: str,
    key: str,
) -> None:
    """Render a clean UTF-8-SIG CSV download button for any analytical table."""
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=key,
    )


def render_executive_findings_grid(cards: list[dict[str, str]]) -> None:
    """Render a responsive 2x2 executive grid of key findings (dual-theme compliant)."""
    blocks = []
    for c in cards:
        accent = c.get("accent", "green")
        accent_cls = f"accent-{accent}" if accent in {"gold", "red", "blue"} else ""
        title_esc = html.escape(c["title"])
        metric_esc = html.escape(c["metric"])
        headline_esc = html.escape(c["headline"])
        body_esc = html.escape(c["body"])
        blocks.append(
            f"<div class='finding-card {accent_cls}'>"
            f"<div class='finding-hdr'>"
            f"<span class='finding-title'>{title_esc}</span>"
            f"<span class='finding-metric {accent_cls}'>{metric_esc}</span>"
            f"</div>"
            f"<div class='finding-headline {accent_cls}'>{headline_esc}</div>"
            f"<p class='finding-body'>{body_esc}</p>"
            f"</div>"
        )
    st.markdown(
        _flat_html(f"<div class='finding-grid'>{''.join(blocks)}</div>"),
        unsafe_allow_html=True,
    )


def render_myth_reality_cards(items: list[dict[str, str]]) -> None:
    """Render structured Myth vs Reality cards backed by quantitative evidence."""
    blocks = []
    for item in items:
        badge_cls = "myth-badge myth-badge-gold" if item.get("badge_style") == "gold" else "myth-badge"
        badge_esc = html.escape(item.get("badge", "Mito"))
        q_esc = html.escape(item["question"])
        tag_esc = html.escape(item.get("reality_tag", "Realidad con datos:"))
        ans_esc = html.escape(item["answer"])
        blocks.append(
            f"<div class='myth-card'>"
            f"<div class='myth-q-row'>"
            f"<span class='{badge_cls}'>{badge_esc}</span>"
            f"<span class='myth-question'>{q_esc}</span>"
            f"</div>"
            f"<div class='reality-row'>"
            f"<span class='reality-tag'>{tag_esc}</span> {ans_esc}"
            f"</div>"
            f"</div>"
        )
    st.markdown(_flat_html("".join(blocks)), unsafe_allow_html=True)
