"""Executive Visual Design System & Reusable UI Components for Tinka Analytics.

Follows the 60-30-10 color rule (60% Slate Neutrals, 30% Royal Blue #0F2C59/#1E40AF,
10% Execution Gold #E5A93C / Soft Crimson #C83E4D), enforces `_flat_html()` to prevent
CommonMark HTML escaping, replaces `st.dataframe` with centered HTML tables + column
legends + CSV downloads, and applies anti-collision Plotly headers and layouts.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# 60-30-10 Executive Palette Constants
PALETTE = {
    "bg_main": "#0E1117",
    "bg_card": "#1A202C",
    "border": "#2D3748",
    "text_primary": "#F8FAFC",
    "text_muted": "#94A3B8",
    "slate_60": "#475569",
    "slate_light": "#64748B",
    "royal_dark": "#0F2C59",
    "royal_30": "#1E40AF",
    "royal_bright": "#3B82F6",
    "gold_10": "#E5A93C",
    "crimson_10": "#C83E4D",
    "emerald_ok": "#10B981",
}

PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def _flat_html(raw_html: str) -> str:
    """Strip leading indentation on every line so CommonMark never escapes HTML as code."""
    return "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())


def inject_global_css() -> None:
    """Inject executive corporate CSS theme aligned with .streamlit/config.toml."""
    css = _flat_html(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        [data-testid="stSidebar"] {
            background-color: #131823;
            border-right: 1px solid #2D3748;
        }
        .sidebar-brand {
            background: linear-gradient(135deg, #0F2C59 0%, #1A202C 100%);
            border: 1px solid #2D3748;
            border-top: 3px solid #E5A93C;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 14px;
        }
        .sidebar-brand-title {
            font-size: 1.08rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            color: #F8FAFC;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.78rem;
            color: #E5A93C;
            margin: 2px 0 0 0;
            font-weight: 600;
        }
        .sidebar-author {
            background-color: #1A202C;
            border: 1px solid #2D3748;
            border-radius: 10px;
            padding: 12px 14px;
            margin-top: 18px;
            font-size: 0.80rem;
            color: #94A3B8;
            line-height: 1.5;
        }
        .sidebar-author strong {
            color: #F8FAFC;
            font-size: 0.86rem;
        }
        .sidebar-author a {
            color: #E5A93C;
            text-decoration: none;
            font-weight: 600;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F2C59 0%, #1A202C 70%, #131823 100%);
            border: 1px solid #2D3748;
            border-left: 5px solid #E5A93C;
            border-radius: 12px;
            padding: 22px 26px;
            margin-bottom: 18px;
        }
        .hero-title {
            font-size: 1.72rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0 0 8px 0;
            line-height: 1.25;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.55;
        }
        .tech-pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            margin-right: 6px;
            margin-bottom: 4px;
            background-color: #0F2C59;
            color: #E5A93C;
            border: 1px solid #2D4A7C;
        }
        .tech-pill-muted {
            background-color: #1E293B;
            color: #CBD5E1;
            border: 1px solid #334155;
        }
        .tech-pill-crimson {
            background-color: rgba(200, 62, 77, 0.18);
            color: #F8A5AE;
            border: 1px solid #C83E4D;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 14px;
            margin: 12px 0 18px 0;
        }
        .kpi-card {
            background-color: #1A202C;
            border: 1px solid #2D3748;
            border-top: 3px solid #1E40AF;
            border-radius: 10px;
            padding: 14px 16px;
        }
        .kpi-card.gold { border-top-color: #E5A93C; }
        .kpi-card.crimson { border-top-color: #C83E4D; }
        .kpi-card.royal { border-top-color: #1E40AF; }
        .kpi-card.slate { border-top-color: #64748B; }
        .kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.52rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .kpi-delta {
            font-size: 0.79rem;
            color: #CBD5E1;
            margin-top: 5px;
        }
        .balls-container {
            background-color: #1A202C;
            border: 1px solid #2D3748;
            border-radius: 10px;
            padding: 14px 18px;
            margin: 10px 0 16px 0;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 12px;
        }
        .balls-label {
            font-size: 0.86rem;
            font-weight: 700;
            color: #CBD5E1;
            margin-right: 6px;
        }
        .tinka-ball {
            width: 44px;
            height: 44px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1.02rem;
            color: #F8FAFC;
            background: radial-gradient(circle at 32% 28%, #3B82F6 0%, #1E40AF 48%, #0F2C59 100%);
            border: 2px solid #E5A93C;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.45), inset 0 2px 4px rgba(255, 255, 255, 0.25);
        }
        .yapa-ball {
            width: 44px;
            height: 44px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1.02rem;
            color: #0E1117;
            background: radial-gradient(circle at 32% 28%, #FDE68A 0%, #E5A93C 55%, #C83E4D 100%);
            border: 2px solid #F8FAFC;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.45), inset 0 2px 4px rgba(255, 255, 255, 0.35);
        }
        .yapa-tag {
            font-size: 0.72rem;
            color: #E5A93C;
            font-weight: 700;
            text-transform: uppercase;
            margin-left: 4px;
        }
        .pedagogy-wrapper {
            background-color: #161C28;
            border: 1px solid #2D3748;
            border-radius: 10px;
            padding: 16px 18px;
            margin: 10px 0 18px 0;
        }
        .pedagogy-title {
            font-size: 1.08rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 4px 0 12px 0;
        }
        .pedagogy-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 12px;
            margin-bottom: 12px;
        }
        .pedagogy-box {
            background-color: #1A202C;
            border: 1px solid #2D3748;
            border-radius: 8px;
            padding: 12px 14px;
            font-size: 0.86rem;
            color: #CBD5E1;
            line-height: 1.5;
        }
        .pedagogy-box-hdr {
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #E5A93C;
            margin-bottom: 6px;
        }
        .read-guide-box {
            background-color: rgba(30, 64, 175, 0.14);
            border-left: 4px solid #3B82F6;
            border-radius: 6px;
            padding: 10px 14px;
            font-size: 0.85rem;
            color: #E2E8F0;
            margin-bottom: 10px;
            line-height: 1.5;
        }
        .honest-box {
            background-color: rgba(200, 62, 77, 0.12);
            border-left: 4px solid #C83E4D;
            border-radius: 6px;
            padding: 11px 14px;
            font-size: 0.87rem;
            color: #F8FAFC;
            line-height: 1.52;
        }
        .chart-hdr {
            margin: 12px 0 4px 0;
        }
        .chart-hdr-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
        }
        .chart-hdr-sub {
            font-size: 0.82rem;
            color: #94A3B8;
            margin: 2px 0 0 0;
        }
        .tinka-table-wrap {
            overflow-x: auto;
            border: 1px solid #2D3748;
            border-radius: 10px;
            margin: 8px 0 8px 0;
            background-color: #1A202C;
        }
        table.tinka-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            color: #E2E8F0;
        }
        table.tinka-table th {
            background-color: #0F2C59;
            color: #F8FAFC;
            font-weight: 700;
            padding: 10px 10px;
            border-bottom: 2px solid #E5A93C;
            text-align: center !important;
            white-space: nowrap;
        }
        table.tinka-table td {
            padding: 8px 10px;
            border-bottom: 1px solid #2D3748;
            text-align: center !important;
        }
        table.tinka-table tr:nth-child(even) td {
            background-color: #151B26;
        }
        table.tinka-table tr:hover td {
            background-color: rgba(229, 169, 60, 0.10);
        }
        .cell-truncate {
            display: inline-block;
            max-width: 240px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            vertical-align: middle;
        }
        .cell-highlight {
            color: #E5A93C;
            font-weight: 700;
        }
        .table-legend {
            background-color: #141923;
            border: 1px solid #2D3748;
            border-radius: 8px;
            padding: 10px 14px;
            margin: 4px 0 12px 0;
            font-size: 0.80rem;
            color: #94A3B8;
            line-height: 1.55;
        }
        .table-legend strong {
            color: #CBD5E1;
        }
        </style>
        """
    )
    st.markdown(css, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, badges: list[str] | None = None) -> None:
    """Render an executive header banner with technical taxonomy pills."""
    pills_html = ""
    if badges:
        pills_html = "<div style='margin-bottom: 8px;'>" + "".join(
            f"<span class='tech-pill'>{html.escape(b)}</span>" for b in badges
        ) + "</div>"
    markup = _flat_html(
        f"""
        <div class="hero-banner">
        {pills_html}
        <div class="hero-title">{html.escape(title)}</div>
        <div class="hero-subtitle">{html.escape(subtitle)}</div>
        </div>
        """
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_kpi_row(items: list[dict[str, str]]) -> None:
    """Render a responsive grid of executive KPI cards."""
    cards = []
    for item in items:
        accent = item.get("accent", "royal")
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
    """Render CSS 3D lottery balls matching La Tinka corporate blue & gold aesthetics."""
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
    """Render one of the 17 structured handbook lessons from pedagogy_registry.py."""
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
        <div><span class="tech-pill">{cap}</span><span class="tech-pill tech-pill-muted">{nivel}</span></div>
        <div class="pedagogy-title">{titulo}</div>
        <div class="pedagogy-grid">
        <div class="pedagogy-box"><div class="pedagogy-box-hdr">1. ¿Qué es esta técnica?</div>{que_es}</div>
        <div class="pedagogy-box"><div class="pedagogy-box-hdr">2. Analogía real en empresas</div>{analogia}</div>
        <div class="pedagogy-box"><div class="pedagogy-box-hdr">3. ¿Por qué este método y no otro?</div>{por_que}</div>
        </div>
        <div class="read-guide-box"><strong>Cómo leer este gráfico:</strong> {como_leer}</div>
        <div class="honest-box"><strong>Veredicto Dinámico:</strong> {dinamica}</div>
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
) -> go.Figure:
    """Apply consistent 60-30-10 executive dark Plotly layout with zero title collision."""
    fig.update_layout(
        title=None,
        height=height,
        paper_bgcolor=PALETTE["bg_card"],
        plot_bgcolor=PALETTE["bg_main"],
        font=dict(family="sans-serif", color=PALETTE["text_primary"], size=12),
        margin=dict(t=28, b=64, l=56, r=22),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=PALETTE["text_primary"]),
        ),
        hoverlabel=dict(bgcolor="#0F2C59", font_color="#F8FAFC", bordercolor="#E5A93C"),
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        title_font=dict(color=PALETTE["text_muted"], size=12),
        tickfont=dict(color=PALETTE["text_muted"], size=11),
        gridcolor="#1F2937",
        zerolinecolor="#334155",
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        title_font=dict(color=PALETTE["text_muted"], size=12),
        tickfont=dict(color=PALETTE["text_muted"], size=11),
        gridcolor="#1F2937",
        zerolinecolor="#334155",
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
