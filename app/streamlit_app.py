"""Tinka Analytics: Decoding Randomness — Executive Interactive Handbook App.

Run locally from repository root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.ui_theme import (
    PALETTE,
    PLOTLY_CONFIG,
    _flat_html,
    apply_tinka_plotly_layout,
    inject_global_css,
    render_centered_table,
    render_chart_header,
    render_csv_download,
    render_hero,
    render_kpi_row,
    render_pedagogy_card,
    render_table_legend,
    render_tinka_balls,
)
from src.features.regime_selector import (
    DEFAULT_UI_SCOPES,
    SCOPE_DEFINITIONS,
    load_processed_datasets,
)
from src.models.ml_laboratory import ARTIFACTS_PATH, run_bayesian_conjugate_audit
from src.models.statistical_audit import run_full_scope_audit
from src.simulation.monte_carlo_risk import (
    DEFAULT_JACKPOT_PEN,
    DEFAULT_UNIVERSO_K,
    OFFICIAL_SIMPLE_COST_PEN,
    analyze_kelly_criterion,
    calculate_multiple_bet_cascade,
    get_exact_odds_table,
    run_strategy_ab_test,
    run_vectorized_monte_carlo,
)
from src.utils.pedagogy_registry import build_dynamic_lesson


ASSET_CACHE_VERSION = "v2.0.0-nov2026"

SECTIONS = [
    "🏠 1. Portada y Ruta de Aprendizaje",
    "📊 2. Exploración Histórica (BI y Descriptiva)",
    "🔬 3. Auditoría de Aleatoriedad (Inferencia)",
    "🤖 4. Laboratorio ML: No Supervisado y Supervisado",
    "🧠 5. Deep Learning Real e Inferencia Bayesiana",
    "🎲 6. Simulador Monte Carlo, Kelly y Auditor de Boleto",
    "📘 7. Arquitectura, Model Cards y API REST",
]


st.set_page_config(
    page_title="Tinka Analytics | Decoding Randomness",
    page_icon="🎱",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_global_css()


# ---------------------------------------------------------------------------
# Versioned Cache Layer (ASSET_CACHE_VERSION injected in every cached loader)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data_cached(cache_version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    _ = cache_version
    return load_processed_datasets()


@st.cache_resource(show_spinner=False)
def load_ml_artifacts_cached(cache_version: str) -> dict[str, Any]:
    _ = cache_version
    return joblib.load(ARTIFACTS_PATH)


@st.cache_data(show_spinner=False)
def compute_scope_audit_cached(scope_id: str, cache_version: str) -> dict[str, Any]:
    df_s, df_b = load_data_cached(cache_version)
    return run_full_scope_audit(df_s, df_b, scope_id)


@st.cache_data(show_spinner=False)
def compute_bayesian_cached(
    scope_id: str, prior_strength: float, cache_version: str
) -> dict[str, Any]:
    df_s, df_b = load_data_cached(cache_version)
    return run_bayesian_conjugate_audit(df_s, df_b, scope_id=scope_id, prior_strength=prior_strength)


@st.cache_data(show_spinner=False)
def compute_ab_test_cached(cache_version: str) -> dict[str, Any]:
    df_s, df_b = load_data_cached(cache_version)
    return run_strategy_ab_test(
        df_s,
        df_b,
        n_sim_draws=500,
        n_replicates=200,
        universo_k=DEFAULT_UNIVERSO_K,
        pozo_millonario=DEFAULT_JACKPOT_PEN,
        costo_jugada=OFFICIAL_SIMPLE_COST_PEN,
        seed=42,
    )


@st.cache_resource(show_spinner=False)
def get_ticket_anomaly_detector(cache_version: str) -> tuple[StandardScaler, IsolationForest]:
    df_s, _ = load_data_cached(cache_version)
    k_arr = df_s["universo_k"].to_numpy(dtype=np.float64)
    mu_k = 3.0 * (k_arr + 1.0)
    std_k = np.sqrt(((k_arr + 1.0) * (k_arr - 6.0)) / 2.0)
    suma_z = (df_s["suma_bolillas"].to_numpy(dtype=np.float64) - mu_k) / std_k
    x_geom = np.column_stack([
        suma_z,
        df_s["std_bolillas"].to_numpy(dtype=np.float64),
        df_s["amplitud_rango"].to_numpy(dtype=np.float64),
        df_s["cant_pares"].to_numpy(dtype=np.float64),
        df_s["consecutivos_adyacentes"].to_numpy(dtype=np.float64),
    ])
    scaler = StandardScaler().fit(x_geom)
    iso = IsolationForest(contamination=0.05, random_state=42).fit(scaler.transform(x_geom))
    return scaler, iso


# ---------------------------------------------------------------------------
# Load Global State & Sidebar Navigation
# ---------------------------------------------------------------------------

df_sorteos, df_bolillas = load_data_cached(ASSET_CACHE_VERSION)
ml_artifacts = load_ml_artifacts_cached(ASSET_CACHE_VERSION)

with st.sidebar:
    st.markdown(
        _flat_html(
            """
            <div class="sidebar-brand">
            <div class="sidebar-brand-title">🎱 TINKA ANALYTICS</div>
            <div class="sidebar-brand-sub">Decoding Randomness · Corte Nov 2026</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    scope_labels = {sid: SCOPE_DEFINITIONS[sid]["label"] for sid in DEFAULT_UI_SCOPES}
    selected_scope = st.selectbox(
        "Régimen Histórico / Alcance",
        options=DEFAULT_UI_SCOPES,
        index=0,
        format_func=lambda sid: scope_labels[sid],
        key="global_scope_selector",
    )
    st.caption(SCOPE_DEFINITIONS[selected_scope]["description"])

    st.markdown("---")
    selected_section = st.radio(
        "Ruta de Aprendizaje (Manual DS & ML)",
        options=SECTIONS,
        index=0,
        key="sidebar_nav_radio",
    )

    st.markdown(
        _flat_html(
            """
            <div class="sidebar-author">
            <strong>Juan Miguel Chocce Puma</strong><br/>
            Systems Engineer &amp; Data Scientist<br/>
            <a href="https://github.com/juanchocce" target="_blank">GitHub</a> &nbsp;·&nbsp;
            <a href="https://juanchocce.github.io/" target="_blank">Portafolio Web</a><br/>
            <span style="color:#64748B;">Versión: v2.0.0 · 1,355 sorteos auditados</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

scope_audit = compute_scope_audit_cached(selected_scope, ASSET_CACHE_VERSION)
scope_meta = scope_audit["meta"]
odds_active = get_exact_odds_table(
    universo_k=int(scope_meta["k_max"]),
    pozo_millonario=DEFAULT_JACKPOT_PEN,
    costo_jugada=OFFICIAL_SIMPLE_COST_PEN,
)


# ---------------------------------------------------------------------------
# SECTION 1: PORTADA Y RUTA DE APRENDIZAJE
# ---------------------------------------------------------------------------

def render_section_1_home() -> None:
    render_hero(
        title="¿Se puede predecir La Tinka? Auditoría Estadística, Machine Learning y Simulación de Riesgos de 1,355 Sorteos",
        subtitle=(
            "Manual práctico interactivo de Ciencia de Datos bajo la filosofía de 'Honestidad Brutal': "
            "auditamos 32 años de historia real (1994–Noviembre 2026) a través de sus 5 regímenes "
            "(6/36 hasta el vigente 6/53) para demostrar qué funciona en problemas reales de negocio y "
            "por qué ningún algoritmo puede vencer un proceso estocástico limpio."
        ),
        badges=[
            "Honestidad Brutal",
            f"Alcance: {scope_meta['label']}",
            "17 Lecciones Prácticas",
            "0% Data Leakage",
        ],
    )

    chi_p = scope_audit["chi_cuadrado"]["p_value"]
    veredicto_chi = "Uniforme (No se rechaza H0)" if chi_p >= 0.05 else "Revisar efecto"

    render_kpi_row([
        {
            "label": "Sorteos Auditados (Alcance)",
            "value": f"{scope_meta['n_sorteos']:,}",
            "delta": f"{scope_meta['fecha_min']} al {scope_meta['fecha_max']}",
            "accent": "royal",
        },
        {
            "label": "Universo de Bolillas (K)",
            "value": f"1 – {scope_meta['k_max']}" if not scope_meta["es_multi_regimen"] else f"{scope_meta['k_min']} → {scope_meta['k_max']}",
            "delta": f"C({scope_meta['k_max']}, 6) = {odds_active['combinaciones_totales']:,}",
            "accent": "gold",
        },
        {
            "label": "Uniformidad Chi-Cuadrado (p)",
            "value": f"{chi_p:.4f}",
            "delta": veredicto_chi,
            "accent": "slate",
        },
        {
            "label": f"ROI Esperado (6/{scope_meta['k_max']}, Pozo S/ 4M)",
            "value": f"{odds_active['roi_esperado_pct']:.2f}%",
            "delta": f"EV bruto S/ {odds_active['valor_esperado_bruto']:.2f} por boleto de S/ 5",
            "accent": "crimson",
        },
    ])

    last_draw = df_sorteos.iloc[-1]
    render_tinka_balls(
        bolillas=[int(x) for x in last_draw["bolillas_list"]],
        yapa=int(last_draw["yapa"]) if pd.notna(last_draw["yapa"]) else None,
        label=f"Último Sorteo Registrado · Sorteo #{int(last_draw['Sorteo'])} ({last_draw['Fecha'].strftime('%d/%m/%Y')} · Régimen 6/53):",
    )

    # Timeline of the 5 historical regimes
    reg_df = (
        df_sorteos.groupby(["regimen_id", "regimen_label", "universo_k"], as_index=False)
        .agg(
            Sorteos=("Sorteo", "count"),
            Primer_Sorteo=("Sorteo", "min"),
            Ultimo_Sorteo=("Sorteo", "max"),
            Fecha_Inicio=("Fecha", lambda s: s.min().strftime("%Y-%m-%d")),
            Fecha_Fin=("Fecha", lambda s: s.max().strftime("%Y-%m-%d")),
            Suma_Media_Obs=("suma_bolillas", lambda s: round(float(s.mean()), 2)),
        )
        .sort_values("universo_k")
        .reset_index(drop=True)
    )
    reg_df["Combinaciones_Posibles"] = reg_df["universo_k"].apply(
        lambda k: int(math.comb(int(k), 6))
    )

    render_chart_header(
        "Evolución Histórica de los 5 Regímenes de La Tinka (1994 – Noviembre 2026)",
        "Cada ampliación del universo K multiplica las combinaciones posibles: de 1.95M en 6/36 a 22.96M en el régimen vigente 6/53.",
    )
    colors_reg = [
        PALETTE["gold_10"] if k == 53 else (PALETTE["royal_30"] if k == 50 else PALETTE["slate_60"])
        for k in reg_df["universo_k"]
    ]
    fig_reg = go.Figure(
        go.Bar(
            x=reg_df["regimen_label"],
            y=reg_df["Sorteos"],
            marker_color=colors_reg,
            text=[f"{n} sorteos (K={k})" for n, k in zip(reg_df["Sorteos"], reg_df["universo_k"])],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Sorteos únicos: %{y}<extra></extra>",
        )
    )
    apply_tinka_plotly_layout(fig_reg, "Régimen Histórico de Juego", "Cantidad de Sorteos Únicos", height=360, show_legend=False)
    st.plotly_chart(fig_reg, use_container_width=True, config=PLOTLY_CONFIG)

    reg_display = reg_df.rename(
        columns={
            "regimen_label": "Régimen",
            "universo_k": "Universo (K)",
            "Primer_Sorteo": "Desde #",
            "Ultimo_Sorteo": "Hasta #",
            "Fecha_Inicio": "Fecha Inicio",
            "Fecha_Fin": "Fecha Fin",
            "Suma_Media_Obs": "Suma Media Obs.",
            "Combinaciones_Posibles": "Combinaciones C(K,6)",
        }
    )[["Régimen", "Universo (K)", "Sorteos", "Desde #", "Hasta #", "Fecha Inicio", "Fecha Fin", "Suma Media Obs.", "Combinaciones C(K,6)"]]

    render_centered_table(reg_display, max_rows=10, highlight_cols=["Universo (K)", "Combinaciones C(K,6)"])
    render_table_legend({
        "Universo (K)": "Total de bolillas en el bolillero durante esa era.",
        "Sorteos": "Cantidad exacta de sorteos únicos tras deduplicación determinista (total = 1,355).",
        "Suma Media Obs.": "Promedio real de la suma de las 6 bolillas ganadoras.",
        "Combinaciones C(K,6)": "Espacio muestral exacto de jugadas simples posibles sin reemplazo.",
    })
    render_csv_download(reg_display, "tinka_regimenes_historicos.csv", "⬇️ Descargar tabla de regímenes (.csv)", key="dl_home_regimes")

    st.markdown("### 🧭 Mapa Pedagógico del Curso Práctico (7 Módulos · 17 Lecciones)")
    roadmap_df = pd.DataFrame([
        {"Módulo": "2. Exploración Histórica", "Taxonomía": "Estadística Descriptiva", "Técnicas Clave": "Exposición exacta, TLC + FPC, Hipergeométrica, Vandermonde", "Aplicación Real en Negocio": "Rotación SKU, Six Sigma, Control de Lotes y Fraude"},
        {"Módulo": "3. Auditoría de Aleatoriedad", "Taxonomía": "Inferencia & Información", "Técnicas Clave": "Chi-Cuadrado + Fisher, Wald-Wolfowitz, ACF/Ljung-Box, Shannon, Gaps", "Aplicación Real en Negocio": "Auditoría RNG, Ruido Blanco Financiero, MTBF vs Memoria"},
        {"Módulo": "4. Laboratorio ML", "Taxonomía": "No Supervisado & Supervisado", "Técnicas Clave": "Co-ocurrencia Lift, PCA+KMeans, Isolation Forest, Walk-Forward LR/RF/XGB", "Aplicación Real en Negocio": "Market Basket, Segmentación, Credit Scoring, Anti-Leakage"},
        {"Módulo": "5. Deep Learning & Bayes", "Taxonomía": "DL Secuencial & Bayesiano", "Técnicas Clave": "MLP Secuencial 35 épocas reales, Beta-Binomial, Savage-Dickey BF", "Aplicación Real en Negocio": "Diagnóstico Overfitting/Early Stopping, Conversión A/B"},
        {"Módulo": "6. Simulación & Riesgo", "Taxonomía": "Estocástica & Optimización", "Técnicas Clave": "Cascada Múltiple, Monte Carlo 100k, Kelly Multi-Premio, A/B Testing", "Aplicación Real en Negocio": "VaR Financiero, Gestión de Bankroll/VC, Experimentación"},
        {"Módulo": "7. Ingeniería & API", "Taxonomía": "MLOps & Arquitectura", "Técnicas Clave": "Parquet, Joblib, FastAPI + Pydantic v2, Pytest + AppTest", "Aplicación Real en Negocio": "Despliegue Cloud Productivo, Contratos de Datos y CI"},
    ])
    render_centered_table(roadmap_df, max_rows=10, highlight_cols=["Módulo", "Taxonomía"])
    render_table_legend({
        "Módulo": "Sección accesible desde el menú vertical de la barra lateral.",
        "Taxonomía": "Familia metodológica de Ciencia de Datos / Machine Learning.",
        "Aplicación Real en Negocio": "Cómo se transfiere la misma técnica a problemas con señal correlacionada.",
    })
    render_csv_download(roadmap_df, "tinka_ruta_aprendizaje.csv", "⬇️ Descargar mapa pedagógico (.csv)", key="dl_home_roadmap")


# ---------------------------------------------------------------------------
# SECTION 2: EXPLORACIÓN HISTÓRICA (BI Y DESCRIPTIVA)
# ---------------------------------------------------------------------------

def render_section_2_descriptive() -> None:
    render_hero(
        title="Exploración Histórica y Estadística Descriptiva (BI)",
        subtitle=(
            f"Alcance activo: {scope_meta['label']} ({scope_meta['n_sorteos']:,} sorteos únicos | "
            f"{scope_meta['fecha_min']} a {scope_meta['fecha_max']}). Todas las tasas se normalizan "
            "por exposición exacta para evitar sesgos artificiales al comparar bolillas."
        ),
        badges=["Módulo 1: Estadística Descriptiva", f"K máx = {scope_meta['k_max']}", "4 Lecciones"],
    )

    # 2.1 Frecuencias ajustadas por exposición
    freq_res = scope_audit["frecuencias"]
    freq_df = freq_res["table"]
    render_pedagogy_card(build_dynamic_lesson("frecuencias", freq_res))

    colors_freq = [
        PALETTE["gold_10"] if c == "Caliente (+1.5σ)" else (PALETTE["crimson_10"] if c == "Fría (-1.5σ)" else PALETTE["slate_60"])
        for c in freq_df["clasificacion"]
    ]
    render_chart_header(
        f"Tasa de Aparición Observada (%) vs Tasa Teórica por Exposición ({scope_meta['label']})",
        "Barras en Dorado (+1.5σ) y Carmesí (-1.5σ) destacan fluctuaciones muestrales; la línea dorada punteada marca la probabilidad teórica exacta.",
    )
    fig_freq = go.Figure()
    fig_freq.add_trace(
        go.Bar(
            x=freq_df["bolilla"].astype(str),
            y=freq_df["tasa_obs_pct"],
            name="Tasa Observada (%)",
            marker_color=colors_freq,
            customdata=np.stack([freq_df["frecuencia_obs"], freq_df["sorteos_expuestos"], freq_df["z_score_proporcion"]], axis=-1),
            hovertemplate="<b>Bolilla %{x}</b><br>Tasa obs: %{y:.2f}%<br>Apariciones: %{customdata[0]:.0f} / %{customdata[1]:.0f}<br>Z-Score: %{customdata[2]:+.2f}σ<extra></extra>",
        )
    )
    fig_freq.add_trace(
        go.Scatter(
            x=freq_df["bolilla"].astype(str),
            y=freq_df["tasa_teorica_pct"],
            mode="lines",
            name="Tasa Teórica Exacta (%)",
            line=dict(color=PALETTE["gold_10"], width=2.2, dash="dash"),
        )
    )
    apply_tinka_plotly_layout(fig_freq, f"Número de Bolilla (1 – {scope_meta['k_max']})", "Tasa de Aparición (%)", height=400)
    st.plotly_chart(fig_freq, use_container_width=True, config=PLOTLY_CONFIG)

    freq_top_disp = freq_df.sort_values("z_score_proporcion", ascending=False).rename(
        columns={
            "bolilla": "Bolilla",
            "frecuencia_obs": "Apariciones",
            "sorteos_expuestos": "Sorteos Expuestos",
            "frecuencia_esperada": "Esperado Exacto",
            "tasa_obs_pct": "Tasa Obs. (%)",
            "tasa_teorica_pct": "Tasa Teo. (%)",
            "z_score_proporcion": "Z-Score",
            "p_valor_binomial_aprox": "p-valor",
            "clasificacion": "Clasificación",
        }
    )[["Bolilla", "Apariciones", "Sorteos Expuestos", "Esperado Exacto", "Tasa Obs. (%)", "Tasa Teo. (%)", "Z-Score", "p-valor", "Clasificación"]]
    render_centered_table(freq_top_disp, max_rows=15, highlight_cols=["Bolilla", "Z-Score"])
    render_table_legend({
        "Sorteos Expuestos": "Cantidad de sorteos del alcance donde esa bolilla estuvo activa (i ≤ K_t).",
        "Esperado Exacto": "Suma exacta de probabilidades E_i = sum(6 / K_t).",
        "Z-Score": "Desviaciones estándar frente al esperado exacto (banda normal: ±1.5σ).",
    })
    render_csv_download(freq_top_disp, f"frecuencias_{selected_scope}.csv", "⬇️ Descargar tabla completa de frecuencias (.csv)", key="dl_s2_freq")

    st.markdown("---")
    # 2.2 Suma de bolillas (TLC + FPC)
    sum_res = scope_audit["suma_campana"]
    render_pedagogy_card(build_dynamic_lesson("suma_campana", sum_res))

    sums = sum_res["series_sumas"]
    mu_t, sd_t = sum_res["media_teorica"], sum_res["std_teorica"]
    x_grid = np.linspace(max(21, mu_t - 3.5 * sd_t), mu_t + 3.5 * sd_t, 200)
    pdf_curve = stats.norm.pdf(x_grid, loc=mu_t, scale=sd_t)

    render_chart_header(
        "Distribución Empírica de Sumas vs Campana Teórica (Con Corrección por Población Finita)",
        f"Media obs. {sum_res['media_obs']:.2f} vs teórica {mu_t:.2f} | Std obs. {sum_res['std_obs']:.2f} vs teórica FPC {sd_t:.2f} | Shapiro-Wilk p = {sum_res['shapiro_p_value']:.4f}.",
    )
    fig_sum = go.Figure()
    fig_sum.add_vrect(
        x0=sum_res["zona_campana_rango"][0],
        x1=sum_res["zona_campana_rango"][1],
        fillcolor="rgba(30, 64, 175, 0.16)",
        line_width=0,
        annotation_text="Zona Central ±1σ",
        annotation_position="top left",
        annotation_font_color=PALETTE["text_muted"],
    )
    fig_sum.add_trace(
        go.Histogram(
            x=sums,
            nbinsx=24,
            histnorm="probability density",
            name="Sumas Observadas",
            marker_color=PALETTE["royal_30"],
            opacity=0.78,
        )
    )
    fig_sum.add_trace(
        go.Scatter(
            x=x_grid,
            y=pdf_curve,
            mode="lines",
            name="Normal Teórica (FPC)",
            line=dict(color=PALETTE["gold_10"], width=2.5),
        )
    )
    apply_tinka_plotly_layout(fig_sum, "Suma de las 6 Bolillas Ganadoras", "Densidad de Probabilidad", height=390)
    st.plotly_chart(fig_sum, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # 2.3 Paridad y Mitades (Hipergeométrica)
    par_res = scope_audit["paridad_hipergeometrica"]
    render_pedagogy_card(build_dynamic_lesson("paridad_hipergeometrica", par_res))

    c1, c2 = st.columns(2)
    with c1:
        pdf = par_res["paridad_df"]
        render_chart_header("Paridad (Pares vs Impares)", f"Ajuste Hipergeométrico sin reemplazo (χ² p = {par_res['chi2_paridad_p_value']:.4f}).")
        fig_p = go.Figure()
        fig_p.add_trace(go.Bar(x=pdf["combinacion"], y=pdf["proporcion_obs"] * 100, name="Observado (%)", marker_color=PALETTE["royal_30"]))
        fig_p.add_trace(go.Scatter(x=pdf["combinacion"], y=pdf["probabilidad_teorica"] * 100, name="Teórico Hipergeom. (%)", mode="lines+markers", line=dict(color=PALETTE["gold_10"], width=2.5)))
        apply_tinka_plotly_layout(fig_p, "Perfil Pares-Impares", "Porcentaje de Sorteos (%)", height=360)
        st.plotly_chart(fig_p, use_container_width=True, config=PLOTLY_CONFIG)

    with c2:
        rdf = par_res["rango_df"]
        render_chart_header("Mitades (Bajos vs Altos)", f"Corte dinámico en K//2 (χ² p = {par_res['chi2_rango_p_value']:.4f}).")
        fig_r = go.Figure()
        fig_r.add_trace(go.Bar(x=rdf["combinacion"], y=rdf["proporcion_obs"] * 100, name="Observado (%)", marker_color=PALETTE["slate_60"]))
        fig_r.add_trace(go.Scatter(x=rdf["combinacion"], y=rdf["probabilidad_teorica"] * 100, name="Teórico Hipergeom. (%)", mode="lines+markers", line=dict(color=PALETTE["gold_10"], width=2.5)))
        apply_tinka_plotly_layout(fig_r, "Perfil Bajos-Altos", "Porcentaje de Sorteos (%)", height=360)
        st.plotly_chart(fig_r, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # 2.4 Consecutivos y Boliyapa
    cons_res = scope_audit["consecutivos_yapa"]
    render_pedagogy_card(build_dynamic_lesson("consecutivos_yapa", cons_res))

    cdf = cons_res["consecutivos_df"]
    render_chart_header(
        "Pares Consecutivos Adyacentes por Sorteo (Observado vs Combinatoria de Vandermonde)",
        f"Sorteos con ≥1 par consecutivo: {cons_res['pct_con_al_menos_un_par_obs']:.2f}% observado vs {cons_res['pct_con_al_menos_un_par_teo']:.2f}% teórico.",
    )
    fig_c = go.Figure()
    fig_c.add_trace(go.Bar(x=cdf["pares_consecutivos"].astype(str), y=cdf["proporcion_obs"] * 100, name="Observado (%)", marker_color=PALETTE["royal_30"]))
    fig_c.add_trace(go.Scatter(x=cdf["pares_consecutivos"].astype(str), y=cdf["probabilidad_teorica"] * 100, name="Teórico Exacto (%)", mode="lines+markers", line=dict(color=PALETTE["gold_10"], width=2.5)))
    apply_tinka_plotly_layout(fig_c, "Cantidad de Pares Consecutivos en el Sorteo", "Porcentaje de Sorteos (%)", height=350)
    st.plotly_chart(fig_c, use_container_width=True, config=PLOTLY_CONFIG)

    cons_disp = cdf.rename(
        columns={
            "pares_consecutivos": "Pares Consecutivos",
            "frecuencia_obs": "Sorteos Obs.",
            "frecuencia_esperada": "Sorteos Esp.",
            "proporcion_obs": "Prop. Obs.",
            "probabilidad_teorica": "Prob. Teórica",
        }
    )
    render_centered_table(cons_disp, max_rows=10, highlight_cols=["Pares Consecutivos", "Prob. Teórica"])
    render_table_legend({
        "Pares Consecutivos": "Número de pares adyacentes (ej. 23 y 24) en las 6 bolillas ordenadas.",
        "Prob. Teórica": "Identidad combinatoria exacta de Vandermonde C(5,c)·C(K-5,6-c)/C(K,6).",
    })
    render_csv_download(cons_disp, f"consecutivos_{selected_scope}.csv", "⬇️ Descargar tabla de consecutivos (.csv)", key="dl_s2_cons")


# ---------------------------------------------------------------------------
# SECTION 3: AUDITORÍA DE ALEATORIEDAD (INFERENCIA)
# ---------------------------------------------------------------------------

def render_section_3_inference() -> None:
    render_hero(
        title="Auditoría Formal de Aleatoriedad e Independencia Temporal",
        subtitle=(
            "Sometemos los resultados reales a los mismos contrastes estadísticos que exigen los "
            "reguladores para certificar generadores de números aleatorios (RNG) y detectar ruido blanco."
        ),
        badges=["Módulo 2: Inferencia & Información", f"Alcance: {scope_meta['label']}", "4 Lecciones"],
    )

    chi_res = scope_audit["chi_cuadrado"]
    ind_res = scope_audit["rachas_autocorrelacion"]
    ent_res = scope_audit["entropia_shannon"]
    gap_res = scope_audit["rezagos_falacia_jugador"]

    render_kpi_row([
        {
            "label": "Uniformidad (Chi² / Fisher p)",
            "value": f"{chi_res['p_value']:.4f}",
            "delta": chi_res["metodo"],
            "accent": "royal",
        },
        {
            "label": "Independencia (Ljung-Box p)",
            "value": f"{ind_res['lb_pvalue']:.4f}",
            "delta": f"Runs Test p = {ind_res['p_value_runs']:.4f}",
            "accent": "slate",
        },
        {
            "label": "Eficiencia Entrópica (Shannon)",
            "value": f"{ent_res['eficiencia_entropica_pct']:.2f}%",
            "delta": f"{ent_res['h_obs_bits']:.4f} / {ent_res['h_max_bits']:.4f} bits",
            "accent": "gold",
        },
        {
            "label": "Correlación Rezago → Siguiente",
            "value": f"{gap_res['correlacion_rezago_vs_siguiente']:+.4f}",
            "delta": f"p = {gap_res['p_valor_correlacion']:.4f} (Falacia refutada)",
            "accent": "crimson",
        },
    ])

    # 3.1 Chi-Cuadrado & Fisher
    render_pedagogy_card(build_dynamic_lesson("chi_cuadrado", chi_res))
    reg_chi_df = chi_res["desglose_regimenes_df"].rename(
        columns={
            "regimen_label": "Régimen",
            "universo_k": "K",
            "n_sorteos": "Sorteos",
            "suma_obs": "Extracciones",
            "chi2_stat": "Estadístico χ²",
            "dof": "dof",
            "p_value": "p-valor",
            "cramers_v": "V Cramér",
            "veredicto_alfa_05": "Veredicto (α=0.05)",
        }
    )
    cols_chi = [c for c in ["Régimen", "K", "Sorteos", "Extracciones", "Estadístico χ²", "dof", "p-valor", "V Cramér", "Veredicto (α=0.05)"] if c in reg_chi_df.columns]
    render_centered_table(reg_chi_df[cols_chi], max_rows=10, highlight_cols=["p-valor", "Veredicto (α=0.05)"])
    render_table_legend({
        "Estadístico χ²": "Distancia acumulada entre frecuencias observadas y el esperado uniforme.",
        "p-valor": "Valores ≥ 0.05 indican ausencia de evidencia contra la uniformidad justa.",
        "V Cramér": "Tamaño de efecto normalizado entre 0 y 1 (valores < 0.05 indican efecto despreciable).",
    })
    render_csv_download(reg_chi_df[cols_chi], f"chi_cuadrado_{selected_scope}.csv", "⬇️ Descargar auditoría Chi-Cuadrado (.csv)", key="dl_s3_chi")

    st.markdown("---")
    # 3.2 Rachas y ACF / Ljung-Box
    render_pedagogy_card(build_dynamic_lesson("rachas_autocorrelacion", ind_res))
    acf_df = ind_res["acf_df"]
    acf_colors = [PALETTE["crimson_10"] if out else PALETTE["royal_30"] for out in acf_df["fuera_banda_95"]]
    render_chart_header(
        "Correlograma Serial (ACF Lags 1–10) con Bandas de Ruido Blanco al 95%",
        f"Serie evaluada: {ind_res['serie_evaluada']} | Ljung-Box Q(10) = {ind_res['lb_stat']:.2f} (p = {ind_res['lb_pvalue']:.4f}).",
    )
    fig_acf = go.Figure()
    fig_acf.add_trace(go.Bar(x=acf_df["lag"], y=acf_df["acf"], name="Autocorrelación (ACF)", marker_color=acf_colors, width=0.45))
    fig_acf.add_trace(go.Scatter(x=acf_df["lag"], y=acf_df["banda_sup_95"], mode="lines", name="Banda +95%", line=dict(color=PALETTE["gold_10"], dash="dash", width=1.8)))
    fig_acf.add_trace(go.Scatter(x=acf_df["lag"], y=acf_df["banda_inf_95"], mode="lines", name="Banda -95%", line=dict(color=PALETTE["gold_10"], dash="dash", width=1.8)))
    apply_tinka_plotly_layout(fig_acf, "Desfase Temporal (Lag en Sorteos)", "Correlación Serial", height=360)
    st.plotly_chart(fig_acf, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # 3.3 Entropía de Shannon
    render_pedagogy_card(build_dynamic_lesson("entropia_shannon", ent_res))
    render_chart_header(
        "Entropía Empírica de Shannon vs Techo Teórico Máximo log₂(K)",
        f"Eficiencia Entrópica = {ent_res['eficiencia_entropica_pct']:.2f}% | Redundancia aprovechable = {ent_res['redundancia_pct']:.2f}%.",
    )
    fig_ent = go.Figure(
        go.Bar(
            x=["Entropía Empírica Observada", "Techo Teórico Máximo log₂(K)"],
            y=[ent_res["h_obs_bits"], ent_res["h_max_bits"]],
            marker_color=[PALETTE["royal_30"], PALETTE["gold_10"]],
            text=[f"{ent_res['h_obs_bits']:.4f} bits", f"{ent_res['h_max_bits']:.4f} bits"],
            textposition="outside",
            width=0.45,
        )
    )
    apply_tinka_plotly_layout(fig_ent, "Medida de Información", "Entropía (Bits)", height=330, show_legend=False)
    fig_ent.update_yaxes(range=[0, ent_res["h_max_bits"] * 1.18])
    st.plotly_chart(fig_ent, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # 3.4 Rezagos y Refutación de la Falacia del Jugador
    render_pedagogy_card(build_dynamic_lesson("rezagos_falacia_jugador", gap_res))
    b_df = gap_res["bucket_falacia_df"].dropna(subset=["tasa_salida_pct"])
    render_chart_header(
        "Prueba Empírica Anti-Falacia: Tasa de Salida Inmediata según Rezago Previo",
        f"Evaluado sobre {gap_res['n_pares_correlacion']:,} pares pre-sorteo → resultado siguiente (correlación r = {gap_res['correlacion_rezago_vs_siguiente']:+.4f}, p = {gap_res['p_valor_correlacion']:.4f}).",
    )
    fig_fal = go.Figure()
    fig_fal.add_trace(
        go.Bar(
            x=b_df["tramo_rezago"].astype(str),
            y=b_df["tasa_salida_pct"],
            name="Tasa Observada en Sorteo Siguiente (%)",
            marker_color=PALETTE["slate_60"],
            text=[f"{v:.2f}%" for v in b_df["tasa_salida_pct"]],
            textposition="outside",
        )
    )
    fig_fal.add_trace(
        go.Scatter(
            x=b_df["tramo_rezago"].astype(str),
            y=b_df["tasa_teorica_pct"],
            mode="lines+markers",
            name="Probabilidad Teórica Sin Memoria (%)",
            line=dict(color=PALETTE["gold_10"], width=2.5, dash="dash"),
        )
    )
    apply_tinka_plotly_layout(fig_fal, "Sorteos sin Salir ANTES del Sorteo (Tramo de Rezago)", "Probabilidad de Salir en el Siguiente Sorteo (%)", height=370)
    st.plotly_chart(fig_fal, use_container_width=True, config=PLOTLY_CONFIG)

    gaps_disp = gap_res["gaps_df"].head(15).rename(
        columns={
            "bolilla": "Bolilla",
            "apariciones": "Apariciones",
            "ultimo_sorteo": "Último Sorteo #",
            "rezago_actual": "Rezago Actual",
            "rezago_medio_obs": "Rezago Medio Obs.",
            "rezago_esperado_teo": "Rezago Teo. (Geom.)",
            "z_score_rezago": "Z-Score Rezago",
        }
    )[["Bolilla", "Apariciones", "Último Sorteo #", "Rezago Actual", "Rezago Medio Obs.", "Rezago Teo. (Geom.)", "Z-Score Rezago"]]
    render_centered_table(gaps_disp, max_rows=15, highlight_cols=["Bolilla", "Rezago Actual"])
    render_table_legend({
        "Rezago Actual": "Sorteos consecutivos transcurridos sin aparecer hasta el cierre del corte.",
        "Rezago Teo. (Geom.)": "Esperanza exacta sin memoria E[Gap] = K/6 - 1.",
        "Z-Score Rezago": "Desviación estándar del atraso actual; un valor alto NO incrementa la probabilidad futura.",
    })
    render_csv_download(gap_res["gaps_df"], f"rezagos_gaps_{selected_scope}.csv", "⬇️ Descargar ranking completo de rezagos (.csv)", key="dl_s3_gaps")


# ---------------------------------------------------------------------------
# SECTION 4: LABORATORIO ML (NO SUPERVISADO Y SUPERVISADO WALK-FORWARD)
# ---------------------------------------------------------------------------

def render_section_4_ml() -> None:
    render_hero(
        title="Laboratorio de Machine Learning: No Supervisado y Supervisado Walk-Forward",
        subtitle=(
            "Demostración práctica end-to-end con 13 variables estrictamente causales (invarianza "
            "verificada con diff = 0.0) y 5 ventanas temporales expansivas hasta el régimen vigente 6/53."
        ),
        badges=["Módulo 3: ML No Supervisado & Supervisado", "62,470 Filas Causales", "5 Folds Walk-Forward"],
    )

    unsup = ml_artifacts["track1_unsupervised"]
    sup = ml_artifacts["track2_supervised"]

    # Block A: Unsupervised Learning
    st.markdown("### 🔎 Bloque A — Aprendizaje No Supervisado (PCA + K-Means, Isolation Forest y Lift)")
    unsup_metrics = {
        "pca_kmeans": unsup["pca_kmeans"],
        "coocurrencia_vigente_6_53": unsup["coocurrencia_vigente_6_53"],
        "isolation_forest": unsup["isolation_forest"],
    }
    render_pedagogy_card(build_dynamic_lesson("ml_no_supervisado", unsup_metrics))

    proj_df = unsup["pca_kmeans"]["projection_df"]
    render_chart_header(
        f"Mapa Estructural 2D (PCA: {unsup['pca_kmeans']['explained_variance_total_pct']:.1f}% varianza) · K-Means (Silhouette = {unsup['pca_kmeans']['silhouette_score']:.3f}) & Isolation Forest",
        "Los 1,355 sorteos forman una nube continua sin islas separadas; los diamantes carmesí marcan el 5% estructuralmente más atípico.",
    )
    fig_pca = go.Figure()
    cluster_colors = [PALETTE["slate_60"], PALETTE["royal_30"], PALETTE["slate_light"]]
    for c_id in sorted(proj_df["cluster"].unique()):
        sub = proj_df[(proj_df["cluster"] == c_id) & (~proj_df["es_anomalia"])]
        fig_pca.add_trace(
            go.Scatter(
                x=sub["PC1"],
                y=sub["PC2"],
                mode="markers",
                name=f"Clúster K-Means {c_id}",
                marker=dict(color=cluster_colors[int(c_id) % 3], size=6, opacity=0.68),
                customdata=np.stack([sub["Sorteo"], sub["Fecha"], sub["bolillas_str"], sub["suma_bolillas"]], axis=-1),
                hovertemplate="<b>Sorteo #%{customdata[0]}</b> (%{customdata[1]})<br>Bolillas: %{customdata[2]}<br>Suma: %{customdata[3]}<extra></extra>",
            )
        )
    anom_sub = proj_df[proj_df["es_anomalia"]]
    fig_pca.add_trace(
        go.Scatter(
            x=anom_sub["PC1"],
            y=anom_sub["PC2"],
            mode="markers",
            name="Anomalía Isolation Forest (Top 5%)",
            marker=dict(color=PALETTE["crimson_10"], size=9, symbol="diamond", line=dict(color=PALETTE["gold_10"], width=1)),
            customdata=np.stack([anom_sub["Sorteo"], anom_sub["Fecha"], anom_sub["bolillas_str"], anom_sub["anomaly_score"]], axis=-1),
            hovertemplate="<b>ANOMALÍA · Sorteo #%{customdata[0]}</b> (%{customdata[1]})<br>Bolillas: %{customdata[2]}<br>Score: %{customdata[3]:.4f}<extra></extra>",
        )
    )
    apply_tinka_plotly_layout(fig_pca, "Componente Principal 1 (PC1 — Dispersión / Amplitud)", "Componente Principal 2 (PC2 — Suma / Balance)", height=430)
    st.plotly_chart(fig_pca, use_container_width=True, config=PLOTLY_CONFIG)

    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("#### Top-10 Pares por Lift (Régimen Vigente 6/53)")
        top_pairs = unsup["coocurrencia_vigente_6_53"]["top10_pairs_df"][
            ["par", "co_ocurrencias", "co_ocurrencias_esp", "p_ab_pct", "lift"]
        ].rename(columns={"par": "Par", "co_ocurrencias": "Co-oc. Obs.", "co_ocurrencias_esp": "Esp.", "p_ab_pct": "P(A∩B) %", "lift": "Lift"})
        render_centered_table(top_pairs, max_rows=10, highlight_cols=["Par", "Lift"])
        render_table_legend({
            "Lift": "P(A∩B)/(P(A)·P(B)). En muestra pequeña (76 sorteos) fluctúa por ruido; el Lift medio global es 0.844.",
        })
        render_csv_download(top_pairs, "coocurrencia_top10_6_53.csv", "⬇️ Descargar Top-10 Pares (.csv)", key="dl_s4_pairs")

    with c_r:
        st.markdown("#### Top-10 Sorteos Más Anómalos (Isolation Forest)")
        top_anoms = unsup["isolation_forest"]["top15_anomalias_df"].head(10)[
            ["Sorteo", "Fecha", "bolillas_str", "suma_bolillas", "consecutivos_adyacentes", "anomaly_score"]
        ].rename(columns={"bolillas_str": "Bolillas", "suma_bolillas": "Suma", "consecutivos_adyacentes": "Consec.", "anomaly_score": "Score Iso."})
        render_centered_table(top_anoms, max_rows=10, highlight_cols=["Sorteo", "Score Iso."])
        render_table_legend({
            "Score Iso.": "Menor (más negativo) indica mayor rareza geométrica estructural frente al historial.",
        })
        render_csv_download(top_anoms, "anomalias_isolation_forest.csv", "⬇️ Descargar anomalías (.csv)", key="dl_s4_anoms")

    st.markdown("---")
    # Block B: Supervised Walk-Forward
    st.markdown("### 📈 Bloque B — Aprendizaje Supervisado Tabular Walk-Forward (5 Folds Temporales)")
    sup_metrics = {
        "summary_walkforward": sup["summary_walkforward_df"].to_dict(orient="records"),
        "fold5_vigente_6_53": sup["fold5_vigente_df"].to_dict(orient="records"),
        "next_draw_prob_range_xgb_pct": sup["next_draw_prob_range_xgb_pct"],
    }
    render_pedagogy_card(build_dynamic_lesson("ml_supervisado_walkforward", sup_metrics))

    wf_view = st.radio(
        "Vista de Evaluación Temporal",
        options=["Promedio 5 Folds Walk-Forward (Sorteos 600–1355)", "Fold 5 Out-of-Time Vigente 6/53 (76 Sorteos Mar–Nov 2026)"],
        horizontal=True,
        key="wf_view_selector",
    )
    eval_df = sup["summary_walkforward_df"] if "Promedio" in wf_view else sup["fold5_vigente_df"][
        ["modelo", "log_loss", "brier_score", "roc_auc", "pr_auc", "top6_hits_avg", "top6_hits_teorico"]
    ]
    eval_disp = eval_df.rename(
        columns={
            "modelo": "Modelo Evaluado",
            "log_loss": "Log-Loss (↓ mejor)",
            "brier_score": "Brier Score (↓ mejor)",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "top6_hits_avg": "Top-6 Hits",
            "top6_hits_teorico": "Top-6 Teórico",
        }
    )
    render_centered_table(eval_disp, max_rows=10, highlight_cols=["Modelo Evaluado", "Log-Loss (↓ mejor)", "ROC-AUC"])
    render_table_legend({
        "Log-Loss / Brier Score": "Reglas de puntuación propia (menor es mejor); ningún modelo ML vence al Modelo Nulo 6/K en promedio Walk-Forward.",
        "ROC-AUC": "0.50 equivale exactamente al azar puro.",
        "Top-6 Hits": "Aciertos promedio al escoger las 6 bolillas con mayor probabilidad predicha.",
    })
    render_csv_download(eval_disp, "walkforward_benchmark_ml.csv", "⬇️ Descargar benchmark Walk-Forward (.csv)", key="dl_s4_wf")

    render_pedagogy_card(build_dynamic_lesson("arboles_xgboost", sup_metrics), expanded=False)

    col_imp, col_next = st.columns(2)
    with col_imp:
        imp_df = sup["feature_importances_df"].sort_values("xgb_importance_fold5", ascending=True)
        render_chart_header(
            "Importancia de Variables Causales (XGBoost · Fold 5)",
            "Todas las variables se calculan estrictamente en t-1 (0% data leakage).",
        )
        fig_imp = go.Figure(
            go.Bar(
                y=imp_df["feature"],
                x=imp_df["xgb_importance_fold5"],
                orientation="h",
                marker_color=PALETTE["royal_30"],
            )
        )
        apply_tinka_plotly_layout(fig_imp, "Importancia Relativa (Gain)", "Feature Causal", height=380, show_legend=False)
        st.plotly_chart(fig_imp, use_container_width=True, config=PLOTLY_CONFIG)

    with col_next:
        next_df = sup["next_draw_predictions_df"].sort_values("bolilla")
        render_chart_header(
            "Probabilidades Calibradas para Próximo Sorteo Hipotético (#1356 · K=53)",
            f"Rango XGBoost: {sup['next_draw_prob_range_xgb_pct'][0]:.2f}% – {sup['next_draw_prob_range_xgb_pct'][1]:.2f}% (pegadas al teórico 11.32%).",
        )
        fig_nxt = go.Figure()
        fig_nxt.add_trace(go.Bar(x=next_df["bolilla"].astype(str), y=next_df["prob_xgb_pct"], name="XGBoost Calibrado (%)", marker_color=PALETTE["slate_60"]))
        fig_nxt.add_trace(go.Scatter(x=next_df["bolilla"].astype(str), y=next_df["prob_teorica_pct"], name="Azar Teórico 6/53 (11.32%)", mode="lines", line=dict(color=PALETTE["gold_10"], width=2.4, dash="dash")))
        apply_tinka_plotly_layout(fig_nxt, "Número de Bolilla (1 – 53)", "Probabilidad Predicha (%)", height=380)
        st.plotly_chart(fig_nxt, use_container_width=True, config=PLOTLY_CONFIG)


# ---------------------------------------------------------------------------
# SECTION 5: DEEP LEARNING REAL E INFERENCIA BAYESIANA
# ---------------------------------------------------------------------------

def render_section_5_dl_bayes() -> None:
    render_hero(
        title="Deep Learning Secuencial Real e Inferencia Bayesiana Conjugada",
        subtitle=(
            "Cero curvas simuladas y cero falacias heurísticas: entrenamos una red neuronal real "
            "durante 35 épocas para exhibir el overfitting en vivo y aplicamos actualización analítica "
            "Beta-Binomial con Factor de Bayes de Savage-Dickey."
        ),
        badges=["Módulo 3: Deep Learning & Bayes", "35 Épocas Reales", "Beta-Binomial Exacto"],
    )

    nn = ml_artifacts["track3_neural"]
    hist_df = nn["history_df"]

    # Block A: Real Neural Network
    st.markdown("### 🧠 Bloque A — Red Neuronal Secuencial Real (MLP 10×53 → 128 → 64 → 53)")
    render_pedagogy_card(build_dynamic_lesson("redes_neuronales_overfitting", nn))

    render_kpi_row([
        {"label": "Train Loss (Época 1 → 35)", "value": f"{nn['epoch1_train_loss']:.3f} → {nn['epoch_final_train_loss']:.3f}", "delta": "Memorización casi perfecta del pasado", "accent": "royal"},
        {"label": "Val Loss OOT 6/53 (Época 1 → 35)", "value": f"{nn['epoch1_val_loss']:.3f} → {nn['epoch_final_val_loss']:.3f}", "delta": "Divergencia severa (Overfitting puro)", "accent": "crimson"},
        {"label": "Piso Teórico Irreducible BCE", "value": f"{nn['theoretical_bce_floor_6_53']:.5f}", "delta": "H_bin(6/53) — techo del azar", "accent": "gold"},
        {"label": "Val ROC-AUC / Top-6 OOT", "value": f"{nn['val_roc_auc']:.4f}", "delta": f"Top-6: {nn['val_top6_hits_avg']:.3f} vs teórico {nn['val_top6_hits_teorico']:.3f}", "accent": "slate"},
    ])

    render_chart_header(
        "Anatomía Real del Overfitting: Train Loss vs Validation Loss (35 Épocas Reales)",
        "Entrenada con 1,253 ventanas pasadas (Sorteo ≤ 1279) y validada estrictamente fuera de tiempo sobre los 76 sorteos 6/53.",
    )
    fig_nn = go.Figure()
    fig_nn.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["train_loss"], mode="lines+markers", name="Train Loss Real (Memorización)", line=dict(color=PALETTE["royal_bright"], width=2.5), marker=dict(size=5)))
    fig_nn.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines+markers", name="Validation Loss Real OOT (6/53)", line=dict(color=PALETTE["crimson_10"], width=2.8), marker=dict(size=5)))
    fig_nn.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["theoretical_bce_floor"], mode="lines", name="Piso Teórico BCE (6/53 = 0.3532)", line=dict(color=PALETTE["gold_10"], width=2.2, dash="dash")))
    apply_tinka_plotly_layout(fig_nn, "Época de Entrenamiento (1 – 35)", "Binary Cross-Entropy (Log-Loss)", height=410)
    st.plotly_chart(fig_nn, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # Block B: Conjugate Beta-Binomial Bayesian Inference
    st.markdown(f"### 🎯 Bloque B — Inferencia Bayesiana Conjugada Beta-Binomial ({scope_meta['label']})")
    kappa = st.slider(
        "Fuerza de Creencia Previa κ (sorteos equivalentes asignados al Prior uniforme 6/K)",
        min_value=10,
        max_value=200,
        value=50,
        step=10,
        key="bayes_kappa_slider",
    )
    bayes_res = compute_bayesian_cached(selected_scope, float(kappa), ASSET_CACHE_VERSION)
    render_pedagogy_card(build_dynamic_lesson("inferencia_bayesiana", bayes_res))

    btbl = bayes_res["table"].sort_values("bolilla").reset_index(drop=True)
    render_chart_header(
        f"Efecto Shrinkage Bayesiano (MLE vs Posterior con IC 95% · κ = {kappa})",
        f"El {bayes_res['pct_bolillas_ic95_cubre_teorico']:.1f}% de los intervalos al 95% cubren la línea teórica; Factor de Bayes mediano BF_01 = {bayes_res['bf01_mediano']:.2f}.",
    )
    fig_b = go.Figure()
    fig_b.add_trace(
        go.Scatter(
            x=btbl["bolilla"].astype(str),
            y=btbl["empirical_mle_pct"],
            mode="markers",
            name="Frecuencia Empírica Cruda (MLE %)",
            marker=dict(color=PALETTE["slate_light"], size=6, opacity=0.75),
        )
    )
    fig_b.add_trace(
        go.Scatter(
            x=btbl["bolilla"].astype(str),
            y=btbl["posterior_mean_pct"],
            mode="markers",
            name="Media Posterior Beta-Binomial (%)",
            marker=dict(color=PALETTE["royal_bright"], size=8),
            error_y=dict(
                type="data",
                symmetric=False,
                array=(btbl["ci95_high_pct"] - btbl["posterior_mean_pct"]).tolist(),
                arrayminus=(btbl["posterior_mean_pct"] - btbl["ci95_low_pct"]).tolist(),
                color="#475569",
                thickness=1.2,
                width=2,
            ),
        )
    )
    fig_b.add_trace(
        go.Scatter(
            x=btbl["bolilla"].astype(str),
            y=btbl["prior_prob_pct"],
            mode="lines",
            name="Prior Teórico Exacto (6/K)",
            line=dict(color=PALETTE["gold_10"], width=2.3, dash="dash"),
        )
    )
    apply_tinka_plotly_layout(fig_b, f"Número de Bolilla (1 – {scope_meta['k_max']})", "Probabilidad de Aparición (%)", height=420)
    st.plotly_chart(fig_b, use_container_width=True, config=PLOTLY_CONFIG)

    b_disp = bayes_res["table"].head(15)[
        ["bolilla", "apariciones", "sorteos_expuestos", "empirical_mle_pct", "posterior_mean_pct", "ci95_low_pct", "ci95_high_pct", "bayes_factor_h0_vs_h1", "ic95_cubre_teorico"]
    ].rename(
        columns={
            "bolilla": "Bolilla",
            "apariciones": "Aciertos",
            "sorteos_expuestos": "Expuestos",
            "empirical_mle_pct": "MLE (%)",
            "posterior_mean_pct": "Posterior (%)",
            "ci95_low_pct": "IC 95% Inf.",
            "ci95_high_pct": "IC 95% Sup.",
            "bayes_factor_h0_vs_h1": "BF_01 (H0 vs H1)",
            "ic95_cubre_teorico": "IC Cubre 6/K",
        }
    )
    render_centered_table(b_disp, max_rows=15, highlight_cols=["Bolilla", "Posterior (%)", "BF_01 (H0 vs H1)"])
    render_table_legend({
        "MLE (%)": "Tasa cruda observada sin regularización previa.",
        "Posterior (%)": "Estimación conjugada Beta-Binomial encogida hacia el prior 6/K.",
        "BF_01 (H0 vs H1)": "Factor de Bayes Savage-Dickey: valores > 1.0 respaldan la hipótesis nula de azar justo.",
    })
    render_csv_download(bayes_res["table"], f"bayes_beta_binomial_{selected_scope}_k{kappa}.csv", "⬇️ Descargar tabla Bayesiana completa (.csv)", key="dl_s5_bayes")


# ---------------------------------------------------------------------------
# SECTION 6: SIMULADOR MONTE CARLO, KELLY, A/B TESTING Y AUDITOR DE BOLETO
# ---------------------------------------------------------------------------

def render_section_6_simulation() -> None:
    render_hero(
        title="Simulador Monte Carlo, Gestión de Capital (Kelly), A/B Testing y Auditor de Boleto",
        subtitle=(
            "Laboratorio interactivo de combinatoria exacta (6/53 + Boliyapa), premios oficiales en Soles (S/), "
            "simulación vectorizada en NumPy, Criterio de Kelly y auditoría en vivo de tu combinación personal."
        ),
        badges=["Módulo 4: Simulación & Riesgo", "Régimen 6/53 · C(53,6) = 22.96M", "4 Herramientas Interactivas"],
    )

    tab_aud, tab_comb, tab_mc, tab_ab = st.tabs([
        "🎟️ Auditor de Boleto (6/53)",
        "📐 Combinatoria y Múltiples",
        "🎲 Monte Carlo y Kelly",
        "⚖️ A/B Testing (4 Estrategias)",
    ])

    # ---- TAB 1: Personal Ticket Auditor ----
    with tab_aud:
        st.markdown("#### Audita tu Jugada Personal frente a 1,355 Sorteos Reales e Isolation Forest")
        c_in1, c_in2 = st.columns([2, 1])
        with c_in1:
            selected_balls = st.multiselect(
                "Elige exactamente 6 bolillas únicas (1 – 53)",
                options=list(range(1, 54)),
                default=[6, 13, 18, 32, 37, 52],
                max_selections=6,
                key="ticket_auditor_balls",
            )
        with c_in2:
            pozo_aud = st.number_input(
                "Pozo Millonario Bruto (S/)",
                min_value=1_000_000.0,
                max_value=50_000_000.0,
                value=4_000_000.0,
                step=1_000_000.0,
                key="ticket_auditor_pozo",
            )

        if len(selected_balls) != 6:
            st.warning("Selecciona exactamente 6 bolillas distintas entre 1 y 53 para ejecutar la auditoría completa.")
        else:
            balls = sorted(int(b) for b in selected_balls)
            render_tinka_balls(balls, label="Tu Combinación Auditada (6/53):")

            scaler, iso = get_ticket_anomaly_detector(ASSET_CACHE_VERSION)
            balls_arr = np.array(balls, dtype=np.float64)
            suma = int(balls_arr.sum())
            std_v = float(balls_arr.std(ddof=1))
            amp = int(balls[-1] - balls[0])
            pares = sum(1 for b in balls if b % 2 == 0)
            consec = sum(1 for i in range(5) if balls[i + 1] - balls[i] == 1)
            mu_53 = 3.0 * (53 + 1.0)
            sd_53 = math.sqrt(((53 + 1.0) * (53 - 6.0)) / 2.0)
            suma_z = (suma - mu_53) / sd_53
            pct_suma = float(stats.norm.cdf(suma_z) * 100.0)

            x_t = scaler.transform(np.array([[suma_z, std_v, amp, pares, consec]], dtype=np.float64))
            iso_score = float(iso.decision_function(x_t)[0])
            is_anom = bool(iso.predict(x_t)[0] == -1)

            hist_mat = df_sorteos[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int16)
            matches = np.isin(hist_mat, balls).sum(axis=1)
            max_h = int(matches.max())
            best_row = df_sorteos.iloc[int(np.flatnonzero(matches == max_h)[-1])]

            b_tbl_53 = ml_artifacts["track4_bayesian"]["REGIMEN_5_6_53"]["table"]
            b_sub = b_tbl_53[b_tbl_53["bolilla"].isin(balls)]
            mean_post = float(b_sub["posterior_mean_pct"].mean())
            odds_t = get_exact_odds_table(53, pozo_aud, OFFICIAL_SIMPLE_COST_PEN)

            render_kpi_row([
                {"label": "Suma & Percentil (6/53)", "value": f"{suma} (P{pct_suma:.0f})", "delta": f"{pares}P-{6-pares}I · {consec} consecutivos · Z={suma_z:+.2f}", "accent": "royal"},
                {"label": "Score Isolation Forest", "value": f"{iso_score:+.4f}", "delta": "Atípica (Top 5%)" if is_anom else "Típica (Centro de campana)", "accent": "crimson" if is_anom else "slate"},
                {"label": "Máx. Aciertos en 1,355 Sorteos", "value": f"{max_h} aciertos", "delta": f"Sorteo #{int(best_row['Sorteo'])} ({best_row['Fecha'].strftime('%Y-%m-%d')})", "accent": "gold"},
                {"label": "Probabilidad Pozo & Bayes", "value": "1 en 22.96M", "delta": f"Bayes medio {mean_post:.2f}% · ROI {odds_t['roi_esperado_pct']:.2f}%", "accent": "crimson"},
            ])

            hist_summary_df = pd.DataFrame([
                {"Categoría Histórica (1,355 sorteos)": "6 Aciertos (Pozo)", "Veces Ocurridas": int(np.sum(matches == 6))},
                {"Categoría Histórica (1,355 sorteos)": "5 Aciertos", "Veces Ocurridas": int(np.sum(matches == 5))},
                {"Categoría Histórica (1,355 sorteos)": "4 Aciertos", "Veces Ocurridas": int(np.sum(matches == 4))},
                {"Categoría Histórica (1,355 sorteos)": "3 Aciertos", "Veces Ocurridas": int(np.sum(matches == 3))},
            ])
            render_centered_table(hist_summary_df, max_rows=6, highlight_cols=["Veces Ocurridas"])
            render_table_legend({
                "Veces Ocurridas": "Conteo exacto contra los 1,355 sorteos únicos históricos (1994–Nov 2026).",
            })
            render_csv_download(hist_summary_df, "auditoria_boleto_historial.csv", "⬇️ Descargar auditoría del boleto (.csv)", key="dl_s6_ticket")

    # ---- TAB 2: Exact Combinatorics & Multiple Bets ----
    with tab_comb:
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            n_mult = st.slider("Cantidad de Números en Jugada Múltiple (n)", min_value=6, max_value=15, value=8, key="mult_n_slider")
        with c_m2:
            pozo_comb = st.slider("Pozo Millonario Bruto (Millones S/)", min_value=2, max_value=30, value=4, step=1, key="comb_pozo_slider") * 1_000_000.0

        odds_c = get_exact_odds_table(53, pozo_comb, OFFICIAL_SIMPLE_COST_PEN)
        mult_c = calculate_multiple_bet_cascade(n_mult, 53, pozo_comb, OFFICIAL_SIMPLE_COST_PEN)
        render_pedagogy_card(build_dynamic_lesson("esperanza_matematica_combinatoria", odds_c))

        render_kpi_row([
            {"label": f"Jugada Múltiple ({n_mult} números)", "value": f"{mult_c['jugadas_simples_equivalentes']:,} jugadas", "delta": f"Costo total: S/ {mult_c['costo_total_soles']:,.2f}", "accent": "royal"},
            {"label": "Prob. Ganar Algún Premio", "value": f"{mult_c['prob_ganar_algun_premio_pct']:.2f}%", "delta": f"Simple (6 nums): {odds_c['prob_ganar_algun_premio_pct']:.2f}%", "accent": "gold"},
            {"label": "Valor Esperado Bruto (EV)", "value": f"S/ {mult_c['valor_esperado_bruto']:,.2f}", "delta": f"Ganancia neta esp.: S/ {mult_c['ganancia_neta_esperada']:+,.2f}", "accent": "slate"},
            {"label": "ROI Esperado (Invariante)", "value": f"{mult_c['roi_esperado_pct']:.2f}%", "delta": f"Idéntico al simple ({odds_c['roi_esperado_pct']:.2f}%)", "accent": "crimson"},
        ])

        odds_disp = odds_c["odds_table"][
            ["categoria", "odds_1_en_n", "probabilidad_pct", "premio_soles", "aporte_ev_soles"]
        ].rename(
            columns={
                "categoria": "Categoría de Premio",
                "odds_1_en_n": "Prob. (1 en N)",
                "probabilidad_pct": "Prob. (%)",
                "premio_soles": "Premio (S/)",
                "aporte_ev_soles": "Aporte al EV (S/)",
            }
        )
        render_centered_table(odds_disp, max_rows=12, highlight_cols=["Categoría de Premio", "Aporte al EV (S/)"])
        render_table_legend({
            "Prob. (1 en N)": "Cálculo exacto Hipergeométrico + Boliyapa condicional en 6/53 (suma total = 100%).",
            "Aporte al EV (S/)": "Fracción del premio que regresa en promedio por cada boleto simple de S/ 5.00.",
        })
        render_csv_download(odds_disp, "combinatoria_exacta_6_53.csv", "⬇️ Descargar tabla combinatoria 6/53 (.csv)", key="dl_s6_odds")

    # ---- TAB 3: Monte Carlo & Kelly Criterion ----
    with tab_mc:
        c_mc1, c_mc2 = st.columns(2)
        with c_mc1:
            n_mc_draws = st.select_slider(
                "Número de Sorteos Simulados (Monte Carlo)",
                options=[1_000, 5_000, 10_000, 25_000, 50_000, 100_000],
                value=100_000,
                key="mc_draws_slider",
            )
        with c_mc2:
            pozo_mc = st.slider("Pozo Millonario para Simulación (Millones S/)", min_value=2, max_value=30, value=4, step=1, key="mc_pozo_slider") * 1_000_000.0

        mc_res = run_vectorized_monte_carlo(n_sorteos=int(n_mc_draws), universo_k=53, pozo_millonario=pozo_mc, costo_jugada=5.0, seed=42)
        kelly_res = analyze_kelly_criterion(capital_inicial=1_000.0, n_pasos=500, n_trayectorias=200, universo_k=53, pozo_millonario=pozo_mc, costo_jugada=5.0, seed=42)

        render_pedagogy_card(build_dynamic_lesson("simulacion_montecarlo", mc_res))
        traj_df = mc_res["trajectory_df"]
        render_chart_header(
            f"Convergencia del ROI Acumulado en {int(n_mc_draws):,} Sorteos Simulados (6/53)",
            f"Inversión: S/ {mc_res['inversion_total']:,.0f} | Retorno: S/ {mc_res['retorno_total']:,.0f} | ROI simulado: {mc_res['roi_simulado_pct']:.2f}% vs teórico {mc_res['roi_teorico_pct']:.2f}%.",
        )
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Scatter(x=traj_df["sorteo_sim"], y=traj_df["roi_acumulado_pct"], mode="lines", name="ROI Acumulado Simulado (%)", line=dict(color=PALETTE["royal_bright"], width=2.2)))
        fig_mc.add_hline(y=mc_res["roi_teorico_pct"], line_dash="dash", line_color=PALETTE["gold_10"], annotation_text=f"ROI Teórico ({mc_res['roi_teorico_pct']:.2f}%)")
        apply_tinka_plotly_layout(fig_mc, "Sorteos Simulados Acumulados", "ROI Acumulado (%)", height=360)
        st.plotly_chart(fig_mc, use_container_width=True, config=PLOTLY_CONFIG)

        kelly_metrics = {
            **{k: v for k, v in kelly_res.items() if k not in {"policies_df", "trajectories"}},
            "policies": kelly_res["policies_df"].to_dict(orient="records"),
        }
        render_pedagogy_card(build_dynamic_lesson("criterio_kelly_riesgo", kelly_metrics))

        render_chart_header(
            "Evolución Mediana de Banca (S/ 1,000 iniciales · 500 Sorteos · 200 Trayectorias)",
            f"Criterio de Kelly exacto multi-premio: f* = {kelly_res['kelly_exacto_multipremio_pct']:.2f}% (pozo equilibrio: S/ {kelly_res['pozo_equilibrio_ev_cero']:,.0f}).",
        )
        fig_k = go.Figure()
        pol_colors = {
            "Kelly Óptimo (0% banca)": PALETTE["gold_10"],
            "Apuesta Conservadora (1% banca)": PALETTE["royal_bright"],
            "Apuesta Agresiva (5% banca)": PALETTE["crimson_10"],
        }
        for pol_name, tdf in kelly_res["trajectories"].items():
            fig_k.add_trace(
                go.Scatter(
                    x=tdf["paso"],
                    y=tdf["mediana"],
                    mode="lines",
                    name=pol_name,
                    line=dict(color=pol_colors.get(pol_name, PALETTE["slate_light"]), width=2.6),
                )
            )
        apply_tinka_plotly_layout(fig_k, "Sorteos Consecutivos (0 – 500)", "Capital Mediano de Banca (S/)", height=360)
        st.plotly_chart(fig_k, use_container_width=True, config=PLOTLY_CONFIG)

        pol_disp = kelly_res["policies_df"].rename(
            columns={
                "politica": "Política de Banca",
                "fraccion_apostada_pct": "Apuesta (%)",
                "capital_mediano_final": "Capital Mediano Final (S/)",
                "tasa_ruina_pct": "Tasa de Ruina (%)",
                "drawdown_max_mediano_pct": "Drawdown Máx. (%)",
            }
        )[["Política de Banca", "Apuesta (%)", "Capital Mediano Final (S/)", "Tasa de Ruina (%)", "Drawdown Máx. (%)"]]
        render_centered_table(pol_disp, max_rows=5, highlight_cols=["Política de Banca", "Tasa de Ruina (%)"])
        render_table_legend({
            "Tasa de Ruina (%)": "Porcentaje de trayectorias que caen por debajo del costo de 1 jugada (S/ 5.00).",
            "Drawdown Máx. (%)": "Caída porcentual máxima mediana desde el pico histórico de capital.",
        })
        render_csv_download(pol_disp, "criterio_kelly_politicas.csv", "⬇️ Descargar simulación Kelly (.csv)", key="dl_s6_kelly")

    # ---- TAB 4: A/B Testing (4 Strategies) ----
    with tab_ab:
        ab_res = compute_ab_test_cached(ASSET_CACHE_VERSION)
        ab_metrics = {
            **{k: v for k, v in ab_res.items() if k not in {"summary_df", "rep0_convergence_df"}},
            "strategies": ab_res["summary_df"].to_dict(orient="records"),
        }
        render_pedagogy_card(build_dynamic_lesson("ab_testing_estrategias", ab_metrics))

        cdf_ab = ab_res["rep0_convergence_df"]
        render_chart_header(
            "Convergencia de Aciertos Promedio por Estrategia (500 Sorteos Simulados · 6/53)",
            f"Las 4 estrategias convergen al valor teórico exacto 6×(6/53) = {ab_res['aciertos_teorico_esperado']:.4f} aciertos por sorteo.",
        )
        fig_ab = go.Figure()
        ab_colors = [PALETTE["gold_10"], PALETTE["royal_bright"], PALETTE["crimson_10"], PALETTE["slate_light"]]
        for idx_c, col in enumerate([c for c in cdf_ab.columns if c != "sorteo"]):
            fig_ab.add_trace(go.Scatter(x=cdf_ab["sorteo"], y=cdf_ab[col], mode="lines", name=col, line=dict(color=ab_colors[idx_c % 4], width=2.0)))
        fig_ab.add_hline(y=ab_res["aciertos_teorico_esperado"], line_dash="dash", line_color="#94A3B8", annotation_text="Teórico (0.6792)")
        apply_tinka_plotly_layout(fig_ab, "Sorteo Simulado (1 – 500)", "Aciertos Acumulados Promedio", height=380)
        st.plotly_chart(fig_ab, use_container_width=True, config=PLOTLY_CONFIG)

        ab_disp = ab_res["summary_df"].rename(
            columns={
                "estrategia": "Estrategia Evaluada",
                "jugada_ejemplo": "Números",
                "aciertos_promedio": "Aciertos Prom.",
                "roi_medio_pct": "ROI Medio (%)",
                "p_valor_welch_hits": "p-valor Welch",
                "p_valor_mannwhitney_roi": "p-valor Mann-Whitney",
                "tasa_falsos_positivos_5pct": "Tasa FP (%)",
            }
        )[["Estrategia Evaluada", "Números", "Aciertos Prom.", "ROI Medio (%)", "p-valor Welch", "p-valor Mann-Whitney", "Tasa FP (%)"]]
        render_centered_table(ab_disp, max_rows=6, highlight_cols=["Estrategia Evaluada", "p-valor Welch"])
        render_table_legend({
            "p-valor Welch / Mann-Whitney": "Contraste frente al Grupo A (Aleatorio Puro) en 200 réplicas; p > 0.05 confirma empate estadístico.",
            "Tasa FP (%)": "Porcentaje de experimentos individuales donde aparece un falso positivo (esperado nominal ~5%).",
        })
        render_csv_download(ab_disp, "ab_testing_estrategias_6_53.csv", "⬇️ Descargar resultados A/B Testing (.csv)", key="dl_s6_ab")


# ---------------------------------------------------------------------------
# SECTION 7: ARQUITECTURA, MODEL CARDS Y API REST
# ---------------------------------------------------------------------------

def render_section_7_architecture() -> None:
    render_hero(
        title="Arquitectura de Ingeniería, Model Cards y API REST (FastAPI)",
        subtitle=(
            "Diseño modular desacoplado listo para producción en la nube (< 0.25 MB de artefactos), "
            "con validación automatizada de datos, pruebas anti-leakage y microservicio REST documentado."
        ),
        badges=["Arquitectura Modular", "FastAPI + Pydantic v2", "Pytest + AppTest"],
    )

    data_kb = sum(p.stat().st_size for p in (ROOT_DIR / "data" / "processed").glob("*.parquet")) / 1024.0
    model_kb = ARTIFACTS_PATH.stat().st_size / 1024.0
    render_kpi_row([
        {"label": "Parquets Maestros (data/processed)", "value": f"{data_kb:.2f} KB", "delta": "1,355 sorteos · 8,130 extracciones", "accent": "royal"},
        {"label": "Artefactos ML/DL/Bayes (models/)", "value": f"{model_kb:.2f} KB", "delta": "Total Cloud: < 0.25 MB (límite 100 MB)", "accent": "gold"},
        {"label": "Lecciones Pedagógicas Integradas", "value": "17 / 17", "delta": "Descriptiva · Inferencia · ML · DL · Riesgo", "accent": "slate"},
        {"label": "Endpoints FastAPI Activos", "value": "4 REST", "delta": "/health · /regimes · /audit-ticket · /simulate", "accent": "royal"},
    ])

    arch_df = pd.DataFrame([
        {"Capa": "1. Ingesta & ETL", "Módulo": "src/ingestion/build_tinka_dataset.py", "Responsabilidad": "Deduplicación determinista (2,637→1,355), 5 regímenes y assertions de dominio hacia Parquet."},
        {"Capa": "2. Features & Exposición", "Módulo": "src/features/regime_selector.py · ml_features.py", "Responsabilidad": "Exposición exacta multi-régimen y 13 features estrictamente causales (0.0 data leakage)."},
        {"Capa": "3. Estadística & ML/DL", "Módulo": "src/models/statistical_audit.py · ml_laboratory.py", "Responsabilidad": "Chi²/Fisher, Shannon, Walk-Forward 5 folds, MLP 35 épocas reales y Bayes Beta-Binomial."},
        {"Capa": "4. Simulación & Riesgo", "Módulo": "src/simulation/monte_carlo_risk.py", "Responsabilidad": "Combinatoria exacta 6/53, cascada múltiple, Monte Carlo 100k, Kelly exacto y A/B Testing."},
        {"Capa": "5. Pedagogía & UI", "Módulo": "src/utils/pedagogy_registry.py · app/streamlit_app.py", "Responsabilidad": "17 fichas didácticas dinámicas, tema 60-30-10, tablas HTML centradas y caché versionado."},
        {"Capa": "6. Servicio API REST", "Módulo": "api/main.py", "Responsabilidad": "Microservicio FastAPI + Pydantic v2 conectado en vivo a Isolation Forest, Bayes y Monte Carlo."},
    ])
    render_centered_table(arch_df, max_rows=10, highlight_cols=["Capa", "Módulo"])
    render_table_legend({
        "Desacoplamiento": "Ningún módulo de src/ ni api/ importa streamlit; toda la lógica es reutilizable y testeable vía pytest.",
    })
    render_csv_download(arch_df, "tinka_arquitectura_capas.csv", "⬇️ Descargar tabla de arquitectura (.csv)", key="dl_s7_arch")

    st.markdown("### 🔌 Endpoints REST en FastAPI (`uvicorn api.main:app --reload`)")
    endpoints_df = pd.DataFrame([
        {"Método": "GET", "Endpoint": "/health", "Descripción": "Estado del servicio, corte de datos (2026-11-29, Sorteo 1355) y régimen vigente 6/53."},
        {"Método": "GET", "Endpoint": "/api/v1/regimes", "Descripción": "Resumen cuantitativo de los 5 regímenes históricos (6/36 a 6/53)."},
        {"Método": "POST", "Endpoint": "/api/v1/audit-ticket", "Descripción": "Audita 6 bolillas únicas [1..53] con Isolation Forest, historial de 1,355 sorteos, Bayes y EV."},
        {"Método": "POST", "Endpoint": "/api/v1/simulate", "Descripción": "Ejecuta Monte Carlo vectorizado (100–200,000 sorteos, 6–15 bolillas) + veredicto Kelly."},
    ])
    render_centered_table(endpoints_df, max_rows=6, highlight_cols=["Método", "Endpoint"])
    render_table_legend({
        "Validación Pydantic v2": "Rechaza automáticamente con HTTP 422 jugadas con bolillas repetidas, longitud distinta de 6 o valores > 53.",
    })

    st.code(
        """# Ejemplo de consulta contra POST /api/v1/audit-ticket
curl -X POST "http://127.0.0.1:8000/api/v1/audit-ticket" \\
  -H "Content-Type: application/json" \\
  -d '{"bolillas": [6, 13, 18, 32, 37, 52], "pozo_millonario": 4000000}'""",
        language="bash",
    )


# ---------------------------------------------------------------------------
# Main Router
# ---------------------------------------------------------------------------

SECTION_HANDLERS = {
    SECTIONS[0]: render_section_1_home,
    SECTIONS[1]: render_section_2_descriptive,
    SECTIONS[2]: render_section_3_inference,
    SECTIONS[3]: render_section_4_ml,
    SECTIONS[4]: render_section_5_dl_bayes,
    SECTIONS[5]: render_section_6_simulation,
    SECTIONS[6]: render_section_7_architecture,
}

SECTION_HANDLERS[selected_section]()
