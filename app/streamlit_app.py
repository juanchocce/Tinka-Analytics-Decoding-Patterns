"""Tinka Analytics: Decoding Randomness — Dual-Theme Executive DS & ML Handbook.

Run locally from repository root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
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
    PLOTLY_CONFIG,
    _flat_html,
    apply_tinka_plotly_layout,
    get_theme_tokens,
    inject_global_css,
    render_centered_table,
    render_chart_header,
    render_csv_download,
    render_executive_findings_grid,
    render_hero,
    render_kpi_row,
    render_myth_reality_cards,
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
from src.models.statistical_audit import (
    run_12_statistical_tests_suite,
    run_full_scope_audit,
)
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
from src.utils.pedagogy_registry import DATA_SCIENCE_ACADEMY, build_dynamic_lesson


ASSET_CACHE_VERSION = "v2.2.0-executive-story"

SECTIONS = [
    "🏠 1. Portada Ejecutiva: Veredicto en 60 Segundos",
    "🎓 2. Academia DS: Glosario, Ecuaciones y Métricas",
    "📊 3. Exploración Histórica (BI y Descriptiva)",
    "🔬 4. Auditoría de Aleatoriedad y 12 Pruebas Estadísticas",
    "🤖 5. Laboratorio ML: Clustering (DBSCAN) y Supervisado",
    "🧠 6. Deep Learning Real e Inferencia Bayesiana",
    "🎲 7. Simulador Monte Carlo, Kelly y Auditor de Boleto",
    "🏆 8. Síntesis Integral: Conclusiones de Todo el Estudio",
    "📘 9. Arquitectura, Model Cards y API REST",
]


st.set_page_config(
    page_title="Tinka Analytics | Decoding Randomness",
    page_icon="🎱",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "light"


def _toggle_theme_mode() -> None:
    st.session_state["theme_mode"] = (
        "dark" if st.session_state["theme_mode"] == "light" else "light"
    )


theme_mode: str = st.session_state["theme_mode"]
T = get_theme_tokens(theme_mode)
inject_global_css(theme_mode)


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
def compute_12_tests_cached(cache_version: str) -> dict[str, Any]:
    df_s, df_b = load_data_cached(cache_version)
    return run_12_statistical_tests_suite(df_s, df_b)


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
# Global State & Sidebar Navigation (Single Compact Dual-Theme Toggle)
# ---------------------------------------------------------------------------

df_sorteos, df_bolillas = load_data_cached(ASSET_CACHE_VERSION)
ml_artifacts = load_ml_artifacts_cached(ASSET_CACHE_VERSION)

with st.sidebar:
    st.markdown(
        _flat_html(
            """
            <div class="sidebar-brand">
            <div class="sidebar-brand-title">🎱 <span class="brand-green">TINKA</span> ANALYTICS</div>
            <div class="sidebar-brand-sub">Decoding Randomness · Corte Nov 2026</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    toggle_label = "🌙 Cambiar a Modo Oscuro" if theme_mode == "light" else "☀️ Cambiar a Modo Claro"
    st.button(
        toggle_label,
        on_click=_toggle_theme_mode,
        use_container_width=True,
        key="theme_toggle_btn",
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
        "Ruta Progresiva (Manual DS & ML)",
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
            <span>Versión v2.2 · 9 módulos · 1,355 sorteos · 19 lecciones</span>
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
# SECTION 2: ACADEMIA DS — GLOSARIO, ECUACIONES, HIPERPARÁMETROS Y MÉTRICAS
# ---------------------------------------------------------------------------

def render_section_2_academy() -> None:
    render_hero(
        title="Academia DS: Glosario Fundamental, Ecuaciones, Hiperparámetros y Métricas",
        subtitle=(
            "Guía de estudio aplicada para perfiles técnicos y de negocio: domina los 4 niveles de "
            "madurez analítica, preprocesamiento, las 12 ecuaciones matemáticas de ML, 12 hiperparámetros, "
            "15 métricas, 9 algoritmos de árboles y 9 técnicas de reducción de dimensionalidad, todo "
            "conectado directamente a su aplicación real en La Tinka."
        ),
        badges=["Manual Práctico DS & ML", "12 Ecuaciones · 15 Métricas", "Descargable en CSV"],
    )

    academy_block = st.radio(
        "Selecciona el capítulo de la Academia DS",
        options=[
            "1. Madurez Analítica y 12 Conceptos",
            "2. Preprocesamiento (Missing, Muestreo, Escalamiento)",
            "3. Las 12 Ecuaciones Matemáticas de ML",
            "4. 12 Hiperparámetros, Tuning y 15 Métricas",
            "5. 9 Árboles y 9 Reducción Dimensionalidad",
        ],
        horizontal=True,
        key="academy_block_radio",
    )

    if academy_block.startswith("1."):
        st.markdown("### 🧭 Los 4 Niveles de Madurez Analítica")
        mat_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["maturity_levels"]).rename(
            columns={
                "nivel": "Nivel",
                "nombre": "Tipo de Análisis",
                "pregunta": "Pregunta Clave",
                "proposito": "Propósito Técnico",
                "en_tinka_analytics": "Aplicación en Tinka Analytics",
                "ejemplo_empresa": "Caso Real en Industria",
            }
        )
        render_centered_table(mat_df, max_rows=10, highlight_cols=["Tipo de Análisis", "Pregunta Clave"])
        render_table_legend({
            "Progresión": "Esta aplicación recorre los 4 niveles en orden: Descriptivo (Sec. 3) → Diagnóstico (Sec. 4) → Predictivo (Sec. 5–6) → Prescriptivo (Sec. 7).",
        })
        render_csv_download(mat_df, "academia_4_niveles_madurez.csv", "⬇️ Descargar 4 niveles (.csv)", key="dl_acad_mat")

        st.markdown("### 📚 Los 12 Conceptos Fundamentales de Estadística y Data Science")
        c12_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["core_glossary"]["concepts_12"]).rename(
            columns={"id": "N°", "concepto": "Concepto", "definicion": "Definición Clara", "uso_tinka": "Dónde se demuestra en La Tinka"}
        )
        render_centered_table(c12_df, max_rows=15, highlight_cols=["Concepto"])
        render_table_legend({"Glosario Base": "Cada concepto se comprueba con cifras reales de los 1,355 sorteos en las siguientes secciones."})
        render_csv_download(c12_df, "academia_12_conceptos_ds.csv", "⬇️ Descargar 12 conceptos (.csv)", key="dl_acad_c12")

    elif academy_block.startswith("2."):
        st.markdown("### 🧩 Mecanismos de Datos Faltantes (`Missing Data`: MCAR, MAR, MNAR)")
        miss_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["core_glossary"]["missing_data"]).rename(
            columns={"tipo": "Código", "nombre": "Nombre Técnico", "mecanismo": "Mecanismo de Ausencia", "estrategia": "Criterio de Imputación"}
        )
        render_centered_table(miss_df, max_rows=5, highlight_cols=["Código"])
        render_table_legend({"Ejemplo en La Tinka": "Los 16 nulos de 'yapa' en 1994–1995 son MAR (dependen del régimen histórico observado, no de un fallo aleatorio)."})

        st.markdown("### 🎯 Técnicas de Muestreo (Probabilístico vs No Probabilístico)")
        samp_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["core_glossary"]["sampling_techniques"]).rename(
            columns={"familia": "Familia", "tecnica": "Técnica", "descripcion": "Cómo funciona", "cuando_usar": "Cuándo aplicarla"}
        )
        render_centered_table(samp_df, max_rows=10, highlight_cols=["Familia", "Técnica"])
        render_table_legend({"Regla de Inferencia": "Solo el muestreo probabilístico permite generalizar resultados con intervalos de confianza válidos."})

        st.markdown("### ⚖️ Estandarización vs Normalización (Qué Algoritmos la Exigen)")
        sc_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["core_glossary"]["scaling_methods"]).rename(
            columns={"metodo": "Método", "formula": "Transformación", "sensibilidad_outliers": "Sensibilidad Outliers", "algoritmos_objetivo": "Algoritmos que lo Exigen / Aplican"}
        )
        render_centered_table(sc_df, max_rows=10, highlight_cols=["Método"])
        render_table_legend({"Regla Anti-Leakage": "Todo escalador (Z-Score, Min-Max, Robust) debe ajustarse exclusivamente sobre el bloque de entrenamiento."})
        render_csv_download(sc_df, "academia_escalamiento.csv", "⬇️ Descargar guía de escalamiento (.csv)", key="dl_acad_scale")

    elif academy_block.startswith("3."):
        st.markdown("### 🧮 Las 12 Ecuaciones Matemáticas Esenciales de Machine Learning")
        eqs = DATA_SCIENCE_ACADEMY["equations_catalog"]
        c_left, c_right = st.columns(2)
        for idx, eq in enumerate(eqs):
            col_target = c_left if idx % 2 == 0 else c_right
            with col_target:
                st.markdown(
                    _flat_html(
                        f"""
                        <div class="academy-card">
                        <div class="academy-card-title">{eq['id']}. {html.escape(eq['nombre'])}</div>
                        <div class="academy-card-sub"><strong>Intuición:</strong> {html.escape(eq['intuicion'])}<br/>
                        <strong>En Tinka Analytics:</strong> {html.escape(eq['donde_en_tinka'])}</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                st.latex(eq["latex"])
        eq_df = pd.DataFrame(eqs).rename(
            columns={"id": "N°", "nombre": "Ecuación", "latex": "Fórmula LaTeX", "intuicion": "Intuición", "donde_en_tinka": "Uso en Tinka Analytics"}
        )
        render_csv_download(eq_df, "academia_12_ecuaciones_ml.csv", "⬇️ Descargar 12 ecuaciones (.csv)", key="dl_acad_eq")

    elif academy_block.startswith("4."):
        st.markdown("### 🎛️ Los 12 Hiperparámetros Esenciales por Familia de Modelo")
        hp_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["hyperparameters_catalog"]["hyperparameters_12"]).rename(
            columns={"id": "N°", "familia": "Familia", "hiperparametro": "Hiperparámetro", "rol": "Impacto en Sesgo–Varianza"}
        )
        render_centered_table(hp_df, max_rows=15, highlight_cols=["Familia", "Hiperparámetro"])
        render_table_legend({"Laboratorio Vivo": "En la Sección 5 puedes inspeccionar las curvas reales de max_depth, n_estimators, C y n_neighbors sobre 6/53."})

        st.markdown("### 🔍 Estrategias de Optimización de Hiperparámetros (Tuning)")
        tun_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["hyperparameters_catalog"]["tuning_strategies"]).rename(
            columns={"estrategia": "Estrategia", "descripcion": "Mecanismo", "ideal_para": "Cuándo Elegirla"}
        )
        render_centered_table(tun_df, max_rows=6, highlight_cols=["Estrategia"])
        render_table_legend({"Criterio Práctico": "Siempre evalúa el tuning con validación temporal Walk-Forward en datos secuenciales."})

        st.markdown("### 📏 Las 15 Métricas de Evaluación de Machine Learning")
        met_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["metrics_catalog"]).rename(
            columns={"id": "N°", "tarea": "Tarea", "metrica": "Métrica", "rango": "Rango / Dirección", "cuando_usar": "Cuándo Usarla (y Trampas Comunes)"}
        )
        render_centered_table(met_df, max_rows=20, highlight_cols=["Tarea", "Métrica"])
        render_table_legend({"Clases Desbalanceadas": "Con 11.3% de positivos (6/53), prioriza Log-Loss, Brier Score y PR-AUC por encima de Accuracy."})
        render_csv_download(met_df, "academia_15_metricas_ml.csv", "⬇️ Descargar 15 métricas ML (.csv)", key="dl_acad_met")

    else:
        st.markdown("### 🌳 Los 9 Algoritmos Basados en Árboles")
        tr_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["tree_algorithms_catalog"]).rename(
            columns={"id": "N°", "algoritmo": "Algoritmo", "familia": "Familia", "fortaleza": "Fortaleza Clave", "riesgo": "Riesgo / Límite"}
        )
        render_centered_table(tr_df, max_rows=12, highlight_cols=["Algoritmo", "Familia"])
        render_table_legend({"Ventaja Tabular": "Los modelos de árboles no requieren escalamiento previo y capturan interacciones no lineales automáticamente."})
        render_csv_download(tr_df, "academia_9_algoritmos_arboles.csv", "⬇️ Descargar 9 algoritmos de árboles (.csv)", key="dl_acad_trees")

        st.markdown("### 📉 Las 9 Técnicas de Reducción de Dimensionalidad")
        dr_df = pd.DataFrame(DATA_SCIENCE_ACADEMY["dim_reduction_catalog"]).rename(
            columns={"id": "N°", "tecnica": "Técnica", "tipo": "Tipo", "uso": "Aplicación Principal"}
        )
        render_centered_table(dr_df, max_rows=12, highlight_cols=["Técnica", "Tipo"])
        render_table_legend({"PCA en Tinka": "Usamos PCA 2D en la Sección 5 para proyectar la geometría de 5 dimensiones de los 1,355 sorteos."})
        render_csv_download(dr_df, "academia_9_reduccion_dimensionalidad.csv", "⬇️ Descargar 9 técnicas de reducción (.csv)", key="dl_acad_dr")


# ---------------------------------------------------------------------------
# SECTION 1: PORTADA EJECUTIVA — VEREDICTO EN 60 SEGUNDOS
# ---------------------------------------------------------------------------

def render_section_1_home() -> None:
    render_hero(
        title="¿Se puede predecir La Tinka? Veredicto en 60 Segundos tras Auditar 1,355 Sorteos",
        subtitle=(
            "Manual práctico interactivo de Data Science, Machine Learning y Gestión de Riesgos bajo la "
            "filosofía de 'Honestidad Brutal': auditamos 32 años de historia real (1994–Noviembre 2026) "
            "a través de sus 5 regímenes (6/36 hasta el vigente 6/53) para mostrar qué técnicas generan "
            "valor real en empresas y por qué ningún algoritmo vence a un sistema estocástico justo."
        ),
        badges=[
            "Veredicto en 60 Segundos",
            f"Alcance: {scope_meta['label']}",
            "9 Módulos · 19 Lecciones",
            "0% Data Leakage",
        ],
    )

    chi_p = scope_audit["chi_cuadrado"]["p_value"]
    veredicto_chi = "Uniforme (no se rechaza azar)" if chi_p >= 0.05 else "Revisar efecto"

    render_kpi_row([
        {
            "label": "Sorteos Auditados (Alcance)",
            "value": f"{scope_meta['n_sorteos']:,}",
            "delta": f"{scope_meta['fecha_min']} al {scope_meta['fecha_max']}",
            "accent": "green",
        },
        {
            "label": "Universo de Bolillas (K)",
            "value": f"1 – {scope_meta['k_max']}" if not scope_meta["es_multi_regimen"] else f"{scope_meta['k_min']} → {scope_meta['k_max']}",
            "delta": f"C({scope_meta['k_max']}, 6) = {odds_active['combinaciones_totales']:,}",
            "accent": "gold",
        },
        {
            "label": "Uniformidad Chi-Cuadrado (Valor p)",
            "value": f"{chi_p:.4f}",
            "delta": veredicto_chi,
            "accent": "green",
        },
        {
            "label": f"ROI Esperado (6/{scope_meta['k_max']}, Pozo S/ 4M)",
            "value": f"{odds_active['roi_esperado_pct']:.2f}%",
            "delta": f"Retorno bruto S/ {odds_active['valor_esperado_bruto']:.2f} por boleto de S/ 5",
            "accent": "red",
        },
    ])

    last_draw = df_sorteos.iloc[-1]
    render_tinka_balls(
        bolillas=[int(x) for x in last_draw["bolillas_list"]],
        yapa=int(last_draw["yapa"]) if pd.notna(last_draw["yapa"]) else None,
        label=f"Último Sorteo Registrado · Sorteo #{int(last_draw['Sorteo'])} ({last_draw['Fecha'].strftime('%d/%m/%Y')} · Régimen 6/53):",
    )

    # 4 Executive Finding Cards (Veredicto en 60 segundos con explicación cotidiana entre paréntesis)
    st.markdown("### 🔎 ¿Qué descubrimos tras auditar 1,355 sorteos con Estadística, ML y Deep Learning?")
    audit_6_53 = compute_scope_audit_cached("REGIMEN_5_6_53", ASSET_CACHE_VERSION)
    odds_6_53 = get_exact_odds_table(
        universo_k=DEFAULT_UNIVERSO_K,
        pozo_millonario=DEFAULT_JACKPOT_PEN,
        costo_jugada=OFFICIAL_SIMPLE_COST_PEN,
    )
    nn_art = ml_artifacts["track3_neural"]
    chi_p_53 = audit_6_53["chi_cuadrado"]["p_value"]
    ent_pct_53 = audit_6_53["entropia_shannon"]["eficiencia_entropica_pct"]

    render_executive_findings_grid([
        {
            "title": "1. Estadística & 12 Pruebas de Hipótesis",
            "metric": f"p = {chi_p_53:.4f} en 6/53",
            "headline": "Equidad confirmada: el bolillero no tiene sesgos ni memoria.",
            "accent": "green",
            "body": (
                f"El Valor p (probabilidad de obtener estos resultados si el sorteo fuera 100% azar) "
                f"es altísimo ({chi_p_53:.4f}), y la Entropía de Shannon (medida de desorden e "
                f"impredecibilidad) alcanza el {ent_pct_53:.2f}% del máximo posible. Ni el día del "
                f"sorteo (miércoles vs. domingo, p = 0.3937) ni el historial previo alteran las probabilidades."
            ),
        },
        {
            "title": "2. Machine Learning Supervisado & No Supervisado",
            "metric": "ROC-AUC ≈ 0.50",
            "headline": "Ningún algoritmo predictivo logra vencer al azar teórico.",
            "accent": "blue",
            "body": (
                "Al evaluar Regresión Logística, Random Forest, XGBoost y SVM mediante validación "
                "temporal Walk-Forward (entrenar en el pasado y probar estrictamente en el futuro sin "
                "filtrar datos), ninguno supera al modelo nulo uniforme (6/53 = 11.32%) en Log-Loss "
                "(error de calibración de probabilidades). En DBSCAN y K-Means (agrupamiento no "
                "supervisado), los sorteos forman una nube continua sin 'clústeres secretos'."
            ),
        },
        {
            "title": "3. Deep Learning Real (MLP Secuencial)",
            "metric": f"Train {nn_art['epoch_final_train_loss']:.3f} vs Val {nn_art['epoch_final_val_loss']:.3f}",
            "headline": "El peligro real del sobreajuste cuando no existe señal.",
            "accent": "red",
            "body": (
                f"Al entrenar una red neuronal real durante {nn_art['n_epochs']} épocas (ciclos "
                f"completos de aprendizaje sobre el historial), el modelo memoriza los sorteos pasados "
                f"(Overfitting o sobreajuste, bajando su error interno a {nn_art['epoch_final_train_loss']:.4f}), "
                f"pero su error al predecir sorteos nuevos empeora más de 4 veces ({nn_art['epoch_final_val_loss']:.4f}) "
                f"frente al piso irreducible del azar ({nn_art['theoretical_bce_floor_6_53']:.4f})."
            ),
        },
        {
            "title": "4. Simulación Monte Carlo, Kelly y A/B Testing",
            "metric": f"ROI = {odds_6_53['roi_esperado_pct']:.2f}%",
            "headline": "Las matemáticas protegen tu capital frente a estrategias engañosas.",
            "accent": "gold",
            "body": (
                f"Con {odds_6_53['combinaciones_totales']:,} combinaciones posibles en 6/53, el ROI "
                f"Esperado (retorno promedio por cada sol apostado) es {odds_6_53['roi_esperado_pct']:.2f}%. "
                f"Tanto el Criterio de Kelly (fórmula matemática para decidir cuánto capital arriesgar: "
                f"f* = 0.0%) como un experimento A/B Testing (comparación controlada de estrategias en "
                f"500 sorteos) demuestran que jugar bolillas 'calientes' o 'atrasadas' rinde igual que el azar."
            ),
        },
    ])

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
    reg_df["Combinaciones_Posibles"] = reg_df["universo_k"].apply(lambda k: int(math.comb(int(k), 6)))

    render_chart_header(
        "Evolución Histórica de los 5 Regímenes de La Tinka (1994 – Noviembre 2026)",
        "El régimen vigente 6/53 (destacado en Verde Tinka) multiplica el espacio combinatorio hasta 22,957,480 jugadas posibles.",
    )
    colors_reg = [
        T["tinka_green"] if k == 53 else (T["tinka_gold"] if k == 50 else T["neutral_bar"])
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
    apply_tinka_plotly_layout(fig_reg, "Régimen Histórico de Juego", "Cantidad de Sorteos Únicos", height=360, show_legend=False, theme_mode=theme_mode)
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
        "Sorteos": "Sorteos únicos tras deduplicación determinista (total = 1,355).",
        "Combinaciones C(K,6)": "Espacio muestral exacto de jugadas simples sin reemplazo.",
    })
    render_csv_download(reg_display, "tinka_regimenes_historicos.csv", "⬇️ Descargar tabla de regímenes (.csv)", key="dl_home_regimes")

    st.markdown("### 🧭 Mapa Pedagógico del Curso Práctico (9 Módulos · 19 Lecciones)")
    roadmap_df = pd.DataFrame([
        {"Módulo": "1. Portada Ejecutiva", "Taxonomía": "Veredicto en 60s", "Técnicas Clave": "4 hallazgos integrales, 5 regímenes (6/36→6/53) y último sorteo", "Aplicación en Empresas": "Resumen C-Level orientado a decisiones"},
        {"Módulo": "2. Academia DS", "Taxonomía": "Fundamentos & Referencia", "Técnicas Clave": "4 niveles, 12 conceptos, MCAR/MAR/MNAR, 12 ecuaciones, 15 métricas", "Aplicación en Empresas": "Glosario común para perfiles técnicos y negocio"},
        {"Módulo": "3. Exploración Histórica", "Taxonomía": "Estadística Descriptiva", "Técnicas Clave": "Exposición exacta, TLC+FPC, Hipergeométrica, Vandermonde", "Aplicación en Empresas": "Rotación SKU, Six Sigma y control de lotes"},
        {"Módulo": "4. Auditoría & 12 Pruebas", "Taxonomía": "Inferencia & Información", "Técnicas Clave": "Chi²/Fisher, 12 pruebas (aplican 10 / no 2), Shannon, Gaps", "Aplicación en Empresas": "Auditoría RNG, ruido blanco y MTBF"},
        {"Módulo": "5. Laboratorio ML", "Taxonomía": "Clustering & Supervisado", "Técnicas Clave": "K-Means vs DBSCAN (3 métricas), Walk-Forward, 4 curvas hiperparámetros", "Aplicación en Empresas": "Segmentación, anomalías y tuning Sesgo–Varianza"},
        {"Módulo": "6. Deep Learning & Bayes", "Taxonomía": "DL Real & Bayesiano", "Técnicas Clave": "MLP 35 épocas reales, Beta-Binomial, Factor de Bayes Savage-Dickey", "Aplicación en Empresas": "Diagnóstico Overfitting y conversión A/B"},
        {"Módulo": "7. Simulación & Riesgo", "Taxonomía": "Estocástica & Optimización", "Técnicas Clave": "Cascada múltiple, Monte Carlo 100k, Kelly, A/B Testing, Auditor", "Aplicación en Empresas": "VaR financiero, gestión de bankroll y pricing"},
        {"Módulo": "8. Síntesis Integral", "Taxonomía": "Conclusiones & Mitos", "Técnicas Clave": "Tabla maestra de 8 etapas, 5 Mitos vs Realidad y comparativa AUC/Hits", "Aplicación en Empresas": "Storytelling ejecutivo y transferencia a negocio"},
        {"Módulo": "9. Ingeniería & API", "Taxonomía": "MLOps & Arquitectura", "Técnicas Clave": "Parquet, Joblib, FastAPI + Pydantic v2, Pytest + AppTest Dual", "Aplicación en Empresas": "Despliegue Cloud productivo (< 0.20 MB) y CI"},
    ])
    render_centered_table(roadmap_df, max_rows=10, highlight_cols=["Módulo", "Taxonomía"])
    render_table_legend({"Pirámide Invertida": "Comienza con el veredicto en 60 segundos (Sec. 1), profundiza según tu interés (Sec. 2–7) y cierra con la Síntesis Integral (Sec. 8)."})
    render_csv_download(roadmap_df, "tinka_ruta_aprendizaje_9modulos.csv", "⬇️ Descargar mapa pedagógico (.csv)", key="dl_home_roadmap")


# ---------------------------------------------------------------------------
# SECTION 3: EXPLORACIÓN HISTÓRICA (BI Y DESCRIPTIVA)
# ---------------------------------------------------------------------------

def render_section_3_descriptive() -> None:
    render_hero(
        title="Exploración Histórica y Estadística Descriptiva (BI)",
        subtitle=(
            f"Alcance activo: {scope_meta['label']} ({scope_meta['n_sorteos']:,} sorteos únicos | "
            f"{scope_meta['fecha_min']} a {scope_meta['fecha_max']}). Tasas normalizadas por exposición real."
        ),
        badges=["Módulo 1: Estadística Descriptiva", f"K máx = {scope_meta['k_max']}", "4 Lecciones"],
    )

    freq_res = scope_audit["frecuencias"]
    freq_df = freq_res["table"]
    render_pedagogy_card(build_dynamic_lesson("frecuencias", freq_res))

    colors_freq = [
        T["tinka_green"] if c == "Caliente (+1.5σ)" else (T["tinka_red"] if c == "Fría (-1.5σ)" else T["neutral_bar"])
        for c in freq_df["clasificacion"]
    ]
    render_chart_header(
        f"Tasa de Aparición Observada (%) vs Tasa Teórica por Exposición ({scope_meta['label']})",
        "Verde Tinka (+1.5σ) y Rojo Carmesí (-1.5σ) destacan fluctuaciones muestrales; la línea dorada marca la probabilidad exacta.",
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
            line=dict(color=T["tinka_gold"], width=2.5, dash="dash"),
        )
    )
    apply_tinka_plotly_layout(fig_freq, f"Número de Bolilla (1 – {scope_meta['k_max']})", "Tasa de Aparición (%)", height=400, theme_mode=theme_mode)
    st.plotly_chart(fig_freq, use_container_width=True, config=PLOTLY_CONFIG)

    freq_disp = freq_df.sort_values("z_score_proporcion", ascending=False).rename(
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
    render_centered_table(freq_disp, max_rows=15, highlight_cols=["Bolilla", "Z-Score"])
    render_table_legend({
        "Sorteos Expuestos": "Sorteos del alcance donde esa bolilla estuvo activa (i ≤ K_t).",
        "Esperado Exacto": "E_i = sum(6 / K_t).",
        "Z-Score": "Desviaciones estándar frente al esperado exacto (banda normal ±1.5σ).",
    })
    render_csv_download(freq_disp, f"frecuencias_{selected_scope}.csv", "⬇️ Descargar frecuencias (.csv)", key="dl_s3_freq")

    st.markdown("---")
    sum_res = scope_audit["suma_campana"]
    render_pedagogy_card(build_dynamic_lesson("suma_campana", sum_res))

    sums = sum_res["series_sumas"]
    mu_t, sd_t = sum_res["media_teorica"], sum_res["std_teorica"]
    x_grid = np.linspace(max(21, mu_t - 3.5 * sd_t), mu_t + 3.5 * sd_t, 200)
    pdf_curve = stats.norm.pdf(x_grid, loc=mu_t, scale=sd_t)

    render_chart_header(
        "Distribución Empírica de Sumas vs Campana Teórica (Con Corrección por Población Finita)",
        f"Media obs. {sum_res['media_obs']:.2f} vs teórica {mu_t:.2f} | Std obs. {sum_res['std_obs']:.2f} vs FPC {sd_t:.2f} | Shapiro-Wilk p = {sum_res['shapiro_p_value']:.4f}.",
    )
    fig_sum = go.Figure()
    fig_sum.add_vrect(
        x0=sum_res["zona_campana_rango"][0],
        x1=sum_res["zona_campana_rango"][1],
        fillcolor="rgba(0, 143, 57, 0.10)",
        line_width=0,
        annotation_text="Zona Central ±1σ",
        annotation_position="top left",
        annotation_font_color=T["tinka_green_text"],
    )
    fig_sum.add_trace(go.Histogram(x=sums, nbinsx=24, histnorm="probability density", name="Sumas Observadas", marker_color=T["tinka_green"], opacity=0.75))
    fig_sum.add_trace(go.Scatter(x=x_grid, y=pdf_curve, mode="lines", name="Normal Teórica (FPC)", line=dict(color=T["tinka_gold"], width=2.8)))
    apply_tinka_plotly_layout(fig_sum, "Suma de las 6 Bolillas Ganadoras", "Densidad de Probabilidad", height=390, theme_mode=theme_mode)
    st.plotly_chart(fig_sum, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    par_res = scope_audit["paridad_hipergeometrica"]
    render_pedagogy_card(build_dynamic_lesson("paridad_hipergeometrica", par_res))

    c1, c2 = st.columns(2)
    with c1:
        pdf = par_res["paridad_df"]
        render_chart_header("Paridad (Pares vs Impares)", f"Ajuste Hipergeométrico sin reemplazo (χ² p = {par_res['chi2_paridad_p_value']:.4f}).")
        fig_p = go.Figure()
        fig_p.add_trace(go.Bar(x=pdf["combinacion"], y=pdf["proporcion_obs"] * 100, name="Observado (%)", marker_color=T["tinka_green"]))
        fig_p.add_trace(go.Scatter(x=pdf["combinacion"], y=pdf["probabilidad_teorica"] * 100, name="Teórico Hipergeom. (%)", mode="lines+markers", line=dict(color=T["tinka_gold"], width=2.6)))
        apply_tinka_plotly_layout(fig_p, "Perfil Pares-Impares", "Porcentaje de Sorteos (%)", height=350, theme_mode=theme_mode)
        st.plotly_chart(fig_p, use_container_width=True, config=PLOTLY_CONFIG)

    with c2:
        rdf = par_res["rango_df"]
        render_chart_header("Mitades (Bajos vs Altos)", f"Corte dinámico en K//2 (χ² p = {par_res['chi2_rango_p_value']:.4f}).")
        fig_r = go.Figure()
        fig_r.add_trace(go.Bar(x=rdf["combinacion"], y=rdf["proporcion_obs"] * 100, name="Observado (%)", marker_color=T["neutral_bar"]))
        fig_r.add_trace(go.Scatter(x=rdf["combinacion"], y=rdf["probabilidad_teorica"] * 100, name="Teórico Hipergeom. (%)", mode="lines+markers", line=dict(color=T["tinka_gold"], width=2.6)))
        apply_tinka_plotly_layout(fig_r, "Perfil Bajos-Altos", "Porcentaje de Sorteos (%)", height=350, theme_mode=theme_mode)
        st.plotly_chart(fig_r, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    cons_res = scope_audit["consecutivos_yapa"]
    render_pedagogy_card(build_dynamic_lesson("consecutivos_yapa", cons_res))

    cdf = cons_res["consecutivos_df"]
    render_chart_header(
        "Pares Consecutivos Adyacentes por Sorteo (Observado vs Combinatoria de Vandermonde)",
        f"Sorteos con ≥1 par consecutivo: {cons_res['pct_con_al_menos_un_par_obs']:.2f}% observado vs {cons_res['pct_con_al_menos_un_par_teo']:.2f}% teórico.",
    )
    fig_c = go.Figure()
    fig_c.add_trace(go.Bar(x=cdf["pares_consecutivos"].astype(str), y=cdf["proporcion_obs"] * 100, name="Observado (%)", marker_color=T["tinka_green"]))
    fig_c.add_trace(go.Scatter(x=cdf["pares_consecutivos"].astype(str), y=cdf["probabilidad_teorica"] * 100, name="Teórico Exacto (%)", mode="lines+markers", line=dict(color=T["tinka_gold"], width=2.6)))
    apply_tinka_plotly_layout(fig_c, "Cantidad de Pares Consecutivos", "Porcentaje de Sorteos (%)", height=350, theme_mode=theme_mode)
    st.plotly_chart(fig_c, use_container_width=True, config=PLOTLY_CONFIG)

    cons_disp = cdf.rename(
        columns={"pares_consecutivos": "Pares Consecutivos", "frecuencia_obs": "Sorteos Obs.", "frecuencia_esperada": "Sorteos Esp.", "proporcion_obs": "Prop. Obs.", "probabilidad_teorica": "Prob. Teórica"}
    )
    render_centered_table(cons_disp, max_rows=10, highlight_cols=["Pares Consecutivos", "Prob. Teórica"])
    render_table_legend({"Prob. Teórica": "Identidad combinatoria exacta de Vandermonde C(5,c)·C(K-5,6-c)/C(K,6)."})
    render_csv_download(cons_disp, f"consecutivos_{selected_scope}.csv", "⬇️ Descargar consecutivos (.csv)", key="dl_s3_cons")


# ---------------------------------------------------------------------------
# SECTION 4: AUDITORÍA DE ALEATORIEDAD Y LAS 12 PRUEBAS ESTADÍSTICAS
# ---------------------------------------------------------------------------

def render_section_4_inference() -> None:
    render_hero(
        title="Auditoría de Aleatoriedad y Batería de las 12 Pruebas Estadísticas",
        subtitle=(
            "Contrastes formales de uniformidad, independencia temporal, entropía de Shannon, "
            "refutación de la Falacia del Jugador y matriz completa de aplicabilidad de las 12 pruebas esenciales."
        ),
        badges=["Módulo 2: Inferencia & Información", "12 Pruebas Estadísticas", "5 Lecciones"],
    )

    chi_res = scope_audit["chi_cuadrado"]
    ind_res = scope_audit["rachas_autocorrelacion"]
    ent_res = scope_audit["entropia_shannon"]
    gap_res = scope_audit["rezagos_falacia_jugador"]
    suite_12 = compute_12_tests_cached(ASSET_CACHE_VERSION)

    render_kpi_row([
        {"label": "Uniformidad (Chi² / Fisher p)", "value": f"{chi_res['p_value']:.4f}", "delta": chi_res["metodo"], "accent": "green"},
        {"label": "Independencia (Ljung-Box p)", "value": f"{ind_res['lb_pvalue']:.4f}", "delta": f"Runs Test p = {ind_res['p_value_runs']:.4f}", "accent": "green"},
        {"label": "Eficiencia Entrópica (Shannon)", "value": f"{ent_res['eficiencia_entropica_pct']:.2f}%", "delta": f"{ent_res['h_obs_bits']:.4f} / {ent_res['h_max_bits']:.4f} bits", "accent": "gold"},
        {"label": "Correlación Rezago → Siguiente", "value": f"{gap_res['correlacion_rezago_vs_siguiente']:+.4f}", "delta": f"p = {gap_res['p_valor_correlacion']:.4f} (Falacia refutada)", "accent": "red"},
    ])

    # 4.1 Matriz Maestra de las 12 Pruebas Estadísticas (Nuevo Fase 6B)
    st.markdown("### 🧪 Matriz de Aplicabilidad: Las 12 Pruebas Estadísticas Esenciales sobre La Tinka")
    render_pedagogy_card(build_dynamic_lesson("pruebas_hipotesis_comparativas", suite_12))

    app12_df = suite_12["applicability_df"]
    render_centered_table(app12_df, max_rows=12, highlight_cols=["Prueba Estadística", "¿Aplica en La Tinka?", "p-valor"])
    render_table_legend({
        "10 Aplican / 2 NO Aplican": "Las pruebas pareadas (t-pareada y Wilcoxon) se descartan por rigor: los sorteos son eventos físicos independientes sin sujetos emparejados Antes/Después.",
        "χ² Paridad vs Consecutivos": "p = 0.0067 refleja una restricción combinatoria matemática (todo par consecutivo aporta 1 par + 1 impar), no un sesgo del bolillero.",
    })
    render_csv_download(app12_df, "matriz_12_pruebas_estadisticas_tinka.csv", "⬇️ Descargar matriz de las 12 pruebas (.csv)", key="dl_s4_12tests")

    # Visual comparison: Miércoles vs Domingo + 4 Regímenes
    df_z = df_sorteos.copy()
    k_v = df_z["universo_k"].to_numpy(dtype=np.float64)
    df_z["suma_z"] = (df_z["suma_bolillas"].to_numpy(dtype=np.float64) - 3.0 * (k_v + 1.0)) / np.sqrt(((k_v + 1.0) * (k_v - 6.0)) / 2.0)

    c_day, c_era = st.columns(2)
    with c_day:
        md = suite_12["miercoles_vs_domingo"]
        render_chart_header(
            "Contraste Miércoles vs Domingo (Suma Estandarizada Z)",
            f"t-Student p = {md['t_pvalue']:.4f} | Mann–Whitney p = {md['mannwhitney_pvalue']:.4f} (sin sesgo por día).",
        )
        fig_day = go.Figure()
        for day_name, color_d in [("Miércoles", T["tinka_green"]), ("Domingo", T["accent_blue"])]:
            vals = df_z.loc[df_z["dia_semana"] == day_name, "suma_z"]
            fig_day.add_trace(go.Box(y=vals, name=f"{day_name} (n={len(vals)})", marker_color=color_d, boxmean=True))
        apply_tinka_plotly_layout(fig_day, "Día del Sorteo", "Suma Estandarizada (Z-Score)", height=340, show_legend=False, theme_mode=theme_mode)
        st.plotly_chart(fig_day, use_container_width=True, config=PLOTLY_CONFIG)

    with c_era:
        r4 = suite_12["regimenes_4_eras"]
        render_chart_header(
            "Estabilidad entre los 4 Regímenes Principales (ANOVA + Levene)",
            f"ANOVA p = {r4['anova_pvalue']:.4f} | Kruskal p = {r4['kruskal_pvalue']:.4f} | Levene p = {r4['levene_pvalue']:.4f}.",
        )
        fig_era = go.Figure()
        era_colors = [T["neutral_bar"], T["accent_blue"], T["tinka_gold"], T["tinka_green"]]
        for rid, col_e in zip(r4["regimenes"], era_colors):
            sub_e = df_z[df_z["regimen_id"] == rid]
            short_lbl = rid.replace("REGIMEN_", "Era ").replace("_6_", " (6/") + ")"
            fig_era.add_trace(go.Box(y=sub_e["suma_z"], name=short_lbl, marker_color=col_e, boxmean=True))
        apply_tinka_plotly_layout(fig_era, "Régimen Histórico", "Suma Estandarizada (Z-Score)", height=340, show_legend=False, theme_mode=theme_mode)
        st.plotly_chart(fig_era, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # 4.2 Chi-Cuadrado & Fisher
    render_pedagogy_card(build_dynamic_lesson("chi_cuadrado", chi_res))
    reg_chi_df = chi_res["desglose_regimenes_df"].rename(
        columns={"regimen_label": "Régimen", "universo_k": "K", "n_sorteos": "Sorteos", "suma_obs": "Extracciones", "chi2_stat": "Estadístico χ²", "dof": "dof", "p_value": "p-valor", "cramers_v": "V Cramér", "veredicto_alfa_05": "Veredicto (α=0.05)"}
    )
    cols_chi = [c for c in ["Régimen", "K", "Sorteos", "Extracciones", "Estadístico χ²", "dof", "p-valor", "V Cramér", "Veredicto (α=0.05)"] if c in reg_chi_df.columns]
    render_centered_table(reg_chi_df[cols_chi], max_rows=10, highlight_cols=["p-valor", "Veredicto (α=0.05)"])
    render_table_legend({"p-valor": "Valores ≥ 0.05 indican ausencia de evidencia contra la uniformidad justa.", "V Cramér": "Tamaño de efecto en [0, 1] (< 0.05 = efecto nulo)."})
    render_csv_download(reg_chi_df[cols_chi], f"chi_cuadrado_{selected_scope}.csv", "⬇️ Descargar auditoría Chi-Cuadrado (.csv)", key="dl_s4_chi")

    st.markdown("---")
    # 4.3 Rachas y ACF / Ljung-Box
    render_pedagogy_card(build_dynamic_lesson("rachas_autocorrelacion", ind_res))
    acf_df = ind_res["acf_df"]
    acf_colors = [T["tinka_red"] if out else T["tinka_green"] for out in acf_df["fuera_banda_95"]]
    render_chart_header(
        "Correlograma Serial (ACF Lags 1–10) con Bandas de Ruido Blanco al 95%",
        f"Serie: {ind_res['serie_evaluada']} | Ljung-Box Q(10) = {ind_res['lb_stat']:.2f} (p = {ind_res['lb_pvalue']:.4f}).",
    )
    fig_acf = go.Figure()
    fig_acf.add_trace(go.Bar(x=acf_df["lag"], y=acf_df["acf"], name="ACF", marker_color=acf_colors, width=0.45))
    fig_acf.add_trace(go.Scatter(x=acf_df["lag"], y=acf_df["banda_sup_95"], mode="lines", name="Banda +95%", line=dict(color=T["tinka_gold"], dash="dash", width=2.0)))
    fig_acf.add_trace(go.Scatter(x=acf_df["lag"], y=acf_df["banda_inf_95"], mode="lines", name="Banda -95%", line=dict(color=T["tinka_gold"], dash="dash", width=2.0)))
    apply_tinka_plotly_layout(fig_acf, "Desfase Temporal (Lag en Sorteos)", "Correlación Serial", height=350, theme_mode=theme_mode)
    st.plotly_chart(fig_acf, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # 4.4 Entropía de Shannon
    render_pedagogy_card(build_dynamic_lesson("entropia_shannon", ent_res))
    render_chart_header(
        "Entropía Empírica de Shannon vs Techo Teórico Máximo log₂(K)",
        f"Eficiencia Entrópica = {ent_res['eficiencia_entropica_pct']:.2f}% | Redundancia = {ent_res['redundancia_pct']:.2f}%.",
    )
    fig_ent = go.Figure(
        go.Bar(
            x=["Entropía Empírica Observada", "Techo Teórico Máximo log₂(K)"],
            y=[ent_res["h_obs_bits"], ent_res["h_max_bits"]],
            marker_color=[T["tinka_green"], T["tinka_gold"]],
            text=[f"{ent_res['h_obs_bits']:.4f} bits", f"{ent_res['h_max_bits']:.4f} bits"],
            textposition="outside",
            width=0.42,
        )
    )
    apply_tinka_plotly_layout(fig_ent, "Medida de Información", "Entropía (Bits)", height=320, show_legend=False, theme_mode=theme_mode)
    fig_ent.update_yaxes(range=[0, ent_res["h_max_bits"] * 1.2])
    st.plotly_chart(fig_ent, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # 4.5 Rezagos y Falacia del Jugador
    render_pedagogy_card(build_dynamic_lesson("rezagos_falacia_jugador", gap_res))
    b_df = gap_res["bucket_falacia_df"].dropna(subset=["tasa_salida_pct"])
    render_chart_header(
        "Refutación Empírica de la Falacia del Jugador: Tasa de Salida Inmediata según Rezago Previo",
        f"{gap_res['n_pares_correlacion']:,} pares pre-sorteo → resultado siguiente (r = {gap_res['correlacion_rezago_vs_siguiente']:+.4f}, p = {gap_res['p_valor_correlacion']:.4f}).",
    )
    fig_fal = go.Figure()
    fig_fal.add_trace(go.Bar(x=b_df["tramo_rezago"].astype(str), y=b_df["tasa_salida_pct"], name="Tasa Observada (%)", marker_color=T["neutral_bar"], text=[f"{v:.2f}%" for v in b_df["tasa_salida_pct"]], textposition="outside"))
    fig_fal.add_trace(go.Scatter(x=b_df["tramo_rezago"].astype(str), y=b_df["tasa_teorica_pct"], mode="lines+markers", name="Teórico Sin Memoria (%)", line=dict(color=T["tinka_gold"], width=2.6, dash="dash")))
    apply_tinka_plotly_layout(fig_fal, "Tramo de Rezago Previo (Sorteos sin Salir)", "Probabilidad de Salida Inmediata (%)", height=360, theme_mode=theme_mode)
    st.plotly_chart(fig_fal, use_container_width=True, config=PLOTLY_CONFIG)

    gaps_disp = gap_res["gaps_df"].head(15).rename(
        columns={"bolilla": "Bolilla", "apariciones": "Apariciones", "ultimo_sorteo": "Último Sorteo #", "rezago_actual": "Rezago Actual", "rezago_medio_obs": "Rezago Medio Obs.", "rezago_esperado_teo": "Rezago Teo. (Geom.)", "z_score_rezago": "Z-Score Rezago"}
    )[["Bolilla", "Apariciones", "Último Sorteo #", "Rezago Actual", "Rezago Medio Obs.", "Rezago Teo. (Geom.)", "Z-Score Rezago"]]
    render_centered_table(gaps_disp, max_rows=15, highlight_cols=["Bolilla", "Rezago Actual"])
    render_table_legend({"Rezago Teo. (Geom.)": "Esperanza exacta sin memoria E[Gap] = K/6 - 1. Un atraso alto NO sube la probabilidad futura."})
    render_csv_download(gap_res["gaps_df"], f"rezagos_gaps_{selected_scope}.csv", "⬇️ Descargar ranking de rezagos (.csv)", key="dl_s4_gaps")


# ---------------------------------------------------------------------------
# SECTION 5: LABORATORIO ML (CLUSTERING K-MEANS/DBSCAN, SUPERVISADO E HIPERPARÁMETROS)
# ---------------------------------------------------------------------------

def render_section_5_ml() -> None:
    render_hero(
        title="Laboratorio ML: Clustering (K-Means vs DBSCAN), Walk-Forward y Curvas de Hiperparámetros",
        subtitle=(
            "13 variables estrictamente causales (invarianza verificada diff = 0.0), comparativa de "
            "K-Means vs DBSCAN con 3 métricas de clustering, benchmark Walk-Forward de 5 folds, familias "
            "extendidas (Árboles, SVM, KNN) y 4 curvas reales de Sesgo–Varianza."
        ),
        badges=["Módulo 3: ML No Supervisado & Supervisado", "DBSCAN + 3 Métricas", "4 Curvas Hiperparámetros"],
    )

    unsup = ml_artifacts["track1_unsupervised"]
    sup = ml_artifacts["track2_supervised"]
    t5 = ml_artifacts["track5_hyperparameters"]
    km = unsup["pca_kmeans"]
    db = unsup["dbscan"]

    # Track 1: Unsupervised Learning (K-Means vs DBSCAN + 3 Metrics)
    st.markdown("### 🔎 Track 1 — Aprendizaje No Supervisado (K-Means vs DBSCAN + Isolation Forest + Lift)")
    render_pedagogy_card(build_dynamic_lesson("ml_no_supervisado", {
        "pca_kmeans": km,
        "coocurrencia_vigente_6_53": unsup["coocurrencia_vigente_6_53"],
        "isolation_forest": unsup["isolation_forest"],
    }))

    clust_algo = st.radio(
        "Algoritmo de Clustering sobre PCA 2D",
        options=["K-Means (k=3, partición esférica)", "DBSCAN (eps=1.1, min_samples=10, densidad)"],
        horizontal=True,
        key="clustering_algo_radio",
    )

    if clust_algo.startswith("K-Means"):
        render_kpi_row([
            {"label": "Silhouette Score (↑ mejor)", "value": f"{km['silhouette_score']:.4f}", "delta": "< 0.35 confirma nube continua", "accent": "gold"},
            {"label": "Davies-Bouldin Index (↓ mejor)", "value": f"{km['davies_bouldin_index']:.4f}", "delta": "> 1.5 indica alto solapamiento", "accent": "red"},
            {"label": "Calinski-Harabasz (↑ mejor)", "value": f"{km['calinski_harabasz_index']:.1f}", "delta": "Ratio de varianza inter/intra", "accent": "green"},
            {"label": "Varianza PCA 2D", "value": f"{km['explained_variance_total_pct']:.2f}%", "delta": "PC1: 40.3% · PC2: 20.1%", "accent": "blue"},
        ])
    else:
        render_kpi_row([
            {"label": "Puntos Núcleo DBSCAN", "value": f"{db['n_core_points']:,} ({db['pct_core_points']:.1f}%)", "delta": f"{db['n_clusters']} clústeres de densidad", "accent": "green"},
            {"label": "Puntos Frontera", "value": f"{db['n_border_points']:,} ({db['pct_border_points']:.1f}%)", "delta": "Borde de la nube principal", "accent": "gold"},
            {"label": "Puntos Ruido (-1)", "value": f"{db['n_noise_points']:,} ({db['pct_noise_points']:.1f}%)", "delta": "Outliers geométricos (incluye #602)", "accent": "red"},
            {"label": "Métricas DBSCAN (No Ruido)", "value": f"Sil: {db['silhouette_score']:.3f}", "delta": f"DBI: {db['davies_bouldin_index']:.2f} · CH: {db['calinski_harabasz_index']:.1f}", "accent": "blue"},
        ])

    proj_df = km["projection_df"]
    fig_pca = go.Figure()
    if clust_algo.startswith("K-Means"):
        render_chart_header(
            f"Mapa PCA 2D — K-Means (k=3, Silhouette={km['silhouette_score']:.3f}) + Anomalías Isolation Forest",
            "Colores: Verde Tinka, Oro y Azul para clústeres; diamantes Rojo Carmesí para el 5% más atípico.",
        )
        c_palette = [T["tinka_green"], T["tinka_gold"], T["accent_blue"]]
        for cid in sorted(proj_df["cluster"].unique()):
            sub = proj_df[(proj_df["cluster"] == cid) & (~proj_df["es_anomalia"])]
            fig_pca.add_trace(
                go.Scatter(
                    x=sub["PC1"], y=sub["PC2"], mode="markers", name=f"Clúster K-Means {cid}",
                    marker=dict(color=c_palette[int(cid) % 3], size=6, opacity=0.72),
                    customdata=np.stack([sub["Sorteo"], sub["Fecha"], sub["bolillas_str"], sub["suma_bolillas"]], axis=-1),
                    hovertemplate="<b>Sorteo #%{customdata[0]}</b> (%{customdata[1]})<br>Bolillas: %{customdata[2]}<br>Suma: %{customdata[3]}<extra></extra>",
                )
            )
        anom_sub = proj_df[proj_df["es_anomalia"]]
        fig_pca.add_trace(
            go.Scatter(
                x=anom_sub["PC1"], y=anom_sub["PC2"], mode="markers", name="Anomalía Isolation Forest (5%)",
                marker=dict(color=T["tinka_red"], size=9, symbol="diamond", line=dict(color=T["tinka_gold"], width=1)),
                customdata=np.stack([anom_sub["Sorteo"], anom_sub["Fecha"], anom_sub["bolillas_str"], anom_sub["anomaly_score"]], axis=-1),
                hovertemplate="<b>ANOMALÍA · Sorteo #%{customdata[0]}</b> (%{customdata[1]})<br>Bolillas: %{customdata[2]}<br>Score: %{customdata[3]:.4f}<extra></extra>",
            )
        )
    else:
        render_chart_header(
            f"Mapa PCA 2D — DBSCAN (eps=1.1, min_samples=10 | Ruido: {db['pct_noise_points']:.2f}%)",
            "DBSCAN separa densidad real (Núcleo en Verde, Frontera en Oro) y etiqueta los extremos como Ruido en Rojo Carmesí.",
        )
        role_styles = [
            ("Núcleo", T["tinka_green"], "circle", 6, 0.72),
            ("Frontera", T["tinka_gold"], "circle", 7, 0.85),
            ("Ruido", T["tinka_red"], "x", 9, 0.95),
        ]
        for rol, col_r, sym, sz, op in role_styles:
            sub = proj_df[proj_df["dbscan_rol"] == rol]
            fig_pca.add_trace(
                go.Scatter(
                    x=sub["PC1"], y=sub["PC2"], mode="markers", name=f"DBSCAN: {rol} ({len(sub)})",
                    marker=dict(color=col_r, symbol=sym, size=sz, opacity=op),
                    customdata=np.stack([sub["Sorteo"], sub["Fecha"], sub["bolillas_str"], sub["dbscan_label"]], axis=-1),
                    hovertemplate="<b>Sorteo #%{customdata[0]}</b> (%{customdata[1]})<br>Bolillas: %{customdata[2]}<br>Etiqueta DBSCAN: %{customdata[3]}<extra></extra>",
                )
            )

    apply_tinka_plotly_layout(fig_pca, "Componente Principal 1 (PC1 — Amplitud / Dispersión)", "Componente Principal 2 (PC2 — Suma / Paridad)", height=420, theme_mode=theme_mode)
    st.plotly_chart(fig_pca, use_container_width=True, config=PLOTLY_CONFIG)

    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("#### Top-10 Pares por Lift (Régimen Vigente 6/53)")
        top_pairs = unsup["coocurrencia_vigente_6_53"]["top10_pairs_df"][
            ["par", "co_ocurrencias", "co_ocurrencias_esp", "p_ab_pct", "lift"]
        ].rename(columns={"par": "Par", "co_ocurrencias": "Co-oc. Obs.", "co_ocurrencias_esp": "Esp.", "p_ab_pct": "P(A∩B) %", "lift": "Lift"})
        render_centered_table(top_pairs, max_rows=10, highlight_cols=["Par", "Lift"])
        render_table_legend({"Lift": "P(A∩B)/(P(A)·P(B)). El Lift medio global de los 1,378 pares es 0.844 (ruido muestral)."})
        render_csv_download(top_pairs, "coocurrencia_top10_6_53.csv", "⬇️ Descargar Top-10 Pares (.csv)", key="dl_s5_pairs")

    with c_r:
        st.markdown("#### Top-10 Sorteos Más Anómalos (Isolation Forest)")
        top_anoms = unsup["isolation_forest"]["top15_anomalias_df"].head(10)[
            ["Sorteo", "Fecha", "bolillas_str", "suma_bolillas", "consecutivos_adyacentes", "anomaly_score"]
        ].rename(columns={"bolillas_str": "Bolillas", "suma_bolillas": "Suma", "consecutivos_adyacentes": "Consec.", "anomaly_score": "Score Iso."})
        render_centered_table(top_anoms, max_rows=10, highlight_cols=["Sorteo", "Score Iso."])
        render_table_legend({"Score Iso.": "Menor (más negativo) indica mayor rareza geométrica estructural."})
        render_csv_download(top_anoms, "anomalias_isolation_forest.csv", "⬇️ Descargar anomalías (.csv)", key="dl_s5_anoms")

    st.markdown("---")
    # Track 2: Supervised Walk-Forward + Extended Families
    st.markdown("### 📈 Track 2 — Supervisado Walk-Forward (5 Folds) y Familias Extendidas")
    sup_metrics = {
        "summary_walkforward": sup["summary_walkforward_df"].to_dict(orient="records"),
        "fold5_vigente_6_53": sup["fold5_vigente_df"].to_dict(orient="records"),
        "next_draw_prob_range_xgb_pct": sup["next_draw_prob_range_xgb_pct"],
    }
    render_pedagogy_card(build_dynamic_lesson("ml_supervisado_walkforward", sup_metrics))

    wf_view = st.radio(
        "Benchmark Supervisado",
        options=[
            "Promedio 5 Folds Walk-Forward (Sorteos 600–1355)",
            "Fold 5 Out-of-Time Vigente 6/53 (76 Sorteos)",
            "Familias Extendidas OOT 6/53 (Árboles, SVM, KNN)",
        ],
        horizontal=True,
        key="wf_view_selector",
    )
    if wf_view.startswith("Promedio"):
        eval_disp = sup["summary_walkforward_df"].rename(
            columns={"modelo": "Modelo", "log_loss": "Log-Loss (↓)", "brier_score": "Brier (↓)", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "top6_hits_avg": "Top-6 Hits", "top6_hits_teorico": "Top-6 Teórico"}
        )
    elif wf_view.startswith("Fold 5"):
        eval_disp = sup["fold5_vigente_df"][["modelo", "log_loss", "brier_score", "roc_auc", "pr_auc", "top6_hits_avg", "top6_hits_teorico"]].rename(
            columns={"modelo": "Modelo", "log_loss": "Log-Loss (↓)", "brier_score": "Brier (↓)", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "top6_hits_avg": "Top-6 Hits", "top6_hits_teorico": "Top-6 Teórico"}
        )
    else:
        eval_disp = t5["extended_benchmark_df"][["modelo", "familia", "requiere_escalamiento", "log_loss", "brier_score", "roc_auc", "pr_auc", "top6_hits_avg"]].rename(
            columns={"modelo": "Modelo", "familia": "Familia", "requiere_escalamiento": "Escala Req.", "log_loss": "Log-Loss (↓)", "brier_score": "Brier (↓)", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "top6_hits_avg": "Top-6 Hits"}
        )
    render_centered_table(eval_disp, max_rows=10, highlight_cols=["Modelo", "Log-Loss (↓)", "ROC-AUC"])
    render_table_legend({
        "Log-Loss (↓)": "Regla propia de calibración: en promedio Walk-Forward y en familias extendidas OOT, el Modelo Nulo 6/K vence a todos los clasificadores.",
        "ROC-AUC": "0.50 equivale exactamente al azar puro.",
    })
    render_csv_download(eval_disp, "benchmark_ml_supervisado.csv", "⬇️ Descargar benchmark ML (.csv)", key="dl_s5_wf")

    render_pedagogy_card(build_dynamic_lesson("arboles_xgboost", sup_metrics), expanded=False)

    col_imp, col_next = st.columns(2)
    with col_imp:
        imp_df = sup["feature_importances_df"].sort_values("xgb_importance_fold5", ascending=True)
        render_chart_header("Importancia de Variables Causales (XGBoost · Fold 5)", "Calculadas estrictamente en t-1 (0.0% data leakage).")
        fig_imp = go.Figure(go.Bar(y=imp_df["feature"], x=imp_df["xgb_importance_fold5"], orientation="h", marker_color=T["tinka_green"]))
        apply_tinka_plotly_layout(fig_imp, "Importancia Relativa (Gain)", "Feature Causal", height=360, show_legend=False, theme_mode=theme_mode)
        st.plotly_chart(fig_imp, use_container_width=True, config=PLOTLY_CONFIG)

    with col_next:
        next_df = sup["next_draw_predictions_df"].sort_values("bolilla")
        render_chart_header(
            "Probabilidades Calibradas para Próximo Sorteo Hipotético (#1356 · K=53)",
            f"Rango XGBoost: {sup['next_draw_prob_range_xgb_pct'][0]:.2f}% – {sup['next_draw_prob_range_xgb_pct'][1]:.2f}% (pegadas al teórico 11.32%).",
        )
        fig_nxt = go.Figure()
        fig_nxt.add_trace(go.Bar(x=next_df["bolilla"].astype(str), y=next_df["prob_xgb_pct"], name="XGBoost Calibrado (%)", marker_color=T["neutral_bar"]))
        fig_nxt.add_trace(go.Scatter(x=next_df["bolilla"].astype(str), y=next_df["prob_teorica_pct"], name="Azar Teórico 6/53 (11.32%)", mode="lines", line=dict(color=T["tinka_gold"], width=2.5, dash="dash")))
        apply_tinka_plotly_layout(fig_nxt, "Número de Bolilla (1 – 53)", "Probabilidad Predicha (%)", height=360, theme_mode=theme_mode)
        st.plotly_chart(fig_nxt, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    # Interactive Hyperparameter Bias-Variance Explorer (Fase 6B)
    st.markdown("### 🎛️ Explorador de Hiperparámetros y Compromiso Sesgo–Varianza (OOT 6/53)")
    t5_metrics = {
        "theoretical_bce_floor_6_53": t5["theoretical_bce_floor_6_53"],
        "curves": {k: v.to_dict(orient="records") for k, v in t5["curves"].items()},
    }
    render_pedagogy_card(build_dynamic_lesson("hiperparametros_sesgo_varianza", t5_metrics))

    curve_options = {
        "knn_n_neighbors": "KNN — n_neighbors (k = 5 → 250 | Overfitting extremo en k=5)",
        "rf_max_depth": "Random Forest — max_depth (1 → 12 | Memorización progresiva)",
        "xgb_n_estimators": "XGBoost — n_estimators (10 → 200 | Boosting secuencial)",
        "logreg_C": "Regresión Logística — C (0.001 → 50.0 | Regularización L2)",
    }
    sel_curve = st.selectbox(
        "Elige el Hiperparámetro a Inspeccionar",
        options=list(curve_options.keys()),
        format_func=lambda k: curve_options[k],
        key="hp_curve_selector",
    )
    cdf_hp = t5["curves"][sel_curve]
    render_chart_header(
        f"Curva Sesgo–Varianza: {curve_options[sel_curve]}",
        f"Train Log-Loss (Azul) vs Validation Log-Loss OOT 6/53 (Rojo Carmesí) frente al piso teórico BCE = {t5['theoretical_bce_floor_6_53']:.5f} (Oro).",
    )
    fig_hp = go.Figure()
    x_vals_hp = cdf_hp["valor"].astype(str) if sel_curve == "logreg_C" else cdf_hp["valor"]
    fig_hp.add_trace(go.Scatter(x=x_vals_hp, y=cdf_hp["train_log_loss"], mode="lines+markers", name="Train Log-Loss", line=dict(color=T["accent_blue"], width=2.6)))
    fig_hp.add_trace(go.Scatter(x=x_vals_hp, y=cdf_hp["val_log_loss"], mode="lines+markers", name="Val Log-Loss OOT (6/53)", line=dict(color=T["tinka_red"], width=2.8)))
    fig_hp.add_trace(go.Scatter(x=x_vals_hp, y=cdf_hp["piso_teorico"], mode="lines", name="Piso Teórico BCE (0.35317)", line=dict(color=T["tinka_gold"], width=2.3, dash="dash")))
    apply_tinka_plotly_layout(fig_hp, f"Valor de {sel_curve}", "Binary Cross-Entropy (Log-Loss ↓)", height=370, theme_mode=theme_mode)
    st.plotly_chart(fig_hp, use_container_width=True, config=PLOTLY_CONFIG)

    hp_disp = cdf_hp.rename(
        columns={"valor": "Valor Hiperparámetro", "train_log_loss": "Train Log-Loss", "val_log_loss": "Val Log-Loss (6/53)", "piso_teorico": "Piso Teórico BCE", "gap_overfitting": "Brecha (Val - Train)"}
    )
    render_centered_table(hp_disp, max_rows=10, highlight_cols=["Valor Hiperparámetro", "Val Log-Loss (6/53)"])
    render_table_legend({"Piso Teórico BCE": "0.35317 es la entropía binaria irreducible de p = 6/53; un Val Log-Loss mayor indica sobreajuste."})
    render_csv_download(hp_disp, f"curva_hiperparametro_{sel_curve}.csv", "⬇️ Descargar curva de hiperparámetro (.csv)", key="dl_s5_hp")


# ---------------------------------------------------------------------------
# SECTION 6: DEEP LEARNING REAL E INFERENCIA BAYESIANA
# ---------------------------------------------------------------------------

def render_section_6_dl_bayes() -> None:
    render_hero(
        title="Deep Learning Secuencial Real e Inferencia Bayesiana Conjugada",
        subtitle=(
            "Cero curvas simuladas y cero falacias heurísticas: 35 épocas reales de entrenamiento "
            "neuronal (MLP secuencial) y actualización analítica Beta-Binomial con Factor de Bayes Savage-Dickey."
        ),
        badges=["Módulo 3: Deep Learning & Bayes", "35 Épocas Reales", "Beta-Binomial Exacto"],
    )

    nn = ml_artifacts["track3_neural"]
    hist_df = nn["history_df"]

    st.markdown("### 🧠 Bloque A — Red Neuronal Secuencial Real (MLP 10×53 → 128 → 64 → 53)")
    render_pedagogy_card(build_dynamic_lesson("redes_neuronales_overfitting", nn))

    render_kpi_row([
        {"label": "Train Loss (Época 1 → 35)", "value": f"{nn['epoch1_train_loss']:.3f} → {nn['epoch_final_train_loss']:.3f}", "delta": "Memorización casi perfecta del pasado", "accent": "blue"},
        {"label": "Val Loss OOT 6/53 (Época 1 → 35)", "value": f"{nn['epoch1_val_loss']:.3f} → {nn['epoch_final_val_loss']:.3f}", "delta": "Divergencia severa (Overfitting puro)", "accent": "red"},
        {"label": "Piso Teórico Irreducible BCE", "value": f"{nn['theoretical_bce_floor_6_53']:.5f}", "delta": "H_bin(6/53) — techo del azar", "accent": "gold"},
        {"label": "Val ROC-AUC / Top-6 OOT", "value": f"{nn['val_roc_auc']:.4f}", "delta": f"Top-6: {nn['val_top6_hits_avg']:.3f} vs teórico {nn['val_top6_hits_teorico']:.3f}", "accent": "slate"},
    ])

    render_chart_header(
        "Anatomía Real del Overfitting: Train Loss vs Validation Loss (35 Épocas Reales)",
        "Entrenada con 1,253 ventanas pasadas (Sorteo ≤ 1279) y validada fuera de tiempo sobre los 76 sorteos 6/53.",
    )
    fig_nn = go.Figure()
    fig_nn.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["train_loss"], mode="lines+markers", name="Train Loss Real (Memorización)", line=dict(color=T["accent_blue"], width=2.5), marker=dict(size=5)))
    fig_nn.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines+markers", name="Validation Loss Real OOT (6/53)", line=dict(color=T["tinka_red"], width=2.8), marker=dict(size=5)))
    fig_nn.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["theoretical_bce_floor"], mode="lines", name="Piso Teórico BCE (6/53 = 0.3532)", line=dict(color=T["tinka_gold"], width=2.3, dash="dash")))
    apply_tinka_plotly_layout(fig_nn, "Época de Entrenamiento (1 – 35)", "Binary Cross-Entropy (Log-Loss)", height=400, theme_mode=theme_mode)
    st.plotly_chart(fig_nn, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown("---")
    st.markdown(f"### 🎯 Bloque B — Inferencia Bayesiana Conjugada Beta-Binomial ({scope_meta['label']})")
    kappa = st.slider(
        "Fuerza de Creencia Previa κ (sorteos equivalentes asignados al Prior uniforme 6/K)",
        min_value=10, max_value=200, value=50, step=10, key="bayes_kappa_slider",
    )
    bayes_res = compute_bayesian_cached(selected_scope, float(kappa), ASSET_CACHE_VERSION)
    render_pedagogy_card(build_dynamic_lesson("inferencia_bayesiana", bayes_res))

    btbl = bayes_res["table"].sort_values("bolilla").reset_index(drop=True)
    render_chart_header(
        f"Efecto Shrinkage Bayesiano (MLE vs Posterior con IC 95% · κ = {kappa})",
        f"El {bayes_res['pct_bolillas_ic95_cubre_teorico']:.1f}% de los IC 95% cubren 6/K; Factor de Bayes mediano BF_01 = {bayes_res['bf01_mediano']:.2f}.",
    )
    fig_b = go.Figure()
    fig_b.add_trace(go.Scatter(x=btbl["bolilla"].astype(str), y=btbl["empirical_mle_pct"], mode="markers", name="MLE Crudo (%)", marker=dict(color=T["neutral_muted"], size=6)))
    fig_b.add_trace(
        go.Scatter(
            x=btbl["bolilla"].astype(str), y=btbl["posterior_mean_pct"], mode="markers", name="Posterior Beta-Binomial (%)",
            marker=dict(color=T["tinka_green"], size=8),
            error_y=dict(
                type="data", symmetric=False,
                array=(btbl["ci95_high_pct"] - btbl["posterior_mean_pct"]).tolist(),
                arrayminus=(btbl["posterior_mean_pct"] - btbl["ci95_low_pct"]).tolist(),
                color=T["neutral_bar"], thickness=1.2, width=2,
            ),
        )
    )
    fig_b.add_trace(go.Scatter(x=btbl["bolilla"].astype(str), y=btbl["prior_prob_pct"], mode="lines", name="Prior Teórico Exacto (6/K)", line=dict(color=T["tinka_gold"], width=2.4, dash="dash")))
    apply_tinka_plotly_layout(fig_b, f"Número de Bolilla (1 – {scope_meta['k_max']})", "Probabilidad de Aparición (%)", height=410, theme_mode=theme_mode)
    st.plotly_chart(fig_b, use_container_width=True, config=PLOTLY_CONFIG)

    b_disp = bayes_res["table"].head(15)[
        ["bolilla", "apariciones", "sorteos_expuestos", "empirical_mle_pct", "posterior_mean_pct", "ci95_low_pct", "ci95_high_pct", "bayes_factor_h0_vs_h1", "ic95_cubre_teorico"]
    ].rename(
        columns={"bolilla": "Bolilla", "apariciones": "Aciertos", "sorteos_expuestos": "Expuestos", "empirical_mle_pct": "MLE (%)", "posterior_mean_pct": "Posterior (%)", "ci95_low_pct": "IC 95% Inf.", "ci95_high_pct": "IC 95% Sup.", "bayes_factor_h0_vs_h1": "BF_01", "ic95_cubre_teorico": "IC Cubre 6/K"}
    )
    render_centered_table(b_disp, max_rows=15, highlight_cols=["Bolilla", "Posterior (%)", "BF_01"])
    render_table_legend({"BF_01": "Factor de Bayes Savage-Dickey: valores > 1.0 respaldan activamente la equidad H0."})
    render_csv_download(bayes_res["table"], f"bayes_beta_binomial_{selected_scope}_k{kappa}.csv", "⬇️ Descargar tabla Bayesiana (.csv)", key="dl_s6_bayes")


# ---------------------------------------------------------------------------
# SECTION 7: SIMULADOR MONTE CARLO, KELLY, A/B TESTING Y AUDITOR DE BOLETO
# ---------------------------------------------------------------------------

def render_section_7_simulation() -> None:
    render_hero(
        title="Simulador Monte Carlo, Criterio de Kelly, A/B Testing y Auditor de Boleto",
        subtitle=(
            "Combinatoria exacta (6/53 + Boliyapa), premios oficiales en Soles (S/), simulación vectorizada "
            "hasta 100,000 sorteos, gestión óptima de capital (Kelly) y auditoría en vivo de tu combinación."
        ),
        badges=["Módulo 4: Simulación & Riesgo", "Régimen 6/53 · C(53,6) = 22.96M", "4 Herramientas"],
    )

    tab_aud, tab_comb, tab_mc, tab_ab = st.tabs([
        "🎟️ Auditor de Boleto (6/53)",
        "📐 Combinatoria y Múltiples",
        "🎲 Monte Carlo y Kelly",
        "⚖️ A/B Testing (4 Estrategias)",
    ])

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
                min_value=1_000_000.0, max_value=50_000_000.0, value=4_000_000.0, step=1_000_000.0,
                key="ticket_auditor_pozo",
            )

        if len(selected_balls) != 6:
            st.warning("Selecciona exactamente 6 bolillas distintas entre 1 y 53 para ejecutar la auditoría.")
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
            mean_post = float(b_tbl_53[b_tbl_53["bolilla"].isin(balls)]["posterior_mean_pct"].mean())
            odds_t = get_exact_odds_table(53, pozo_aud, OFFICIAL_SIMPLE_COST_PEN)

            render_kpi_row([
                {"label": "Suma & Percentil (6/53)", "value": f"{suma} (P{pct_suma:.0f})", "delta": f"{pares}P-{6-pares}I · {consec} consecutivos · Z={suma_z:+.2f}", "accent": "green"},
                {"label": "Score Isolation Forest", "value": f"{iso_score:+.4f}", "delta": "Atípica (Top 5%)" if is_anom else "Típica (Centro de campana)", "accent": "red" if is_anom else "slate"},
                {"label": "Máx. Aciertos en 1,355 Sorteos", "value": f"{max_h} aciertos", "delta": f"Sorteo #{int(best_row['Sorteo'])} ({best_row['Fecha'].strftime('%Y-%m-%d')})", "accent": "gold"},
                {"label": "Probabilidad Pozo & Bayes", "value": "1 en 22.96M", "delta": f"Bayes medio {mean_post:.2f}% · ROI {odds_t['roi_esperado_pct']:.2f}%", "accent": "red"},
            ])

            hist_summary_df = pd.DataFrame([
                {"Categoría Histórica (1,355 sorteos)": "6 Aciertos (Pozo)", "Veces Ocurridas": int(np.sum(matches == 6))},
                {"Categoría Histórica (1,355 sorteos)": "5 Aciertos", "Veces Ocurridas": int(np.sum(matches == 5))},
                {"Categoría Histórica (1,355 sorteos)": "4 Aciertos", "Veces Ocurridas": int(np.sum(matches == 4))},
                {"Categoría Histórica (1,355 sorteos)": "3 Aciertos", "Veces Ocurridas": int(np.sum(matches == 3))},
            ])
            render_centered_table(hist_summary_df, max_rows=6, highlight_cols=["Veces Ocurridas"])
            render_table_legend({"Veces Ocurridas": "Conteo exacto contra los 1,355 sorteos históricos únicos (1994–Nov 2026)."})
            render_csv_download(hist_summary_df, "auditoria_boleto_historial.csv", "⬇️ Descargar auditoría (.csv)", key="dl_s7_ticket")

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
            {"label": f"Jugada Múltiple ({n_mult} números)", "value": f"{mult_c['jugadas_simples_equivalentes']:,} jugadas", "delta": f"Costo total: S/ {mult_c['costo_total_soles']:,.2f}", "accent": "green"},
            {"label": "Prob. Ganar Algún Premio", "value": f"{mult_c['prob_ganar_algun_premio_pct']:.2f}%", "delta": f"Simple (6 nums): {odds_c['prob_ganar_algun_premio_pct']:.2f}%", "accent": "gold"},
            {"label": "Valor Esperado Bruto (EV)", "value": f"S/ {mult_c['valor_esperado_bruto']:,.2f}", "delta": f"Ganancia neta esp.: S/ {mult_c['ganancia_neta_esperada']:+,.2f}", "accent": "slate"},
            {"label": "ROI Esperado (Invariante)", "value": f"{mult_c['roi_esperado_pct']:.2f}%", "delta": f"Idéntico al simple ({odds_c['roi_esperado_pct']:.2f}%)", "accent": "red"},
        ])

        odds_disp = odds_c["odds_table"][["categoria", "odds_1_en_n", "probabilidad_pct", "premio_soles", "aporte_ev_soles"]].rename(
            columns={"categoria": "Categoría de Premio", "odds_1_en_n": "Prob. (1 en N)", "probabilidad_pct": "Prob. (%)", "premio_soles": "Premio (S/)", "aporte_ev_soles": "Aporte al EV (S/)"}
        )
        render_centered_table(odds_disp, max_rows=12, highlight_cols=["Categoría de Premio", "Aporte al EV (S/)"])
        render_table_legend({"Prob. (1 en N)": "Cálculo exacto Hipergeométrico + Boliyapa condicional en 6/53 (suma = 100%)."})
        render_csv_download(odds_disp, "combinatoria_exacta_6_53.csv", "⬇️ Descargar tabla combinatoria (.csv)", key="dl_s7_odds")

    with tab_mc:
        c_mc1, c_mc2 = st.columns(2)
        with c_mc1:
            n_mc_draws = st.select_slider("Número de Sorteos Simulados (Monte Carlo)", options=[1_000, 5_000, 10_000, 25_000, 50_000, 100_000], value=100_000, key="mc_draws_slider")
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
        fig_mc.add_trace(go.Scatter(x=traj_df["sorteo_sim"], y=traj_df["roi_acumulado_pct"], mode="lines", name="ROI Simulado (%)", line=dict(color=T["accent_blue"], width=2.3)))
        fig_mc.add_hline(y=mc_res["roi_teorico_pct"], line_dash="dash", line_color=T["tinka_gold"], annotation_text=f"ROI Teórico ({mc_res['roi_teorico_pct']:.2f}%)")
        apply_tinka_plotly_layout(fig_mc, "Sorteos Simulados Acumulados", "ROI Acumulado (%)", height=350, theme_mode=theme_mode)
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
            "Kelly Óptimo (0% banca)": T["tinka_green"],
            "Apuesta Conservadora (1% banca)": T["tinka_gold"],
            "Apuesta Agresiva (5% banca)": T["tinka_red"],
        }
        for pol_name, tdf in kelly_res["trajectories"].items():
            fig_k.add_trace(go.Scatter(x=tdf["paso"], y=tdf["mediana"], mode="lines", name=pol_name, line=dict(color=pol_colors.get(pol_name, T["neutral_bar"]), width=2.6)))
        apply_tinka_plotly_layout(fig_k, "Sorteos Consecutivos (0 – 500)", "Capital Mediano de Banca (S/)", height=350, theme_mode=theme_mode)
        st.plotly_chart(fig_k, use_container_width=True, config=PLOTLY_CONFIG)

        pol_disp = kelly_res["policies_df"].rename(
            columns={"politica": "Política de Banca", "fraccion_apostada_pct": "Apuesta (%)", "capital_mediano_final": "Capital Mediano Final (S/)", "tasa_ruina_pct": "Tasa de Ruina (%)", "drawdown_max_mediano_pct": "Drawdown Máx. (%)"}
        )[["Política de Banca", "Apuesta (%)", "Capital Mediano Final (S/)", "Tasa de Ruina (%)", "Drawdown Máx. (%)"]]
        render_centered_table(pol_disp, max_rows=5, highlight_cols=["Política de Banca", "Tasa de Ruina (%)"])
        render_table_legend({"Tasa de Ruina (%)": "Porcentaje de trayectorias que caen por debajo de S/ 5.00."})
        render_csv_download(pol_disp, "criterio_kelly_politicas.csv", "⬇️ Descargar simulación Kelly (.csv)", key="dl_s7_kelly")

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
            f"Las 4 estrategias convergen al teórico exacto 6×(6/53) = {ab_res['aciertos_teorico_esperado']:.4f} aciertos por sorteo.",
        )
        fig_ab = go.Figure()
        ab_colors = [T["tinka_green"], T["tinka_gold"], T["tinka_red"], T["accent_blue"]]
        for idx_c, col in enumerate([c for c in cdf_ab.columns if c != "sorteo"]):
            fig_ab.add_trace(go.Scatter(x=cdf_ab["sorteo"], y=cdf_ab[col], mode="lines", name=col, line=dict(color=ab_colors[idx_c % 4], width=2.1)))
        fig_ab.add_hline(y=ab_res["aciertos_teorico_esperado"], line_dash="dash", line_color=T["neutral_bar"], annotation_text="Teórico (0.6792)")
        apply_tinka_plotly_layout(fig_ab, "Sorteo Simulado (1 – 500)", "Aciertos Acumulados Promedio", height=370, theme_mode=theme_mode)
        st.plotly_chart(fig_ab, use_container_width=True, config=PLOTLY_CONFIG)

        ab_disp = ab_res["summary_df"].rename(
            columns={"estrategia": "Estrategia Evaluada", "jugada_ejemplo": "Números", "aciertos_promedio": "Aciertos Prom.", "roi_medio_pct": "ROI Medio (%)", "p_valor_welch_hits": "p-valor Welch", "p_valor_mannwhitney_roi": "p-valor Mann-Whitney", "tasa_falsos_positivos_5pct": "Tasa FP (%)"}
        )[["Estrategia Evaluada", "Números", "Aciertos Prom.", "ROI Medio (%)", "p-valor Welch", "p-valor Mann-Whitney", "Tasa FP (%)"]]
        render_centered_table(ab_disp, max_rows=6, highlight_cols=["Estrategia Evaluada", "p-valor Welch"])
        render_table_legend({"p-valor Welch / Mann-Whitney": "Contraste frente al Grupo A (Aleatorio Puro) en 200 réplicas; p > 0.05 confirma empate estadístico."})
        render_csv_download(ab_disp, "ab_testing_estrategias_6_53.csv", "⬇️ Descargar A/B Testing (.csv)", key="dl_s7_ab")


# ---------------------------------------------------------------------------
# SECTION 8: SÍNTESIS INTEGRAL — CONCLUSIONES DE TODO EL ESTUDIO
# ---------------------------------------------------------------------------

def render_section_8_synthesis() -> None:
    render_hero(
        title="Síntesis Integral: Conclusiones Científicas de 32 Años de Datos (1994 – Nov 2026)",
        subtitle=(
            "Integración ejecutiva de las 8 capas de evidencia del proyecto —desde estadística descriptiva "
            "hasta Deep Learning y simulación de riesgo— traduciendo cada métrica técnica a lenguaje claro "
            "para responder mitos comunes y mostrar el valor real del rigor en Ciencia de Datos."
        ),
        badges=["Cierre Científico", "8 Capas de Evidencia", "5 Mitos Refutados", "Comparativa vs Azar"],
    )

    audit_53 = compute_scope_audit_cached("REGIMEN_5_6_53", ASSET_CACHE_VERSION)
    audit_all = compute_scope_audit_cached("ALL", ASSET_CACHE_VERSION)
    ab_res = compute_ab_test_cached(ASSET_CACHE_VERSION)
    bayes_53 = compute_bayesian_cached("REGIMEN_5_6_53", 50.0, ASSET_CACHE_VERSION)
    odds_53 = get_exact_odds_table(
        universo_k=DEFAULT_UNIVERSO_K,
        pozo_millonario=DEFAULT_JACKPOT_PEN,
        costo_jugada=OFFICIAL_SIMPLE_COST_PEN,
    )

    unsup = ml_artifacts["track1_unsupervised"]
    km = unsup["pca_kmeans"]
    db = unsup["dbscan"]
    sup_wf = ml_artifacts["track2_supervised"]["summary_walkforward_df"]
    sup_f5 = ml_artifacts["track2_supervised"]["fold5_vigente_df"]
    ext_df = ml_artifacts["track5_hyperparameters"]["extended_benchmark_df"]
    nn = ml_artifacts["track3_neural"]

    top_gap_53 = audit_53["rezagos_falacia_jugador"]["gaps_df"].iloc[0]
    corr_all = audit_all["rezagos_falacia_jugador"]["correlacion_rezago_vs_siguiente"]
    p_corr_all = audit_all["rezagos_falacia_jugador"]["p_valor_correlacion"]
    ab_sum = ab_res["summary_df"].set_index("estrategia")
    hits_ctrl = float(ab_sum.loc["Grupo A (Control): Aleatorio Puro", "aciertos_promedio"])
    hits_hot = float(ab_sum.loc["Grupo B: Top-6 Calientes (6/53)", "aciertos_promedio"])
    p_hot = float(ab_sum.loc["Grupo B: Top-6 Calientes (6/53)", "p_valor_welch_hits"])

    # Bloque A — Tabla Maestra de Evidencia (8 Etapas)
    st.markdown("### 📋 Bloque A — Tabla Maestra de Evidencia (De lo Descriptivo al Deep Learning)")
    master_df = pd.DataFrame([
        {
            "Etapa / Paradigma": "1. Estadística Descriptiva",
            "Herramienta Matemática (con definición simple)": "Exposición exacta, TLC con FPC (campana ajustada sin reemplazo) e Hipergeométrica (probabilidad de pares/impares sin devolver bolillas)",
            "Resultado Real Obtenido (Corte Nov 2026)": f"1,355 sorteos en 5 eras (6/36 → 6/53); suma media 6/53 = {audit_53['suma_campana']['media_obs']:.2f} vs teórico {audit_53['suma_campana']['media_teorica']:.2f}",
            "¿Qué significa en lenguaje sencillo?": "La distribución de sumas, pares/impares y consecutivos calza exactamente con un bolillero físico equilibrado.",
            "Veredicto": "Equilibrio Confirmado",
        },
        {
            "Etapa / Paradigma": "2. Pruebas de Uniformidad χ² y Fisher",
            "Herramienta Matemática (con definición simple)": "Chi-Cuadrado (mide si unas bolillas salen más de lo esperado), Combinación de Fisher (une 4 eras) y 12 Pruebas (t, ANOVA, Kruskal, Levene)",
            "Resultado Real Obtenido (Corte Nov 2026)": f"χ² 6/53 p = {audit_53['chi_cuadrado']['p_value']:.4f} | Fisher ALL p = {audit_all['chi_cuadrado']['p_value']:.4f} | Miércoles vs Domingo p = 0.3937",
            "¿Qué significa en lenguaje sencillo?": "El Valor p (probabilidad de ver estas diferencias solo por azar) es alto: ninguna bolilla ni día de sorteo tiene ventaja.",
            "Veredicto": "Sin Sesgo de Uniformidad",
        },
        {
            "Etapa / Paradigma": "3. Independencia Temporal y Rezagos",
            "Herramienta Matemática (con definición simple)": "Wald-Wolfowitz (rachas), Ljung-Box (autocorrelación serial), Entropía de Shannon (desorden máximo) y análisis causal de rezagos (gaps)",
            "Resultado Real Obtenido (Corte Nov 2026)": f"Entropía 6/53 = {audit_53['entropia_shannon']['eficiencia_entropica_pct']:.2f}% (ALL {audit_all['entropia_shannon']['eficiencia_entropica_pct']:.2f}%) | Ljung-Box p = {audit_53['rachas_autocorrelacion']['lb_pvalue']:.4f} | Correlación rezago r = {corr_all:+.5f}",
            "¿Qué significa en lenguaje sencillo?": "El bolillero no tiene memoria: saber qué salió la semana pasada o cuánto atraso lleva un número aporta cero información.",
            "Veredicto": "Ruido Blanco Sin Memoria",
        },
        {
            "Etapa / Paradigma": "4. Clustering K-Means y DBSCAN",
            "Herramienta Matemática (con definición simple)": "PCA 2D (proyección geométrica), K-Means (partición esférica), DBSCAN (agrupamiento por densidad) e Isolation Forest (detector de rarezas)",
            "Resultado Real Obtenido (Corte Nov 2026)": f"K-Means Silhouette = {km['silhouette_score']:.4f} | DBSCAN: {db['pct_core_points']:.2f}% núcleo, {db['pct_noise_points']:.2f}% ruido (55 sorteos, incl. #602)",
            "¿Qué significa en lenguaje sencillo?": "Los sorteos forman una sola nube continua sin 'clústeres secretos'; solo existen combinaciones extremas aisladas por azar.",
            "Veredicto": "Sin Patrones Ocultos",
        },
        {
            "Etapa / Paradigma": "5. ML Supervisado Walk-Forward",
            "Herramienta Matemática (con definición simple)": "Validación Walk-Forward (entrenar en pasado y probar en futuro sin fuga), Log-Loss (error probabilístico) y ROC-AUC (capacidad de separar aciertos)",
            "Resultado Real Obtenido (Corte Nov 2026)": f"5 Folds WF: Modelo Nulo Log-Loss = 0.37485 vence a LogReg (0.37507), RF (0.37525) y XGBoost (0.37517); ROC-AUC ≈ 0.50",
            "¿Qué significa en lenguaje sencillo?": "Sin Data Leakage (fuga del futuro), ningún algoritmo tabular supera a predecir siempre la probabilidad plana 6/K.",
            "Veredicto": "Nulo Teórico Invicto",
        },
        {
            "Etapa / Paradigma": "6. Red Neuronal Secuencial (35 Épocas)",
            "Herramienta Matemática (con definición simple)": "MLP Secuencial (red neuronal con ventana de 10 sorteos) medida contra el piso teórico BCE (entropía binaria irreducible)",
            "Resultado Real Obtenido (Corte Nov 2026)": f"Época 35: Train Loss = {nn['epoch_final_train_loss']:.4f} vs Val Loss OOT = {nn['epoch_final_val_loss']:.4f} (>4× peor que piso {nn['theoretical_bce_floor_6_53']:.4f})",
            "¿Qué significa en lenguaje sencillo?": "La red aprende de memoria el pasado (Overfitting o sobreajuste), pero al enfrentarse a sorteos nuevos falla peor que lanzar una moneda.",
            "Veredicto": "Overfitting Empírico",
        },
        {
            "Etapa / Paradigma": "7. Inferencia Bayesiana Beta-Binomial",
            "Herramienta Matemática (con definición simple)": "Actualización Bayesiana Conjugada (combina creencia inicial con datos reales) y Factor de Bayes BF_01 (evidencia a favor de la equidad)",
            "Resultado Real Obtenido (Corte Nov 2026)": f"6/53 (κ=50): 100% de intervalos creíbles al 95% cubren 11.32% | BF_01 mediano = {bayes_53['bf01_mediano']:.2f} (ALL: 3.35)",
            "¿Qué significa en lenguaje sencillo?": "La evidencia estadística respalda activamente que todas las bolillas tienen la misma probabilidad real de salir (6/53).",
            "Veredicto": "Evidencia a Favor de H0",
        },
        {
            "Etapa / Paradigma": "8. Monte Carlo, Kelly y A/B Testing",
            "Herramienta Matemática (con definición simple)": "Combinatoria exacta 6/53, Monte Carlo (miles de simulaciones), Criterio de Kelly (fracción óptima a apostar) y A/B Testing (experimento controlado)",
            "Resultado Real Obtenido (Corte Nov 2026)": f"EV bruto = S/ {odds_53['valor_esperado_bruto']:.2f} | ROI = {odds_53['roi_esperado_pct']:.2f}% | Kelly f* = 0.0% | A/B p > 0.39 en todas las estrategias",
            "¿Qué significa en lenguaje sencillo?": "Por cada S/ 5 apostados se recuperan en promedio S/ 0.56; ninguna táctica de selección cambia el retorno negativo.",
            "Veredicto": "Kelly = 0% (No Apostar)",
        },
    ])
    render_centered_table(master_df, max_rows=10, highlight_cols=["Etapa / Paradigma", "Veredicto"])
    render_table_legend({
        "Filosofía Honestidad Brutal": "Las 8 capas independientes convergen a la misma conclusión científica: La Tinka es un proceso estocástico justo e impredecible.",
    })
    render_csv_download(master_df, "sintesis_maestra_8_etapas_tinka.csv", "⬇️ Descargar tabla maestra de evidencia (.csv)", key="dl_s8_master")

    st.markdown("---")
    # Bloque B — Mito vs. Realidad (5 Preguntas Frecuentes)
    st.markdown("### 💡 Bloque B — Mito vs. Realidad: 5 Preguntas Frecuentes Respondidas con Datos")
    render_myth_reality_cards([
        {
            "badge": "Mito #1",
            "question": "¿Conviene jugar las bolillas que más salen ('números calientes')?",
            "reality_tag": "Refutado por A/B Testing:",
            "answer": (
                f"Al simular 500 sorteos replicados 200 veces (A/B Testing: experimento controlado "
                f"contra un grupo de control), elegir el Top-6 de bolillas 'calientes' obtuvo {hits_hot:.4f} "
                f"aciertos promedio por sorteo frente a {hits_ctrl:.4f} del azar puro (Valor p = {p_hot:.4f}, "
                f"empate estadístico total). Las rachas pasadas son ruido muestral, no una ventaja futura."
            ),
        },
        {
            "badge": "Mito #2",
            "question": f"¿Si una bolilla lleva {int(top_gap_53['rezago_actual'])} sorteos sin salir (como la #{int(top_gap_53['bolilla'])} en 6/53), ya 'le toca' salir?",
            "reality_tag": "Refutado (Falacia del Jugador):",
            "answer": (
                f"Creer que el azar 'compensa' los atrasos se llama Falacia del Jugador (confundir "
                f"promedios de largo plazo con memoria física). Sobre 62,414 pares históricos reales "
                f"antes de cada sorteo, la correlación entre el atraso previo y salir en el sorteo "
                f"siguiente es r = {corr_all:+.5f} (Valor p = {p_corr_all:.4f}): exactamente cero. "
                f"La bolilla #{int(top_gap_53['bolilla'])} sigue teniendo el mismo 11.32% (6/53) que cualquier otra."
            ),
        },
        {
            "badge": "Mito #3",
            "question": "¿Una Inteligencia Artificial o Red Neuronal puede encontrar patrones ocultos en los sorteos?",
            "reality_tag": "Refutado por Walk-Forward y Deep Learning Real:",
            "answer": (
                f"Evaluamos 9 familias de algoritmos con validación temporal Walk-Forward (probar "
                f"estrictamente en el futuro para evitar Data Leakage o fuga de datos) y una red "
                f"neuronal real de {nn['n_epochs']} épocas. Cuando no existe señal causal en los datos, "
                f"aumentar la complejidad del modelo solo produce Overfitting (memorización de ruido): "
                f"su error en entrenamiento cae a {nn['epoch_final_train_loss']:.4f}, pero su error real "
                f"en sorteos nuevos explota a {nn['epoch_final_val_loss']:.4f}."
            ),
        },
        {
            "badge": "Mito #4",
            "question": "¿Comprar jugadas múltiples (8, 10 o 12 números) mejora la rentabilidad?",
            "reality_tag": "Refutado por Combinatoria Exacta:",
            "answer": (
                f"Una jugada múltiple equivale a comprar simultáneamente C(m, 6) boletos simples "
                f"(por ejemplo, 28 boletos con 8 números o 210 boletos con 10 números). Aunque aumenta "
                f"la probabilidad de cobrar premios menores en cascada, multiplica el costo y el valor "
                f"esperado en la misma proporción exacta, manteniendo el ROI Esperado (retorno promedio "
                f"por sol apostado) idéntico en {odds_53['roi_esperado_pct']:.2f}%."
            ),
        },
        {
            "badge": "Valor Profesional",
            "badge_style": "gold",
            "question": "¿Para qué sirve entonces aplicar Data Science y Machine Learning a La Tinka?",
            "reality_tag": "Transferencia Directa al Negocio:",
            "answer": (
                "En industria, la mitad del éxito en Ciencia de Datos consiste en saber cuándo NO "
                "existe señal antes de quemar presupuesto en modelos complejos. Este proyecto demuestra "
                "cómo auditar integridad estadística, blindar pipelines contra Data Leakage (fuga de "
                "datos del futuro al pasado), diagnosticar Overfitting (sobreajuste), calibrar "
                "incertidumbre bayesiana y cuantificar riesgo financiero (Criterio de Kelly y Monte Carlo) "
                "antes de asignar capital."
            ),
        },
    ])

    st.markdown("---")
    # Bloque C — Gráfico Resumen Comparativo (ROC-AUC y Aciertos Top-6 vs Azar)
    st.markdown("### 📊 Bloque C — Rendimiento Predictivo Real vs. Azar Teórico (`6/53`)")

    wf_idx = sup_wf.set_index("modelo")
    f5_idx = sup_f5.set_index("modelo")
    ext_idx = ext_df.set_index("modelo")

    auc_df = pd.DataFrame([
        {"Modelo": "Azar Teórico (6/53)", "ROC_AUC": 0.50000, "Origen": "Línea base teórica", "Color": T["tinka_gold"]},
        {"Modelo": "Regresión Logística", "ROC_AUC": float(wf_idx.loc["Regresión Logística (L2)", "roc_auc"]), "Origen": "Walk-Forward 5 Folds", "Color": T["neutral_bar"]},
        {"Modelo": "Random Forest", "ROC_AUC": float(wf_idx.loc["Random Forest (depth=4)", "roc_auc"]), "Origen": "Walk-Forward 5 Folds", "Color": T["neutral_bar"]},
        {"Modelo": "XGBoost Classifier", "ROC_AUC": float(wf_idx.loc["XGBoost Classifier", "roc_auc"]), "Origen": "Walk-Forward 5 Folds", "Color": T["accent_blue"]},
        {"Modelo": "SVM RBF Calibrado", "ROC_AUC": float(ext_idx.loc["SVM RBF Calibrado (C=1.0)", "roc_auc"]), "Origen": "OOT 6/53 (76 sorteos)", "Color": T["neutral_bar"]},
        {"Modelo": "Red Neuronal (35 ép.)", "ROC_AUC": float(nn["val_roc_auc"]), "Origen": "OOT 6/53 (76 sorteos)", "Color": T["tinka_red"]},
    ])

    hits_df = pd.DataFrame([
        {"Estrategia": "Azar Teórico (6/53)", "Aciertos_Top6": float(ab_res["aciertos_teorico_esperado"]), "Grupo": "Base Teórica", "Color": T["tinka_gold"]},
        {"Estrategia": "A/B: Aleatorio Puro", "Aciertos_Top6": float(ab_sum.loc["Grupo A (Control): Aleatorio Puro", "aciertos_promedio"]), "Grupo": "A/B (500×200)", "Color": T["tinka_green"]},
        {"Estrategia": "A/B: Top-6 Calientes", "Aciertos_Top6": float(ab_sum.loc["Grupo B: Top-6 Calientes (6/53)", "aciertos_promedio"]), "Grupo": "A/B (500×200)", "Color": T["tinka_green"]},
        {"Estrategia": "A/B: Top-6 Rezagadas", "Aciertos_Top6": float(ab_sum.loc["Grupo C: Top-6 Rezagadas (Falacia Jugador)", "aciertos_promedio"]), "Grupo": "A/B (500×200)", "Color": T["tinka_green"]},
        {"Estrategia": "A/B: Top-6 ML/Bayes", "Aciertos_Top6": float(ab_sum.loc["Grupo D: Top-6 Probabilidad ML/Bayes", "aciertos_promedio"]), "Grupo": "A/B (500×200)", "Color": T["tinka_green"]},
        {"Estrategia": "SVM RBF (OOT 6/53)", "Aciertos_Top6": float(ext_idx.loc["SVM RBF Calibrado (C=1.0)", "top6_hits_avg"]), "Grupo": "ML OOT (n=76)", "Color": T["neutral_bar"]},
        {"Estrategia": "Reg. Logística (OOT)", "Aciertos_Top6": float(f5_idx.loc["Regresión Logística (L2)", "top6_hits_avg"]), "Grupo": "ML OOT (n=76)", "Color": T["neutral_bar"]},
        {"Estrategia": "Red Neuronal (35 ép.)", "Aciertos_Top6": float(nn["val_top6_hits_avg"]), "Grupo": "DL OOT (n=76)", "Color": T["tinka_red"]},
        {"Estrategia": "Random Forest (OOT)", "Aciertos_Top6": float(f5_idx.loc["Random Forest (depth=4)", "top6_hits_avg"]), "Grupo": "ML OOT (n=76)", "Color": T["accent_blue"]},
        {"Estrategia": "XGBoost (OOT 6/53)", "Aciertos_Top6": float(f5_idx.loc["XGBoost Classifier", "top6_hits_avg"]), "Grupo": "ML OOT (n=76)", "Color": T["accent_blue"]},
    ])

    col_auc, col_hits = st.columns(2)
    with col_auc:
        render_chart_header(
            "Capacidad Discriminativa (ROC-AUC vs. Línea Base 0.50 = Azar Puro)",
            "Un modelo útil en negocio busca ROC-AUC > 0.70–0.80; todos los algoritmos en La Tinka quedan pegados a 0.50.",
        )
        fig_auc = go.Figure(
            go.Bar(
                x=auc_df["Modelo"],
                y=auc_df["ROC_AUC"],
                marker_color=auc_df["Color"],
                text=[f"{v:.4f}" for v in auc_df["ROC_AUC"]],
                textposition="outside",
                customdata=auc_df["Origen"],
                hovertemplate="<b>%{x}</b><br>ROC-AUC: %{y:.4f}<br>Evaluación: %{customdata}<extra></extra>",
            )
        )
        fig_auc.add_hline(y=0.50, line_dash="dash", line_color=T["tinka_gold"], line_width=2.2, annotation_text="Azar Puro (0.50)")
        apply_tinka_plotly_layout(fig_auc, "Modelo Evaluado", "ROC-AUC (0.50 = Azar)", height=390, show_legend=False, theme_mode=theme_mode)
        fig_auc.update_yaxes(range=[0.0, 0.75])
        st.plotly_chart(fig_auc, use_container_width=True, config=PLOTLY_CONFIG)

    with col_hits:
        render_chart_header(
            "Aciertos Promedio Top-6 por Sorteo (Modelos y 4 Estrategias A/B vs. 0.679)",
            "Sobre 6 bolillas posibles (se premia desde 3 aciertos), todas las tácticas rondan ~0.68 aciertos por sorteo.",
        )
        fig_hits = go.Figure(
            go.Bar(
                x=hits_df["Estrategia"],
                y=hits_df["Aciertos_Top6"],
                marker_color=hits_df["Color"],
                text=[f"{v:.3f}" for v in hits_df["Aciertos_Top6"]],
                textposition="outside",
                customdata=hits_df["Grupo"],
                hovertemplate="<b>%{x}</b><br>Aciertos prom.: %{y:.4f}<br>Evaluación: %{customdata}<extra></extra>",
            )
        )
        fig_hits.add_hline(
            y=float(ab_res["aciertos_teorico_esperado"]),
            line_dash="dash",
            line_color=T["tinka_gold"],
            line_width=2.2,
            annotation_text="Teórico 6/53 (0.679)",
        )
        apply_tinka_plotly_layout(fig_hits, "Modelo o Estrategia A/B", "Aciertos Promedio (de 6)", height=390, show_legend=False, theme_mode=theme_mode)
        fig_hits.update_yaxes(range=[0.0, 1.45])
        fig_hits.update_xaxes(tickangle=-28)
        st.plotly_chart(fig_hits, use_container_width=True, config=PLOTLY_CONFIG)

    comp_export = hits_df[["Estrategia", "Grupo", "Aciertos_Top6"]].rename(
        columns={"Estrategia": "Modelo / Estrategia", "Grupo": "Protocolo de Evaluación", "Aciertos_Top6": "Aciertos Top-6 Prom."}
    )
    render_table_legend({
        "Lectura Honesta": "En muestras cortas (n=76 sorteos de 6/53) existen oscilaciones aleatorias (±0.10–0.25 aciertos), pero ningún modelo vence al azar en Log-Loss ni en 200 réplicas A/B de 500 sorteos.",
    })
    render_csv_download(comp_export, "comparativa_final_modelos_vs_azar.csv", "⬇️ Descargar comparativa final (.csv)", key="dl_s8_comp")


# ---------------------------------------------------------------------------
# SECTION 9: ARQUITECTURA, MODEL CARDS Y API REST
# ---------------------------------------------------------------------------

def render_section_9_architecture() -> None:
    render_hero(
        title="Arquitectura de Ingeniería, Model Cards y API REST (FastAPI)",
        subtitle=(
            "Plataforma modular desacoplada (< 0.25 MB de artefactos desplegables), con validación "
            "automatizada de datos, invarianza causal verificada, tema dual La Tinka y microservicio FastAPI."
        ),
        badges=["Arquitectura Modular", "FastAPI + Pydantic v2", "Pytest + AppTest Dual"],
    )

    data_kb = sum(p.stat().st_size for p in (ROOT_DIR / "data" / "processed").glob("*.parquet")) / 1024.0
    model_kb = ARTIFACTS_PATH.stat().st_size / 1024.0
    render_kpi_row([
        {"label": "Parquets Maestros (data/processed)", "value": f"{data_kb:.2f} KB", "delta": "1,355 sorteos · 8,130 extracciones", "accent": "green"},
        {"label": "Artefactos ML/DL/Bayes (models/)", "value": f"{model_kb:.2f} KB", "delta": f"Total Cloud: {data_kb + model_kb:.2f} KB (límite 100 MB)", "accent": "gold"},
        {"label": "Lecciones Pedagógicas + Academia", "value": "19 / 19", "delta": "+ 12 pruebas · 12 ecuaciones · 15 métricas", "accent": "blue"},
        {"label": "Endpoints FastAPI Activos", "value": "4 REST", "delta": "/health · /regimes · /audit-ticket · /simulate", "accent": "green"},
    ])

    arch_df = pd.DataFrame([
        {"Capa": "1. Ingesta & ETL", "Módulo": "src/ingestion/build_tinka_dataset.py", "Responsabilidad": "Deduplicación determinista (2,637→1,355), 5 regímenes y assertions hacia Parquet."},
        {"Capa": "2. Features & Exposición", "Módulo": "src/features/regime_selector.py · ml_features.py", "Responsabilidad": "Exposición exacta multi-régimen y 13 features causales (0.0 data leakage)."},
        {"Capa": "3. Estadística & ML/DL", "Módulo": "src/models/statistical_audit.py · ml_laboratory.py", "Responsabilidad": "12 pruebas estadísticas, Chi²/Fisher, K-Means/DBSCAN, Walk-Forward, 4 curvas hiperparámetros, MLP y Bayes."},
        {"Capa": "4. Simulación & Riesgo", "Módulo": "src/simulation/monte_carlo_risk.py", "Responsabilidad": "Combinatoria exacta 6/53, cascada múltiple, Monte Carlo 100k, Kelly exacto y A/B Testing."},
        {"Capa": "5. Academia & UI Dual", "Módulo": "src/utils/pedagogy_registry.py · app/streamlit_app.py", "Responsabilidad": "DATA_SCIENCE_ACADEMY, 19 fichas dinámicas, tema dual Claro/Oscuro La Tinka y caché versionado."},
        {"Capa": "6. Servicio API REST", "Módulo": "api/main.py", "Responsabilidad": "Microservicio FastAPI + Pydantic v2 conectado en vivo a Isolation Forest, Bayes y Monte Carlo."},
    ])
    render_centered_table(arch_df, max_rows=10, highlight_cols=["Capa", "Módulo"])
    render_table_legend({"Desacoplamiento": "Ningún módulo de src/ ni api/ importa streamlit; toda la lógica es reutilizable y testeable vía pytest."})
    render_csv_download(arch_df, "tinka_arquitectura_capas.csv", "⬇️ Descargar arquitectura (.csv)", key="dl_s8_arch")

    st.markdown("### 🔌 Endpoints REST en FastAPI (`uvicorn api.main:app --reload`)")
    endpoints_df = pd.DataFrame([
        {"Método": "GET", "Endpoint": "/health", "Descripción": "Estado del servicio, corte de datos (2026-11-29, Sorteo 1355) y régimen vigente 6/53."},
        {"Método": "GET", "Endpoint": "/api/v1/regimes", "Descripción": "Resumen cuantitativo de los 5 regímenes históricos (6/36 a 6/53)."},
        {"Método": "POST", "Endpoint": "/api/v1/audit-ticket", "Descripción": "Audita 6 bolillas únicas [1..53] con Isolation Forest, historial de 1,355 sorteos, Bayes y EV."},
        {"Método": "POST", "Endpoint": "/api/v1/simulate", "Descripción": "Ejecuta Monte Carlo vectorizado (100–200,000 sorteos, 6–15 bolillas) + veredicto Kelly."},
    ])
    render_centered_table(endpoints_df, max_rows=6, highlight_cols=["Método", "Endpoint"])
    render_table_legend({"Validación Pydantic v2": "Rechaza automáticamente con HTTP 422 jugadas con bolillas repetidas, longitud ≠ 6 o valores > 53."})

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
    SECTIONS[1]: render_section_2_academy,
    SECTIONS[2]: render_section_3_descriptive,
    SECTIONS[3]: render_section_4_inference,
    SECTIONS[4]: render_section_5_ml,
    SECTIONS[5]: render_section_6_dl_bayes,
    SECTIONS[6]: render_section_7_simulation,
    SECTIONS[7]: render_section_8_synthesis,
    SECTIONS[8]: render_section_9_architecture,
}

SECTION_HANDLERS[selected_section]()
