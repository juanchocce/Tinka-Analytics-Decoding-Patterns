"""Automated UI Regression Gate (Streamlit AppTest Dual-Theme 9 Sections) & Hygiene Tests."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.utils.pedagogy_registry import PEDAGOGY_CATALOG


ROOT_DIR = Path(__file__).resolve().parents[1]
APP_FILE = ROOT_DIR / "app" / "streamlit_app.py"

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


def _assert_no_escaped_html(at: AppTest, context_label: str) -> None:
    """Verify no markdown element contains escaped HTML tags or indented code-block HTML."""
    for md in at.markdown:
        val = str(md.value)
        assert "&lt;div" not in val, f"HTML escapado (&lt;div) en {context_label}"
        assert "&lt;table" not in val, f"HTML escapado (&lt;table) en {context_label}"
        assert "&lt;span" not in val, f"HTML escapado (&lt;span) en {context_label}"
        assert "<code><div" not in val and "<pre><code><div" not in val, (
            f"HTML atrapado dentro de <code> en {context_label}"
        )
        for line in val.splitlines():
            if (
                line.startswith("    <div")
                or line.startswith("    <table")
                or line.startswith("    <span")
            ):
                pytest.fail(f"HTML indentado >=4 espacios en {context_label}: {line[:80]}")


def test_apptest_all_9_sections_light_and_dark_themes_zero_exceptions() -> None:
    at = AppTest.from_file(str(APP_FILE), default_timeout=60)
    at.run()

    # 1. Default view must be Portada Ejecutiva (Inverted Pyramid) in Light Fintech mode
    assert at.session_state["theme_mode"] == "light"
    assert at.sidebar.radio(key="sidebar_nav_radio").value == SECTIONS[0]

    for section in SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        assert len(at.exception) == 0, f"Excepción en Light / {section}: {at.exception}"
        assert len(at.error) == 0, f"Error UI en Light / {section}: {at.error}"
        _assert_no_escaped_html(at, f"Light / {section}")

    # 2. Click single sidebar theme toggle button -> Dark Pizarra ("dark")
    at.sidebar.button(key="theme_toggle_btn").click().run()
    assert at.session_state["theme_mode"] == "dark"
    for section in SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        assert len(at.exception) == 0, f"Excepción en Dark / {section}: {at.exception}"
        assert len(at.error) == 0, f"Error UI en Dark / {section}: {at.error}"
        _assert_no_escaped_html(at, f"Dark / {section}")


def test_apptest_interactive_academy_dbscan_and_hyperparameters() -> None:
    at = AppTest.from_file(str(APP_FILE), default_timeout=60)
    at.run()

    # Traverse all 5 Academia DS sub-chapters (Section 2, including 12 LaTeX equations)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(SECTIONS[1]).run()
    academy_options = list(at.radio(key="academy_block_radio").options)
    assert len(academy_options) == 5
    for opt in academy_options:
        at.radio(key="academy_block_radio").set_value(opt).run()
        assert len(at.exception) == 0, f"Excepción en Academia ({opt}): {at.exception}"
        assert len(at.error) == 0, f"Error UI en Academia ({opt}): {at.error}"
        _assert_no_escaped_html(at, f"Academia / {opt}")

    # Traverse DBSCAN toggle, Extended Families & all 4 Hyperparameter curves in Section 5
    at.sidebar.radio(key="sidebar_nav_radio").set_value(SECTIONS[4]).run()
    at.radio(key="clustering_algo_radio").set_value(
        "DBSCAN (eps=1.1, min_samples=10, densidad)"
    ).run()
    assert len(at.exception) == 0, f"Excepción al activar DBSCAN: {at.exception}"
    _assert_no_escaped_html(at, "ML / DBSCAN")

    at.radio(key="wf_view_selector").set_value(
        "Familias Extendidas OOT 6/53 (Árboles, SVM, KNN)"
    ).run()
    assert len(at.exception) == 0, f"Excepción en Familias Extendidas: {at.exception}"
    _assert_no_escaped_html(at, "ML / Familias Extendidas")

    for curve_key in ("knn_n_neighbors", "rf_max_depth", "xgb_n_estimators", "logreg_C"):
        at.selectbox(key="hp_curve_selector").set_value(curve_key).run()
        assert len(at.exception) == 0, f"Excepción en curva {curve_key}: {at.exception}"
        _assert_no_escaped_html(at, f"ML / HP {curve_key}")


def test_apptest_scope_switching_all_and_moderna_zero_exceptions() -> None:
    at = AppTest.from_file(str(APP_FILE), default_timeout=60)
    at.run()

    for scope_id in ("ALL", "MODERNA_6_50_PLUS", "REGIMEN_4_6_50"):
        at.sidebar.selectbox(key="global_scope_selector").set_value(scope_id).run()
        assert len(at.exception) == 0, f"Excepción al cambiar alcance a {scope_id}: {at.exception}"
        assert len(at.error) == 0, f"Error UI en alcance {scope_id}: {at.error}"
        _assert_no_escaped_html(at, f"Scope {scope_id} - Portada")

        for section in (SECTIONS[2], SECTIONS[3], SECTIONS[5], SECTIONS[7]):
            at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
            assert len(at.exception) == 0, f"Excepción en {scope_id} / {section}: {at.exception}"
            assert len(at.error) == 0, f"Error en {scope_id} / {section}: {at.error}"
            _assert_no_escaped_html(at, f"{scope_id} / {section}")


def test_app_standards_zero_st_dataframe_19_lessons_dual_theme_and_cache() -> None:
    app_src = APP_FILE.read_text(encoding="utf-8")
    theme_src = (ROOT_DIR / "app" / "ui_theme.py").read_text(encoding="utf-8")
    config_toml = (ROOT_DIR / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    combined = app_src + "\n" + theme_src

    assert "st.dataframe(" not in combined, "Prohibido usar st.dataframe en app/"
    assert 'ASSET_CACHE_VERSION = "v2.2.0-executive-story"' in app_src
    assert 'key="theme_toggle_btn"' in app_src
    assert 'base = "light"' in config_toml
    assert "#008F39" in config_toml
    assert "#F3F5F8" in config_toml

    # Confirm ALL 19/19 dynamic lessons in PEDAGOGY_CATALOG are wired into app/streamlit_app.py
    assert len(PEDAGOGY_CATALOG) == 19
    for topic_key in PEDAGOGY_CATALOG.keys():
        assert f'"{topic_key}"' in app_src, f"Lección pedagógica faltante en UI: {topic_key}"

    # Zero absolute OS paths in app/
    pattern = re.compile(r"([A-Za-z]:\\|" + "/" + "Users/" + "|" + "/" + "home/)")
    for py_file in (ROOT_DIR / "app").rglob("*.py"):
        assert not pattern.search(py_file.read_text(encoding="utf-8")), (
            f"Ruta absoluta detectada en {py_file}"
        )


def test_cloud_deployment_weight_legacy_cleanup_and_git_hygiene() -> None:
    assert not (ROOT_DIR / "tinka-analytics").exists(), "Carpeta legada tinka-analytics/ aún existe"

    # Zero loose logo PNG files in repository root
    loose_logos = [
        p.name
        for p in ROOT_DIR.glob("*.png")
        if "logo" in p.name.lower() or "tinka" in p.name.lower()
    ]
    assert loose_logos == [], f"Logos sueltos detectados en la raíz: {loose_logos}"

    processed_bytes = sum(
        p.stat().st_size for p in (ROOT_DIR / "data" / "processed").glob("*.parquet")
    )
    models_bytes = sum(p.stat().st_size for p in (ROOT_DIR / "models").glob("*"))
    total_deploy_bytes = processed_bytes + models_bytes
    assert total_deploy_bytes < 100 * 1024 * 1024, (
        f"Peso desplegable excede 100 MB: {total_deploy_bytes}"
    )
    assert total_deploy_bytes < 1 * 1024 * 1024, (
        f"Peso desplegable inesperado (> 1 MB): {total_deploy_bytes}"
    )

    out = subprocess.check_output(
        ["git", "ls-files", "-i", "-c", "--exclude-standard"],
        cwd=str(ROOT_DIR),
        text=True,
    ).strip()
    assert out == "", f"Existen archivos ignorados rastreados en Git: {out}"
