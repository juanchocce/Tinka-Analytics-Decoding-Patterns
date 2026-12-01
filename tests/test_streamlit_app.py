"""Automated UI Regression Gate (Streamlit AppTest) & Cloud Deployment Hygiene Tests."""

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
    "🏠 1. Portada y Ruta de Aprendizaje",
    "📊 2. Exploración Histórica (BI y Descriptiva)",
    "🔬 3. Auditoría de Aleatoriedad (Inferencia)",
    "🤖 4. Laboratorio ML: No Supervisado y Supervisado",
    "🧠 5. Deep Learning Real e Inferencia Bayesiana",
    "🎲 6. Simulador Monte Carlo, Kelly y Auditor de Boleto",
    "📘 7. Arquitectura, Model Cards y API REST",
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
            if line.startswith("    <div") or line.startswith("    <table") or line.startswith("    <span"):
                pytest.fail(f"HTML indentado >=4 espacios en {context_label}: {line[:80]}")


def test_apptest_all_7_sections_zero_exceptions_and_no_escaped_html() -> None:
    at = AppTest.from_file(str(APP_FILE), default_timeout=45)
    at.run()

    for section in SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        assert len(at.exception) == 0, f"Excepción en {section}: {at.exception}"
        assert len(at.error) == 0, f"Error UI en {section}: {at.error}"
        _assert_no_escaped_html(at, section)


def test_apptest_scope_switching_all_and_moderna_zero_exceptions() -> None:
    at = AppTest.from_file(str(APP_FILE), default_timeout=45)
    at.run()

    for scope_id in ("ALL", "MODERNA_6_50_PLUS", "REGIMEN_4_6_50"):
        at.sidebar.selectbox(key="global_scope_selector").set_value(scope_id).run()
        assert len(at.exception) == 0, f"Excepción al cambiar alcance a {scope_id}: {at.exception}"
        assert len(at.error) == 0, f"Error UI en alcance {scope_id}: {at.error}"
        _assert_no_escaped_html(at, f"Scope {scope_id} - Portada")

        for section in (SECTIONS[1], SECTIONS[2], SECTIONS[4]):
            at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
            assert len(at.exception) == 0, f"Excepción en {scope_id} / {section}: {at.exception}"
            assert len(at.error) == 0, f"Error en {scope_id} / {section}: {at.error}"
            _assert_no_escaped_html(at, f"{scope_id} / {section}")


def test_app_standards_zero_st_dataframe_17_lessons_and_versioned_cache() -> None:
    app_src = APP_FILE.read_text(encoding="utf-8")
    theme_src = (ROOT_DIR / "app" / "ui_theme.py").read_text(encoding="utf-8")
    combined = app_src + "\n" + theme_src

    assert "st.dataframe(" not in combined, "Prohibido usar st.dataframe en app/"
    assert "ASSET_CACHE_VERSION" in app_src
    assert (ROOT_DIR / ".streamlit" / "config.toml").exists()

    # Confirm all 17 pedagogical lessons are wired into app/streamlit_app.py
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

    processed_bytes = sum(p.stat().st_size for p in (ROOT_DIR / "data" / "processed").glob("*.parquet"))
    models_bytes = sum(p.stat().st_size for p in (ROOT_DIR / "models").glob("*"))
    total_deploy_bytes = processed_bytes + models_bytes
    assert total_deploy_bytes < 100 * 1024 * 1024, f"Peso desplegable excede 100 MB: {total_deploy_bytes}"
    assert total_deploy_bytes < 1 * 1024 * 1024, f"Peso desplegable inesperado (> 1 MB): {total_deploy_bytes}"

    out = subprocess.check_output(
        ["git", "ls-files", "-i", "-c", "--exclude-standard"],
        cwd=str(ROOT_DIR),
        text=True,
    ).strip()
    assert out == "", f"Existen archivos ignorados rastreados en Git: {out}"
