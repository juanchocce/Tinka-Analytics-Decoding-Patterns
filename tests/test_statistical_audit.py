"""Automated pytest suite for Phase 2 Statistical Audit Engine & Pedagogical Layer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.features.regime_selector import DEFAULT_UI_SCOPES, filter_by_scope, load_processed_datasets
from src.models.statistical_audit import METRICS_OUT_PATH, run_full_scope_audit
from src.utils.pedagogy_registry import (
    PEDAGOGY_CATALOG,
    REQUIRED_STATIC_FIELDS,
    build_dynamic_lesson,
)


ROOT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def datasets():
    return load_processed_datasets()


@pytest.fixture(scope="module")
def all_scope_audits(datasets):
    df_sorteos, df_bolillas = datasets
    return {
        sid: run_full_scope_audit(df_sorteos, df_bolillas, sid)
        for sid in DEFAULT_UI_SCOPES
    }


def test_regime_selector_exact_counts_and_exposure_conservation(datasets) -> None:
    df_sorteos, df_bolillas = datasets
    expected_n = {
        "REGIMEN_5_6_53": (76, 53, False),
        "REGIMEN_4_6_50": (169, 50, False),
        "REGIMEN_3_6_48": (254, 48, False),
        "REGIMEN_2_6_45": (840, 45, False),
        "MODERNA_6_50_PLUS": (435, 53, True),
        "ALL": (1355, 53, True),
    }
    for sid, (exp_n, exp_k_max, exp_multi) in expected_n.items():
        s_filt, b_filt, meta = filter_by_scope(df_sorteos, df_bolillas, sid)
        assert len(s_filt) == exp_n
        assert len(b_filt) == exp_n * 6
        assert meta["k_max"] == exp_k_max
        assert meta["es_multi_regimen"] is exp_multi
        exp_df = meta["exposure_df"]
        assert len(exp_df) == exp_k_max
        assert np.isclose(exp_df["esperado_exacto"].sum(), exp_n * 6.0, rtol=1e-9, atol=1e-9)


def test_chi_square_observed_equals_expected_in_all_scopes(all_scope_audits) -> None:
    for sid, audit in all_scope_audits.items():
        chi = audit["chi_cuadrado"]
        assert np.isclose(chi["suma_obs"], chi["suma_esp"], rtol=1e-9, atol=1e-6), (
            f"Descuadre suma obs vs esp en {sid}"
        )
        reg_df = chi["desglose_regimenes_df"]
        for row in reg_df.itertuples(index=False):
            assert np.isclose(row.suma_obs, row.suma_esp, rtol=1e-9, atol=1e-2)

        freq_tbl = audit["frecuencias"]["table"]
        assert np.isclose(
            freq_tbl["frecuencia_obs"].sum(),
            freq_tbl["frecuencia_esperada"].sum(),
            rtol=1e-9,
            atol=1e-9,
        )


def test_hypergeometric_and_consecutive_probabilities_sum_to_one(all_scope_audits) -> None:
    for sid, audit in all_scope_audits.items():
        par = audit["paridad_hipergeometrica"]
        assert np.isclose(par["suma_prob_hipergeom"], 1.0, atol=1e-12), f"Hypergeom != 1 en {sid}"
        assert np.isclose(par["paridad_df"]["probabilidad_teorica"].sum(), 1.0, atol=1e-12)
        assert np.isclose(par["rango_df"]["probabilidad_teorica"].sum(), 1.0, atol=1e-12)

        cons = audit["consecutivos_yapa"]
        assert np.isclose(cons["suma_prob_consecutivos"], 1.0, atol=1e-12), f"Consec != 1 en {sid}"
        assert np.isclose(cons["consecutivos_df"]["probabilidad_teorica"].sum(), 1.0, atol=1e-12)


def test_shannon_entropy_efficiency_between_98_and_100(all_scope_audits) -> None:
    for sid, audit in all_scope_audits.items():
        if audit["meta"]["n_sorteos"] >= 70:
            ef = audit["entropia_shannon"]["eficiencia_entropica_pct"]
            assert 98.0 <= ef <= 100.0, f"Eficiencia entrópica fuera de [98, 100] en {sid}: {ef}"


def test_randomness_hypotheses_no_significant_bias_alpha_001(all_scope_audits) -> None:
    for sid, audit in all_scope_audits.items():
        p_chi = audit["chi_cuadrado"]["p_value"]
        p_runs = audit["rachas_autocorrelacion"]["p_value_runs"]
        p_lb = audit["rachas_autocorrelacion"]["lb_pvalue"]
        assert p_chi > 0.01, f"Uniformidad rechazada a alpha=0.01 en {sid}: p={p_chi}"
        assert p_runs > 0.01, f"Runs Test rechazado a alpha=0.01 en {sid}: p={p_runs}"
        assert p_lb > 0.01, f"Ljung-Box rechazado a alpha=0.01 en {sid}: p={p_lb}"

        # Gambler's Fallacy empirical refutation: correlation near 0
        gap_res = audit["rezagos_falacia_jugador"]
        assert abs(gap_res["correlacion_rezago_vs_siguiente"]) < 0.05
        assert gap_res["falacia_refutada"] is True


def test_pedagogy_registry_has_8_complete_lessons_and_dynamic_generation(all_scope_audits) -> None:
    expected_keys = {
        "frecuencias",
        "suma_campana",
        "paridad_hipergeometrica",
        "consecutivos_yapa",
        "chi_cuadrado",
        "rachas_autocorrelacion",
        "entropia_shannon",
        "rezagos_falacia_jugador",
    }
    assert expected_keys.issubset(set(PEDAGOGY_CATALOG.keys()))
    assert len(PEDAGOGY_CATALOG) >= 8

    for key in expected_keys:
        entry = PEDAGOGY_CATALOG[key]
        for field in REQUIRED_STATIC_FIELDS:
            min_len = 5 if field == "capitulo" else (20 if field in {"nivel", "titulo_didactico"} else 50)
            assert field in entry and isinstance(entry[field], str) and len(entry[field].strip()) >= min_len, (
                f"Campo pedagógico vacío o corto: {key}.{field}"
            )

        for sid in ("REGIMEN_5_6_53", "ALL"):
            lesson = build_dynamic_lesson(key, all_scope_audits[sid][key])
            assert "interpretacion_dinamica" in lesson
            assert len(lesson["interpretacion_dinamica"].strip()) > 60
            assert "Honestidad Brutal" in lesson["interpretacion_dinamica"]


def test_src_decoupled_from_streamlit_and_metrics_json_exists() -> None:
    for py_file in (ROOT_DIR / "src").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "import streamlit" not in text, f"Acoplamiento UI detectado en {py_file}"
        assert "from streamlit" not in text, f"Acoplamiento UI detectado en {py_file}"

    assert METRICS_OUT_PATH.exists(), "No existe data/interim/stats_phase2_metrics.json"
    data = json.loads(METRICS_OUT_PATH.read_text(encoding="utf-8"))
    for sid in ("REGIMEN_5_6_53", "REGIMEN_4_6_50", "MODERNA_6_50_PLUS", "ALL"):
        assert sid in data
