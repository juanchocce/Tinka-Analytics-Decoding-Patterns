"""Automated pytest suite for Phase 4 Combinatorics, Monte Carlo, Kelly, A/B & FastAPI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.features.regime_selector import load_processed_datasets
from src.simulation.monte_carlo_risk import (
    METRICS_OUT_PATH,
    analyze_kelly_criterion,
    calculate_multiple_bet_cascade,
    get_exact_odds_table,
    run_strategy_ab_test,
    run_vectorized_monte_carlo,
)
from src.utils.pedagogy_registry import (
    PEDAGOGY_CATALOG,
    REQUIRED_STATIC_FIELDS,
    build_dynamic_lesson,
)


ROOT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


@pytest.fixture(scope="module")
def sim_metrics():
    assert METRICS_OUT_PATH.exists(), f"No existe {METRICS_OUT_PATH}"
    return json.loads(METRICS_OUT_PATH.read_text(encoding="utf-8"))


def test_combinatorics_probabilities_sum_to_one_across_regimes() -> None:
    expected_combos = {
        45: 8_145_060,
        48: 12_271_512,
        50: 15_890_700,
        53: 22_957_480,
    }
    for k, exp_c in expected_combos.items():
        res = get_exact_odds_table(universo_k=k, pozo_millonario=4_000_000.0, costo_jugada=5.0)
        assert res["combinaciones_totales"] == exp_c
        assert res["prob_pozo_1_en_n"] == exp_c
        assert np.isclose(res["odds_table"]["probabilidad"].sum(), 1.0, atol=1e-12)
        assert res["ganancia_neta_esperada"] < 0.0
        assert res["roi_esperado_pct"] < 0.0


def test_multiple_bet_roi_invariance_and_official_cascade_payout() -> None:
    base = get_exact_odds_table(universo_k=53, pozo_millonario=4_000_000.0, costo_jugada=5.0)
    base_roi = base["roi_esperado_pct"]

    for n in range(6, 13):
        mult = calculate_multiple_bet_cascade(
            n_numeros=n, universo_k=53, pozo_millonario=4_000_000.0, costo_jugada=5.0
        )
        assert np.isclose(mult["cascade_df"]["probabilidad"].sum(), 1.0, atol=1e-12)
        assert np.isclose(mult["roi_esperado_pct"], base_roi, atol=1e-3), (
            f"ROI múltiple divergió en n={n}: {mult['roi_esperado_pct']} vs {base_roi}"
        )

    # Verify official guide example (guia tinka.txt line 155): n=10, 5 + Boliyapa == S/ 86,600
    m10 = calculate_multiple_bet_cascade(10, 53, 4_000_000.0, 5.0)["cascade_df"]
    row_5y = m10[(m10["aciertos_principales"] == 5) & (m10["acierta_boliyapa"])].iloc[0]
    assert row_5y["premio_cascada_soles"] == 86_600.0


def test_monte_carlo_100k_and_kelly_zero_optimal() -> None:
    mc = run_vectorized_monte_carlo(
        n_sorteos=100_000, jugadas_por_sorteo=1, universo_k=53, pozo_millonario=4_000_000.0, costo_jugada=5.0, seed=42
    )
    assert mc["inversion_total"] == 500_000.0
    assert mc["roi_simulado_pct"] < 0.0
    assert mc["roi_teorico_pct"] < 0.0
    assert mc["ganancia_neta"] < 0.0

    kelly = analyze_kelly_criterion(
        capital_inicial=1_000.0, n_pasos=500, n_trayectorias=200, universo_k=53, pozo_millonario=4_000_000.0, seed=42
    )
    assert kelly["kelly_binario_optimo_pct"] == 0.0
    assert kelly["kelly_exacto_multipremio_pct"] == 0.0
    pol_df = kelly["policies_df"]
    kelly_row = pol_df[pol_df["fraccion_apostada_pct"] == 0.0].iloc[0]
    agres_row = pol_df[pol_df["fraccion_apostada_pct"] == 5.0].iloc[0]
    assert kelly_row["capital_mediano_final"] == 1_000.0
    assert kelly_row["tasa_ruina_pct"] == 0.0
    assert agres_row["capital_mediano_final"] < 20.0


def test_ab_testing_no_strategy_beats_random_control() -> None:
    df_s, df_b = load_processed_datasets()
    ab = run_strategy_ab_test(df_s, df_b, n_sim_draws=500, n_replicates=200, universo_k=53, seed=42)
    tbl = ab["summary_df"]
    assert len(tbl) == 4
    non_ctrl = tbl.iloc[1:]
    assert (non_ctrl["p_valor_welch_hits"] > 0.05).all(), "Alguna estrategia superó inesperadamente al control"
    assert (~non_ctrl["supera_control_alfa_05"]).all()


def test_pedagogy_registry_17_complete_lessons(sim_metrics) -> None:
    assert len(PEDAGOGY_CATALOG) == 17
    for key, entry in PEDAGOGY_CATALOG.items():
        for field in REQUIRED_STATIC_FIELDS:
            min_len = 5 if field == "capitulo" else (20 if field in {"nivel", "titulo_didactico"} else 50)
            assert field in entry and len(entry[field].strip()) >= min_len, (
                f"Campo pedagógico inválido: {key}.{field}"
            )

    phase4_topics = {
        "esperanza_matematica_combinatoria": sim_metrics["exact_odds_6_53"],
        "simulacion_montecarlo": sim_metrics["monte_carlo_100k"],
        "criterio_kelly_riesgo": sim_metrics["kelly_criterion"],
        "ab_testing_estrategias": sim_metrics["ab_testing"],
    }
    for key, payload in phase4_topics.items():
        lesson = build_dynamic_lesson(key, payload)
        assert "Honestidad Brutal" in lesson["interpretacion_dinamica"]
        assert len(lesson["interpretacion_dinamica"]) > 60


def test_fastapi_health_and_regimes_endpoints(client: TestClient) -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["ultimo_sorteo"] == 1355
    assert h["fecha_corte"] == "2026-11-29"
    assert h["regimen_activo"] == "REGIMEN_5_6_53"
    assert h["universo_k"] == 53

    r_reg = client.get("/api/v1/regimes")
    assert r_reg.status_code == 200
    reg = r_reg.json()
    assert reg["total_regimenes"] == 5
    assert reg["total_sorteos_unicos"] == 1355


def test_fastapi_audit_ticket_valid_and_validation_422(client: TestClient) -> None:
    # Valid 6/53 ticket (matches Sorteo 1280 exact winning numbers!)
    r_ok = client.post(
        "/api/v1/audit-ticket",
        json={"bolillas": [6, 13, 18, 32, 37, 52], "pozo_millonario": 4_000_000.0},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["bolillas_ordenadas"] == [6, 13, 18, 32, 37, 52]
    assert body["perfil_estructural"]["suma"] == 158
    assert body["combinatoria_6_53"]["prob_pozo_1_en_n"] == 22_957_480
    assert body["historial_1355_sorteos"]["veces_6_aciertos"] == 1
    assert body["historial_1355_sorteos"]["sorteo_mas_cercano"]["sorteo"] == 1280

    # Reject duplicates -> 422
    r_dup = client.post("/api/v1/audit-ticket", json={"bolillas": [1, 1, 10, 20, 30, 40]})
    assert r_dup.status_code == 422

    # Reject out of range > 53 -> 422
    r_oor = client.post("/api/v1/audit-ticket", json={"bolillas": [1, 10, 20, 30, 40, 54]})
    assert r_oor.status_code == 422

    # Reject wrong length -> 422
    r_len = client.post("/api/v1/audit-ticket", json={"bolillas": [1, 2, 3, 4, 5]})
    assert r_len.status_code == 422


def test_fastapi_simulate_endpoint_and_no_streamlit_in_api(client: TestClient) -> None:
    r_sim = client.post(
        "/api/v1/simulate",
        json={"n_sorteos": 10_000, "n_numeros": 7, "pozo_millonario": 4_000_000.0, "seed": 42},
    )
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["costo_por_sorteo_soles"] == 35.0
    assert sim["roi_esperado_pct"] < 0.0
    assert sim["kelly_optimo_pct"] == 0.0

    pattern = re.compile(r"([A-Za-z]:\\|" + "/" + "Users/" + "|" + "/" + "home/)")
    for py_file in (ROOT_DIR / "api").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "import streamlit" not in text
        assert "from streamlit" not in text
        assert not pattern.search(text), f"Ruta absoluta detectada en {py_file}"
