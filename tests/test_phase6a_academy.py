"""Automated pytest suite for Phase 6A: 12 Statistical Tests, DBSCAN, Hyperparameter Curves & Academy."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from src.features.regime_selector import load_processed_datasets
from src.models.ml_laboratory import ARTIFACTS_PATH, METRICS_JSON_PATH
from src.models.statistical_audit import run_12_statistical_tests_suite
from src.utils.pedagogy_registry import (
    DATA_SCIENCE_ACADEMY,
    PEDAGOGY_CATALOG,
    REQUIRED_STATIC_FIELDS,
    build_dynamic_lesson,
)


ROOT_DIR = Path(__file__).resolve().parents[1]


def test_12_statistical_tests_suite_and_applicability_matrix() -> None:
    df_s, df_b = load_processed_datasets()
    res = run_12_statistical_tests_suite(df_s, df_b)

    assert res["n_total_pruebas"] == 12
    assert res["n_aplican"] == 10
    assert res["n_no_aplican"] == 2

    df_app = res["applicability_df"]
    assert len(df_app) == 12
    expected_cols = [
        "N°",
        "Prueba Estadística",
        "Tipo",
        "¿Aplica en La Tinka?",
        "Estadístico",
        "p-valor",
        "¿Por qué SÍ o por qué NO aplica?",
        "Veredicto",
    ]
    assert list(df_app.columns) == expected_cols
    assert int((df_app["¿Aplica en La Tinka?"] == "SÍ").sum()) == 10
    assert int(df_app["¿Aplica en La Tinka?"].str.startswith("NO APLICA").sum()) == 2

    # Wednesday vs Sunday must show no bias (p > 0.05)
    assert res["miercoles_vs_domingo"]["t_pvalue"] > 0.05
    assert res["miercoles_vs_domingo"]["mannwhitney_pvalue"] > 0.05
    # Levene homoscedasticity across 4 regimes (p > 0.05)
    assert res["regimenes_4_eras"]["levene_pvalue"] > 0.05
    # Strong geometric correlation vs zero lag correlation
    assert res["pearson_vs_spearman"]["geometria_pearson_r"] > 0.85
    assert res["pearson_vs_spearman"]["geometria_spearman_rho"] > 0.85
    assert abs(res["pearson_vs_spearman"]["rezago_pearson_r"]) < 0.05


def test_clustering_dbscan_3_metrics_and_hyperparameter_curves_in_artifacts() -> None:
    assert ARTIFACTS_PATH.exists()
    assert ARTIFACTS_PATH.stat().st_size < 2 * 1024 * 1024, "Artefacto joblib supera 2 MB"

    art = joblib.load(ARTIFACTS_PATH)
    unsup = art["track1_unsupervised"]
    km = unsup["pca_kmeans"]
    assert "silhouette_score" in km
    assert "davies_bouldin_index" in km and km["davies_bouldin_index"] > 0.0
    assert "calinski_harabasz_index" in km and km["calinski_harabasz_index"] > 0.0

    db = unsup["dbscan"]
    assert db["eps"] == 1.1 and db["min_samples"] == 10
    assert db["n_core_points"] + db["n_border_points"] + db["n_noise_points"] == 1355
    assert 0.0 <= db["pct_noise_points"] <= 100.0

    t5 = art["track5_hyperparameters"]
    assert t5["split_sorteo"] == 1280
    assert len(t5["extended_benchmark_df"]) == 7  # Null + 6 extended families
    curves = t5["curves"]
    assert set(curves.keys()) == {"rf_max_depth", "xgb_n_estimators", "logreg_C", "knn_n_neighbors"}
    assert len(curves["rf_max_depth"]) == 7
    assert len(curves["xgb_n_estimators"]) == 5
    assert len(curves["logreg_C"]) == 6
    assert len(curves["knn_n_neighbors"]) == 6

    # Confirm bias-variance behavior in Random Forest depth curve: deeper trees drop train loss
    rf_df = curves["rf_max_depth"]
    assert float(rf_df.iloc[-1]["train_log_loss"]) < float(rf_df.iloc[0]["train_log_loss"])
    # Confirm KNN small k=5 has much higher val_log_loss than large k=250
    knn_df = curves["knn_n_neighbors"]
    assert float(knn_df.iloc[0]["val_log_loss"]) > float(knn_df.iloc[-1]["val_log_loss"])


def test_pedagogy_19_lessons_and_data_science_academy_structure() -> None:
    assert len(PEDAGOGY_CATALOG) == 19
    for key, entry in PEDAGOGY_CATALOG.items():
        for field in REQUIRED_STATIC_FIELDS:
            min_len = 5 if field == "capitulo" else (20 if field in {"nivel", "titulo_didactico"} else 50)
            assert field in entry and len(entry[field].strip()) >= min_len

    # Dynamic generation for the 2 new Phase 6A cards
    df_s, df_b = load_processed_datasets()
    s12 = run_12_statistical_tests_suite(df_s, df_b)
    l1 = build_dynamic_lesson("pruebas_hipotesis_comparativas", s12)
    assert "Honestidad Brutal" in l1["interpretacion_dinamica"]

    m_json = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    l2 = build_dynamic_lesson("hiperparametros_sesgo_varianza", m_json["track5_hyperparameters"])
    assert "Honestidad Brutal" in l2["interpretacion_dinamica"]

    # Verify DATA_SCIENCE_ACADEMY exact structure counts
    assert len(DATA_SCIENCE_ACADEMY["maturity_levels"]) == 4
    assert len(DATA_SCIENCE_ACADEMY["core_glossary"]["concepts_12"]) == 12
    assert len(DATA_SCIENCE_ACADEMY["core_glossary"]["missing_data"]) == 3
    assert len(DATA_SCIENCE_ACADEMY["core_glossary"]["sampling_techniques"]) == 8
    assert len(DATA_SCIENCE_ACADEMY["core_glossary"]["scaling_methods"]) == 6
    assert len(DATA_SCIENCE_ACADEMY["equations_catalog"]) == 12
    assert len(DATA_SCIENCE_ACADEMY["hyperparameters_catalog"]["hyperparameters_12"]) == 12
    assert len(DATA_SCIENCE_ACADEMY["hyperparameters_catalog"]["tuning_strategies"]) == 4
    assert len(DATA_SCIENCE_ACADEMY["metrics_catalog"]) == 15
    assert len(DATA_SCIENCE_ACADEMY["tree_algorithms_catalog"]) == 9
    assert len(DATA_SCIENCE_ACADEMY["dim_reduction_catalog"]) == 9
