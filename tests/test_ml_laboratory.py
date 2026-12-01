"""Automated pytest suite for Phase 3 Causal ML, Sequential DL, Bayesian & Unsupervised Lab."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.features.ml_features import CAUSAL_FEATURE_COLS, build_causal_ball_panel, build_sequence_tensors
from src.features.regime_selector import load_processed_datasets
from src.models.ml_laboratory import ARTIFACTS_PATH, METRICS_JSON_PATH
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
def artifacts():
    assert ARTIFACTS_PATH.exists(), f"No existe {ARTIFACTS_PATH}"
    return joblib.load(ARTIFACTS_PATH)


@pytest.fixture(scope="module")
def metrics_json():
    assert METRICS_JSON_PATH.exists(), f"No existe {METRICS_JSON_PATH}"
    return json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))


def test_causal_invariance_zero_target_leakage_on_last_draw(datasets) -> None:
    """Modifying the last draw (Sorteo 1355) must cause EXACTLY 0.0 change in all features."""
    df_sorteos, df_bolillas = datasets

    panel_orig = build_causal_ball_panel(df_sorteos, df_bolillas, min_sorteo=17)

    # Mutate ONLY the last draw (Sorteo 1355) with completely different balls
    df_mut = df_sorteos.copy()
    last_idx = df_mut["Sorteo"].idxmax()
    assert int(df_mut.loc[last_idx, "Sorteo"]) == 1355

    new_balls = [1, 2, 3, 4, 5, 6]
    for i, val in enumerate(new_balls, start=1):
        df_mut.loc[last_idx, f"b{i}"] = val
    df_mut.loc[last_idx, "suma_bolillas"] = sum(new_balls)
    df_mut.loc[last_idx, "cant_pares"] = 3

    panel_mut = build_causal_ball_panel(df_mut, None, min_sorteo=17)

    assert len(panel_orig) == len(panel_mut)
    # Confirm target actually changed on Sorteo 1355
    mask_last = panel_orig["Sorteo"] == 1355
    assert not np.array_equal(
        panel_orig.loc[mask_last, "is_drawn"].to_numpy(),
        panel_mut.loc[mask_last, "is_drawn"].to_numpy(),
    )

    # Confirm ZERO change (0.0) in EVERY causal feature across ALL draws including Sorteo 1355
    for col in CAUSAL_FEATURE_COLS:
        diff = np.abs(panel_orig[col].to_numpy() - panel_mut[col].to_numpy()).max()
        assert diff == 0.0, f"DATA LEAKAGE detectado en feature '{col}': max_diff={diff}"


def test_sequence_tensors_strictly_causal(datasets) -> None:
    df_sorteos, _ = datasets
    seq_orig = build_sequence_tensors(df_sorteos, window_size=10, k_max=53, min_sorteo=17)

    df_mut = df_sorteos.copy()
    last_idx = df_mut["Sorteo"].idxmax()
    for i, val in enumerate([1, 2, 3, 4, 5, 6], start=1):
        df_mut.loc[last_idx, f"b{i}"] = val
    seq_mut = build_sequence_tensors(df_mut, window_size=10, k_max=53, min_sorteo=17)

    assert np.array_equal(seq_orig["X"], seq_mut["X"]), "Leakage en tensor secuencial X"
    assert not np.array_equal(seq_orig["Y"][-1], seq_mut["Y"][-1])


def test_walkforward_temporal_order_and_fold5_exact_6_53(artifacts) -> None:
    sup = artifacts["track2_supervised"]
    folds_df = sup["folds_df"]

    assert sup["n_folds"] == 5
    assert set(folds_df["fold"].unique()) == {1, 2, 3, 4, 5}
    assert len(folds_df) == 20  # 5 folds x 4 models

    for row in folds_df.itertuples(index=False):
        assert row.train_max_sorteo < row.test_min_sorteo, f"Orden temporal violado en Fold {row.fold}"

    fold5 = sup["fold5_vigente_df"]
    assert len(fold5) == 4
    assert (fold5["test_min_sorteo"] == 1280).all()
    assert (fold5["test_max_sorteo"] == 1355).all()
    assert (fold5["n_test_draws"] == 76).all()

    # Check next draw calibrated probabilities stay realistic around 6/53 (~11.32%)
    next_df = sup["next_draw_predictions_df"]
    assert len(next_df) == 53
    assert next_df["prob_xgb_pct"].between(2.0, 30.0).all()


def test_neural_sequence_realism_35_epochs_and_overfitting(artifacts) -> None:
    nn = artifacts["track3_neural"]
    hist = nn["history_df"]

    assert len(hist) == 35
    assert nn["train_max_sorteo"] < nn["val_min_sorteo"]
    assert nn["val_min_sorteo"] == 1280
    assert nn["n_val_sequences"] == 76

    # Real learning on train set + real overfitting on out-of-time i.i.d. validation set
    assert nn["epoch_final_train_loss"] < nn["epoch1_train_loss"], "Train loss no descendió"
    assert nn["epoch_final_val_loss"] > nn["theoretical_bce_floor_6_53"], (
        "Val loss debe superar el piso teórico de entropía en datos i.i.d."
    )
    assert nn["epoch_final_val_loss"] > nn["epoch_final_train_loss"]


def test_bayesian_conjugate_bounds_and_credible_intervals(artifacts) -> None:
    bayes_map = artifacts["track4_bayesian"]
    assert "REGIMEN_5_6_53" in bayes_map

    for sid, res in bayes_map.items():
        tbl = res["table"]
        for row in tbl.itertuples(index=False):
            lo_bound = min(row.prior_prob_pct, row.empirical_mle_pct) - 0.01
            hi_bound = max(row.prior_prob_pct, row.empirical_mle_pct) + 0.01
            assert lo_bound <= row.posterior_mean_pct <= hi_bound, (
                f"Posterior fuera de [prior, MLE] en {sid} bolilla {row.bolilla}"
            )
            assert row.ci95_low_pct < row.posterior_mean_pct < row.ci95_high_pct
            assert row.bayes_factor_h0_vs_h1 > 0.0

    vig = bayes_map["REGIMEN_5_6_53"]
    assert vig["pct_bolillas_ic95_cubre_teorico"] >= 90.0
    assert vig["bf01_mediano"] > 1.0


def test_unsupervised_lab_integrity(artifacts) -> None:
    unsup = artifacts["track1_unsupervised"]
    pca_km = unsup["pca_kmeans"]
    assert 0.0 < pca_km["explained_variance_total_pct"] <= 100.0
    assert -1.0 <= pca_km["silhouette_score"] <= 1.0

    iso = unsup["isolation_forest"]
    assert iso["n_anomalias_detectadas"] > 0
    assert len(iso["top15_anomalias_df"]) == 15

    cooc = unsup["coocurrencia_vigente_6_53"]
    mat = cooc["cooc_matrix"]
    assert mat.shape == (53, 53)
    assert np.array_equal(mat, mat.T)
    assert len(cooc["top10_pairs_df"]) == 10


def test_pedagogy_13_lessons_and_artifact_size_under_5mb(metrics_json) -> None:
    assert ARTIFACTS_PATH.stat().st_size < 5 * 1024 * 1024
    assert len(PEDAGOGY_CATALOG) >= 13

    phase3_keys = {
        "ml_no_supervisado": metrics_json["track1_unsupervised"],
        "ml_supervisado_walkforward": metrics_json["track2_supervised"],
        "arboles_xgboost": metrics_json["track2_supervised"],
        "redes_neuronales_overfitting": metrics_json["track3_neural"],
        "inferencia_bayesiana": metrics_json["track4_bayesian"]["REGIMEN_5_6_53"],
    }

    for key, entry in PEDAGOGY_CATALOG.items():
        for field in REQUIRED_STATIC_FIELDS:
            min_len = 5 if field == "capitulo" else (20 if field in {"nivel", "titulo_didactico"} else 50)
            assert field in entry and len(entry[field].strip()) >= min_len, (
                f"Campo pedagógico inválido: {key}.{field}"
            )

    for key, payload in phase3_keys.items():
        lesson = build_dynamic_lesson(key, payload)
        assert "interpretacion_dinamica" in lesson
        assert len(lesson["interpretacion_dinamica"].strip()) > 60
        assert "Honestidad Brutal" in lesson["interpretacion_dinamica"]
