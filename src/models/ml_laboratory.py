"""Progressive ML, Deep Learning & Bayesian Inference Laboratory (Anti-Leakage).

Pure Python/NumPy/Pandas/SciPy/Scikit-learn/XGBoost module (zero Streamlit imports).
Implements 4 audited tracks under the "Brutal Honesty" philosophy:
  - Track 1: Unsupervised Learning (Co-occurrence Lift, PCA + K-Means, Isolation Forest)
  - Track 2: Supervised Tabular Walk-Forward (Null 6/K vs LogReg vs RF vs XGBoost)
  - Track 3: Real Sequential Neural Network (35-epoch MLP on 10-draw multi-hot windows)
  - Track 4: Conjugate Beta-Binomial Bayesian Inference (with Savage-Dickey Bayes Factor)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    calinski_harabasz_score,
    davies_bouldin_score,
    log_loss,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.features.ml_features import (
    CAUSAL_FEATURE_COLS,
    build_causal_ball_panel,
    build_next_draw_feature_frame,
    build_sequence_tensors,
)
from src.features.regime_selector import filter_by_scope, load_processed_datasets
from src.models.statistical_audit import analyze_ball_frequencies


ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"
INTERIM_DIR = ROOT_DIR / "data" / "interim"

ARTIFACTS_PATH = MODELS_DIR / "phase3_ml_artifacts.joblib"
METRICS_JSON_PATH = INTERIM_DIR / "ml_phase3_metrics.json"

WALKFORWARD_FOLDS: list[dict[str, Any]] = [
    {"fold": 1, "train_max_sorteo": 599, "test_min_sorteo": 600, "test_max_sorteo": 769, "label": "Fold 1 (Sorteos 600–769)"},
    {"fold": 2, "train_max_sorteo": 769, "test_min_sorteo": 770, "test_max_sorteo": 939, "label": "Fold 2 (Sorteos 770–939)"},
    {"fold": 3, "train_max_sorteo": 939, "test_min_sorteo": 940, "test_max_sorteo": 1109, "label": "Fold 3 (Sorteos 940–1109)"},
    {"fold": 4, "train_max_sorteo": 1109, "test_min_sorteo": 1110, "test_max_sorteo": 1279, "label": "Fold 4 (Sorteos 1110–1279 | Era 6/50)"},
    {"fold": 5, "train_max_sorteo": 1279, "test_min_sorteo": 1280, "test_max_sorteo": 1355, "label": "Fold 5 (Sorteos 1280–1355 | Vigente 6/53)"},
]


# ---------------------------------------------------------------------------
# Internal Metric & Calibration Helpers
# ---------------------------------------------------------------------------

def _recalibrate_weighted_proba(p_raw: np.ndarray, spw: float) -> np.ndarray:
    """Undo exact Bayes prior-odds shift induced by `scale_pos_weight` (fitted on train only)."""
    eps = 1e-7
    p_clip = np.clip(np.asarray(p_raw, dtype=np.float64), eps, 1.0 - eps)
    logit_raw = np.log(p_clip / (1.0 - p_clip))
    logit_cal = logit_raw - math.log(max(spw, eps))
    return 1.0 / (1.0 + np.exp(-logit_cal))


def _evaluate_binary_and_top6(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    is_null_model: bool = False,
) -> dict[str, float]:
    """Compute Log-Loss, Brier Score, ROC-AUC, PR-AUC, and Top-6 Hits on test draws."""
    y_true = test_df["is_drawn"].to_numpy(dtype=np.int32)
    p_clip = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    ll = float(log_loss(y_true, p_clip, labels=[0, 1]))
    bs = float(brier_score_loss(y_true, p_clip))
    roc = float(roc_auc_score(y_true, p_clip)) if len(np.unique(p_clip)) > 1 else 0.5
    pr = float(average_precision_score(y_true, p_clip)) if len(np.unique(p_clip)) > 1 else float(y_true.mean())

    # Exact theoretical expected Top-6 hits per draw: E[hits] = 6 * (6 / K_t)
    draw_k = test_df.groupby("Sorteo", sort=False)["universo_k"].first().to_numpy(dtype=np.float64)
    top6_teo = float(np.mean(36.0 / draw_k))

    if is_null_model:
        top6_obs = top6_teo
    else:
        eval_frame = pd.DataFrame({
            "Sorteo": test_df["Sorteo"].to_numpy(),
            "is_drawn": y_true,
            "prob": p_clip,
        })
        # Deterministic tie-breaking by ball order preserved inside each draw
        top6_per_draw = (
            eval_frame.sort_values(["Sorteo", "prob"], ascending=[True, False], kind="mergesort")
            .groupby("Sorteo", sort=False)
            .head(6)
            .groupby("Sorteo", sort=False)["is_drawn"]
            .sum()
        )
        top6_obs = float(top6_per_draw.mean())

    return {
        "log_loss": round(ll, 5),
        "brier_score": round(bs, 5),
        "roc_auc": round(roc, 5),
        "pr_auc": round(pr, 5),
        "top6_hits_avg": round(top6_obs, 4),
        "top6_hits_teorico": round(top6_teo, 4),
    }


def _masked_bce(y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray) -> float:
    eps = 1e-7
    p = np.clip(y_prob[mask], eps, 1.0 - eps)
    y = y_true[mask]
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _compute_cooccurrence_lift(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    scope_id: str,
    min_cooccurrences: int = 2,
) -> dict[str, Any]:
    """Compute exact exposure-consistent Co-occurrence Matrix and Lift P(A∩B)/(P(A)P(B))."""
    s_filt, _, meta = filter_by_scope(df_sorteos, df_bolillas, scope_id)
    n = len(s_filt)
    k_max = int(meta["k_max"])
    k_arr = s_filt["universo_k"].to_numpy(dtype=np.int32)
    balls_mat = s_filt[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int32)

    appeared = np.zeros((n, k_max), dtype=np.int32)
    row_rep = np.repeat(np.arange(n), 6)
    appeared[row_rep, balls_mat.ravel() - 1] = 1

    cooc_mat = appeared.T @ appeared
    rows = []
    for i in range(k_max):
        for j in range(i + 1, k_max):
            # Only draws where BOTH ball (i+1) and ball (j+1) existed in the drum
            avail_mask = k_arr >= (j + 1)
            n_ij = int(avail_mask.sum())
            if n_ij == 0:
                continue
            c_i = int(appeared[avail_mask, i].sum())
            c_j = int(appeared[avail_mask, j].sum())
            c_ij = int(cooc_mat[i, j])
            p_i = c_i / n_ij
            p_j = c_j / n_ij
            p_ij = c_ij / n_ij
            lift = (p_ij / (p_i * p_j)) if (p_i > 0 and p_j > 0) else 0.0
            exp_cooc = float(np.sum((6.0 / k_arr[avail_mask]) * (5.0 / (k_arr[avail_mask] - 1.0))))
            rows.append({
                "par": f"{i + 1:02d}-{j + 1:02d}",
                "bolilla_a": i + 1,
                "bolilla_b": j + 1,
                "sorteos_expuestos": n_ij,
                "co_ocurrencias": c_ij,
                "co_ocurrencias_esp": round(exp_cooc, 2),
                "p_a_pct": round(p_i * 100.0, 2),
                "p_b_pct": round(p_j * 100.0, 2),
                "p_ab_pct": round(p_ij * 100.0, 2),
                "lift": round(lift, 3),
            })

    pairs_df = pd.DataFrame(rows)
    filtered = pairs_df[pairs_df["co_ocurrencias"] >= min_cooccurrences].sort_values(
        ["lift", "co_ocurrencias"], ascending=[False, False]
    )
    top10_df = filtered.head(10).reset_index(drop=True)

    return {
        "scope_id": scope_id,
        "label": meta["label"],
        "n_sorteos": n,
        "k_max": k_max,
        "total_pares": int(len(pairs_df)),
        "min_coocurrencias_filtro": min_cooccurrences,
        "lift_medio_global": round(float(pairs_df["lift"].mean()), 4),
        "lift_mediana_global": round(float(pairs_df["lift"].median()), 4),
        "lift_std_global": round(float(pairs_df["lift"].std(ddof=1)), 4),
        "cooc_matrix": cooc_mat.astype(np.int16),
        "top10_pairs_df": top10_df,
        "top_pair": top10_df.iloc[0].to_dict() if not top10_df.empty else {},
    }


# ---------------------------------------------------------------------------
# TRACK 1 — APRENDIZAJE NO SUPERVISADO
# ---------------------------------------------------------------------------

def run_unsupervised_lab(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
) -> dict[str, Any]:
    """Run Co-occurrence Lift, PCA + K-Means geometry clustering, and Isolation Forest anomalies."""
    cooc_vigente = _compute_cooccurrence_lift(df_sorteos, df_bolillas, "REGIMEN_5_6_53", min_cooccurrences=2)
    cooc_moderna = _compute_cooccurrence_lift(df_sorteos, df_bolillas, "MODERNA_6_50_PLUS", min_cooccurrences=5)

    # Draw-level geometry dataset across all 1,355 unique draws (regime-standardized suma_z)
    df = df_sorteos.sort_values("Sorteo").reset_index(drop=True).copy()
    k_arr = df["universo_k"].to_numpy(dtype=np.float64)
    mu_k = 3.0 * (k_arr + 1.0)
    std_k = np.sqrt(((k_arr + 1.0) * (k_arr - 6.0)) / 2.0)
    df["suma_z"] = (df["suma_bolillas"].to_numpy(dtype=np.float64) - mu_k) / std_k

    geom_cols = [
        "suma_z",
        "std_bolillas",
        "amplitud_rango",
        "cant_pares",
        "consecutivos_adyacentes",
    ]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[geom_cols].to_numpy(dtype=np.float64))

    # PCA (2D) + K-Means (3 clusters)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(x_scaled)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(x_scaled)
    sil_score = float(silhouette_score(x_scaled, clusters))
    db_index = float(davies_bouldin_score(x_scaled, clusters))
    ch_index = float(calinski_harabasz_score(x_scaled, clusters))

    # DBSCAN density-based clustering (eps=1.1, min_samples=10)
    dbscan = DBSCAN(eps=1.1, min_samples=10)
    db_labels = dbscan.fit_predict(x_scaled)
    core_mask = np.zeros(len(x_scaled), dtype=bool)
    core_mask[dbscan.core_sample_indices_] = True
    noise_mask = db_labels == -1
    border_mask = (~core_mask) & (~noise_mask)
    n_db_clusters = len(set(db_labels) - {-1})

    valid_db = ~noise_mask
    if n_db_clusters >= 2 and valid_db.sum() > n_db_clusters:
        db_sil = round(float(silhouette_score(x_scaled[valid_db], db_labels[valid_db])), 5)
        db_dbi = round(float(davies_bouldin_score(x_scaled[valid_db], db_labels[valid_db])), 5)
        db_chi = round(float(calinski_harabasz_score(x_scaled[valid_db], db_labels[valid_db])), 3)
    else:
        db_sil, db_dbi, db_chi = None, None, None

    # Isolation Forest (5% contamination)
    iso = IsolationForest(contamination=0.05, random_state=42)
    iso_pred = iso.fit_predict(x_scaled)
    iso_scores = iso.decision_function(x_scaled)

    proj_df = pd.DataFrame({
        "Sorteo": df["Sorteo"].astype(int),
        "Fecha": df["Fecha"].dt.strftime("%Y-%m-%d"),
        "regimen_id": df["regimen_id"].astype(str),
        "universo_k": df["universo_k"].astype(int),
        "bolillas_str": df["bolillas_list"].apply(lambda lst: " ".join(f"{int(x):02d}" for x in lst)),
        "suma_bolillas": df["suma_bolillas"].astype(int),
        "suma_z": np.round(df["suma_z"], 3),
        "std_bolillas": np.round(df["std_bolillas"], 2),
        "amplitud_rango": df["amplitud_rango"].astype(int),
        "cant_pares": df["cant_pares"].astype(int),
        "consecutivos_adyacentes": df["consecutivos_adyacentes"].astype(int),
        "PC1": np.round(coords[:, 0], 4),
        "PC2": np.round(coords[:, 1], 4),
        "cluster": clusters.astype(int),
        "dbscan_label": db_labels.astype(int),
        "dbscan_rol": np.where(core_mask, "Núcleo", np.where(noise_mask, "Ruido", "Frontera")),
        "anomaly_score": np.round(iso_scores, 5),
        "es_anomalia": (iso_pred == -1),
    })

    anomalies_df = proj_df.sort_values("anomaly_score", ascending=True).head(15).reset_index(drop=True)
    most_anomalous = anomalies_df.iloc[0].to_dict()

    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=geom_cols,
        columns=["PC1_loading", "PC2_loading"],
    ).reset_index().rename(columns={"index": "feature"})

    cluster_summary_df = (
        proj_df.groupby("cluster", as_index=False)
        .agg(
            n_sorteos=("Sorteo", "count"),
            suma_z_media=("suma_z", "mean"),
            amplitud_media=("amplitud_rango", "mean"),
            pares_media=("cant_pares", "mean"),
            consecutivos_media=("consecutivos_adyacentes", "mean"),
        )
        .round(3)
    )

    return {
        "coocurrencia_vigente_6_53": cooc_vigente,
        "coocurrencia_moderna": cooc_moderna,
        "pca_kmeans": {
            "n_sorteos": int(len(df)),
            "features_usadas": geom_cols,
            "explained_variance_ratio": [round(float(v), 5) for v in pca.explained_variance_ratio_],
            "explained_variance_total_pct": round(float(pca.explained_variance_ratio_.sum() * 100.0), 2),
            "silhouette_score": round(sil_score, 5),
            "davies_bouldin_index": round(db_index, 5),
            "calinski_harabasz_index": round(ch_index, 3),
            "loadings_df": loadings_df,
            "cluster_summary_df": cluster_summary_df,
            "projection_df": proj_df,
        },
        "dbscan": {
            "eps": 1.1,
            "min_samples": 10,
            "n_clusters": int(n_db_clusters),
            "n_core_points": int(core_mask.sum()),
            "pct_core_points": round(float(core_mask.mean() * 100.0), 2),
            "n_border_points": int(border_mask.sum()),
            "pct_border_points": round(float(border_mask.mean() * 100.0), 2),
            "n_noise_points": int(noise_mask.sum()),
            "pct_noise_points": round(float(noise_mask.mean() * 100.0), 2),
            "silhouette_score": db_sil,
            "davies_bouldin_index": db_dbi,
            "calinski_harabasz_index": db_chi,
        },
        "isolation_forest": {
            "contamination": 0.05,
            "n_anomalias_detectadas": int(proj_df["es_anomalia"].sum()),
            "pct_anomalias": round(float(proj_df["es_anomalia"].mean() * 100.0), 2),
            "sorteo_mas_anomalo": most_anomalous,
            "top15_anomalias_df": anomalies_df,
        },
    }


# ---------------------------------------------------------------------------
# TRACK 2 — APRENDIZAJE SUPERVISADO TABULAR WALK-FORWARD
# ---------------------------------------------------------------------------

def run_supervised_walkforward(
    panel_df: pd.DataFrame,
    next_draw_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate Null 6/K vs LogisticRegression vs RandomForest vs XGBoost across 5 temporal folds."""
    fold_records: list[dict[str, Any]] = []
    fold5_importances: dict[str, dict[str, float]] = {}

    for spec in WALKFORWARD_FOLDS:
        fold_id = spec["fold"]
        train_df = panel_df[panel_df["Sorteo"] <= spec["train_max_sorteo"]].copy()
        test_df = panel_df[
            (panel_df["Sorteo"] >= spec["test_min_sorteo"])
            & (panel_df["Sorteo"] <= spec["test_max_sorteo"])
        ].copy()

        # Strict temporal anti-leakage assertion
        assert int(train_df["Sorteo"].max()) < int(test_df["Sorteo"].min()), (
            f"Leakage temporal en Fold {fold_id}"
        )

        x_train = train_df[CAUSAL_FEATURE_COLS].to_numpy(dtype=np.float64)
        y_train = train_df["is_drawn"].to_numpy(dtype=np.int32)
        x_test = test_df[CAUSAL_FEATURE_COLS].to_numpy(dtype=np.float64)
        p_null = test_df["theoretical_prior"].to_numpy(dtype=np.float64)

        # Compute class weight strictly on training fold
        pos_train = float(y_train.sum())
        neg_train = float(len(y_train) - pos_train)
        spw_train = neg_train / max(pos_train, 1.0)

        n_test_draws = int(test_df["Sorteo"].nunique())
        n_train_draws = int(train_df["Sorteo"].nunique())

        # 1. Null theoretical model (6/K)
        m_null = _evaluate_binary_and_top6(test_df, p_null, is_null_model=True)
        fold_records.append({
            "fold": fold_id,
            "fold_label": spec["label"],
            "train_max_sorteo": int(train_df["Sorteo"].max()),
            "test_min_sorteo": int(test_df["Sorteo"].min()),
            "test_max_sorteo": int(test_df["Sorteo"].max()),
            "n_train_draws": n_train_draws,
            "n_test_draws": n_test_draws,
            "modelo": "Modelo Nulo (Azar Teórico 6/K)",
            **m_null,
        })

        # 2. Logistic Regression (L2) with StandardScaler strictly inside train
        lr_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=42)),
        ])
        lr_pipe.fit(x_train, y_train)
        p_lr = lr_pipe.predict_proba(x_test)[:, 1]
        m_lr = _evaluate_binary_and_top6(test_df, p_lr)
        fold_records.append({
            "fold": fold_id,
            "fold_label": spec["label"],
            "train_max_sorteo": int(train_df["Sorteo"].max()),
            "test_min_sorteo": int(test_df["Sorteo"].min()),
            "test_max_sorteo": int(test_df["Sorteo"].max()),
            "n_train_draws": n_train_draws,
            "n_test_draws": n_test_draws,
            "modelo": "Regresión Logística (L2)",
            **m_lr,
        })

        # 3. Random Forest
        rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=4,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(x_train, y_train)
        p_rf = rf.predict_proba(x_test)[:, 1]
        m_rf = _evaluate_binary_and_top6(test_df, p_rf)
        fold_records.append({
            "fold": fold_id,
            "fold_label": spec["label"],
            "train_max_sorteo": int(train_df["Sorteo"].max()),
            "test_min_sorteo": int(test_df["Sorteo"].min()),
            "test_max_sorteo": int(test_df["Sorteo"].max()),
            "n_train_draws": n_train_draws,
            "n_test_draws": n_test_draws,
            "modelo": "Random Forest (depth=4)",
            **m_rf,
        })

        # 4. XGBoost Classifier with train-only scale_pos_weight + exact prior-odds recalibration
        xgb = XGBClassifier(
            max_depth=3,
            learning_rate=0.03,
            n_estimators=120,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw_train,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        xgb.fit(x_train, y_train)
        p_xgb_raw = xgb.predict_proba(x_test)[:, 1]
        p_xgb = _recalibrate_weighted_proba(p_xgb_raw, spw_train)
        m_xgb = _evaluate_binary_and_top6(test_df, p_xgb)
        fold_records.append({
            "fold": fold_id,
            "fold_label": spec["label"],
            "train_max_sorteo": int(train_df["Sorteo"].max()),
            "test_min_sorteo": int(test_df["Sorteo"].min()),
            "test_max_sorteo": int(test_df["Sorteo"].max()),
            "n_train_draws": n_train_draws,
            "n_test_draws": n_test_draws,
            "modelo": "XGBoost Classifier",
            **m_xgb,
        })

        if fold_id == 5:
            fold5_importances["Random Forest (depth=4)"] = {
                col: round(float(val), 5)
                for col, val in zip(CAUSAL_FEATURE_COLS, rf.feature_importances_)
            }
            fold5_importances["XGBoost Classifier"] = {
                col: round(float(val), 5)
                for col, val in zip(CAUSAL_FEATURE_COLS, xgb.feature_importances_)
            }

    folds_df = pd.DataFrame(fold_records)

    model_order = [
        "Modelo Nulo (Azar Teórico 6/K)",
        "Regresión Logística (L2)",
        "Random Forest (depth=4)",
        "XGBoost Classifier",
    ]
    summary_wf_df = (
        folds_df.groupby("modelo", as_index=False)[
            ["log_loss", "brier_score", "roc_auc", "pr_auc", "top6_hits_avg", "top6_hits_teorico"]
        ]
        .mean()
        .round(5)
    )
    summary_wf_df["_ord"] = summary_wf_df["modelo"].apply(lambda m: model_order.index(m))
    summary_wf_df = summary_wf_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    fold5_df = folds_df[folds_df["fold"] == 5].copy().reset_index(drop=True)

    # Fit final models on full continuous panel (17..1355) to inspect next hypothetical draw (1356, K=53)
    x_all = panel_df[CAUSAL_FEATURE_COLS].to_numpy(dtype=np.float64)
    y_all = panel_df["is_drawn"].to_numpy(dtype=np.int32)
    x_next = next_draw_df[CAUSAL_FEATURE_COLS].to_numpy(dtype=np.float64)
    spw_all = float(len(y_all) - y_all.sum()) / max(float(y_all.sum()), 1.0)

    lr_full = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=42)),
    ]).fit(x_all, y_all)

    rf_full = RandomForestClassifier(
        n_estimators=150, max_depth=4, min_samples_leaf=20, random_state=42, n_jobs=-1
    ).fit(x_all, y_all)

    xgb_full = XGBClassifier(
        max_depth=3,
        learning_rate=0.03,
        n_estimators=120,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw_all,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ).fit(x_all, y_all)

    next_probs_df = pd.DataFrame({
        "bolilla": next_draw_df["bolilla"].astype(int),
        "prob_teorica_pct": np.round(next_draw_df["theoretical_prior"] * 100.0, 2),
        "prob_logreg_pct": np.round(lr_full.predict_proba(x_next)[:, 1] * 100.0, 2),
        "prob_rf_pct": np.round(rf_full.predict_proba(x_next)[:, 1] * 100.0, 2),
        "prob_xgb_pct": np.round(
            _recalibrate_weighted_proba(xgb_full.predict_proba(x_next)[:, 1], spw_all) * 100.0, 2
        ),
        "lag_sorteos": next_draw_df["lag_sorteos"].astype(int),
        "z_score_causal": np.round(next_draw_df["z_score_causal"], 3),
    }).sort_values("prob_xgb_pct", ascending=False).reset_index(drop=True)

    importances_df = pd.DataFrame({
        "feature": CAUSAL_FEATURE_COLS,
        "xgb_importance_fold5": [fold5_importances["XGBoost Classifier"][c] for c in CAUSAL_FEATURE_COLS],
        "rf_importance_fold5": [fold5_importances["Random Forest (depth=4)"][c] for c in CAUSAL_FEATURE_COLS],
        "xgb_importance_full": np.round(xgb_full.feature_importances_, 5),
        "rf_importance_full": np.round(rf_full.feature_importances_, 5),
    }).sort_values("xgb_importance_fold5", ascending=False).reset_index(drop=True)

    return {
        "n_folds": len(WALKFORWARD_FOLDS),
        "feature_cols": CAUSAL_FEATURE_COLS,
        "folds_df": folds_df,
        "summary_walkforward_df": summary_wf_df,
        "fold5_vigente_df": fold5_df,
        "feature_importances_df": importances_df,
        "next_draw_predictions_df": next_probs_df,
        "next_draw_prob_range_xgb_pct": [
            float(next_probs_df["prob_xgb_pct"].min()),
            float(next_probs_df["prob_xgb_pct"].max()),
        ],
    }


# ---------------------------------------------------------------------------
# TRACK 3 — DEEP LEARNING SECUENCIAL REAL (MLP MULTI-LABEL 35 ÉPOCAS)
# ---------------------------------------------------------------------------

def run_neural_sequence_lab(
    seq_data: dict[str, Any],
    n_epochs: int = 35,
    split_sorteo: int = 1280,
) -> dict[str, Any]:
    """Train a real multi-label sequential MLP epoch-by-epoch via partial_fit on 10-draw windows."""
    x_3d = seq_data["X"]  # (M, W, 53)
    y_all = seq_data["Y"].astype(np.int32)  # (M, 53)
    mask_all = seq_data["active_mask"]
    sorteo_ids = seq_data["sorteo_ids"]

    m_total, w_size, k_max = x_3d.shape
    x_flat = x_3d.reshape(m_total, w_size * k_max)

    train_idx = sorteo_ids < split_sorteo
    val_idx = sorteo_ids >= split_sorteo

    assert int(sorteo_ids[train_idx].max()) < int(sorteo_ids[val_idx].min())

    x_train, y_train, mask_train = x_flat[train_idx], y_all[train_idx], mask_all[train_idx]
    x_val, y_val, mask_val = x_flat[val_idx], y_all[val_idx], mask_all[val_idx]

    # Exact theoretical binary cross-entropy floor for K=53: -[p*ln(p) + (1-p)*ln(1-p)]
    p_53 = 6.0 / 53.0
    bce_floor_53 = float(-(p_53 * math.log(p_53) + (1.0 - p_53) * math.log(1.0 - p_53)))

    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=0.005,
        batch_size=64,
        random_state=42,
    )

    classes = np.arange(k_max)
    batch_size = 64
    history_rows = []
    n_train = len(x_train)

    for epoch in range(1, n_epochs + 1):
        rng = np.random.default_rng(42 + epoch)
        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            batch_ids = perm[start : start + batch_size]
            if epoch == 1 and start == 0:
                mlp.partial_fit(x_train[batch_ids], y_train[batch_ids], classes=classes)
            else:
                mlp.partial_fit(x_train[batch_ids], y_train[batch_ids])

        p_tr = mlp.predict_proba(x_train)
        p_va = mlp.predict_proba(x_val)

        tr_loss = _masked_bce(y_train, p_tr, mask_train)
        va_loss = _masked_bce(y_val, p_va, mask_val)

        history_rows.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "theoretical_bce_floor": round(bce_floor_53, 5),
            "overfitting_gap": round(va_loss - tr_loss, 5),
        })

    history_df = pd.DataFrame(history_rows)

    # Final OOT validation metrics on REGIMEN_5_6_53 (76 draws)
    p_val_final = mlp.predict_proba(x_val)
    y_val_flat = y_val[mask_val]
    p_val_flat = np.clip(p_val_final[mask_val], 1e-7, 1.0 - 1e-7)
    val_roc = float(roc_auc_score(y_val_flat, p_val_flat))
    val_brier = float(brier_score_loss(y_val_flat, p_val_flat))
    val_pr = float(average_precision_score(y_val_flat, p_val_flat))

    # Top-6 hits on validation draws
    top6_hits = []
    for i in range(len(y_val)):
        top6_idx = np.argsort(-p_val_final[i])[:6]
        top6_hits.append(int(y_val[i, top6_idx].sum()))
    val_top6_avg = float(np.mean(top6_hits))

    return {
        "architecture": f"MLP Secuencial ({w_size}x{k_max} -> 128 -> 64 -> {k_max}, ReLU/Adam)",
        "window_size": w_size,
        "n_epochs": n_epochs,
        "n_train_sequences": int(n_train),
        "n_val_sequences": int(len(x_val)),
        "train_max_sorteo": int(sorteo_ids[train_idx].max()),
        "val_min_sorteo": int(sorteo_ids[val_idx].min()),
        "val_max_sorteo": int(sorteo_ids[val_idx].max()),
        "theoretical_bce_floor_6_53": round(bce_floor_53, 5),
        "epoch1_train_loss": float(history_df.iloc[0]["train_loss"]),
        "epoch1_val_loss": float(history_df.iloc[0]["val_loss"]),
        "epoch_final_train_loss": float(history_df.iloc[-1]["train_loss"]),
        "epoch_final_val_loss": float(history_df.iloc[-1]["val_loss"]),
        "best_val_epoch": int(history_df.loc[history_df["val_loss"].idxmin(), "epoch"]),
        "best_val_loss": float(history_df["val_loss"].min()),
        "val_roc_auc": round(val_roc, 5),
        "val_pr_auc": round(val_pr, 5),
        "val_brier_score": round(val_brier, 5),
        "val_top6_hits_avg": round(val_top6_avg, 4),
        "val_top6_hits_teorico": round(36.0 / 53.0, 4),
        "history_df": history_df,
    }


# ---------------------------------------------------------------------------
# TRACK 4 — INFERENCIA BAYESIANA CONJUGADA BETA-BINOMIAL
# ---------------------------------------------------------------------------

def run_bayesian_conjugate_audit(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    scope_id: str = "REGIMEN_5_6_53",
    prior_strength: float = 50.0,
) -> dict[str, Any]:
    """Exact Beta-Binomial conjugate Bayesian update with 95% credible intervals & Savage-Dickey BF."""
    s_filt, b_filt, meta = filter_by_scope(df_sorteos, df_bolillas, scope_id)
    freq_res = analyze_ball_frequencies(s_filt, b_filt, meta)
    tbl = freq_res["table"]

    rows = []
    for r in tbl.itertuples(index=False):
        n_exp = float(r.sorteos_expuestos)
        hits = float(r.frecuencia_obs)
        p0 = float(r.tasa_teorica_pct) / 100.0
        mle = hits / n_exp if n_exp > 0 else p0

        alpha_0 = prior_strength * p0
        beta_0 = prior_strength * (1.0 - p0)
        alpha_post = alpha_0 + hits
        beta_post = beta_0 + (n_exp - hits)

        post_mean = alpha_post / (alpha_post + beta_post)
        ci_lo, ci_hi = stats.beta.ppf([0.025, 0.975], alpha_post, beta_post)
        shrinkage = prior_strength / (prior_strength + n_exp)

        # Savage-Dickey Bayes Factor BF_01 = p(theta=p0 | data) / p(theta=p0)
        prior_dens = float(stats.beta.pdf(p0, alpha_0, beta_0))
        post_dens = float(stats.beta.pdf(p0, alpha_post, beta_post))
        bf_01 = post_dens / prior_dens if prior_dens > 0 else 1.0

        rows.append({
            "bolilla": int(r.bolilla),
            "sorteos_expuestos": int(r.sorteos_expuestos),
            "apariciones": int(r.frecuencia_obs),
            "alpha_post": round(alpha_post, 3),
            "beta_post": round(beta_post, 3),
            "prior_prob_pct": round(p0 * 100.0, 3),
            "empirical_mle_pct": round(mle * 100.0, 3),
            "posterior_mean_pct": round(post_mean * 100.0, 3),
            "ci95_low_pct": round(float(ci_lo) * 100.0, 3),
            "ci95_high_pct": round(float(ci_hi) * 100.0, 3),
            "shrinkage_factor": round(shrinkage, 4),
            "bayes_factor_h0_vs_h1": round(bf_01, 4),
            "ic95_cubre_teorico": bool(ci_lo <= p0 <= ci_hi),
        })

    bayes_df = pd.DataFrame(rows).sort_values("posterior_mean_pct", ascending=False).reset_index(drop=True)
    top_row = bayes_df.iloc[0]
    bot_row = bayes_df.iloc[-1]

    return {
        "scope_id": scope_id,
        "label": meta["label"],
        "n_sorteos": int(meta["n_sorteos"]),
        "k_max": int(meta["k_max"]),
        "prior_strength_kappa": float(prior_strength),
        "pct_bolillas_ic95_cubre_teorico": round(float(bayes_df["ic95_cubre_teorico"].mean() * 100.0), 2),
        "bf01_mediano": round(float(bayes_df["bayes_factor_h0_vs_h1"].median()), 4),
        "bf01_min": round(float(bayes_df["bayes_factor_h0_vs_h1"].min()), 4),
        "pct_bf01_favor_h0": round(float((bayes_df["bayes_factor_h0_vs_h1"] >= 1.0).mean() * 100.0), 2),
        "bolilla_mayor_posterior": {
            "bolilla": int(top_row["bolilla"]),
            "empirical_mle_pct": float(top_row["empirical_mle_pct"]),
            "posterior_mean_pct": float(top_row["posterior_mean_pct"]),
            "ci95_low_pct": float(top_row["ci95_low_pct"]),
            "ci95_high_pct": float(top_row["ci95_high_pct"]),
            "bayes_factor_h0_vs_h1": float(top_row["bayes_factor_h0_vs_h1"]),
        },
        "bolilla_menor_posterior": {
            "bolilla": int(bot_row["bolilla"]),
            "empirical_mle_pct": float(bot_row["empirical_mle_pct"]),
            "posterior_mean_pct": float(bot_row["posterior_mean_pct"]),
            "ci95_low_pct": float(bot_row["ci95_low_pct"]),
            "ci95_high_pct": float(bot_row["ci95_high_pct"]),
            "bayes_factor_h0_vs_h1": float(bot_row["bayes_factor_h0_vs_h1"]),
        },
        "table": bayes_df,
    }


# ---------------------------------------------------------------------------
# TRACK 5 — FAMILIAS DE ÁRBOLES / SVM / KNN Y CURVAS DE HIPERPARÁMETROS (FASE 6A)
# ---------------------------------------------------------------------------

def run_hyperparameter_and_trees_lab(
    panel_df: pd.DataFrame,
    split_sorteo: int = 1280,
) -> dict[str, Any]:
    """Benchmark additional algorithm families and generate 4 real bias-variance hyperparameter curves.

    Uses strict temporal split: Train (Sorteo < 1280) vs Out-of-Time Val (REGIMEN_5_6_53, 76 draws).
    """
    train_df = panel_df[panel_df["Sorteo"] < split_sorteo].copy()
    val_df = panel_df[panel_df["Sorteo"] >= split_sorteo].copy()

    assert int(train_df["Sorteo"].max()) < int(val_df["Sorteo"].min())

    x_train = train_df[CAUSAL_FEATURE_COLS].to_numpy(dtype=np.float64)
    y_train = train_df["is_drawn"].to_numpy(dtype=np.int32)
    x_val = val_df[CAUSAL_FEATURE_COLS].to_numpy(dtype=np.float64)
    y_val = val_df["is_drawn"].to_numpy(dtype=np.int32)
    p_null_val = val_df["theoretical_prior"].to_numpy(dtype=np.float64)

    scaler = StandardScaler().fit(x_train)
    x_train_sc = scaler.transform(x_train)
    x_val_sc = scaler.transform(x_val)

    pos_tr = float(y_train.sum())
    spw_tr = float(len(y_train) - pos_tr) / max(pos_tr, 1.0)
    p_53 = 6.0 / 53.0
    bce_floor_53 = float(-(p_53 * math.log(p_53) + (1.0 - p_53) * math.log(1.0 - p_53)))

    # 1. Extended algorithm families benchmark on OOT 6/53
    bench_rows: list[dict[str, Any]] = []
    m_null = _evaluate_binary_and_top6(val_df, p_null_val, is_null_model=True)
    bench_rows.append({"modelo": "Modelo Nulo (Azar Teórico 6/53)", "familia": "Baseline Teórico", "requiere_escalamiento": False, **m_null})

    # Recent temporal subset (last 8,000 causal rows <= 1279) for O(n^2) RBF SVM speed
    x_svm_tr = x_train_sc[-8000:]
    y_svm_tr = y_train[-8000:]

    models_spec = [
        ("Decision Tree (depth=4)", "Árbol Individual", False, DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=42), x_train, x_val),
        ("Extra Trees (depth=4)", "Árboles (Bagging)", False, ExtraTreesClassifier(n_estimators=120, max_depth=4, min_samples_leaf=20, random_state=42, n_jobs=-1), x_train, x_val),
        ("AdaBoost (n=60)", "Árboles (Boosting)", False, AdaBoostClassifier(n_estimators=60, learning_rate=0.5, random_state=42), x_train, x_val),
        ("HistGradientBoosting (depth=3)", "Árboles (Boosting)", False, HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, random_state=42), x_train, x_val),
        ("KNN (k=50, escalado)", "Distancias", True, KNeighborsClassifier(n_neighbors=50, n_jobs=-1), x_train_sc, x_val_sc),
        ("SVM RBF Calibrado (C=1.0)", "Kernel / Margen", True, SVC(kernel="rbf", C=1.0, probability=True, random_state=42), x_svm_tr, x_val_sc),
    ]

    for name, fam, req_sc, clf, x_tr_use, x_va_use in models_spec:
        y_tr_use = y_svm_tr if "SVM" in name else y_train
        clf.fit(x_tr_use, y_tr_use)
        p_va = clf.predict_proba(x_va_use)[:, 1]
        metrics = _evaluate_binary_and_top6(val_df, p_va)
        bench_rows.append({"modelo": name, "familia": fam, "requiere_escalamiento": req_sc, **metrics})

    extended_benchmark_df = pd.DataFrame(bench_rows)

    # 2. Four real Bias-Variance hyperparameter sensitivity curves (Train vs OOT Val Log-Loss)
    def _ll(y_t: np.ndarray, p_hat: np.ndarray) -> float:
        return round(float(log_loss(y_t, np.clip(p_hat, 1e-7, 1.0 - 1e-7), labels=[0, 1])), 5)

    # Curve 1: max_depth in Random Forest
    rf_depth_rows = []
    for depth in [1, 2, 3, 4, 6, 8, 12]:
        rf_c = RandomForestClassifier(n_estimators=80, max_depth=depth, min_samples_leaf=10, random_state=42, n_jobs=-1)
        rf_c.fit(x_train, y_train)
        tr_ll = _ll(y_train, rf_c.predict_proba(x_train)[:, 1])
        va_ll = _ll(y_val, rf_c.predict_proba(x_val)[:, 1])
        rf_depth_rows.append({
            "valor": depth,
            "train_log_loss": tr_ll,
            "val_log_loss": va_ll,
            "piso_teorico": round(bce_floor_53, 5),
            "gap_overfitting": round(va_ll - tr_ll, 5),
        })

    # Curve 2: n_estimators in XGBoost (train-only spw + exact odds recalibration)
    xgb_est_rows = []
    for n_est in [10, 30, 60, 120, 200]:
        xgb_c = XGBClassifier(
            max_depth=3,
            learning_rate=0.03,
            n_estimators=n_est,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw_tr,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        xgb_c.fit(x_train, y_train)
        p_tr_cal = _recalibrate_weighted_proba(xgb_c.predict_proba(x_train)[:, 1], spw_tr)
        p_va_cal = _recalibrate_weighted_proba(xgb_c.predict_proba(x_val)[:, 1], spw_tr)
        tr_ll = _ll(y_train, p_tr_cal)
        va_ll = _ll(y_val, p_va_cal)
        xgb_est_rows.append({
            "valor": n_est,
            "train_log_loss": tr_ll,
            "val_log_loss": va_ll,
            "piso_teorico": round(bce_floor_53, 5),
            "gap_overfitting": round(va_ll - tr_ll, 5),
        })

    # Curve 3: C in Logistic Regression (scaled strictly on train)
    lr_c_rows = []
    for c_val in [0.001, 0.01, 0.1, 1.0, 10.0, 50.0]:
        lr_c = LogisticRegression(C=c_val, max_iter=500, random_state=42)
        lr_c.fit(x_train_sc, y_train)
        tr_ll = _ll(y_train, lr_c.predict_proba(x_train_sc)[:, 1])
        va_ll = _ll(y_val, lr_c.predict_proba(x_val_sc)[:, 1])
        lr_c_rows.append({
            "valor": c_val,
            "train_log_loss": tr_ll,
            "val_log_loss": va_ll,
            "piso_teorico": round(bce_floor_53, 5),
            "gap_overfitting": round(va_ll - tr_ll, 5),
        })

    # Curve 4: n_neighbors in KNN (scaled strictly on train)
    knn_rows = []
    for k_nb in [5, 15, 30, 60, 120, 250]:
        knn_c = KNeighborsClassifier(n_neighbors=k_nb, n_jobs=-1)
        knn_c.fit(x_train_sc, y_train)
        tr_ll = _ll(y_train, knn_c.predict_proba(x_train_sc)[:, 1])
        va_ll = _ll(y_val, knn_c.predict_proba(x_val_sc)[:, 1])
        knn_rows.append({
            "valor": k_nb,
            "train_log_loss": tr_ll,
            "val_log_loss": va_ll,
            "piso_teorico": round(bce_floor_53, 5),
            "gap_overfitting": round(va_ll - tr_ll, 5),
        })

    return {
        "split_sorteo": int(split_sorteo),
        "n_train_rows": int(len(train_df)),
        "n_val_rows": int(len(val_df)),
        "theoretical_bce_floor_6_53": round(bce_floor_53, 5),
        "extended_benchmark_df": extended_benchmark_df,
        "curves": {
            "rf_max_depth": pd.DataFrame(rf_depth_rows),
            "xgb_n_estimators": pd.DataFrame(xgb_est_rows),
            "logreg_C": pd.DataFrame(lr_c_rows),
            "knn_n_neighbors": pd.DataFrame(knn_rows),
        },
    }


# ---------------------------------------------------------------------------
# Full Pipeline & Artifact Exporter
# ---------------------------------------------------------------------------

def run_and_export_phase3() -> dict[str, Any]:
    """Run all 5 tracks, serialize compact joblib artifacts (< 2 MB), and write JSON metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    df_sorteos, df_bolillas = load_processed_datasets()

    panel_df = build_causal_ball_panel(df_sorteos, df_bolillas, min_sorteo=17)
    next_draw_df = build_next_draw_feature_frame(df_sorteos, min_sorteo=17, next_k=53, next_is_sunday=0)
    seq_data = build_sequence_tensors(df_sorteos, window_size=10, k_max=53, min_sorteo=17)

    track1 = run_unsupervised_lab(df_sorteos, df_bolillas)
    track2 = run_supervised_walkforward(panel_df, next_draw_df)
    track3 = run_neural_sequence_lab(seq_data, n_epochs=35, split_sorteo=1280)
    track4_by_scope = {
        sid: run_bayesian_conjugate_audit(df_sorteos, df_bolillas, scope_id=sid, prior_strength=50.0)
        for sid in ("REGIMEN_5_6_53", "REGIMEN_4_6_50", "MODERNA_6_50_PLUS", "ALL")
    }
    track5 = run_hyperparameter_and_trees_lab(panel_df, split_sorteo=1280)

    artifacts = {
        "metadata": {
            "panel_rows": int(len(panel_df)),
            "panel_sorteos": int(panel_df["Sorteo"].nunique()),
            "causal_features": CAUSAL_FEATURE_COLS,
            "sequence_window_size": int(seq_data["window_size"]),
        },
        "track1_unsupervised": track1,
        "track2_supervised": track2,
        "track3_neural": track3,
        "track4_bayesian": track4_by_scope,
        "track5_hyperparameters": track5,
    }

    joblib.dump(artifacts, ARTIFACTS_PATH, compress=3)
    artifact_bytes = ARTIFACTS_PATH.stat().st_size
    assert artifact_bytes < 2 * 1024 * 1024, (
        f"Artefacto joblib supera 2 MB: {artifact_bytes} bytes"
    )

    metrics_summary = {
        "artifact": {
            "path": "models/phase3_ml_artifacts.joblib",
            "size_bytes": int(artifact_bytes),
            "size_kb": round(artifact_bytes / 1024.0, 2),
        },
        "panel": artifacts["metadata"],
        "track1_unsupervised": {
            "coocurrencia_vigente_6_53": {
                k: v for k, v in track1["coocurrencia_vigente_6_53"].items()
                if k not in {"cooc_matrix", "top10_pairs_df"}
            },
            "coocurrencia_moderna": {
                k: v for k, v in track1["coocurrencia_moderna"].items()
                if k not in {"cooc_matrix", "top10_pairs_df"}
            },
            "pca_kmeans": {
                k: v for k, v in track1["pca_kmeans"].items()
                if k not in {"loadings_df", "cluster_summary_df", "projection_df"}
            },
            "dbscan": track1["dbscan"],
            "isolation_forest": {
                k: v for k, v in track1["isolation_forest"].items()
                if k != "top15_anomalias_df"
            },
        },
        "track2_supervised": {
            "n_folds": track2["n_folds"],
            "summary_walkforward": track2["summary_walkforward_df"].to_dict(orient="records"),
            "fold5_vigente_6_53": track2["fold5_vigente_df"].to_dict(orient="records"),
            "top5_xgb_features_fold5": track2["feature_importances_df"].head(5).to_dict(orient="records"),
            "next_draw_prob_range_xgb_pct": track2["next_draw_prob_range_xgb_pct"],
        },
        "track3_neural": {
            k: v for k, v in track3.items() if k != "history_df"
        },
        "track4_bayesian": {
            sid: {k: v for k, v in res.items() if k != "table"}
            for sid, res in track4_by_scope.items()
        },
        "track5_hyperparameters": {
            "split_sorteo": track5["split_sorteo"],
            "n_train_rows": track5["n_train_rows"],
            "n_val_rows": track5["n_val_rows"],
            "theoretical_bce_floor_6_53": track5["theoretical_bce_floor_6_53"],
            "extended_benchmark": track5["extended_benchmark_df"].to_dict(orient="records"),
            "curves": {
                cname: cdf.to_dict(orient="records")
                for cname, cdf in track5["curves"].items()
            },
        },
    }

    METRICS_JSON_PATH.write_text(json.dumps(metrics_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics_summary


if __name__ == "__main__":
    summary = run_and_export_phase3()
    print(f"Artefacto guardado: {ARTIFACTS_PATH} ({summary['artifact']['size_kb']} KB)")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
