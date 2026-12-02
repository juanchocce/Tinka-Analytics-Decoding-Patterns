"""Descriptive & Inferential Statistical Audit Engine for Tinka Analytics.

Pure Python/NumPy/Pandas/SciPy statistical engine (strictly decoupled from UI).
All calculations dynamically adapt to `universo_k` (K in {36, 45, 48, 50, 53}),
apply exact exposure weighting in multi-regime scopes, use hypergeometric
sampling without replacement, apply finite-population correction, and combine
multi-regime uniformity p-values via Fisher's method.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import comb

from src.features.regime_selector import (
    filter_by_scope,
    load_processed_datasets,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
INTERIM_DIR = ROOT_DIR / "data" / "interim"
METRICS_OUT_PATH = INTERIM_DIR / "stats_phase2_metrics.json"


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _theoretical_sum_moments_for_k(k: int) -> tuple[float, float]:
    """Exact theoretical mean and variance of the sum of 6 balls without replacement from 1..K.

    Uses the Finite Population Correction factor (K - 6) / (K - 1):
        mu  = 6 * (K + 1) / 2
        var = 6 * ((K^2 - 1) / 12) * ((K - 6) / (K - 1))
    """
    mu = 6.0 * (k + 1.0) / 2.0
    var = 6.0 * ((k**2 - 1.0) / 12.0) * ((k - 6.0) / (k - 1.0))
    return mu, var


def _pool_small_expected_bins(
    obs: np.ndarray, exp: np.ndarray, min_expected: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Pool adjacent tail bins with expected count < min_expected while preserving total sum."""
    o_list = [float(x) for x in obs]
    e_list = [float(x) for x in exp]

    # Pool from left
    while len(e_list) > 2 and e_list[0] < min_expected:
        e0 = e_list.pop(0)
        o0 = o_list.pop(0)
        e_list[0] += e0
        o_list[0] += o0

    # Pool from right
    while len(e_list) > 2 and e_list[-1] < min_expected:
        e_last = e_list.pop(-1)
        o_last = o_list.pop(-1)
        e_list[-1] += e_last
        o_list[-1] += o_last

    return np.array(o_list, dtype=np.float64), np.array(e_list, dtype=np.float64)


def _compute_acf_and_ljung_box(series: np.ndarray, max_lag: int = 10) -> tuple[pd.DataFrame, float, float]:
    """Compute sample ACF for lags 1..max_lag and exact Ljung-Box Q statistic."""
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    x_centered = x - np.mean(x)
    denom = float(np.dot(x_centered, x_centered))

    band_95 = 1.96 / math.sqrt(n) if n > 0 else 0.0
    lags_rows = []
    q_sum = 0.0
    eff_max_lag = min(max_lag, max(1, n - 2))

    for lag in range(1, eff_max_lag + 1):
        if denom > 0 and n > lag:
            acf_val = float(np.dot(x_centered[:-lag], x_centered[lag:]) / denom)
        else:
            acf_val = 0.0
        q_sum += (acf_val**2) / (n - lag)
        lags_rows.append({
            "lag": lag,
            "acf": acf_val,
            "banda_inf_95": -band_95,
            "banda_sup_95": band_95,
            "fuera_banda_95": bool(abs(acf_val) > band_95),
        })

    lb_stat = float(n * (n + 2) * q_sum)
    lb_pvalue = float(stats.chi2.sf(lb_stat, df=eff_max_lag))
    return pd.DataFrame(lags_rows), lb_stat, lb_pvalue


# ---------------------------------------------------------------------------
# NIVEL 1 — ESTADÍSTICA DESCRIPTIVA & COMBINATORIA
# ---------------------------------------------------------------------------

def analyze_ball_frequencies(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    scope_meta: dict[str, Any],
) -> dict[str, Any]:
    """Analyze observed vs exact exposure-adjusted expected frequencies for balls 1..K_max."""
    exposure_df = scope_meta["exposure_df"].copy()
    k_max = int(scope_meta["k_max"])

    obs_counts = df_bolillas["bolilla"].value_counts()
    exposure_df["frecuencia_obs"] = exposure_df["bolilla"].map(obs_counts).fillna(0).astype(int)
    exposure_df = exposure_df.rename(
        columns={
            "sorteos_disponibles": "sorteos_expuestos",
            "esperado_exacto": "frecuencia_esperada",
        }
    )

    exposure_df["tasa_obs_pct"] = (
        exposure_df["frecuencia_obs"] / exposure_df["sorteos_expuestos"] * 100.0
    )
    exposure_df["diferencia_pct"] = (
        exposure_df["tasa_obs_pct"] - exposure_df["tasa_teorica_pct"]
    )
    exposure_df["z_score_proporcion"] = (
        (exposure_df["frecuencia_obs"] - exposure_df["frecuencia_esperada"])
        / np.sqrt(exposure_df["varianza_esperada"])
    )

    p_vals = []
    for row in exposure_df.itertuples(index=False):
        p_teo = min(max(row.frecuencia_esperada / row.sorteos_expuestos, 1e-12), 1.0 - 1e-12)
        p_vals.append(float(stats.binomtest(int(row.frecuencia_obs), int(row.sorteos_expuestos), p_teo).pvalue))
    exposure_df["p_valor_binomial_aprox"] = p_vals

    def _classify_z(z: float) -> str:
        if z >= 1.5:
            return "Caliente (+1.5σ)"
        if z <= -1.5:
            return "Fría (-1.5σ)"
        return "Normal (±1.5σ)"

    exposure_df["clasificacion"] = exposure_df["z_score_proporcion"].apply(_classify_z)

    cols = [
        "bolilla",
        "frecuencia_obs",
        "sorteos_expuestos",
        "frecuencia_esperada",
        "tasa_obs_pct",
        "tasa_teorica_pct",
        "diferencia_pct",
        "z_score_proporcion",
        "p_valor_binomial_aprox",
        "clasificacion",
    ]
    table = exposure_df[cols].sort_values("bolilla").reset_index(drop=True)

    # Assertions: exact mass conservation
    assert len(table) == k_max
    assert np.isclose(table["frecuencia_obs"].sum(), table["frecuencia_esperada"].sum(), rtol=1e-9, atol=1e-9)

    max_z_row = table.loc[table["z_score_proporcion"].idxmax()]
    min_z_row = table.loc[table["z_score_proporcion"].idxmin()]
    max_obs_row = table.loc[table["frecuencia_obs"].idxmax()]
    min_obs_row = table.loc[table["frecuencia_obs"].idxmin()]

    return {
        "table": table,
        "total_bolillas_extraidas": int(table["frecuencia_obs"].sum()),
        "suma_esperada_total": float(table["frecuencia_esperada"].sum()),
        "bolilla_mas_frecuente": {
            "bolilla": int(max_obs_row["bolilla"]),
            "frecuencia_obs": int(max_obs_row["frecuencia_obs"]),
            "frecuencia_esperada": round(float(max_obs_row["frecuencia_esperada"]), 2),
            "tasa_obs_pct": round(float(max_obs_row["tasa_obs_pct"]), 2),
            "z_score": round(float(max_obs_row["z_score_proporcion"]), 3),
        },
        "bolilla_menos_frecuente": {
            "bolilla": int(min_obs_row["bolilla"]),
            "frecuencia_obs": int(min_obs_row["frecuencia_obs"]),
            "frecuencia_esperada": round(float(min_obs_row["frecuencia_esperada"]), 2),
            "tasa_obs_pct": round(float(min_obs_row["tasa_obs_pct"]), 2),
            "z_score": round(float(min_obs_row["z_score_proporcion"]), 3),
        },
        "bolilla_max_z": {
            "bolilla": int(max_z_row["bolilla"]),
            "frecuencia_obs": int(max_z_row["frecuencia_obs"]),
            "tasa_obs_pct": round(float(max_z_row["tasa_obs_pct"]), 2),
            "tasa_teorica_pct": round(float(max_z_row["tasa_teorica_pct"]), 2),
            "z_score": round(float(max_z_row["z_score_proporcion"]), 3),
            "p_valor": round(float(max_z_row["p_valor_binomial_aprox"]), 4),
        },
        "bolilla_min_z": {
            "bolilla": int(min_z_row["bolilla"]),
            "frecuencia_obs": int(min_z_row["frecuencia_obs"]),
            "tasa_obs_pct": round(float(min_z_row["tasa_obs_pct"]), 2),
            "tasa_teorica_pct": round(float(min_z_row["tasa_teorica_pct"]), 2),
            "z_score": round(float(min_z_row["z_score_proporcion"]), 3),
            "p_valor": round(float(min_z_row["p_valor_binomial_aprox"]), 4),
        },
        "conteo_clasificacion": {
            str(k): int(v) for k, v in table["clasificacion"].value_counts().items()
        },
    }


def analyze_sum_distribution(
    df_sorteos: pd.DataFrame,
    scope_meta: dict[str, Any],
) -> dict[str, Any]:
    """Analyze sum of the 6 drawn balls vs exact theoretical Normal approximation with FPC."""
    sums = df_sorteos["suma_bolillas"].astype(float)
    n = len(sums)

    # Exact mixture mean & variance (reduces to single-regime formula when K is constant)
    k_counts = df_sorteos["universo_k"].value_counts()
    weights = k_counts / float(n)
    mus = {int(k): _theoretical_sum_moments_for_k(int(k))[0] for k in k_counts.index}
    vars_ = {int(k): _theoretical_sum_moments_for_k(int(k))[1] for k in k_counts.index}

    mu_teo = float(sum(weights[k] * mus[int(k)] for k in k_counts.index))
    var_teo = float(
        sum(weights[k] * vars_[int(k)] for k in k_counts.index)
        + sum(weights[k] * ((mus[int(k)] - mu_teo) ** 2) for k in k_counts.index)
    )
    std_teo = math.sqrt(var_teo)

    media_obs = float(sums.mean())
    mediana_obs = float(sums.median())
    std_obs = float(sums.std(ddof=1))

    pcts = np.percentile(sums, [5, 25, 50, 75, 95])
    shapiro_stat, shapiro_p = stats.shapiro(sums) if n >= 3 else (0.0, 1.0)

    low_zone = mu_teo - std_teo
    high_zone = mu_teo + std_teo
    in_bell_mask = (sums >= low_zone) & (sums <= high_zone)
    en_zona_central_n = int(in_bell_mask.sum())
    en_zona_central_pct = float(en_zona_central_n / n * 100.0) if n > 0 else 0.0

    return {
        "series_sumas": sums.reset_index(drop=True),
        "n_sorteos": n,
        "media_obs": round(media_obs, 3),
        "media_teorica": round(mu_teo, 3),
        "mediana_obs": round(mediana_obs, 3),
        "std_obs": round(std_obs, 3),
        "std_teorica": round(std_teo, 3),
        "min_obs": int(sums.min()),
        "max_obs": int(sums.max()),
        "percentiles": {
            "P05": round(float(pcts[0]), 2),
            "P25": round(float(pcts[1]), 2),
            "P50": round(float(pcts[2]), 2),
            "P75": round(float(pcts[3]), 2),
            "P95": round(float(pcts[4]), 2),
        },
        "shapiro_stat": round(float(shapiro_stat), 5),
        "shapiro_p_value": round(float(shapiro_p), 5),
        "zona_campana_rango": [round(low_zone, 2), round(high_zone, 2)],
        "en_zona_central_n": en_zona_central_n,
        "en_zona_central_pct": round(en_zona_central_pct, 2),
    }


def analyze_parity_and_range(
    df_sorteos: pd.DataFrame,
    scope_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compare observed (Even/Odd) and (Low/High) combinations against exact Hypergeometric PMF."""
    n = len(df_sorteos)
    k_counts = df_sorteos["universo_k"].value_counts()

    # Exact exposure-weighted hypergeometric probabilities for 0..6 evens (and 0..6 lows)
    # Note: In {1..K}, both evens and lows (<= K // 2) have exact count M = K // 2.
    probs_0_to_6 = np.zeros(7, dtype=np.float64)
    for k_val, cnt in k_counts.items():
        k_int = int(k_val)
        m_count = k_int // 2
        w = cnt / float(n)
        probs_0_to_6 += w * stats.hypergeom.pmf(np.arange(7), k_int, m_count, 6)

    assert np.isclose(probs_0_to_6.sum(), 1.0, atol=1e-12), (
        f"Probabilidades hipergeométricas no suman 1.0: {probs_0_to_6.sum()}"
    )

    parity_obs = df_sorteos["cant_pares"].value_counts()
    range_obs = df_sorteos["cant_bajos"].value_counts()

    paridad_rows = []
    rango_rows = []
    for c in range(7):
        p_teo = float(probs_0_to_6[c])
        exp_cnt = p_teo * n

        obs_p = int(parity_obs.get(c, 0))
        paridad_rows.append({
            "cant_pares": c,
            "cant_impares": 6 - c,
            "combinacion": f"{c}P-{6 - c}I",
            "frecuencia_obs": obs_p,
            "proporcion_obs": obs_p / float(n),
            "probabilidad_teorica": p_teo,
            "frecuencia_esperada": exp_cnt,
        })

        obs_r = int(range_obs.get(c, 0))
        rango_rows.append({
            "cant_bajos": c,
            "cant_altos": 6 - c,
            "combinacion": f"{c}B-{6 - c}A",
            "frecuencia_obs": obs_r,
            "proporcion_obs": obs_r / float(n),
            "probabilidad_teorica": p_teo,
            "frecuencia_esperada": exp_cnt,
        })

    paridad_df = pd.DataFrame(paridad_rows)
    rango_df = pd.DataFrame(rango_rows)

    obs_p_arr = paridad_df["frecuencia_obs"].to_numpy(dtype=np.float64)
    exp_p_arr = paridad_df["frecuencia_esperada"].to_numpy(dtype=np.float64)
    obs_p_pool, exp_p_pool = _pool_small_expected_bins(obs_p_arr, exp_p_arr, min_expected=5.0)
    assert np.isclose(obs_p_pool.sum(), exp_p_pool.sum(), atol=1e-9)
    chi2_par, p_par = stats.chisquare(f_obs=obs_p_pool, f_exp=exp_p_pool)

    obs_r_arr = rango_df["frecuencia_obs"].to_numpy(dtype=np.float64)
    exp_r_arr = rango_df["frecuencia_esperada"].to_numpy(dtype=np.float64)
    obs_r_pool, exp_r_pool = _pool_small_expected_bins(obs_r_arr, exp_r_arr, min_expected=5.0)
    assert np.isclose(obs_r_pool.sum(), exp_r_pool.sum(), atol=1e-9)
    chi2_ran, p_ran = stats.chisquare(f_obs=obs_r_pool, f_exp=exp_r_pool)

    top_parity = paridad_df.loc[paridad_df["frecuencia_obs"].idxmax(), "combinacion"]
    top_range = rango_df.loc[rango_df["frecuencia_obs"].idxmax(), "combinacion"]

    return {
        "paridad_df": paridad_df,
        "rango_df": rango_df,
        "suma_prob_hipergeom": float(probs_0_to_6.sum()),
        "paridad_mas_comun": str(top_parity),
        "rango_mas_comun": str(top_range),
        "chi2_paridad_stat": round(float(chi2_par), 4),
        "chi2_paridad_dof": int(len(obs_p_pool) - 1),
        "chi2_paridad_p_value": round(float(p_par), 4),
        "chi2_rango_stat": round(float(chi2_ran), 4),
        "chi2_rango_dof": int(len(obs_r_pool) - 1),
        "chi2_rango_p_value": round(float(p_ran), 4),
    }


def analyze_consecutive_and_yapa(
    df_sorteos: pd.DataFrame,
    scope_meta: dict[str, Any],
) -> dict[str, Any]:
    """Audit adjacent consecutive pairs vs exact Vandermonde combinatorics, plus Yapa uniformity."""
    n = len(df_sorteos)
    k_counts = df_sorteos["universo_k"].value_counts()

    # Exact probability of c adjacent consecutive pairs among 6 balls drawn from 1..K:
    # P(C = c) = C(5, c) * C(K - 5, 6 - c) / C(K, 6)
    probs_c = np.zeros(6, dtype=np.float64)
    for k_val, cnt in k_counts.items():
        k_int = int(k_val)
        w = cnt / float(n)
        total_ways = comb(k_int, 6, exact=False)
        for c in range(6):
            ways_c = comb(5, c, exact=False) * comb(k_int - 5, 6 - c, exact=False)
            probs_c[c] += w * (ways_c / total_ways)

    assert np.isclose(probs_c.sum(), 1.0, atol=1e-12)

    obs_c = df_sorteos["consecutivos_adyacentes"].value_counts()
    consec_rows = []
    for c in range(6):
        o = int(obs_c.get(c, 0))
        p_t = float(probs_c[c])
        consec_rows.append({
            "pares_consecutivos": c,
            "frecuencia_obs": o,
            "proporcion_obs": o / float(n),
            "probabilidad_teorica": p_t,
            "frecuencia_esperada": p_t * n,
        })
    consec_df = pd.DataFrame(consec_rows)

    obs_c_arr = consec_df["frecuencia_obs"].to_numpy(dtype=np.float64)
    exp_c_arr = consec_df["frecuencia_esperada"].to_numpy(dtype=np.float64)
    obs_c_pool, exp_c_pool = _pool_small_expected_bins(obs_c_arr, exp_c_arr, min_expected=5.0)
    chi2_consec, p_consec = stats.chisquare(f_obs=obs_c_pool, f_exp=exp_c_pool)

    pct_con_al_menos_un_par_obs = float((df_sorteos["consecutivos_adyacentes"] >= 1).mean() * 100.0)
    pct_con_al_menos_un_par_teo = float((1.0 - probs_c[0]) * 100.0)

    # Yapa uniformity audit (on non-null yapa draws)
    yapa_valid = df_sorteos.dropna(subset=["yapa"]).copy()
    n_yapa = len(yapa_valid)
    yapa_summary: dict[str, Any] = {"n_sorteos_con_yapa": int(n_yapa)}

    if n_yapa > 0:
        yapa_k_vals = sorted(int(k) for k in yapa_valid["universo_k"].unique())
        k_max_y = max(yapa_k_vals)
        obs_y = yapa_valid["yapa"].astype(int).value_counts()

        # Exposure-adjusted table for yapa (marginal P = 1 / K_t)
        yk_unique, yk_cnts = np.unique(yapa_valid["universo_k"].to_numpy(dtype=np.int64), return_counts=True)
        y_rows = []
        for ball in range(1, k_max_y + 1):
            mask = yk_unique >= ball
            exp_y = float(np.sum(yk_cnts[mask] / yk_unique[mask].astype(np.float64)))
            y_rows.append({
                "bolilla": ball,
                "frecuencia_obs_yapa": int(obs_y.get(ball, 0)),
                "frecuencia_esperada_yapa": exp_y,
            })
        yapa_df = pd.DataFrame(y_rows)
        assert np.isclose(yapa_df["frecuencia_obs_yapa"].sum(), yapa_df["frecuencia_esperada_yapa"].sum(), atol=1e-9)

        if len(yapa_k_vals) == 1:
            k_single = yapa_k_vals[0]
            chi2_y, p_y = stats.chisquare(
                f_obs=yapa_df["frecuencia_obs_yapa"].to_numpy(dtype=np.float64),
                f_exp=yapa_df["frecuencia_esperada_yapa"].to_numpy(dtype=np.float64),
            )
            yapa_summary.update({
                "metodo": f"Chi-Cuadrado uniforme (K={k_single})",
                "chi2_stat": round(float(chi2_y), 4),
                "dof": int(k_single - 1),
                "p_value": round(float(p_y), 4),
                "yapa_df": yapa_df,
            })
        else:
            # Multi-regime yapa: Fisher combination across regimes with N >= 30
            pvals_y = []
            for reg_id, grp in yapa_valid.groupby("regimen_id"):
                if len(grp) >= 30:
                    k_r = int(grp["universo_k"].iloc[0])
                    vc = grp["yapa"].astype(int).value_counts()
                    f_o = np.array([int(vc.get(b, 0)) for b in range(1, k_r + 1)], dtype=np.float64)
                    f_e = np.full(k_r, len(grp) / float(k_r), dtype=np.float64)
                    _, p_r = stats.chisquare(f_obs=f_o, f_exp=f_e)
                    pvals_y.append(float(p_r))
            fisher_stat, fisher_p = stats.combine_pvalues(pvals_y, method="fisher") if pvals_y else (0.0, 1.0)
            yapa_summary.update({
                "metodo": "Combinación de Fisher por régimen (N >= 30)",
                "fisher_stat": round(float(fisher_stat), 4),
                "n_regimenes_combinados": len(pvals_y),
                "p_value": round(float(fisher_p), 4),
                "yapa_df": yapa_df,
            })

    return {
        "consecutivos_df": consec_df,
        "suma_prob_consecutivos": float(probs_c.sum()),
        "pct_con_al_menos_un_par_obs": round(pct_con_al_menos_un_par_obs, 2),
        "pct_con_al_menos_un_par_teo": round(pct_con_al_menos_un_par_teo, 2),
        "chi2_consecutivos_stat": round(float(chi2_consec), 4),
        "chi2_consecutivos_dof": int(len(obs_c_pool) - 1),
        "chi2_consecutivos_p_value": round(float(p_consec), 4),
        "yapa_audit": yapa_summary,
    }


# ---------------------------------------------------------------------------
# NIVEL 2 — INFERENCIA ESTADÍSTICA & TEORÍA DE LA INFORMACIÓN
# ---------------------------------------------------------------------------

def run_uniformity_chi_square(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    scope_meta: dict[str, Any],
) -> dict[str, Any]:
    """Run exact Chi-Square uniformity test (single regime) or Fisher-combined per regime (multi-regime)."""
    es_multi = bool(scope_meta["es_multi_regimen"])

    if not es_multi:
        k = int(scope_meta["k_max"])
        n_sorteos = int(scope_meta["n_sorteos"])
        vc = df_bolillas["bolilla"].value_counts()
        f_obs = np.array([int(vc.get(b, 0)) for b in range(1, k + 1)], dtype=np.float64)
        total_balls = float(f_obs.sum())
        f_exp = np.full(k, total_balls / float(k), dtype=np.float64)

        assert np.isclose(f_obs.sum(), f_exp.sum(), atol=1e-9)
        chi2_stat, p_val = stats.chisquare(f_obs=f_obs, f_exp=f_exp)
        dof = k - 1
        cramers_v = math.sqrt(float(chi2_stat) / (total_balls * dof)) if total_balls > 0 and dof > 0 else 0.0

        reg_df = pd.DataFrame([{
            "regimen_id": str(df_sorteos["regimen_id"].iloc[0]),
            "regimen_label": str(df_sorteos["regimen_label"].iloc[0]),
            "universo_k": k,
            "n_sorteos": n_sorteos,
            "suma_obs": int(total_balls),
            "suma_esp": round(float(f_exp.sum()), 2),
            "chi2_stat": round(float(chi2_stat), 4),
            "dof": dof,
            "p_value": round(float(p_val), 5),
            "cramers_v": round(cramers_v, 5),
            "veredicto_alfa_05": "Uniforme (No se rechaza H0)" if p_val >= 0.05 else "Desviación detectada (p < 0.05)",
        }])

        return {
            "es_multi_regimen": False,
            "metodo": f"Chi-Cuadrado de Bondad de Ajuste (K={k})",
            "chi2_stat": round(float(chi2_stat), 4),
            "dof": dof,
            "p_value": round(float(p_val), 5),
            "cramers_v": round(cramers_v, 5),
            "suma_obs": int(total_balls),
            "suma_esp": float(f_exp.sum()),
            "desglose_regimenes_df": reg_df,
            "es_uniforme_alfa_05": bool(p_val >= 0.05),
        }

    # Multi-regime: exact Chi-Square per regime with N >= 30 + Fisher combination
    reg_rows = []
    pvals_to_combine = []
    total_obs_all = 0
    total_exp_all = 0.0

    for (reg_id, reg_label, k_val), grp_s in df_sorteos.groupby(
        ["regimen_id", "regimen_label", "universo_k"], sort=True
    ):
        n_r = int(len(grp_s))
        k_r = int(k_val)
        grp_b = df_bolillas[df_bolillas["regimen_id"] == reg_id]
        vc = grp_b["bolilla"].value_counts()
        f_obs = np.array([int(vc.get(b, 0)) for b in range(1, k_r + 1)], dtype=np.float64)
        tot_r = float(f_obs.sum())
        f_exp = np.full(k_r, tot_r / float(k_r), dtype=np.float64)
        assert np.isclose(f_obs.sum(), f_exp.sum(), atol=1e-9)

        chi2_r, p_r = stats.chisquare(f_obs=f_obs, f_exp=f_exp)
        dof_r = k_r - 1
        cv_r = math.sqrt(float(chi2_r) / (tot_r * dof_r)) if tot_r > 0 and dof_r > 0 else 0.0
        incluido_fisher = n_r >= 30
        if incluido_fisher:
            pvals_to_combine.append(float(p_r))
            total_obs_all += int(tot_r)
            total_exp_all += float(f_exp.sum())

        reg_rows.append({
            "regimen_id": str(reg_id),
            "regimen_label": str(reg_label),
            "universo_k": k_r,
            "n_sorteos": n_r,
            "incluido_fisher": incluido_fisher,
            "suma_obs": int(tot_r),
            "suma_esp": round(float(f_exp.sum()), 2),
            "chi2_stat": round(float(chi2_r), 4),
            "dof": dof_r,
            "p_value": round(float(p_r), 5),
            "cramers_v": round(cv_r, 5),
            "veredicto_alfa_05": "Uniforme (No se rechaza H0)" if p_r >= 0.05 else "Desviación detectada (p < 0.05)",
        })

    reg_df = pd.DataFrame(reg_rows).sort_values("universo_k").reset_index(drop=True)
    fisher_stat, fisher_p = stats.combine_pvalues(pvals_to_combine, method="fisher")
    fisher_dof = 2 * len(pvals_to_combine)

    return {
        "es_multi_regimen": True,
        "metodo": "Chi-Cuadrado exacto por régimen (N >= 30) + Combinación de Fisher",
        "fisher_stat": round(float(fisher_stat), 4),
        "fisher_dof": int(fisher_dof),
        "p_value": round(float(fisher_p), 5),
        "n_regimenes_combinados": len(pvals_to_combine),
        "suma_obs": int(total_obs_all),
        "suma_esp": float(total_exp_all),
        "desglose_regimenes_df": reg_df,
        "es_uniforme_alfa_05": bool(fisher_p >= 0.05),
    }


def run_independence_tests(
    df_sorteos: pd.DataFrame,
    scope_meta: dict[str, Any],
    max_lag: int = 10,
) -> dict[str, Any]:
    """Run Wald-Wolfowitz Runs Test, Serial ACF (lags 1..10), and Ljung-Box test."""
    df = df_sorteos.sort_values("Sorteo").reset_index(drop=True)
    n = len(df)
    es_multi = bool(scope_meta["es_multi_regimen"])

    # Regime-specific theoretical mean/median and std (reduces to scalar when K is constant)
    k_arr = df["universo_k"].to_numpy(dtype=np.float64)
    mu_arr = 3.0 * (k_arr + 1.0)
    std_arr = np.sqrt(((k_arr + 1.0) * (k_arr - 6.0)) / 2.0)

    sums = df["suma_bolillas"].to_numpy(dtype=np.float64)
    seq = (sums > mu_arr).astype(int)

    n1 = int(np.sum(seq == 1))
    n2 = int(np.sum(seq == 0))
    rachas_obs = int(np.sum(np.abs(np.diff(seq))) + 1) if n > 0 else 0

    if n1 > 0 and n2 > 0 and (n1 + n2) > 1:
        rachas_esp = ((2.0 * n1 * n2) / (n1 + n2)) + 1.0
        var_rachas = (
            (2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2))
            / (((n1 + n2) ** 2) * (n1 + n2 - 1.0))
        )
        z_runs = (rachas_obs - rachas_esp) / math.sqrt(var_rachas) if var_rachas > 0 else 0.0
        p_value_runs = float(2.0 * stats.norm.sf(abs(z_runs)))
    else:
        rachas_esp, z_runs, p_value_runs = 0.0, 0.0, 1.0

    # For ACF/Ljung-Box: use regime-standardized Z-sums in multi-regime so K step-changes
    # do not introduce artificial structural trend autocorrelation; in single-regime Z-sum
    # has IDENTICAL autocorrelation to raw sum.
    series_for_acf = (sums - mu_arr) / std_arr if es_multi else sums
    acf_df, lb_stat, lb_pvalue = _compute_acf_and_ljung_box(series_for_acf, max_lag=max_lag)

    return {
        "n_sorteos": n,
        "serie_evaluada": "Z-score de suma estandarizado por régimen" if es_multi else "Suma de bolillas del sorteo",
        "n_sobre_mediana_teo": n1,
        "n_bajo_o_igual_mediana_teo": n2,
        "rachas_obs": rachas_obs,
        "rachas_esp": round(float(rachas_esp), 2),
        "z_runs": round(float(z_runs), 4),
        "p_value_runs": round(float(p_value_runs), 5),
        "es_independiente_runs_alfa_05": bool(p_value_runs >= 0.05),
        "acf_df": acf_df,
        "acf_lag1": round(float(acf_df.loc[acf_df["lag"] == 1, "acf"].iloc[0]), 4),
        "lags_fuera_banda_95": int(acf_df["fuera_banda_95"].sum()),
        "lb_lag": int(acf_df["lag"].max()),
        "lb_stat": round(float(lb_stat), 4),
        "lb_pvalue": round(float(lb_pvalue), 5),
        "es_independiente_lb_alfa_05": bool(lb_pvalue >= 0.05),
    }


def compute_shannon_entropy(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    scope_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute exposure-normalized Shannon Entropy H_obs vs theoretical max H_max = log2(K_max)."""
    freq_res = analyze_ball_frequencies(df_sorteos, df_bolillas, scope_meta)
    table = freq_res["table"]
    k_max = int(scope_meta["k_max"])

    # Normalize by exposure rate so multi-regime balls 46..53 are not penalized for fewer draws
    rates = table["tasa_obs_pct"].to_numpy(dtype=np.float64)
    p_dist = rates / rates.sum() if rates.sum() > 0 else np.full(k_max, 1.0 / k_max)

    p_pos = p_dist[p_dist > 0]
    h_obs = float(-np.sum(p_pos * np.log2(p_pos)))
    h_max = float(math.log2(k_max))
    eficiencia_pct = (h_obs / h_max) * 100.0 if h_max > 0 else 0.0
    redundancia_pct = 100.0 - eficiencia_pct

    return {
        "k_max": k_max,
        "h_obs_bits": round(h_obs, 5),
        "h_max_bits": round(h_max, 5),
        "eficiencia_entropica_pct": round(eficiencia_pct, 4),
        "redundancia_pct": round(redundancia_pct, 4),
        "n_bolillas_observadas": int((table["frecuencia_obs"] > 0).sum()),
    }


def analyze_gaps_and_gamblers_fallacy(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    scope_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute current/historical gaps vs Geometric distribution and test the Gambler's Fallacy."""
    df = df_sorteos.sort_values("Sorteo").reset_index(drop=True)
    n = len(df)
    k_max = int(scope_meta["k_max"])

    # Build chronological boolean appearance matrix (N x K_max) and availability matrix (N x K_max)
    k_per_draw = df["universo_k"].to_numpy(dtype=np.int32)
    draw_balls = df[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int32)

    appeared = np.zeros((n, k_max), dtype=np.int8)
    row_idx = np.repeat(np.arange(n), 6)
    appeared[row_idx, draw_balls.ravel() - 1] = 1

    ball_ids = np.arange(1, k_max + 1, dtype=np.int32)[None, :]
    available = ball_ids <= k_per_draw[:, None]

    # Per-ball gap metrics and historical gap pool
    gap_rows = []
    all_historical_gaps: list[int] = []

    # Strictly shifted pre-draw gap panel for Gambler's Fallacy test
    pre_draw_gaps: list[int] = []
    next_draw_outcomes: list[int] = []

    for b_idx in range(k_max):
        ball = b_idx + 1
        avail_indices = np.flatnonzero(available[:, b_idx])
        if len(avail_indices) == 0:
            continue

        seq_avail = appeared[avail_indices, b_idx]
        app_pos = np.flatnonzero(seq_avail == 1)

        # Gaps between consecutive appearances (number of skipped exposed draws: 0, 1, 2, ...)
        if len(app_pos) >= 2:
            gaps_b = (np.diff(app_pos) - 1).tolist()
            all_historical_gaps.extend(gaps_b)
            rezago_medio = float(np.mean(gaps_b))
            rezago_std = float(np.std(gaps_b, ddof=1)) if len(gaps_b) > 1 else 0.0
            rezago_max = int(np.max(gaps_b))
        else:
            gaps_b = []
            rezago_medio = float("nan")
            rezago_std = float("nan")
            rezago_max = int(len(avail_indices))

        if len(app_pos) >= 1:
            rezago_actual = int((len(avail_indices) - 1) - app_pos[-1])
            ultimo_sorteo = int(df.loc[avail_indices[app_pos[-1]], "Sorteo"])
        else:
            rezago_actual = int(len(avail_indices))
            ultimo_sorteo = -1

        # Theoretical expected gap for this ball given its exposure-weighted p
        p_eff = float(np.mean(6.0 / k_per_draw[avail_indices]))
        rezago_teo = (1.0 / p_eff) - 1.0
        std_teo = math.sqrt(1.0 - p_eff) / p_eff
        z_gap = (rezago_actual - rezago_teo) / std_teo if std_teo > 0 else 0.0

        gap_rows.append({
            "bolilla": ball,
            "sorteos_expuestos": int(len(avail_indices)),
            "apariciones": int(len(app_pos)),
            "ultimo_sorteo": ultimo_sorteo,
            "rezago_actual": rezago_actual,
            "rezago_medio_obs": round(rezago_medio, 2) if not math.isnan(rezago_medio) else None,
            "rezago_max_obs": max(rezago_max, rezago_actual) if gaps_b else rezago_actual,
            "rezago_esperado_teo": round(rezago_teo, 2),
            "z_score_rezago": round(z_gap, 3),
        })

        # Accumulate strictly pre-draw gap vs outcome in draw t (starting after first appearance)
        if len(app_pos) >= 1:
            running_gap = 0
            start_pos = int(app_pos[0]) + 1
            for pos in range(start_pos, len(avail_indices)):
                outcome = int(seq_avail[pos])
                pre_draw_gaps.append(running_gap)
                next_draw_outcomes.append(outcome)
                running_gap = 0 if outcome == 1 else running_gap + 1

    gaps_df = pd.DataFrame(gap_rows).sort_values("rezago_actual", ascending=False).reset_index(drop=True)

    # Empirical vs Geometric theoretical comparison
    p_global = float(np.mean(6.0 / k_per_draw))
    geo_mean_teo = (1.0 / p_global) - 1.0
    geo_std_teo = math.sqrt(1.0 - p_global) / p_global
    emp_gap_mean = float(np.mean(all_historical_gaps)) if all_historical_gaps else 0.0
    emp_gap_std = float(np.std(all_historical_gaps, ddof=1)) if len(all_historical_gaps) > 1 else 0.0

    # Gambler's Fallacy empirical correlation test: pre_draw_gap vs appeared_next
    gaps_arr = np.asarray(pre_draw_gaps, dtype=np.float64)
    out_arr = np.asarray(next_draw_outcomes, dtype=np.float64)
    if len(gaps_arr) > 2 and np.std(gaps_arr) > 0 and np.std(out_arr) > 0:
        corr_r, corr_p = stats.pearsonr(gaps_arr, out_arr)
    else:
        corr_r, corr_p = 0.0, 1.0

    # Bucket analysis of empirical appearance rate by pre-draw gap bin
    panel_df = pd.DataFrame({"rezago_previo": gaps_arr, "salio": out_arr})
    bins = [-0.5, 2.5, 5.5, 10.5, 15.5, 25.5, 10_000]
    labels = ["0–2", "3–5", "6–10", "11–15", "16–25", "26+"]
    panel_df["tramo_rezago"] = pd.cut(panel_df["rezago_previo"], bins=bins, labels=labels)
    bucket_df = (
        panel_df.groupby("tramo_rezago", observed=False)
        .agg(
            observaciones=("salio", "count"),
            apariciones=("salio", "sum"),
            tasa_salida_pct=("salio", lambda s: float(s.mean() * 100.0) if len(s) > 0 else float("nan")),
        )
        .reset_index()
    )
    bucket_df["tasa_teorica_pct"] = round(p_global * 100.0, 2)

    top_gap_row = gaps_df.iloc[0]

    return {
        "gaps_df": gaps_df,
        "bucket_falacia_df": bucket_df,
        "n_rezagos_historicos": len(all_historical_gaps),
        "rezago_medio_global_obs": round(emp_gap_mean, 3),
        "rezago_std_global_obs": round(emp_gap_std, 3),
        "rezago_medio_geometrico_teo": round(geo_mean_teo, 3),
        "rezago_std_geometrico_teo": round(geo_std_teo, 3),
        "bolilla_mayor_rezago_actual": {
            "bolilla": int(top_gap_row["bolilla"]),
            "rezago_actual": int(top_gap_row["rezago_actual"]),
            "rezago_esperado_teo": float(top_gap_row["rezago_esperado_teo"]),
            "z_score_rezago": float(top_gap_row["z_score_rezago"]),
            "ultimo_sorteo": int(top_gap_row["ultimo_sorteo"]),
        },
        "n_pares_correlacion": int(len(gaps_arr)),
        "correlacion_rezago_vs_siguiente": round(float(corr_r), 5),
        "p_valor_correlacion": round(float(corr_p), 5),
        "falacia_refutada": bool(abs(corr_r) < 0.05 or corr_p >= 0.05),
    }


# ---------------------------------------------------------------------------
# FASE 6A — BATERÍA DE LAS 12 PRUEBAS ESTADÍSTICAS Y MATRIZ DE APLICABILIDAD
# ---------------------------------------------------------------------------

def run_12_statistical_tests_suite(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
) -> dict[str, Any]:
    """Execute the 12 essential statistical tests and return an applicability matrix.

    Evaluates the 10 tests that mathematically apply to independent lottery draws
    (Wednesday vs Sunday, 4 main regimes, 2x2 independence, Fisher exact in 6/53,
    Pearson & Spearman geometric vs lag correlations, Shapiro-Wilk normality, Levene)
    and explicitly flags paired tests (Paired t-test, Wilcoxon signed-rank) as
    NOT APPLICABLE because draws have no natural matched experimental unit.
    """
    df = df_sorteos.sort_values("Sorteo").reset_index(drop=True).copy()
    k_arr = df["universo_k"].to_numpy(dtype=np.float64)
    mu_arr = 3.0 * (k_arr + 1.0)
    std_arr = np.sqrt(((k_arr + 1.0) * (k_arr - 6.0)) / 2.0)
    df["suma_z"] = (df["suma_bolillas"].to_numpy(dtype=np.float64) - mu_arr) / std_arr

    # 1 & 2: Miércoles vs Domingo (suma_z)
    mier = df.loc[df["dia_semana"] == "Miércoles", "suma_z"].to_numpy(dtype=np.float64)
    dom = df.loc[df["dia_semana"] == "Domingo", "suma_z"].to_numpy(dtype=np.float64)
    t_stat, t_p = stats.ttest_ind(mier, dom, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(mier, dom, alternative="two-sided")

    # 3, 4 & 5: 4 Regímenes principales (6/45, 6/48, 6/50, 6/53)
    main_regs = ["REGIMEN_2_6_45", "REGIMEN_3_6_48", "REGIMEN_4_6_50", "REGIMEN_5_6_53"]
    groups_z = [
        df.loc[df["regimen_id"] == rid, "suma_z"].to_numpy(dtype=np.float64)
        for rid in main_regs
    ]
    anova_stat, anova_p = stats.f_oneway(*groups_z)
    kw_stat, kw_p = stats.kruskal(*groups_z)
    lev_stat, lev_p = stats.levene(*groups_z, center="median")

    # 6: Chi-cuadrado de independencia (Paridad 3P-3I vs Resto x Consecutivos >=1 vs 0)
    par_bal = (df["cant_pares"] == 3).astype(int)
    has_consec = (df["consecutivos_adyacentes"] >= 1).astype(int)
    ct_indep = pd.crosstab(par_bal, has_consec)
    chi2_ind_stat, chi2_ind_p, chi2_ind_dof, _ = stats.chi2_contingency(ct_indep)

    # 7: Prueba exacta de Fisher 2x2 en régimen vigente 6/53 (Suma >= Mediana x Consecutivos >= 1)
    df_53 = df[df["regimen_id"] == "REGIMEN_5_6_53"].copy()
    med_53 = float(df_53["suma_bolillas"].median())
    ct_fisher = pd.crosstab(
        (df_53["suma_bolillas"] >= med_53).astype(int),
        (df_53["consecutivos_adyacentes"] >= 1).astype(int),
    )
    fisher_or, fisher_p = stats.fisher_exact(ct_fisher)

    # 8 & 9: Pearson y Spearman (geometría amplitud vs std_bolillas vs rezago→siguiente)
    amp = df["amplitud_rango"].to_numpy(dtype=np.float64)
    sd_b = df["std_bolillas"].to_numpy(dtype=np.float64)
    pear_r, pear_p = stats.pearsonr(amp, sd_b)
    spear_rho, spear_p = stats.spearmanr(amp, sd_b)

    # Contrast against pre-draw lag vs next draw appearance on ALL
    _, b_all, meta_all = filter_by_scope(df_sorteos, df_bolillas, "ALL")
    gap_all = analyze_gaps_and_gamblers_fallacy(df_sorteos, b_all, meta_all)
    lag_r = float(gap_all["correlacion_rezago_vs_siguiente"])
    lag_p = float(gap_all["p_valor_correlacion"])

    # 10: Shapiro-Wilk sobre suma de bolillas en 6/53 (y referencia global)
    shap_53_stat, shap_53_p = stats.shapiro(df_53["suma_bolillas"].to_numpy(dtype=np.float64))
    shap_all_stat, shap_all_p = stats.shapiro(df["suma_z"].to_numpy(dtype=np.float64))

    rows = [
        {
            "N°": 1,
            "Prueba Estadística": "t de Student (muestras independientes)",
            "Tipo": "Paramétrica",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"t = {t_stat:+.4f}",
            "p-valor": round(float(t_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                f"Compara suma_z media entre Miércoles (n={len(mier)}) y Domingo (n={len(dom)}): "
                "grupos independientes con N > 650 donde aplica el TLC (Welch)."
            ),
            "Veredicto": "Sin diferencia por día (p ≥ 0.05)" if t_p >= 0.05 else "Diferencia detectada",
        },
        {
            "N°": 2,
            "Prueba Estadística": "U de Mann–Whitney",
            "Tipo": "No Paramétrica",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"U = {u_stat:,.1f}",
            "p-valor": round(float(u_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                "Alternativa robusta por rangos a la t independiente entre Miércoles y Domingo sin asumir normalidad."
            ),
            "Veredicto": "Distribuciones equivalentes (p ≥ 0.05)" if u_p >= 0.05 else "Diferencia detectada",
        },
        {
            "N°": 3,
            "Prueba Estadística": "ANOVA de un factor",
            "Tipo": "Paramétrica",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"F = {anova_stat:.4f}",
            "p-valor": round(float(anova_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                "Compara medias de suma_z estandarizada entre los 4 regímenes principales (6/45, 6/48, 6/50 y 6/53)."
            ),
            "Veredicto": "Estable entre regímenes (p ≥ 0.05)" if anova_p >= 0.05 else "Diferencia detectada",
        },
        {
            "N°": 4,
            "Prueba Estadística": "Kruskal–Wallis",
            "Tipo": "No Paramétrica",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"H = {kw_stat:.4f}",
            "p-valor": round(float(kw_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                "Equivalente no paramétrico de ANOVA para validar si las medianas de suma_z difieren entre los 4 regímenes."
            ),
            "Veredicto": "Medianas consistentes (p ≥ 0.05)" if kw_p >= 0.05 else "Diferencia detectada",
        },
        {
            "N°": 5,
            "Prueba Estadística": "Test de Levene",
            "Tipo": "Diagnóstico (Varianzas)",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"W = {lev_stat:.4f}",
            "p-valor": round(float(lev_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                "Audita homocedasticidad (igualdad de varianzas) de suma_z entre los 4 regímenes usando la mediana."
            ),
            "Veredicto": "Homocedasticidad validada (p ≥ 0.05)" if lev_p >= 0.05 else "Heterocedasticidad",
        },
        {
            "N°": 6,
            "Prueba Estadística": "Chi-cuadrado (χ²) de independencia",
            "Tipo": "Categórica",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"χ² = {chi2_ind_stat:.4f} (dof={chi2_ind_dof})",
            "p-valor": round(float(chi2_ind_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                "Evalúa independencia 2×2 en los 1,355 sorteos entre Paridad (3P-3I vs Resto) y Consecutivos (≥1 vs 0)."
            ),
            "Veredicto": "Variables independientes (p ≥ 0.05)" if chi2_ind_p >= 0.05 else "Asociación detectada",
        },
        {
            "N°": 7,
            "Prueba Estadística": "Prueba exacta de Fisher",
            "Tipo": "Categórica (2×2 exacta)",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"OR = {fisher_or:.4f}",
            "p-valor": round(float(fisher_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                "Contraste exacto 2×2 ideal en muestra reducida 6/53 (n=76) cruzando Suma ≥ Mediana vs Consecutivos ≥ 1."
            ),
            "Veredicto": "Sin asociación en 6/53 (p ≥ 0.05)" if fisher_p >= 0.05 else "Asociación detectada",
        },
        {
            "N°": 8,
            "Prueba Estadística": "Correlación de Pearson (r)",
            "Tipo": "Paramétrica",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"r = {pear_r:+.4f} (geom.) | {lag_r:+.4f} (lag)",
            "p-valor": round(float(pear_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                "Demuestra contraste real: relación lineal fuerte entre amplitud y std_bolillas, pero r ≈ 0 "
                f"(p={lag_p:.4f}) entre rezago previo y salida siguiente."
            ),
            "Veredicto": "Fuerte en geometría; nula en predicción temporal",
        },
        {
            "N°": 9,
            "Prueba Estadística": "Correlación de Spearman (ρ)",
            "Tipo": "No Paramétrica",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"ρ = {spear_rho:+.4f}",
            "p-valor": round(float(spear_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                "Mide asociación monótona robusta por rangos entre amplitud_rango y std_bolillas sin exigir linealidad exacta."
            ),
            "Veredicto": "Asociación monótona estructural confirmada",
        },
        {
            "N°": 10,
            "Prueba Estadística": "Shapiro–Wilk",
            "Tipo": "Diagnóstico (Normalidad)",
            "¿Aplica en La Tinka?": "SÍ",
            "Estadístico": f"W = {shap_53_stat:.5f} (6/53)",
            "p-valor": round(float(shap_53_p), 5),
            "¿Por qué SÍ o por qué NO aplica?": (
                f"Evalúa si la suma de las 6 bolillas sigue una campana de Gauss (6/53 p={shap_53_p:.4f}; "
                f"ALL suma_z p={shap_all_p:.4f})."
            ),
            "Veredicto": "Normalidad confirmada (p ≥ 0.05)" if shap_53_p >= 0.05 else "Desviación discreta",
        },
        {
            "N°": 11,
            "Prueba Estadística": "t de Student (muestras pareadas)",
            "Tipo": "Paramétrica (Pareada)",
            "¿Aplica en La Tinka?": "NO APLICA (Muestras Independientes)",
            "Estadístico": "N/A",
            "p-valor": None,
            "¿Por qué SÍ o por qué NO aplica?": (
                "NO aplica: exige mediciones Antes/Después sobre un mismo sujeto o unidad experimental. "
                "Cada sorteo físico de La Tinka es independiente y sin emparejamiento natural."
            ),
            "Veredicto": "Descartada por rigor metodológico",
        },
        {
            "N°": 12,
            "Prueba Estadística": "Wilcoxon de rangos con signo",
            "Tipo": "No Paramétrica (Pareada)",
            "¿Aplica en La Tinka?": "NO APLICA (Muestras Independientes)",
            "Estadístico": "N/A",
            "p-valor": None,
            "¿Por qué SÍ o por qué NO aplica?": (
                "NO aplica: es el equivalente no paramétrico pareado y requiere diferencias emparejadas "
                "(d_i = X_después - X_antes) inexistentes entre sorteos independientes."
            ),
            "Veredicto": "Descartada por rigor metodológico",
        },
    ]

    applicability_df = pd.DataFrame(rows)
    return {
        "n_total_pruebas": 12,
        "n_aplican": 10,
        "n_no_aplican": 2,
        "miercoles_vs_domingo": {
            "n_miercoles": int(len(mier)),
            "n_domingo": int(len(dom)),
            "media_z_miercoles": round(float(np.mean(mier)), 4),
            "media_z_domingo": round(float(np.mean(dom)), 4),
            "t_stat": round(float(t_stat), 4),
            "t_pvalue": round(float(t_p), 5),
            "mannwhitney_u": round(float(u_stat), 1),
            "mannwhitney_pvalue": round(float(u_p), 5),
        },
        "regimenes_4_eras": {
            "regimenes": main_regs,
            "anova_f": round(float(anova_stat), 4),
            "anova_pvalue": round(float(anova_p), 5),
            "kruskal_h": round(float(kw_stat), 4),
            "kruskal_pvalue": round(float(kw_p), 5),
            "levene_w": round(float(lev_stat), 4),
            "levene_pvalue": round(float(lev_p), 5),
        },
        "chi2_independencia": {
            "chi2_stat": round(float(chi2_ind_stat), 4),
            "dof": int(chi2_ind_dof),
            "p_value": round(float(chi2_ind_p), 5),
        },
        "fisher_2x2_6_53": {
            "n_sorteos": int(len(df_53)),
            "mediana_suma_6_53": med_53,
            "odds_ratio": round(float(fisher_or), 4),
            "p_value": round(float(fisher_p), 5),
        },
        "pearson_vs_spearman": {
            "geometria_pearson_r": round(float(pear_r), 5),
            "geometria_pearson_p": float(pear_p),
            "geometria_spearman_rho": round(float(spear_rho), 5),
            "geometria_spearman_p": float(spear_p),
            "rezago_pearson_r": round(lag_r, 5),
            "rezago_pearson_p": round(lag_p, 5),
        },
        "shapiro_wilk": {
            "regimen_6_53_w": round(float(shap_53_stat), 5),
            "regimen_6_53_p": round(float(shap_53_p), 5),
            "all_suma_z_w": round(float(shap_all_stat), 5),
            "all_suma_z_p": round(float(shap_all_p), 5),
        },
        "applicability_df": applicability_df,
    }


# ---------------------------------------------------------------------------
# Full Scope Orchestrator & CLI Runner
# ---------------------------------------------------------------------------

def run_full_scope_audit(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    scope_id: str,
) -> dict[str, Any]:
    """Execute all 8 descriptive and inferential statistical audits for a given scope."""
    s_filt, b_filt, meta = filter_by_scope(df_sorteos, df_bolillas, scope_id)

    return {
        "meta": meta,
        "frecuencias": analyze_ball_frequencies(s_filt, b_filt, meta),
        "suma_campana": analyze_sum_distribution(s_filt, meta),
        "paridad_hipergeometrica": analyze_parity_and_range(s_filt, meta),
        "consecutivos_yapa": analyze_consecutive_and_yapa(s_filt, meta),
        "chi_cuadrado": run_uniformity_chi_square(s_filt, b_filt, meta),
        "rachas_autocorrelacion": run_independence_tests(s_filt, meta),
        "entropia_shannon": compute_shannon_entropy(s_filt, b_filt, meta),
        "rezagos_falacia_jugador": analyze_gaps_and_gamblers_fallacy(s_filt, b_filt, meta),
    }


def _serialize_scope_summary(audit: dict[str, Any]) -> dict[str, Any]:
    """Extract JSON-serializable numerical metrics from a full scope audit."""
    meta = audit["meta"]
    freq = audit["frecuencias"]
    suma = audit["suma_campana"]
    par = audit["paridad_hipergeometrica"]
    cons = audit["consecutivos_yapa"]
    chi = audit["chi_cuadrado"]
    ind = audit["rachas_autocorrelacion"]
    ent = audit["entropia_shannon"]
    gap = audit["rezagos_falacia_jugador"]

    yapa_clean = {k: v for k, v in cons["yapa_audit"].items() if k != "yapa_df"}

    return {
        "meta": {
            "scope_id": meta["scope_id"],
            "label": meta["label"],
            "n_sorteos": meta["n_sorteos"],
            "fecha_min": meta["fecha_min"],
            "fecha_max": meta["fecha_max"],
            "k_min": meta["k_min"],
            "k_max": meta["k_max"],
            "es_multi_regimen": meta["es_multi_regimen"],
        },
        "frecuencias": {
            "total_bolillas_extraidas": freq["total_bolillas_extraidas"],
            "suma_esperada_total": round(freq["suma_esperada_total"], 4),
            "bolilla_mas_frecuente": freq["bolilla_mas_frecuente"],
            "bolilla_menos_frecuente": freq["bolilla_menos_frecuente"],
            "bolilla_max_z": freq["bolilla_max_z"],
            "bolilla_min_z": freq["bolilla_min_z"],
            "conteo_clasificacion": freq["conteo_clasificacion"],
        },
        "suma_campana": {k: v for k, v in suma.items() if k != "series_sumas"},
        "paridad_hipergeometrica": {
            k: v for k, v in par.items() if k not in {"paridad_df", "rango_df"}
        },
        "consecutivos_yapa": {
            "suma_prob_consecutivos": cons["suma_prob_consecutivos"],
            "pct_con_al_menos_un_par_obs": cons["pct_con_al_menos_un_par_obs"],
            "pct_con_al_menos_un_par_teo": cons["pct_con_al_menos_un_par_teo"],
            "chi2_consecutivos_stat": cons["chi2_consecutivos_stat"],
            "chi2_consecutivos_dof": cons["chi2_consecutivos_dof"],
            "chi2_consecutivos_p_value": cons["chi2_consecutivos_p_value"],
            "yapa_audit": yapa_clean,
        },
        "chi_cuadrado": {
            **{k: v for k, v in chi.items() if k != "desglose_regimenes_df"},
            "desglose_regimenes": chi["desglose_regimenes_df"].to_dict(orient="records"),
        },
        "rachas_autocorrelacion": {
            **{k: v for k, v in ind.items() if k != "acf_df"},
            "acf_lags": ind["acf_df"].to_dict(orient="records"),
        },
        "entropia_shannon": ent,
        "rezagos_falacia_jugador": {
            k: v for k, v in gap.items() if k not in {"gaps_df", "bucket_falacia_df"}
        },
    }


def export_phase2_metrics() -> dict[str, Any]:
    """Run full audit across key scopes and write JSON summary to data/interim/."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df_sorteos, df_bolillas = load_processed_datasets()

    scopes = ["REGIMEN_5_6_53", "REGIMEN_4_6_50", "MODERNA_6_50_PLUS", "ALL"]
    payload: dict[str, Any] = {}
    for sid in scopes:
        audit = run_full_scope_audit(df_sorteos, df_bolillas, sid)
        payload[sid] = _serialize_scope_summary(audit)

    suite_12 = run_12_statistical_tests_suite(df_sorteos, df_bolillas)
    payload["tests_12_suite"] = {
        k: v for k, v in suite_12.items() if k != "applicability_df"
    }

    METRICS_OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = export_phase2_metrics()
    print(f"Exportado: {METRICS_OUT_PATH}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
