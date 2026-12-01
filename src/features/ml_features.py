"""Strictly Causal Feature Engineering and Sequence Tensors for Tinka Analytics.

Pure Python/NumPy/Pandas module (zero Streamlit imports). Every engineered
feature at draw `t` uses strictly historical information from draws `<= t - 1`
(zero target/data leakage), dynamically adapting to the active ball universe
`universo_k` across historical regimes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


CAUSAL_FEATURE_COLS: list[str] = [
    "lag_sorteos",
    "lag_norm_ratio",
    "freq_roll_10",
    "freq_roll_30",
    "freq_roll_50",
    "cum_rate_causal",
    "rate_diff_vs_prior",
    "z_score_causal",
    "prev_suma_z",
    "prev_cant_pares",
    "neighbor_prev_hit",
    "es_domingo",
    "theoretical_prior",
]


def _compute_draw_z_sum(df_sorteos: pd.DataFrame) -> np.ndarray:
    k_arr = df_sorteos["universo_k"].to_numpy(dtype=np.float64)
    sums = df_sorteos["suma_bolillas"].to_numpy(dtype=np.float64)
    mu = 3.0 * (k_arr + 1.0)
    std = np.sqrt(((k_arr + 1.0) * (k_arr - 6.0)) / 2.0)
    return (sums - mu) / std


def build_causal_ball_panel(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame | None = None,
    min_sorteo: int = 17,
) -> pd.DataFrame:
    """Build strictly causal long panel `(Sorteo_t, bolilla_i)` for `Sorteo >= min_sorteo`.

    Generates exactly `K_t` rows per draw `t` (`bolilla` in `[1, K_t]`), ensuring
    every feature at draw `t` depends exclusively on draws `<= t - 1`.
    """
    df = (
        df_sorteos[df_sorteos["Sorteo"] >= min_sorteo]
        .sort_values("Sorteo")
        .reset_index(drop=True)
    )
    n_draws = len(df)
    if n_draws == 0:
        raise ValueError(f"No hay sorteos con Sorteo >= {min_sorteo}")

    k_arr = df["universo_k"].to_numpy(dtype=np.int32)
    k_max = int(k_arr.max())
    sorteo_arr = df["Sorteo"].to_numpy(dtype=np.int64)
    fecha_arr = df["Fecha"].to_numpy()
    regimen_arr = df["regimen_id"].astype(str).to_numpy()
    es_domingo_arr = (df["dia_semana"].astype(str) == "Domingo").to_numpy(dtype=np.int8)

    # Strictly shifted draw-level context features (using t-1 only)
    suma_z_curr = _compute_draw_z_sum(df)
    prev_suma_z = np.concatenate([[0.0], suma_z_curr[:-1]])
    cant_pares_curr = df["cant_pares"].to_numpy(dtype=np.float64)
    prev_cant_pares = np.concatenate([[3.0], cant_pares_curr[:-1]])

    # Build chronological appearance matrix (N x K_max)
    balls_mat = df[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int32)
    appeared = np.zeros((n_draws, k_max), dtype=np.int8)
    row_rep = np.repeat(np.arange(n_draws), 6)
    appeared[row_rep, balls_mat.ravel() - 1] = 1

    # Previous draw appearance matrix (strictly shifted by 1 draw)
    prev_appeared = np.zeros_like(appeared)
    prev_appeared[1:, :] = appeared[:-1, :]

    # Neighbor hit in t-1 (bolilla - 1 or bolilla + 1 appeared in t-1)
    neighbor_prev = np.zeros((n_draws, k_max), dtype=np.int8)
    neighbor_prev[:, 1:] |= prev_appeared[:, :-1]
    neighbor_prev[:, :-1] |= prev_appeared[:, 1:]

    # Availability matrix: ball b is active at draw t iff b <= K_t
    ball_ids = np.arange(1, k_max + 1, dtype=np.int32)[None, :]
    available = ball_ids <= k_arr[:, None]

    # Pre-allocate feature matrices (N x K_max)
    lag_mat = np.zeros((n_draws, k_max), dtype=np.float64)
    roll10_mat = np.zeros((n_draws, k_max), dtype=np.float64)
    roll30_mat = np.zeros((n_draws, k_max), dtype=np.float64)
    roll50_mat = np.zeros((n_draws, k_max), dtype=np.float64)
    cum_rate_mat = np.zeros((n_draws, k_max), dtype=np.float64)
    z_causal_mat = np.zeros((n_draws, k_max), dtype=np.float64)

    for b_idx in range(k_max):
        avail_idx = np.flatnonzero(available[:, b_idx])
        m = len(avail_idx)
        if m == 0:
            continue

        y_b = appeared[avail_idx, b_idx].astype(np.float64)
        k_b = k_arr[avail_idx].astype(np.float64)
        p_b = 6.0 / k_b
        exp_gap_b = (k_b / 6.0) - 1.0

        # 1. Strictly causal lag_sorteos (impute expected gap K_t/6 - 1 before first appearance)
        lags_b = np.empty(m, dtype=np.float64)
        seen_first = False
        running_gap = 0.0
        for pos in range(m):
            if not seen_first:
                lags_b[pos] = exp_gap_b[pos]
            else:
                lags_b[pos] = running_gap

            # Update state AFTER recording feature for `pos` (strictly causal)
            if y_b[pos] == 1.0:
                seen_first = True
                running_gap = 0.0
            elif seen_first:
                running_gap += 1.0
        lag_mat[avail_idx, b_idx] = lags_b

        # 2. Rolling causal rates (strict .shift(1))
        s_y = pd.Series(y_b, dtype=np.float64)
        shifted_y = s_y.shift(1)
        r10 = shifted_y.rolling(10, min_periods=1).mean().to_numpy(copy=True)
        r30 = shifted_y.rolling(30, min_periods=1).mean().to_numpy(copy=True)
        r50 = shifted_y.rolling(50, min_periods=1).mean().to_numpy(copy=True)
        r10[0] = p_b[0]
        r30[0] = p_b[0]
        r50[0] = p_b[0]
        roll10_mat[avail_idx, b_idx] = r10
        roll30_mat[avail_idx, b_idx] = r30
        roll50_mat[avail_idx, b_idx] = r50

        # 3. Cumulative causal rate and exposure-adjusted Z-score up to t-1
        cum_hits_prev = np.concatenate([[0.0], np.cumsum(y_b[:-1])])
        cum_exp_prev = np.arange(m, dtype=np.float64)
        cum_rate = np.where(cum_exp_prev > 0.0, cum_hits_prev / np.maximum(cum_exp_prev, 1.0), p_b)
        cum_rate_mat[avail_idx, b_idx] = cum_rate

        cum_expected_prev = np.concatenate([[0.0], np.cumsum(p_b[:-1])])
        cum_var_prev = np.concatenate([[0.0], np.cumsum(p_b[:-1] * (1.0 - p_b[:-1]))])
        z_b = np.where(
            cum_var_prev > 0.0,
            (cum_hits_prev - cum_expected_prev) / np.sqrt(np.maximum(cum_var_prev, 1e-12)),
            0.0,
        )
        z_causal_mat[avail_idx, b_idx] = z_b

    # Flatten strictly active (t, b) pairs in chronological (Sorteo, bolilla) order
    t_indices, b_indices = np.nonzero(available)
    k_flat = k_arr[t_indices]
    prior_flat = 6.0 / k_flat.astype(np.float64)
    exp_gap_flat = (k_flat.astype(np.float64) / 6.0) - 1.0
    lag_flat = lag_mat[t_indices, b_indices]
    cum_rate_flat = cum_rate_mat[t_indices, b_indices]

    panel = pd.DataFrame({
        "Sorteo": sorteo_arr[t_indices],
        "Fecha": fecha_arr[t_indices],
        "regimen_id": regimen_arr[t_indices],
        "universo_k": k_flat.astype(np.int16),
        "bolilla": (b_indices + 1).astype(np.int16),
        "is_drawn": appeared[t_indices, b_indices].astype(np.int8),
        "lag_sorteos": lag_flat,
        "lag_norm_ratio": lag_flat / exp_gap_flat,
        "freq_roll_10": roll10_mat[t_indices, b_indices],
        "freq_roll_30": roll30_mat[t_indices, b_indices],
        "freq_roll_50": roll50_mat[t_indices, b_indices],
        "cum_rate_causal": cum_rate_flat,
        "rate_diff_vs_prior": cum_rate_flat - prior_flat,
        "z_score_causal": z_causal_mat[t_indices, b_indices],
        "prev_suma_z": prev_suma_z[t_indices],
        "prev_cant_pares": prev_cant_pares[t_indices],
        "neighbor_prev_hit": neighbor_prev[t_indices, b_indices].astype(np.int8),
        "es_domingo": es_domingo_arr[t_indices].astype(np.int8),
        "theoretical_prior": prior_flat,
    })

    panel["regimen_id"] = panel["regimen_id"].astype("string")
    assert len(panel) == int(k_arr.sum()), "Número de filas del panel causal no coincide con sum(K_t)"
    assert panel[CAUSAL_FEATURE_COLS].isna().sum().sum() == 0, "Existen NaN en features causales"
    return panel


def build_next_draw_feature_frame(
    df_sorteos: pd.DataFrame,
    min_sorteo: int = 17,
    next_k: int = 53,
    next_is_sunday: int = 0,
) -> pd.DataFrame:
    """Construct causal feature rows for the hypothetical next draw (Sorteo max + 1, K=next_k).

    Uses all real draws up to the latest draw (`Sorteo 1355`) to evaluate what
    calibrated probabilities ML models assign to balls `1..next_k`.
    """
    df = (
        df_sorteos[df_sorteos["Sorteo"] >= min_sorteo]
        .sort_values("Sorteo")
        .reset_index(drop=True)
    )
    n_draws = len(df)
    k_arr = df["universo_k"].to_numpy(dtype=np.int32)
    k_max = max(int(k_arr.max()), next_k)

    balls_mat = df[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int32)
    appeared = np.zeros((n_draws, k_max), dtype=np.int8)
    row_rep = np.repeat(np.arange(n_draws), 6)
    appeared[row_rep, balls_mat.ravel() - 1] = 1

    last_suma_z = float(_compute_draw_z_sum(df)[-1])
    last_cant_pares = float(df["cant_pares"].iloc[-1])
    last_row_appeared = appeared[-1, :]
    next_sorteo_id = int(df["Sorteo"].iloc[-1]) + 1
    prior_next = 6.0 / float(next_k)
    exp_gap_next = (float(next_k) / 6.0) - 1.0

    rows = []
    for ball in range(1, next_k + 1):
        b_idx = ball - 1
        avail_idx = np.flatnonzero(k_arr >= ball)
        y_b = appeared[avail_idx, b_idx].astype(np.float64)
        k_b = k_arr[avail_idx].astype(np.float64)
        p_b = 6.0 / k_b

        app_pos = np.flatnonzero(y_b == 1.0)
        if len(app_pos) > 0:
            lag_val = float((len(y_b) - 1) - app_pos[-1])
        else:
            lag_val = exp_gap_next

        r10 = float(np.mean(y_b[-10:])) if len(y_b) > 0 else prior_next
        r30 = float(np.mean(y_b[-30:])) if len(y_b) > 0 else prior_next
        r50 = float(np.mean(y_b[-50:])) if len(y_b) > 0 else prior_next

        cum_hits = float(np.sum(y_b))
        cum_exp = float(len(y_b))
        cum_rate = cum_hits / cum_exp if cum_exp > 0 else prior_next
        cum_expected = float(np.sum(p_b))
        cum_var = float(np.sum(p_b * (1.0 - p_b)))
        z_val = (cum_hits - cum_expected) / math.sqrt(cum_var) if cum_var > 0 else 0.0

        neigh = int(
            (b_idx - 1 >= 0 and last_row_appeared[b_idx - 1] == 1)
            or (b_idx + 1 < k_max and last_row_appeared[b_idx + 1] == 1)
        )

        rows.append({
            "Sorteo": next_sorteo_id,
            "universo_k": next_k,
            "bolilla": ball,
            "lag_sorteos": lag_val,
            "lag_norm_ratio": lag_val / exp_gap_next,
            "freq_roll_10": r10,
            "freq_roll_30": r30,
            "freq_roll_50": r50,
            "cum_rate_causal": cum_rate,
            "rate_diff_vs_prior": cum_rate - prior_next,
            "z_score_causal": z_val,
            "prev_suma_z": last_suma_z,
            "prev_cant_pares": last_cant_pares,
            "neighbor_prev_hit": neigh,
            "es_domingo": int(next_is_sunday),
            "theoretical_prior": prior_next,
        })

    return pd.DataFrame(rows)


def build_sequence_tensors(
    df_sorteos: pd.DataFrame,
    window_size: int = 10,
    k_max: int = 53,
    min_sorteo: int = 17,
) -> dict[str, Any]:
    """Build strictly causal multi-hot sliding sequence windows X_t (W x K_max) -> Y_t (K_max)."""
    df = (
        df_sorteos[df_sorteos["Sorteo"] >= min_sorteo]
        .sort_values("Sorteo")
        .reset_index(drop=True)
    )
    n_draws = len(df)
    if n_draws <= window_size:
        raise ValueError(f"Se requieren más de {window_size} sorteos para ventanas secuenciales.")

    k_arr = df["universo_k"].to_numpy(dtype=np.int32)
    balls_mat = df[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int32)

    multi_hot = np.zeros((n_draws, k_max), dtype=np.float32)
    row_rep = np.repeat(np.arange(n_draws), 6)
    multi_hot[row_rep, balls_mat.ravel() - 1] = 1.0

    n_samples = n_draws - window_size
    x_seq = np.zeros((n_samples, window_size, k_max), dtype=np.float32)
    y_target = np.zeros((n_samples, k_max), dtype=np.float32)
    active_mask = np.zeros((n_samples, k_max), dtype=bool)

    ball_ids = np.arange(1, k_max + 1, dtype=np.int32)
    for i in range(n_samples):
        t = i + window_size
        x_seq[i] = multi_hot[t - window_size : t]
        y_target[i] = multi_hot[t]
        active_mask[i] = ball_ids <= k_arr[t]

    return {
        "X": x_seq,
        "Y": y_target,
        "active_mask": active_mask,
        "sorteo_ids": df["Sorteo"].to_numpy(dtype=np.int64)[window_size:],
        "fechas": df["Fecha"].to_numpy()[window_size:],
        "universo_k": k_arr[window_size:],
        "regimen_id": df["regimen_id"].astype(str).to_numpy()[window_size:],
        "window_size": window_size,
        "k_max": k_max,
    }
