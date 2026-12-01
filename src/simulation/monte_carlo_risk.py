"""Exact Combinatorics (6/53 & Dynamic K), Vectorized Monte Carlo, Kelly & A/B Testing.

Pure Python/NumPy/Pandas/SciPy module (zero Streamlit imports).
Prize tiers and play costs follow the official rules documented in
`base_informativa/guia tinka.txt` and `base_informativa/premios.png` (Soles, S/):
  - Simple bet (6 numbers): S/ 5.00
  - Multiple bets (n in 6..15): C(n, 6) * S/ 5.00
  - Fixed prizes per winning simple combination:
      * 6 Aciertos: Pozo Millonario (configurable, base S/ 4,000,000)
      * 5 Aciertos + Boliyapa: S/ 50,000
      * 5 Aciertos: S/ 5,000
      * 4 Aciertos + Boliyapa: S/ 500
      * 4 Aciertos: S/ 100
      * 3 Aciertos + Boliyapa: S/ 50
      * 3 Aciertos: S/ 10
      * 2 Aciertos + Boliyapa: S/ 5
  Note: The "Sí o Sí" (S/ 50,000 shared among extra-draw winners) depends on total
  national ticket volume (external unobserved variable) and is explicitly excluded
  from the deterministic base ticket EV, while the jackpot assumes gross single-winner
  payout before statutory tax withholding.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import comb

from src.features.regime_selector import filter_by_scope, load_processed_datasets
from src.models.statistical_audit import analyze_ball_frequencies, analyze_gaps_and_gamblers_fallacy


ROOT_DIR = Path(__file__).resolve().parents[2]
INTERIM_DIR = ROOT_DIR / "data" / "interim"
MODELS_DIR = ROOT_DIR / "models"
METRICS_OUT_PATH = INTERIM_DIR / "sim_phase4_metrics.json"
PHASE3_ARTIFACTS_PATH = MODELS_DIR / "phase3_ml_artifacts.joblib"

OFFICIAL_SIMPLE_COST_PEN = 5.0
DEFAULT_JACKPOT_PEN = 4_000_000.0
DEFAULT_UNIVERSO_K = 53


def _prize_lookup(pozo_millonario: float) -> dict[tuple[int, bool], tuple[str, float]]:
    """Return official prize categories mapped by (main_matches, has_boliyapa)."""
    return {
        (6, False): ("6 Aciertos (Pozo Millonario)", float(pozo_millonario)),
        (5, True): ("5 Aciertos + Boliyapa", 50_000.0),
        (5, False): ("5 Aciertos", 5_000.0),
        (4, True): ("4 Aciertos + Boliyapa", 500.0),
        (4, False): ("4 Aciertos", 100.0),
        (3, True): ("3 Aciertos + Boliyapa", 50.0),
        (3, False): ("3 Aciertos", 10.0),
        (2, True): ("2 Aciertos + Boliyapa", 5.0),
    }


def get_exact_odds_table(
    universo_k: int = DEFAULT_UNIVERSO_K,
    pozo_millonario: float = DEFAULT_JACKPOT_PEN,
    costo_jugada: float = OFFICIAL_SIMPLE_COST_PEN,
) -> dict[str, Any]:
    """Compute exact Hypergeometric + conditional Boliyapa odds and Expected Value (EV)."""
    if universo_k < 13:
        raise ValueError(f"universo_k debe ser >= 13, recibido: {universo_k}")

    total_combos = int(comb(universo_k, 6, exact=True))
    prizes = _prize_lookup(pozo_millonario)

    ordered_win_keys = [
        (6, False),
        (5, True),
        (5, False),
        (4, True),
        (4, False),
        (3, True),
        (3, False),
        (2, True),
    ]

    rows: list[dict[str, Any]] = []
    p_total_all_states = 0.0
    p_total_win = 0.0

    # Calculate exact probabilities for all mutually exclusive (m, yapa) states
    state_probs: dict[tuple[int, bool], float] = {}
    for m in range(7):
        p_m = float(comb(6, m, exact=True) * comb(universo_k - 6, 6 - m, exact=True)) / float(total_combos)
        if m == 6:
            state_probs[(6, False)] = p_m
            p_total_all_states += p_m
        else:
            p_with_yapa = p_m * ((6 - m) / float(universo_k - 6))
            p_no_yapa = p_m * ((universo_k - 12 + m) / float(universo_k - 6))
            state_probs[(m, True)] = p_with_yapa
            state_probs[(m, False)] = p_no_yapa
            p_total_all_states += p_with_yapa + p_no_yapa

    assert math.isclose(p_total_all_states, 1.0, rel_tol=1e-12, abs_tol=1e-12), (
        f"Suma total de probabilidades != 1.0: {p_total_all_states}"
    )

    ev_bruto = 0.0
    ev_sin_pozo = 0.0
    for key in ordered_win_keys:
        label, prize = prizes[key]
        prob = state_probs[key]
        p_total_win += prob
        ev_part = prob * prize
        ev_bruto += ev_part
        if key != (6, False):
            ev_sin_pozo += ev_part
        rows.append({
            "categoria": label,
            "aciertos_principales": key[0],
            "requiere_boliyapa": key[1],
            "probabilidad": prob,
            "probabilidad_pct": prob * 100.0,
            "odds_1_en_n": (1.0 / prob) if prob > 0 else float("inf"),
            "premio_soles": prize,
            "aporte_ev_soles": ev_part,
        })

    p_no_prize = 1.0 - p_total_win
    rows.append({
        "categoria": "Sin Premio (0–2 aciertos sin Boliyapa)",
        "aciertos_principales": 0,
        "requiere_boliyapa": False,
        "probabilidad": p_no_prize,
        "probabilidad_pct": p_no_prize * 100.0,
        "odds_1_en_n": 1.0 / p_no_prize,
        "premio_soles": 0.0,
        "aporte_ev_soles": 0.0,
    })

    odds_df = pd.DataFrame(rows)
    assert math.isclose(float(odds_df["probabilidad"].sum()), 1.0, rel_tol=1e-12, abs_tol=1e-12)

    ev_neto = ev_bruto - costo_jugada
    roi_esperado_pct = (ev_neto / costo_jugada) * 100.0
    pozo_equilibrio = max(0.0, (costo_jugada - ev_sin_pozo) * float(total_combos))

    return {
        "universo_k": int(universo_k),
        "combinaciones_totales": total_combos,
        "costo_jugada": float(costo_jugada),
        "pozo_millonario": float(pozo_millonario),
        "prob_pozo": float(state_probs[(6, False)]),
        "prob_pozo_1_en_n": total_combos,
        "prob_ganar_algun_premio": float(p_total_win),
        "prob_ganar_algun_premio_pct": round(p_total_win * 100.0, 4),
        "prob_ganar_algun_premio_1_en_n": round(1.0 / p_total_win, 2),
        "valor_esperado_bruto": round(ev_bruto, 5),
        "ganancia_neta_esperada": round(ev_neto, 5),
        "roi_esperado_pct": round(roi_esperado_pct, 4),
        "ventaja_casa_pct": round(-roi_esperado_pct, 4),
        "pozo_equilibrio_ev_cero": round(pozo_equilibrio, 2),
        "odds_table": odds_df,
    }


def _cascade_payout_for_scenario(
    n_numeros: int,
    k_main_hits: int,
    has_yapa: bool,
    pozo_millonario: float,
) -> tuple[float, dict[str, int]]:
    """Exact cascade prize breakdown for a multiple bet of n numbers hitting (k_main, has_yapa)."""
    prizes = _prize_lookup(pozo_millonario)
    y_avail = 1 if has_yapa else 0
    misses = n_numeros - k_main_hits - y_avail

    total_payout = 0.0
    breakdown: dict[str, int] = {}

    for (m, req_yapa), (label, prize_val) in prizes.items():
        y_pick = 1 if req_yapa else 0
        miss_pick = 6 - m - y_pick
        if (
            m <= k_main_hits
            and y_pick <= y_avail
            and 0 <= miss_pick <= misses
        ):
            ways = int(
                comb(k_main_hits, m, exact=True)
                * comb(y_avail, y_pick, exact=True)
                * comb(misses, miss_pick, exact=True)
            )
            if ways > 0:
                breakdown[label] = ways
                total_payout += ways * prize_val

    return float(total_payout), breakdown


def calculate_multiple_bet_cascade(
    n_numeros: int = 8,
    universo_k: int = DEFAULT_UNIVERSO_K,
    pozo_millonario: float = DEFAULT_JACKPOT_PEN,
    costo_jugada: float = OFFICIAL_SIMPLE_COST_PEN,
) -> dict[str, Any]:
    """Compute exact multiple-bet cost, multivariate hypergeometric odds, cascade payouts & ROI."""
    if not (6 <= n_numeros <= 15):
        raise ValueError(f"n_numeros debe estar en [6, 15], recibido: {n_numeros}")

    jugadas_simples = int(comb(n_numeros, 6, exact=True))
    costo_total = float(jugadas_simples) * float(costo_jugada)
    denom = float(comb(universo_k, n_numeros, exact=True))

    scenario_rows: list[dict[str, Any]] = []
    prob_sum = 0.0
    ev_bruto = 0.0
    prob_any_prize = 0.0

    for k_hits in range(7):
        for y_hit in (0, 1):
            misses = n_numeros - k_hits - y_hit
            if misses < 0 or misses > (universo_k - 7):
                continue
            ways = (
                comb(6, k_hits, exact=True)
                * comb(1, y_hit, exact=True)
                * comb(universo_k - 7, misses, exact=True)
            )
            prob = float(ways) / denom
            prob_sum += prob

            payout, breakdown = _cascade_payout_for_scenario(
                n_numeros, k_hits, bool(y_hit), pozo_millonario
            )
            ev_part = prob * payout
            ev_bruto += ev_part
            if payout > 0:
                prob_any_prize += prob

            scenario_rows.append({
                "aciertos_principales": k_hits,
                "acierta_boliyapa": bool(y_hit),
                "escenario": f"{k_hits} Aciertos" + (" + Boliyapa" if y_hit else ""),
                "probabilidad": prob,
                "probabilidad_pct": prob * 100.0,
                "odds_1_en_n": (1.0 / prob) if prob > 0 else float("inf"),
                "premio_cascada_soles": payout,
                "aporte_ev_soles": ev_part,
                "desglose_premios": breakdown,
            })

    assert math.isclose(prob_sum, 1.0, rel_tol=1e-12, abs_tol=1e-12), (
        f"Suma de probabilidades de jugada múltiple != 1.0: {prob_sum}"
    )

    cascade_df = (
        pd.DataFrame(scenario_rows)
        .sort_values(["premio_cascada_soles", "aciertos_principales"], ascending=[False, False])
        .reset_index(drop=True)
    )
    ev_neto = ev_bruto - costo_total
    roi_pct = (ev_neto / costo_total) * 100.0

    return {
        "n_numeros": int(n_numeros),
        "universo_k": int(universo_k),
        "jugadas_simples_equivalentes": jugadas_simples,
        "costo_total_soles": costo_total,
        "prob_ganar_algun_premio_pct": round(prob_any_prize * 100.0, 4),
        "valor_esperado_bruto": round(ev_bruto, 4),
        "ganancia_neta_esperada": round(ev_neto, 4),
        "roi_esperado_pct": round(roi_pct, 4),
        "cascade_df": cascade_df,
    }


def run_vectorized_monte_carlo(
    n_sorteos: int = 100_000,
    jugadas_por_sorteo: int = 1,
    universo_k: int = DEFAULT_UNIVERSO_K,
    pozo_millonario: float = DEFAULT_JACKPOT_PEN,
    costo_jugada: float = OFFICIAL_SIMPLE_COST_PEN,
    n_numeros: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Run fast vectorized NumPy Monte Carlo simulation from exact category probabilities."""
    if n_sorteos < 1:
        raise ValueError("n_sorteos debe ser >= 1")
    if jugadas_por_sorteo < 1:
        raise ValueError("jugadas_por_sorteo debe ser >= 1")

    rng = np.random.default_rng(seed)

    if n_numeros == 6:
        odds_info = get_exact_odds_table(universo_k, pozo_millonario, costo_jugada)
        table = odds_info["odds_table"]
        probs = table["probabilidad"].to_numpy(dtype=np.float64)
        payouts = table["premio_soles"].to_numpy(dtype=np.float64)
        labels = table["categoria"].tolist()
        unit_cost = float(costo_jugada)
        roi_teorico_pct = float(odds_info["roi_esperado_pct"])
        ev_neto_unitario = float(odds_info["ganancia_neta_esperada"])
    else:
        mult_info = calculate_multiple_bet_cascade(n_numeros, universo_k, pozo_millonario, costo_jugada)
        table = mult_info["cascade_df"]
        probs = table["probabilidad"].to_numpy(dtype=np.float64)
        payouts = table["premio_cascada_soles"].to_numpy(dtype=np.float64)
        labels = table["escenario"].tolist()
        unit_cost = float(mult_info["costo_total_soles"])
        roi_teorico_pct = float(mult_info["roi_esperado_pct"])
        ev_neto_unitario = float(mult_info["ganancia_neta_esperada"])

    probs = probs / probs.sum()
    n_total_tickets = int(n_sorteos) * int(jugadas_por_sorteo)
    inversion_total = float(n_total_tickets) * unit_cost

    # Primary vectorized draw sequence (size = n_sorteos, summing jugadas_por_sorteo per draw)
    if jugadas_por_sorteo == 1:
        sampled_idx = rng.choice(len(probs), size=n_sorteos, p=probs)
        draw_payouts = payouts[sampled_idx]
        cat_counts = np.bincount(sampled_idx, minlength=len(probs))
    else:
        draw_cat_counts = rng.multinomial(jugadas_por_sorteo, probs, size=n_sorteos)
        draw_payouts = draw_cat_counts @ payouts
        cat_counts = draw_cat_counts.sum(axis=0)

    retorno_total = float(draw_payouts.sum())
    ganancia_neta = retorno_total - inversion_total
    roi_simulado_pct = (ganancia_neta / inversion_total) * 100.0

    # Downsampled cumulative trajectory (~250 points) for fast plotting
    cum_ret = np.cumsum(draw_payouts)
    draw_nums = np.arange(1, n_sorteos + 1, dtype=np.int64)
    cum_inv = draw_nums.astype(np.float64) * (unit_cost * jugadas_por_sorteo)
    cum_net = cum_ret - cum_inv
    cum_roi = (cum_net / cum_inv) * 100.0

    step = max(1, n_sorteos // 250)
    idx_sample = np.unique(np.concatenate([np.arange(0, n_sorteos, step), [n_sorteos - 1]]))
    trajectory_df = pd.DataFrame({
        "sorteo_sim": draw_nums[idx_sample],
        "inversion_acumulada": cum_inv[idx_sample],
        "retorno_acumulado": cum_ret[idx_sample],
        "ganancia_neta_acumulada": cum_net[idx_sample],
        "roi_acumulado_pct": np.round(cum_roi[idx_sample], 3),
    })

    # 1,000 exact multinomial universes of length n_total_tickets for distribution percentiles
    n_universes = 1_000
    universe_counts = rng.multinomial(n_total_tickets, probs, size=n_universes)
    universe_returns = universe_counts @ payouts
    universe_rois = ((universe_returns - inversion_total) / inversion_total) * 100.0
    prob_profit_pct = float(np.mean(universe_returns > inversion_total) * 100.0)
    pcts = np.percentile(universe_returns, [5, 50, 95, 99])
    roi_pcts = np.percentile(universe_rois, [5, 50, 95, 99])

    hit_breakdown_df = pd.DataFrame({
        "categoria": labels,
        "premio_unitario_soles": payouts,
        "aciertos_simulados": cat_counts.astype(int),
        "aciertos_esperados": np.round(probs * n_total_tickets, 2),
        "monto_total_soles": np.round(cat_counts * payouts, 2),
    })

    return {
        "n_sorteos": int(n_sorteos),
        "jugadas_por_sorteo": int(jugadas_por_sorteo),
        "n_numeros": int(n_numeros),
        "n_boletos_totales": n_total_tickets,
        "universo_k": int(universo_k),
        "pozo_millonario": float(pozo_millonario),
        "costo_por_boleto": unit_cost,
        "inversion_total": round(inversion_total, 2),
        "retorno_total": round(retorno_total, 2),
        "ganancia_neta": round(ganancia_neta, 2),
        "ev_neto_esperado_total": round(ev_neto_unitario * n_total_tickets, 2),
        "roi_simulado_pct": round(roi_simulado_pct, 4),
        "roi_teorico_pct": round(roi_teorico_pct, 4),
        "prob_terminar_en_ganancia_pct": round(prob_profit_pct, 2),
        "percentiles_retorno": {
            "P05": round(float(pcts[0]), 2),
            "P50": round(float(pcts[1]), 2),
            "P95": round(float(pcts[2]), 2),
            "P99": round(float(pcts[3]), 2),
        },
        "percentiles_roi_pct": {
            "P05": round(float(roi_pcts[0]), 2),
            "P50": round(float(roi_pcts[1]), 2),
            "P95": round(float(roi_pcts[2]), 2),
            "P99": round(float(roi_pcts[3]), 2),
        },
        "hit_breakdown_df": hit_breakdown_df,
        "trajectory_df": trajectory_df,
    }


def analyze_kelly_criterion(
    capital_inicial: float = 1_000.0,
    n_pasos: int = 500,
    n_trayectorias: int = 200,
    universo_k: int = DEFAULT_UNIVERSO_K,
    pozo_millonario: float = DEFAULT_JACKPOT_PEN,
    costo_jugada: float = OFFICIAL_SIMPLE_COST_PEN,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute binary & exact multi-prize Kelly Criterion and simulate 3 bankroll policies."""
    odds_info = get_exact_odds_table(universo_k, pozo_millonario, costo_jugada)
    table = odds_info["odds_table"]
    probs = table["probabilidad"].to_numpy(dtype=np.float64)
    payouts = table["premio_soles"].to_numpy(dtype=np.float64)
    net_returns = (payouts - costo_jugada) / costo_jugada  # -1.0 on loss

    # 1. Binary simplified Kelly: f* = (b*p - q) / b
    p_win = float(odds_info["prob_ganar_algun_premio"])
    q_lose = 1.0 - p_win
    expected_win_payout = float(odds_info["valor_esperado_bruto"]) / max(p_win, 1e-12)
    b_net_odds = (expected_win_payout - costo_jugada) / costo_jugada
    f_bin_raw = ((b_net_odds * p_win) - q_lose) / b_net_odds if b_net_odds > 0 else -1.0
    f_bin_optimal = max(0.0, float(f_bin_raw))

    # 2. Exact multi-prize Kelly: argmax_{f in [0, 0.99]} E[ln(1 + f * R)]
    ev_ratio = float(np.dot(probs, net_returns))
    if ev_ratio <= 0.0:
        f_exact_optimal = 0.0
    else:
        res = optimize.minimize_scalar(
            lambda f: -float(np.dot(probs, np.log(1.0 + f * net_returns))),
            bounds=(0.0, 0.99),
            method="bounded",
        )
        f_exact_optimal = float(max(0.0, res.x))

    # 3. Simulate 200 bankroll trajectories over 500 draws for 3 policies
    rng = np.random.default_rng(seed)
    probs_norm = probs / probs.sum()
    sampled_outcomes = rng.choice(len(probs_norm), size=(n_trayectorias, n_pasos), p=probs_norm)
    r_matrix = net_returns[sampled_outcomes]  # (200, 500)

    policies = [
        ("Kelly Óptimo (0% banca)", f_exact_optimal),
        ("Apuesta Conservadora (1% banca)", 0.01),
        ("Apuesta Agresiva (5% banca)", 0.05),
    ]

    policy_summaries: list[dict[str, Any]] = []
    trajectories_dict: dict[str, pd.DataFrame] = {}

    for label, frac in policies:
        cap = np.full((n_trayectorias, n_pasos + 1), float(capital_inicial), dtype=np.float64)
        for t in range(n_pasos):
            curr = cap[:, t]
            alive = curr >= costo_jugada
            bet = np.where(alive, curr * frac, 0.0)
            nxt = curr + bet * r_matrix[:, t]
            cap[:, t + 1] = np.maximum(0.0, nxt)

        final_cap = cap[:, -1]
        ruin_rate_pct = float(np.mean(final_cap < costo_jugada) * 100.0)

        # Max drawdown per trajectory
        running_peak = np.maximum.accumulate(cap, axis=1)
        drawdowns = (running_peak - cap) / np.maximum(running_peak, 1e-12)
        max_dd_per_path = drawdowns.max(axis=1) * 100.0

        policy_summaries.append({
            "politica": label,
            "fraccion_apostada_pct": round(frac * 100.0, 2),
            "capital_inicial": float(capital_inicial),
            "capital_mediano_final": round(float(np.median(final_cap)), 2),
            "capital_medio_final": round(float(np.mean(final_cap)), 2),
            "capital_p05_final": round(float(np.percentile(final_cap, 5)), 2),
            "capital_p95_final": round(float(np.percentile(final_cap, 95)), 2),
            "tasa_ruina_pct": round(ruin_rate_pct, 2),
            "drawdown_max_mediano_pct": round(float(np.median(max_dd_per_path)), 2),
        })

        steps = np.arange(0, n_pasos + 1, 5)
        if steps[-1] != n_pasos:
            steps = np.append(steps, n_pasos)
        trajectories_dict[label] = pd.DataFrame({
            "paso": steps,
            "mediana": np.round(np.median(cap[:, steps], axis=0), 2),
            "p10": np.round(np.percentile(cap[:, steps], 10, axis=0), 2),
            "p90": np.round(np.percentile(cap[:, steps], 90, axis=0), 2),
        })

    return {
        "universo_k": int(universo_k),
        "pozo_millonario": float(pozo_millonario),
        "costo_jugada": float(costo_jugada),
        "capital_inicial": float(capital_inicial),
        "n_pasos": int(n_pasos),
        "n_trayectorias": int(n_trayectorias),
        "edge_esperado_pct": round(ev_ratio * 100.0, 4),
        "kelly_binario_raw": round(float(f_bin_raw), 6),
        "kelly_binario_optimo_pct": round(f_bin_optimal * 100.0, 4),
        "kelly_exacto_multipremio_pct": round(f_exact_optimal * 100.0, 4),
        "veredicto_kelly": (
            "NO APOSTAR (f* = 0.0%): la esperanza matemática es negativa; cualquier fracción > 0 "
            "destruye el capital geométricamente a largo plazo."
            if f_exact_optimal == 0.0
            else f"Edge positivo detectado: fracción óptima f* = {f_exact_optimal * 100:.2f}%."
        ),
        "pozo_equilibrio_ev_cero": float(odds_info["pozo_equilibrio_ev_cero"]),
        "policies_df": pd.DataFrame(policy_summaries),
        "trajectories": trajectories_dict,
    }


def _payout_vector_from_matches(
    main_hits: np.ndarray,
    yapa_hits: np.ndarray,
    pozo_millonario: float,
) -> np.ndarray:
    """Vectorized payout lookup from arrays of (main_hits, yapa_hits)."""
    pay = np.zeros(main_hits.shape, dtype=np.float64)
    pay[(main_hits == 2) & yapa_hits] = 5.0
    pay[(main_hits == 3) & (~yapa_hits)] = 10.0
    pay[(main_hits == 3) & yapa_hits] = 50.0
    pay[(main_hits == 4) & (~yapa_hits)] = 100.0
    pay[(main_hits == 4) & yapa_hits] = 500.0
    pay[(main_hits == 5) & (~yapa_hits)] = 5_000.0
    pay[(main_hits == 5) & yapa_hits] = 50_000.0
    pay[main_hits == 6] = float(pozo_millonario)
    return pay


def run_strategy_ab_test(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    n_sim_draws: int = 500,
    n_replicates: int = 200,
    universo_k: int = DEFAULT_UNIVERSO_K,
    pozo_millonario: float = DEFAULT_JACKPOT_PEN,
    costo_jugada: float = OFFICIAL_SIMPLE_COST_PEN,
    seed: int = 42,
) -> dict[str, Any]:
    """Controlled A/B test comparing 4 ball-selection strategies over 500 draws x 200 replicates."""
    s_vig, b_vig, meta_vig = filter_by_scope(df_sorteos, df_bolillas, "REGIMEN_5_6_53")
    freq_tbl = analyze_ball_frequencies(s_vig, b_vig, meta_vig)["table"]
    gaps_tbl = analyze_gaps_and_gamblers_fallacy(s_vig, b_vig, meta_vig)["gaps_df"]

    hot_ticket = sorted(
        freq_tbl.sort_values(["frecuencia_obs", "bolilla"], ascending=[False, True])
        .head(6)["bolilla"]
        .astype(int)
        .tolist()
    )
    overdue_ticket = sorted(
        gaps_tbl.sort_values(["rezago_actual", "bolilla"], ascending=[False, True])
        .head(6)["bolilla"]
        .astype(int)
        .tolist()
    )

    # Top-6 Bayesian / ML ticket from Phase 3 artifacts if available, else Beta-Binomial posterior
    if PHASE3_ARTIFACTS_PATH.exists():
        p3 = joblib.load(PHASE3_ARTIFACTS_PATH)
        next_df = p3["track2_supervised"]["next_draw_predictions_df"]
        bayes_ml_ticket = sorted(
            next_df.sort_values(["prob_xgb_pct", "bolilla"], ascending=[False, True])
            .head(6)["bolilla"]
            .astype(int)
            .tolist()
        )
    else:
        bayes_ml_ticket = hot_ticket

    # Build binary mask for each fixed strategy (1 x K)
    def _ticket_mask(ticket: list[int]) -> np.ndarray:
        m = np.zeros(universo_k, dtype=np.int8)
        m[np.array(ticket, dtype=np.int32) - 1] = 1
        return m

    rng = np.random.default_rng(seed)

    # Vectorized generation of (n_replicates, n_sim_draws, 7) distinct balls in [0..K-1]
    # First 6 are main drawn balls; 7th is Boliyapa.
    total_draws = n_replicates * n_sim_draws
    rand_keys = rng.random((total_draws, universo_k))
    draw_7 = np.argpartition(rand_keys, 7, axis=1)[:, :7]
    # Shuffle the 7 selected so index 6 (Boliyapa) is uniformly random among the 7
    sub_order = rng.random((total_draws, 7)).argsort(axis=1)
    draw_7 = np.take_along_axis(draw_7, sub_order, axis=1)

    main_6 = draw_7[:, :6]
    yapa_1 = draw_7[:, 6]

    # One-hot representation for fast matrix dot-products (total_draws x K)
    main_onehot = np.zeros((total_draws, universo_k), dtype=np.int8)
    row_rep = np.repeat(np.arange(total_draws), 6)
    main_onehot[row_rep, main_6.ravel()] = 1

    # Strategy A (Control): Fresh random 6-ball pick for every single draw
    rand_ctrl_keys = rng.random((total_draws, universo_k))
    ctrl_6 = np.argpartition(rand_ctrl_keys, 6, axis=1)[:, :6]
    ctrl_hits = np.take_along_axis(main_onehot, ctrl_6, axis=1).sum(axis=1)
    ctrl_yapa = np.any(ctrl_6 == yapa_1[:, None], axis=1)

    strategies_spec = [
        ("Grupo A (Control): Aleatorio Puro", None, ctrl_hits, ctrl_yapa),
        ("Grupo B: Top-6 Calientes (6/53)", hot_ticket, None, None),
        ("Grupo C: Top-6 Rezagadas (Falacia Jugador)", overdue_ticket, None, None),
        ("Grupo D: Top-6 Probabilidad ML/Bayes", bayes_ml_ticket, None, None),
    ]

    inversion_rep = float(n_sim_draws) * float(costo_jugada)
    theoretical_hits = 36.0 / float(universo_k)

    # First compute Control replicate arrays
    ctrl_hits_2d = ctrl_hits.reshape(n_replicates, n_sim_draws)
    ctrl_pay_2d = _payout_vector_from_matches(ctrl_hits, ctrl_yapa, pozo_millonario).reshape(
        n_replicates, n_sim_draws
    )
    ctrl_mean_hits_rep = ctrl_hits_2d.mean(axis=1)
    ctrl_roi_rep = ((ctrl_pay_2d.sum(axis=1) - inversion_rep) / inversion_rep) * 100.0

    # Also keep replicate 0 (first 500 draws) cumulative mean hits for visual learning curve
    rep0_curves: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []

    for name, ticket, pre_hits, pre_yapa in strategies_spec:
        if ticket is None:
            hits_1d = pre_hits
            yapa_1d = pre_yapa
            ticket_str = "Aleatorio por sorteo"
        else:
            mask = _ticket_mask(ticket)
            hits_1d = main_onehot @ mask
            yapa_1d = mask[yapa_1] == 1
            ticket_str = ", ".join(f"{b:02d}" for b in ticket)

        hits_2d = hits_1d.reshape(n_replicates, n_sim_draws)
        pay_2d = _payout_vector_from_matches(hits_1d, yapa_1d, pozo_millonario).reshape(
            n_replicates, n_sim_draws
        )

        mean_hits_rep = hits_2d.mean(axis=1)
        roi_rep = ((pay_2d.sum(axis=1) - inversion_rep) / inversion_rep) * 100.0
        rep0_curves[name] = np.cumsum(hits_2d[0]) / np.arange(1, n_sim_draws + 1)

        if ticket is None:
            p_welch = 1.0
            p_mw_roi = 1.0
            fp_rate = 0.0
        else:
            _, p_welch = stats.ttest_ind(mean_hits_rep, ctrl_mean_hits_rep, equal_var=False)
            _, p_mw_roi = stats.mannwhitneyu(roi_rep, ctrl_roi_rep, alternative="two-sided")
            # Per-replicate draw-level t-test false positive rate across the 200 replicates
            sig_count = 0
            for r in range(n_replicates):
                _, p_r = stats.ttest_ind(hits_2d[r], ctrl_hits_2d[r], equal_var=False)
                if p_r < 0.05:
                    sig_count += 1
            fp_rate = (sig_count / float(n_replicates)) * 100.0

        summary_rows.append({
            "estrategia": name,
            "jugada_ejemplo": ticket_str,
            "aciertos_promedio": round(float(mean_hits_rep.mean()), 4),
            "aciertos_teorico": round(theoretical_hits, 4),
            "roi_medio_pct": round(float(roi_rep.mean()), 2),
            "roi_mediano_pct": round(float(np.median(roi_rep)), 2),
            "p_valor_welch_hits": round(float(p_welch), 4),
            "p_valor_mannwhitney_roi": round(float(p_mw_roi), 4),
            "tasa_falsos_positivos_5pct": round(fp_rate, 2),
            "supera_control_alfa_05": bool(p_welch < 0.05 and float(mean_hits_rep.mean()) > float(ctrl_mean_hits_rep.mean())),
        })

    curves_df = pd.DataFrame({"sorteo": np.arange(1, n_sim_draws + 1)})
    for name, arr in rep0_curves.items():
        curves_df[name] = np.round(arr, 4)

    return {
        "n_sim_draws": int(n_sim_draws),
        "n_replicates": int(n_replicates),
        "universo_k": int(universo_k),
        "aciertos_teorico_esperado": round(theoretical_hits, 4),
        "tickets_usados": {
            "calientes": hot_ticket,
            "rezagadas": overdue_ticket,
            "ml_bayes": bayes_ml_ticket,
        },
        "summary_df": pd.DataFrame(summary_rows),
        "rep0_convergence_df": curves_df,
    }


def export_phase4_metrics() -> dict[str, Any]:
    """Run all Phase 4 risk/simulation engines and save JSON summary to data/interim/."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df_sorteos, df_bolillas = load_processed_datasets()

    odds = get_exact_odds_table(DEFAULT_UNIVERSO_K, DEFAULT_JACKPOT_PEN, OFFICIAL_SIMPLE_COST_PEN)
    mult8 = calculate_multiple_bet_cascade(8, DEFAULT_UNIVERSO_K, DEFAULT_JACKPOT_PEN, OFFICIAL_SIMPLE_COST_PEN)
    mult10 = calculate_multiple_bet_cascade(10, DEFAULT_UNIVERSO_K, DEFAULT_JACKPOT_PEN, OFFICIAL_SIMPLE_COST_PEN)
    mc = run_vectorized_monte_carlo(100_000, 1, DEFAULT_UNIVERSO_K, DEFAULT_JACKPOT_PEN, OFFICIAL_SIMPLE_COST_PEN, 6, seed=42)
    kelly = analyze_kelly_criterion(1_000.0, 500, 200, DEFAULT_UNIVERSO_K, DEFAULT_JACKPOT_PEN, OFFICIAL_SIMPLE_COST_PEN, seed=42)
    ab = run_strategy_ab_test(df_sorteos, df_bolillas, 500, 200, DEFAULT_UNIVERSO_K, DEFAULT_JACKPOT_PEN, OFFICIAL_SIMPLE_COST_PEN, seed=42)

    payload = {
        "exact_odds_6_53": {
            **{k: v for k, v in odds.items() if k != "odds_table"},
            "categories": odds["odds_table"].to_dict(orient="records"),
        },
        "multiple_bet_examples": {
            "n_8": {k: v for k, v in mult8.items() if k != "cascade_df"},
            "n_10": {k: v for k, v in mult10.items() if k != "cascade_df"},
        },
        "monte_carlo_100k": {
            **{k: v for k, v in mc.items() if k not in {"hit_breakdown_df", "trajectory_df"}},
            "hit_breakdown": mc["hit_breakdown_df"].to_dict(orient="records"),
        },
        "kelly_criterion": {
            **{k: v for k, v in kelly.items() if k not in {"policies_df", "trajectories"}},
            "policies": kelly["policies_df"].to_dict(orient="records"),
        },
        "ab_testing": {
            **{k: v for k, v in ab.items() if k not in {"summary_df", "rep0_convergence_df"}},
            "strategies": ab["summary_df"].to_dict(orient="records"),
        },
    }

    METRICS_OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = export_phase4_metrics()
    print(f"Exportado: {METRICS_OUT_PATH}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
