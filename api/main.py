"""FastAPI REST API for Tinka Analytics: Decoding Randomness.

Exposes audited endpoints connected directly to Phase 1-4 data marts,
Isolation Forest structural anomaly detector, Beta-Binomial Bayesian posteriors,
exact 6/53 combinatorics, vectorized Monte Carlo simulation, and Kelly Criterion.

Run locally:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.features.regime_selector import load_processed_datasets
from src.models.ml_laboratory import ARTIFACTS_PATH
from src.simulation.monte_carlo_risk import (
    DEFAULT_JACKPOT_PEN,
    DEFAULT_UNIVERSO_K,
    OFFICIAL_SIMPLE_COST_PEN,
    analyze_kelly_criterion,
    get_exact_odds_table,
    run_vectorized_monte_carlo,
)


ROOT_DIR = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Preloaded Service State (Singleton loaded once at startup)
# ---------------------------------------------------------------------------

class _AppState:
    def __init__(self) -> None:
        self.loaded: bool = False
        self.df_sorteos: pd.DataFrame | None = None
        self.df_bolillas: pd.DataFrame | None = None
        self.artifacts: dict[str, Any] | None = None
        self.scaler: StandardScaler | None = None
        self.iso_forest: IsolationForest | None = None
        self.hist_balls_matrix: np.ndarray | None = None
        self.bayes_6_53_lookup: dict[int, dict[str, Any]] = {}

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        df_s, df_b = load_processed_datasets()
        self.df_sorteos = df_s
        self.df_bolillas = df_b

        if ARTIFACTS_PATH.exists():
            self.artifacts = joblib.load(ARTIFACTS_PATH)
            b_tbl = self.artifacts["track4_bayesian"]["REGIMEN_5_6_53"]["table"]
            self.bayes_6_53_lookup = {
                int(r.bolilla): {
                    "bolilla": int(r.bolilla),
                    "posterior_mean_pct": float(r.posterior_mean_pct),
                    "ci95_low_pct": float(r.ci95_low_pct),
                    "ci95_high_pct": float(r.ci95_high_pct),
                    "bayes_factor_h0_vs_h1": float(r.bayes_factor_h0_vs_h1),
                }
                for r in b_tbl.itertuples(index=False)
            }

        # Fit exact structural scaler + Isolation Forest identical to Phase 3 Track 1
        k_arr = df_s["universo_k"].to_numpy(dtype=np.float64)
        mu_k = 3.0 * (k_arr + 1.0)
        std_k = np.sqrt(((k_arr + 1.0) * (k_arr - 6.0)) / 2.0)
        suma_z = (df_s["suma_bolillas"].to_numpy(dtype=np.float64) - mu_k) / std_k

        x_geom = np.column_stack([
            suma_z,
            df_s["std_bolillas"].to_numpy(dtype=np.float64),
            df_s["amplitud_rango"].to_numpy(dtype=np.float64),
            df_s["cant_pares"].to_numpy(dtype=np.float64),
            df_s["consecutivos_adyacentes"].to_numpy(dtype=np.float64),
        ])
        self.scaler = StandardScaler().fit(x_geom)
        self.iso_forest = IsolationForest(contamination=0.05, random_state=42).fit(
            self.scaler.transform(x_geom)
        )
        self.hist_balls_matrix = df_s[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int16)
        self.loaded = True


STATE = _AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE.ensure_loaded()
    yield


app = FastAPI(
    title="Tinka Analytics: Decoding Randomness API",
    description=(
        "API REST profesional de auditoría combinatoria (6/53), detección estructural "
        "con Isolation Forest, inferencia Bayesiana conjugada y simulación Monte Carlo/Kelly."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Pydantic v2 Request / Response Schemas
# ---------------------------------------------------------------------------

class AuditTicketRequest(BaseModel):
    bolillas: list[int] = Field(
        ...,
        description="Exactamente 6 bolillas enteras únicas entre 1 y 53 (régimen vigente 6/53).",
        examples=[[6, 13, 18, 32, 37, 52]],
    )
    pozo_millonario: float = Field(
        default=DEFAULT_JACKPOT_PEN,
        gt=0,
        description="Pozo Millonario bruto en Soles (S/) para cálculo de EV.",
    )

    @field_validator("bolillas")
    @classmethod
    def validate_bolillas(cls, value: list[int]) -> list[int]:
        if len(value) != 6:
            raise ValueError("Debe ingresar exactamente 6 bolillas.")
        if len(set(value)) != 6:
            raise ValueError("Las 6 bolillas deben ser únicas (sin duplicados).")
        if any(b < 1 or b > DEFAULT_UNIVERSO_K for b in value):
            raise ValueError(f"Todas las bolillas deben estar en el rango [1, {DEFAULT_UNIVERSO_K}].")
        return sorted(value)


class SimulateRequest(BaseModel):
    n_sorteos: int = Field(default=10_000, ge=100, le=200_000)
    n_numeros: int = Field(default=6, ge=6, le=15)
    pozo_millonario: float = Field(default=DEFAULT_JACKPOT_PEN, gt=0)
    costo_jugada: float = Field(default=OFFICIAL_SIMPLE_COST_PEN, gt=0)
    seed: int = Field(default=42, ge=0)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check() -> dict[str, Any]:
    STATE.ensure_loaded()
    df_s = STATE.df_sorteos
    assert df_s is not None
    return {
        "status": "ok",
        "api_version": app.version,
        "total_sorteos": int(len(df_s)),
        "ultimo_sorteo": int(df_s["Sorteo"].max()),
        "fecha_corte": df_s["Fecha"].max().strftime("%Y-%m-%d"),
        "regimen_activo": "REGIMEN_5_6_53",
        "universo_k": DEFAULT_UNIVERSO_K,
        "ml_artifacts_loaded": STATE.artifacts is not None,
    }


@app.get("/api/v1/regimes")
def list_regimes() -> dict[str, Any]:
    STATE.ensure_loaded()
    df_s = STATE.df_sorteos
    assert df_s is not None

    regimes = []
    for (reg_id, reg_label, k_val), grp in df_s.groupby(
        ["regimen_id", "regimen_label", "universo_k"], sort=True
    ):
        k_int = int(k_val)
        regimes.append({
            "regimen_id": str(reg_id),
            "regimen_label": str(reg_label),
            "universo_k": k_int,
            "n_sorteos": int(len(grp)),
            "sorteo_min": int(grp["Sorteo"].min()),
            "sorteo_max": int(grp["Sorteo"].max()),
            "fecha_min": grp["Fecha"].min().strftime("%Y-%m-%d"),
            "fecha_max": grp["Fecha"].max().strftime("%Y-%m-%d"),
            "suma_media_obs": round(float(grp["suma_bolillas"].mean()), 2),
            "suma_media_teorica": round(3.0 * (k_int + 1.0), 2),
        })

    regimes.sort(key=lambda r: r["universo_k"])
    return {
        "total_regimenes": len(regimes),
        "total_sorteos_unicos": int(len(df_s)),
        "regimenes": regimes,
    }


@app.post("/api/v1/audit-ticket")
def audit_ticket(request: AuditTicketRequest) -> dict[str, Any]:
    STATE.ensure_loaded()
    df_s = STATE.df_sorteos
    assert df_s is not None and STATE.scaler is not None and STATE.iso_forest is not None
    assert STATE.hist_balls_matrix is not None

    balls = request.bolillas  # already sorted & validated [1..53]
    balls_arr = np.array(balls, dtype=np.float64)

    suma = int(balls_arr.sum())
    media = float(balls_arr.mean())
    std_val = float(balls_arr.std(ddof=1))
    amplitud = int(balls[-1] - balls[0])
    pares = int(sum(1 for b in balls if b % 2 == 0))
    impares = 6 - pares
    bajos = int(sum(1 for b in balls if b <= (DEFAULT_UNIVERSO_K // 2)))
    altos = 6 - bajos
    consecutivos = int(sum(1 for i in range(5) if balls[i + 1] - balls[i] == 1))

    # Structural anomaly score via trained Isolation Forest (6/53 theoretical moments)
    mu_53 = 3.0 * (DEFAULT_UNIVERSO_K + 1.0)
    std_53 = math.sqrt(((DEFAULT_UNIVERSO_K + 1.0) * (DEFAULT_UNIVERSO_K - 6.0)) / 2.0)
    suma_z = (suma - mu_53) / std_53
    pct_suma = float(stats.norm.cdf(suma_z) * 100.0)

    x_ticket = np.array([[suma_z, std_val, amplitud, pares, consecutivos]], dtype=np.float64)
    x_ticket_scaled = STATE.scaler.transform(x_ticket)
    iso_score = float(STATE.iso_forest.decision_function(x_ticket_scaled)[0])
    is_anom = bool(STATE.iso_forest.predict(x_ticket_scaled)[0] == -1)

    if is_anom:
        rareza_label = "Estructuralmente Atípica (Top 5% Isolation Forest)"
    elif abs(suma_z) > 1.5:
        rareza_label = "Moderadamente Inusual (Extremo de Campana)"
    else:
        rareza_label = "Estructuralmente Típica (Centro de Campana)"

    # Exact historical hit lookup across all 1,355 real draws
    matches_per_draw = np.isin(STATE.hist_balls_matrix, balls).sum(axis=1)
    max_hits = int(matches_per_draw.max())
    best_idx = int(np.flatnonzero(matches_per_draw == max_hits)[-1])  # most recent max hit
    best_row = df_s.iloc[best_idx]

    # Bayesian posterior lookup (REGIMEN_5_6_53)
    bayes_details = [STATE.bayes_6_53_lookup[b] for b in balls if b in STATE.bayes_6_53_lookup]
    mean_bayes_pct = (
        round(float(np.mean([d["posterior_mean_pct"] for d in bayes_details])), 3)
        if bayes_details
        else round((6.0 / DEFAULT_UNIVERSO_K) * 100.0, 3)
    )

    odds = get_exact_odds_table(
        universo_k=DEFAULT_UNIVERSO_K,
        pozo_millonario=request.pozo_millonario,
        costo_jugada=OFFICIAL_SIMPLE_COST_PEN,
    )

    return {
        "bolillas_ordenadas": balls,
        "perfil_estructural": {
            "suma": suma,
            "media": round(media, 2),
            "std_bolillas": round(std_val, 2),
            "amplitud_rango": amplitud,
            "pares": pares,
            "impares": impares,
            "paridad": f"{pares}P-{impares}I",
            "bajos": bajos,
            "altos": altos,
            "mitad": f"{bajos}B-{altos}A",
            "consecutivos_adyacentes": consecutivos,
            "suma_z_6_53": round(suma_z, 3),
            "percentil_suma_teorica_6_53": round(pct_suma, 2),
        },
        "auditoria_anomalia": {
            "anomaly_score_isolation_forest": round(iso_score, 5),
            "es_anomalia_estructural": is_anom,
            "clasificacion_rareza": rareza_label,
        },
        "historial_1355_sorteos": {
            "veces_6_aciertos": int(np.sum(matches_per_draw == 6)),
            "veces_5_aciertos": int(np.sum(matches_per_draw == 5)),
            "veces_4_aciertos": int(np.sum(matches_per_draw == 4)),
            "veces_3_aciertos": int(np.sum(matches_per_draw == 3)),
            "max_aciertos_historico": max_hits,
            "sorteo_mas_cercano": {
                "sorteo": int(best_row["Sorteo"]),
                "fecha": best_row["Fecha"].strftime("%Y-%m-%d"),
                "regimen_id": str(best_row["regimen_id"]),
                "bolillas": [int(x) for x in best_row["bolillas_list"]],
                "aciertos": max_hits,
            },
        },
        "inferencia_bayesiana_6_53": {
            "prob_teorica_uniforme_pct": round((6.0 / DEFAULT_UNIVERSO_K) * 100.0, 3),
            "prob_media_posterior_pct": mean_bayes_pct,
            "detalle_bolillas": bayes_details,
        },
        "combinatoria_6_53": {
            "prob_pozo_exacta": odds["prob_pozo"],
            "prob_pozo_1_en_n": odds["prob_pozo_1_en_n"],
            "prob_algun_premio_pct": odds["prob_ganar_algun_premio_pct"],
            "valor_esperado_bruto_soles": odds["valor_esperado_bruto"],
            "roi_esperado_pct": odds["roi_esperado_pct"],
        },
        "veredicto_honestidad_brutal": (
            f"Sin importar cuán típica o rara sea esta combinación, su probabilidad exacta de ganar "
            f"el Pozo Millonario es 1 en {odds['prob_pozo_1_en_n']:,} y su ROI esperado es "
            f"{odds['roi_esperado_pct']:.2f}%."
        ),
    }


@app.post("/api/v1/simulate")
def simulate_strategy(request: SimulateRequest) -> dict[str, Any]:
    mc = run_vectorized_monte_carlo(
        n_sorteos=request.n_sorteos,
        jugadas_por_sorteo=1,
        universo_k=DEFAULT_UNIVERSO_K,
        pozo_millonario=request.pozo_millonario,
        costo_jugada=request.costo_jugada,
        n_numeros=request.n_numeros,
        seed=request.seed,
    )
    kelly = analyze_kelly_criterion(
        capital_inicial=1_000.0,
        n_pasos=100,
        n_trayectorias=20,
        universo_k=DEFAULT_UNIVERSO_K,
        pozo_millonario=request.pozo_millonario,
        costo_jugada=request.costo_jugada,
        seed=request.seed,
    )

    return {
        "parametros": request.model_dump(),
        "costo_por_sorteo_soles": mc["costo_por_boleto"],
        "inversion_total_soles": mc["inversion_total"],
        "retorno_total_soles": mc["retorno_total"],
        "ganancia_neta_soles": mc["ganancia_neta"],
        "ev_neto_esperado_total_soles": mc["ev_neto_esperado_total"],
        "roi_esperado_pct": mc["roi_teorico_pct"],
        "roi_simulado_pct": mc["roi_simulado_pct"],
        "prob_terminar_en_ganancia_pct": mc["prob_terminar_en_ganancia_pct"],
        "percentiles_retorno_soles": mc["percentiles_retorno"],
        "kelly_optimo_pct": kelly["kelly_exacto_multipremio_pct"],
        "veredicto_kelly": kelly["veredicto_kelly"],
    }
