"""Historical Regime Selector and Exact Ball Exposure Calculator.

Provides pure, UI-agnostic functions to load the validated Parquet marts from
`data/processed/` and filter them by any historical game regime or multi-regime
scope while computing exact ball-level exposure and expected frequencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FACT_SORTEOS_PATH = PROCESSED_DIR / "fact_sorteos_tinka.parquet"
FACT_BOLILLAS_PATH = PROCESSED_DIR / "fact_bolillas_sorteo.parquet"

SCOPE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "REGIMEN_5_6_53": {
        "label": "Era 5: 6/53 Vigente (Mar–Nov 2026)",
        "description": "Régimen vigente actual con universo de 53 bolillas (Sorteos 1280–1355).",
        "filter_type": "regimen_id",
        "filter_value": "REGIMEN_5_6_53",
    },
    "REGIMEN_4_6_50": {
        "label": "Era 4: 6/50 (Jul 2024–Mar 2026)",
        "description": "Régimen de 50 bolillas previo a la expansión a 53 (Sorteos 1111–1279).",
        "filter_type": "regimen_id",
        "filter_value": "REGIMEN_4_6_50",
    },
    "REGIMEN_3_6_48": {
        "label": "Era 3: 6/48 (Feb 2022–Jul 2024)",
        "description": "Régimen de 48 bolillas (Sorteos 857–1110).",
        "filter_type": "regimen_id",
        "filter_value": "REGIMEN_3_6_48",
    },
    "REGIMEN_2_6_45": {
        "label": "Era 2: 6/45 (Oct 2013–Feb 2022)",
        "description": "Régimen clásico de 45 bolillas con mayor muestra única (Sorteos 17–856).",
        "filter_type": "regimen_id",
        "filter_value": "REGIMEN_2_6_45",
    },
    "REGIMEN_1_6_36": {
        "label": "Era 1: 6/36 (Oct 1994–Ene 1995)",
        "description": "Primeros 16 sorteos históricos sin yapa (Sorteos 1–16).",
        "filter_type": "regimen_id",
        "filter_value": "REGIMEN_1_6_36",
    },
    "MODERNA_6_50_PLUS": {
        "label": "Era Moderna Post Oct 2022 (6/48–6/53)",
        "description": "Corte multi-régimen desde octubre 2022 hasta noviembre 2026 (435 sorteos).",
        "filter_type": "flag",
        "filter_value": "es_era_moderna_6_50_plus",
    },
    "ALL": {
        "label": "Histórico Completo (1994–2026)",
        "description": "Todos los 1,355 sorteos únicos a través de los 5 regímenes históricos.",
        "filter_type": "all",
        "filter_value": None,
    },
}

DEFAULT_UI_SCOPES: list[str] = [
    "REGIMEN_5_6_53",
    "REGIMEN_4_6_50",
    "REGIMEN_3_6_48",
    "REGIMEN_2_6_45",
    "MODERNA_6_50_PLUS",
    "ALL",
]


def load_processed_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load read-only Parquet master tables from `data/processed/`."""
    if not FACT_SORTEOS_PATH.exists():
        raise FileNotFoundError(f"No se encontró {FACT_SORTEOS_PATH}")
    if not FACT_BOLILLAS_PATH.exists():
        raise FileNotFoundError(f"No se encontró {FACT_BOLILLAS_PATH}")

    df_sorteos = pd.read_parquet(FACT_SORTEOS_PATH).sort_values("Sorteo").reset_index(drop=True)
    df_bolillas = pd.read_parquet(FACT_BOLILLAS_PATH).sort_values(["Sorteo", "posicion_asc"]).reset_index(drop=True)
    return df_sorteos, df_bolillas


def compute_ball_exposure(df_sorteos: pd.DataFrame) -> pd.DataFrame:
    """Compute exact exposure and expected frequency E_i = sum_{t: i <= K_t} (6 / K_t).

    Prevents artificial 'cold ball' bias when evaluating multi-regime scopes where
    higher numbers (46..53) only entered the drum in later years.
    """
    if df_sorteos.empty:
        return pd.DataFrame(
            columns=["bolilla", "sorteos_disponibles", "esperado_exacto", "tasa_teorica_pct", "varianza_esperada"]
        )

    k_values = df_sorteos["universo_k"].to_numpy(dtype=np.int64)
    k_max = int(k_values.max())

    # Group by distinct universo_k for exact vectorized calculation
    unique_k, counts_k = np.unique(k_values, return_counts=True)

    rows = []
    for ball in range(1, k_max + 1):
        mask = unique_k >= ball
        avail_k = unique_k[mask]
        avail_n = counts_k[mask]

        n_exposed = int(avail_n.sum())
        p_vec = 6.0 / avail_k.astype(np.float64)
        expected_freq = float(np.sum(avail_n * p_vec))
        variance_exp = float(np.sum(avail_n * p_vec * (1.0 - p_vec)))
        tasa_teo_pct = (expected_freq / n_exposed) * 100.0 if n_exposed > 0 else 0.0

        rows.append({
            "bolilla": ball,
            "sorteos_disponibles": n_exposed,
            "esperado_exacto": expected_freq,
            "tasa_teorica_pct": tasa_teo_pct,
            "varianza_esperada": variance_exp,
        })

    return pd.DataFrame(rows)


def filter_by_scope(
    df_sorteos: pd.DataFrame,
    df_bolillas: pd.DataFrame,
    scope_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Filter both master tables by scope_id and compute exact regime/exposure metadata."""
    if scope_id not in SCOPE_DEFINITIONS:
        valid = ", ".join(SCOPE_DEFINITIONS.keys())
        raise ValueError(f"scope_id inválido '{scope_id}'. Valores soportados: {valid}")

    spec = SCOPE_DEFINITIONS[scope_id]
    ftype = spec["filter_type"]
    fval = spec["filter_value"]

    if ftype == "regimen_id":
        s_filt = df_sorteos[df_sorteos["regimen_id"] == fval].copy()
        b_filt = df_bolillas[df_bolillas["regimen_id"] == fval].copy()
    elif ftype == "flag":
        s_filt = df_sorteos[df_sorteos[fval].astype(bool)].copy()
        b_filt = df_bolillas[df_bolillas[fval].astype(bool)].copy()
    else:
        s_filt = df_sorteos.copy()
        b_filt = df_bolillas.copy()

    s_filt = s_filt.sort_values("Sorteo").reset_index(drop=True)
    b_filt = b_filt.sort_values(["Sorteo", "posicion_asc"]).reset_index(drop=True)

    k_unique = sorted(int(k) for k in s_filt["universo_k"].unique())
    k_max = int(max(k_unique)) if k_unique else 0
    k_min = int(min(k_unique)) if k_unique else 0
    es_multi_regimen = len(k_unique) > 1

    exposure_df = compute_ball_exposure(s_filt)

    regime_counts = (
        s_filt.groupby(["regimen_id", "regimen_label", "universo_k"], as_index=False)
        .agg(
            n_sorteos=("Sorteo", "count"),
            fecha_min=("Fecha", "min"),
            fecha_max=("Fecha", "max"),
        )
        .sort_values("universo_k")
        .reset_index(drop=True)
    )

    meta: dict[str, Any] = {
        "scope_id": scope_id,
        "label": spec["label"],
        "description": spec["description"],
        "n_sorteos": int(len(s_filt)),
        "n_bolillas_extraidas": int(len(b_filt)),
        "fecha_min": s_filt["Fecha"].min().strftime("%Y-%m-%d") if not s_filt.empty else None,
        "fecha_max": s_filt["Fecha"].max().strftime("%Y-%m-%d") if not s_filt.empty else None,
        "sorteo_min": int(s_filt["Sorteo"].min()) if not s_filt.empty else None,
        "sorteo_max": int(s_filt["Sorteo"].max()) if not s_filt.empty else None,
        "k_min": k_min,
        "k_max": k_max,
        "universos_presentes": k_unique,
        "es_multi_regimen": es_multi_regimen,
        "regime_breakdown_df": regime_counts,
        "exposure_df": exposure_df,
    }

    return s_filt, b_filt, meta
