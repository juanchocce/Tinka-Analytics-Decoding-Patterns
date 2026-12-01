"""Deterministic ETL Pipeline for Tinka Analytics: Decoding Randomness.

Reads immutable raw sources from `base_informativa/` (strictly read-only),
cross-validates CSV vs XLSX, deduplicates draws deterministically, assigns
the 5 historical ball-universe regimes (6/36, 6/45, 6/48, 6/50, 6/53), enforces
strict schema and mathematical integrity assertions, and writes Parquet marts
to `data/processed/` plus reconciliation metrics to `data/interim/`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_BASE_DIR = ROOT_DIR / "base_informativa"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
INTERIM_DIR = ROOT_DIR / "data" / "interim"

CSV_PATH = RAW_BASE_DIR / "data historica.csv"
XLSX_PATH = RAW_BASE_DIR / "data historica.xlsx"
FACT_SORTEOS_PATH = PROCESSED_DIR / "fact_sorteos_tinka.parquet"
FACT_BOLILLAS_PATH = PROCESSED_DIR / "fact_bolillas_sorteo.parquet"
METRICS_PATH = INTERIM_DIR / "etl_phase1_metrics.json"

EXPECTED_RAW_COLUMNS = [
    "Fecha",
    "Sorteo",
    "Bolillas",
    "yapa",
    "Adicionales",
    "Sorteo Extra",
]

DAY_NAME_ES = {
    0: "Lunes",
    1: "Martes",
    2: "Miércoles",
    3: "Jueves",
    4: "Viernes",
    5: "Sábado",
    6: "Domingo",
}

REGIME_SPECS = [
    ("REGIMEN_1_6_36", "Era 1: 6/36 (1994-1995)", 36, 1, 16),
    ("REGIMEN_2_6_45", "Era 2: 6/45 (2013-2022)", 45, 17, 856),
    ("REGIMEN_3_6_48", "Era 3: 6/48 (2022-2024)", 48, 857, 1110),
    ("REGIMEN_4_6_50", "Era 4: 6/50 (2024-2026)", 50, 1111, 1279),
    ("REGIMEN_5_6_53", "Era 5: 6/53 (2026-Vigente)", 53, 1280, 999999),
]


def _parse_int_tokens(val: Any) -> list[int]:
    if pd.isna(val):
        return []
    return [int(tok) for tok in re.findall(r"\d+", str(val))]


def _assign_regime(sorteo_id: int) -> tuple[str, str, int]:
    for reg_id, reg_label, k, lo, hi in REGIME_SPECS:
        if lo <= sorteo_id <= hi:
            return reg_id, reg_label, k
    raise ValueError(f"Sorteo {sorteo_id} fuera de todos los regímenes definidos.")


def _normalize_date_str(val: Any) -> pd.Timestamp:
    if pd.isna(val):
        return pd.NaT
    if isinstance(val, pd.Timestamp):
        return val
    s = str(val).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def _validate_csv_vs_xlsx(df_csv: pd.DataFrame, df_xlsx: pd.DataFrame) -> dict[str, Any]:
    assert list(df_csv.columns) == EXPECTED_RAW_COLUMNS, (
        f"Esquema inesperado en CSV: {list(df_csv.columns)}"
    )
    assert list(df_xlsx.columns) == EXPECTED_RAW_COLUMNS, (
        f"Esquema inesperado en XLSX: {list(df_xlsx.columns)}"
    )
    assert len(df_csv) == len(df_xlsx), (
        f"Discrepancia de filas CSV ({len(df_csv)}) vs XLSX ({len(df_xlsx)})"
    )

    csv_dedup = (
        df_csv.assign(
            _s=df_csv["Sorteo"].astype(str).str.strip().astype(int),
            _f=df_csv["Fecha"].apply(_normalize_date_str),
            _b=df_csv["Bolillas"].apply(lambda x: tuple(sorted(_parse_int_tokens(x)))),
            _y=pd.to_numeric(df_csv["yapa"], errors="coerce"),
        )
        .drop_duplicates(subset=["_s"])
        .sort_values("_s")
        .reset_index(drop=True)
    )
    xlsx_dedup = (
        df_xlsx.assign(
            _s=df_xlsx["Sorteo"].astype(str).str.strip().astype(int),
            _f=df_xlsx["Fecha"].apply(_normalize_date_str),
            _b=df_xlsx["Bolillas"].apply(lambda x: tuple(sorted(_parse_int_tokens(x)))),
            _y=pd.to_numeric(df_xlsx["yapa"], errors="coerce"),
        )
        .drop_duplicates(subset=["_s"])
        .sort_values("_s")
        .reset_index(drop=True)
    )

    assert (csv_dedup["_s"].values == xlsx_dedup["_s"].values).all(), "IDs de Sorteo difieren entre CSV y XLSX"
    assert (csv_dedup["_f"].values == xlsx_dedup["_f"].values).all(), "Fechas difieren entre CSV y XLSX"
    assert (csv_dedup["_b"].values == xlsx_dedup["_b"].values).all(), "Bolillas difieren entre CSV y XLSX"
    yapa_equal = (csv_dedup["_y"].fillna(-1).values == xlsx_dedup["_y"].fillna(-1).values).all()
    assert yapa_equal, "Valores de yapa difieren entre CSV y XLSX"

    return {
        "csv_rows": int(len(df_csv)),
        "xlsx_rows": int(len(df_xlsx)),
        "unique_sorteos_matched": int(len(csv_dedup)),
        "columns_match": True,
        "dates_balls_yapa_identical": True,
    }


def _assert_zero_duplicate_conflicts(df_raw: pd.DataFrame) -> dict[str, int]:
    work = df_raw.copy()
    work["_sorteo_int"] = pd.to_numeric(work["Sorteo"], errors="raise").astype(int)
    work["_fecha_iso"] = work["Fecha"].apply(_normalize_date_str)
    work["_bolillas_norm"] = work["Bolillas"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    work["_yapa_norm"] = work["yapa"].fillna("__NULL__").astype(str).str.strip()

    dup_mask = work["_sorteo_int"].duplicated(keep=False)
    dup_groups = work[dup_mask].groupby("_sorteo_int")

    conflicts = 0
    for _, grp in dup_groups:
        if (
            grp["_fecha_iso"].nunique() > 1
            or grp["_bolillas_norm"].nunique() > 1
            or grp["_yapa_norm"].nunique() > 1
        ):
            conflicts += 1

    assert conflicts == 0, f"Se detectaron {conflicts} sorteos duplicados con datos conflictivos."

    return {
        "raw_rows": int(len(work)),
        "unique_sorteos": int(work["_sorteo_int"].nunique()),
        "duplicate_rows_removed": int(len(work) - work["_sorteo_int"].nunique()),
        "duplicated_sorteo_ids": int(work.loc[dup_mask, "_sorteo_int"].nunique()),
        "conflicting_sorteos": int(conflicts),
    }


def build_datasets() -> dict[str, Any]:
    assert CSV_PATH.exists(), f"Archivo fuente no encontrado: {CSV_PATH}"
    assert XLSX_PATH.exists(), f"Archivo fuente no encontrado: {XLSX_PATH}"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    df_raw_csv = pd.read_csv(CSV_PATH, sep=";", encoding="utf-8-sig", dtype=str)
    df_raw_xlsx = pd.read_excel(XLSX_PATH, sheet_name="data", dtype=str)

    cross_check = _validate_csv_vs_xlsx(df_raw_csv, df_raw_xlsx)
    dedup_stats = _assert_zero_duplicate_conflicts(df_raw_csv)

    # Deterministic deduplication by Sorteo, sorted chronologically
    df = df_raw_csv.copy()
    df["Sorteo"] = pd.to_numeric(df["Sorteo"], errors="raise").astype("int64")
    df = df.drop_duplicates(subset=["Sorteo"], keep="first").sort_values("Sorteo").reset_index(drop=True)

    # Strict primary key and date validation
    assert len(df) == 1355, f"Se esperaban 1,355 sorteos únicos, se obtuvieron {len(df)}"
    assert df["Sorteo"].is_unique, "Sorteo no es único tras deduplicación"
    assert df["Sorteo"].min() == 1 and df["Sorteo"].max() == 1355, "Rango de Sorteo inesperado"
    assert set(df["Sorteo"].tolist()) == set(range(1, 1356)), "Existen IDs de Sorteo faltantes"

    df["Fecha"] = pd.to_datetime(df["Fecha"].str.strip(), format="%d/%m/%Y", errors="raise").astype("datetime64[ns]")
    assert df["Fecha"].isna().sum() == 0, "Existen fechas nulas"
    assert df["Fecha"].is_monotonic_increasing, "Las fechas no son estrictamente crecientes respecto a Sorteo"
    assert df["Fecha"].is_unique, "Existen fechas duplicadas tras deduplicación"

    # Calendar & gap features
    df["anio"] = df["Fecha"].dt.year.astype("int32")
    df["mes"] = df["Fecha"].dt.month.astype("int32")
    df["dia_semana"] = df["Fecha"].dt.dayofweek.map(DAY_NAME_ES).astype("string")
    df["dias_desde_sorteo_anterior"] = df["Fecha"].diff().dt.days.astype("Int64")
    df["flag_brecha_historica"] = (df["dias_desde_sorteo_anterior"].fillna(0) > 7).astype(bool)

    # Regime classification
    regime_tuples = df["Sorteo"].apply(_assign_regime)
    df["regimen_id"] = [t[0] for t in regime_tuples]
    df["regimen_id"] = df["regimen_id"].astype("string")
    df["regimen_label"] = [t[1] for t in regime_tuples]
    df["regimen_label"] = df["regimen_label"].astype("string")
    df["universo_k"] = pd.Series([t[2] for t in regime_tuples], dtype="int16")
    df["es_era_moderna_6_50_plus"] = (df["Fecha"] >= pd.Timestamp("2022-10-01")).astype(bool)
    df["es_regimen_vigente_6_53"] = (df["Fecha"] >= pd.Timestamp("2026-03-11")).astype(bool)

    # Parse main balls (sorted ascending)
    parsed_balls = df["Bolillas"].apply(lambda s: sorted(_parse_int_tokens(s)))
    assert all(len(b) == 6 for b in parsed_balls), "Algún sorteo no tiene exactamente 6 bolillas"
    assert all(len(set(b)) == 6 for b in parsed_balls), "Algún sorteo contiene bolillas principales repetidas"

    df["bolillas_list"] = parsed_balls
    for i in range(6):
        df[f"b{i + 1}"] = pd.Series([b[i] for b in parsed_balls], dtype="int16")

    # Parse yapa & adicionales
    df["yapa"] = pd.to_numeric(df["yapa"], errors="coerce").astype("Int64")
    df["tiene_si_o_si"] = (
        df["Sorteo Extra"].fillna("").str.contains("Sí o Sí", case=False, regex=False)
    ).astype(bool)
    df["bolillas_adicionales"] = df["Adicionales"].apply(_parse_int_tokens)
    df["cant_adicionales"] = df["bolillas_adicionales"].apply(len).astype("int16")

    # Strict domain range assertions per regime: 1 <= ball <= universo_k & 0 overlap with yapa
    for idx, row in df.iterrows():
        k = int(row["universo_k"])
        balls = row["bolillas_list"]
        assert all(1 <= b <= k for b in balls), (
            f"Sorteo {row['Sorteo']} ({row['regimen_id']}): bolillas {balls} fuera de [1, {k}]"
        )
        if pd.notna(row["yapa"]):
            y_val = int(row["yapa"])
            assert 1 <= y_val <= k, (
                f"Sorteo {row['Sorteo']} ({row['regimen_id']}): yapa {y_val} fuera de [1, {k}]"
            )
            assert y_val not in balls, (
                f"Sorteo {row['Sorteo']}: yapa {y_val} se solapa con bolillas principales {balls}"
            )

    # Draw-level statistical base metrics
    balls_matrix = df[["b1", "b2", "b3", "b4", "b5", "b6"]].to_numpy(dtype=np.int32)
    k_vec = df["universo_k"].to_numpy(dtype=np.int32)[:, None]

    df["suma_bolillas"] = balls_matrix.sum(axis=1).astype("int32")
    df["media_bolillas"] = balls_matrix.mean(axis=1).astype("float64")
    df["std_bolillas"] = balls_matrix.std(axis=1, ddof=1).astype("float64")
    df["amplitud_rango"] = (balls_matrix[:, 5] - balls_matrix[:, 0]).astype("int32")
    df["cant_pares"] = (balls_matrix % 2 == 0).sum(axis=1).astype("int16")
    df["cant_impares"] = (balls_matrix % 2 != 0).sum(axis=1).astype("int16")
    df["cant_bajos"] = (balls_matrix <= (k_vec // 2)).sum(axis=1).astype("int16")
    df["cant_altos"] = (balls_matrix > (k_vec // 2)).sum(axis=1).astype("int16")
    df["consecutivos_adyacentes"] = (np.diff(balls_matrix, axis=1) == 1).sum(axis=1).astype("int16")

    assert (df["cant_pares"] + df["cant_impares"] == 6).all(), "Inconsistencia paridad"
    assert (df["cant_bajos"] + df["cant_altos"] == 6).all(), "Inconsistencia bajos/altos"

    # Select final ordered columns for fact_sorteos_tinka
    fact_sorteos_cols = [
        "Sorteo",
        "Fecha",
        "anio",
        "mes",
        "dia_semana",
        "dias_desde_sorteo_anterior",
        "flag_brecha_historica",
        "regimen_id",
        "regimen_label",
        "universo_k",
        "es_era_moderna_6_50_plus",
        "es_regimen_vigente_6_53",
        "b1",
        "b2",
        "b3",
        "b4",
        "b5",
        "b6",
        "bolillas_list",
        "yapa",
        "tiene_si_o_si",
        "bolillas_adicionales",
        "cant_adicionales",
        "suma_bolillas",
        "media_bolillas",
        "std_bolillas",
        "amplitud_rango",
        "cant_pares",
        "cant_impares",
        "cant_bajos",
        "cant_altos",
        "consecutivos_adyacentes",
    ]
    fact_sorteos = df[fact_sorteos_cols].copy()

    # Build fact_bolillas_sorteo (1,355 x 6 = 8,130 rows)
    exploded_records: list[dict[str, Any]] = []
    for row in fact_sorteos.itertuples(index=False):
        for pos, ball in enumerate(row.bolillas_list, start=1):
            exploded_records.append({
                "Sorteo": int(row.Sorteo),
                "Fecha": row.Fecha,
                "regimen_id": row.regimen_id,
                "regimen_label": row.regimen_label,
                "universo_k": int(row.universo_k),
                "es_era_moderna_6_50_plus": bool(row.es_era_moderna_6_50_plus),
                "es_regimen_vigente_6_53": bool(row.es_regimen_vigente_6_53),
                "bolilla": int(ball),
                "posicion_asc": int(pos),
                "es_par": bool(ball % 2 == 0),
                "es_yapa": False,
            })

    fact_bolillas = pd.DataFrame(exploded_records)
    fact_bolillas["Sorteo"] = fact_bolillas["Sorteo"].astype("int64")
    fact_bolillas["Fecha"] = fact_bolillas["Fecha"].astype("datetime64[ns]")
    fact_bolillas["regimen_id"] = fact_bolillas["regimen_id"].astype("string")
    fact_bolillas["regimen_label"] = fact_bolillas["regimen_label"].astype("string")
    fact_bolillas["universo_k"] = fact_bolillas["universo_k"].astype("int16")
    fact_bolillas["bolilla"] = fact_bolillas["bolilla"].astype("int16")
    fact_bolillas["posicion_asc"] = fact_bolillas["posicion_asc"].astype("int8")
    fact_bolillas["es_par"] = fact_bolillas["es_par"].astype(bool)
    fact_bolillas["es_yapa"] = fact_bolillas["es_yapa"].astype(bool)

    assert len(fact_bolillas) == len(fact_sorteos) * 6 == 8130, (
        f"Conteo inválido en fact_bolillas: {len(fact_bolillas)}"
    )
    assert ((fact_bolillas["bolilla"] >= 1) & (fact_bolillas["bolilla"] <= fact_bolillas["universo_k"])).all(), (
        "Violación de rango [1, universo_k] en fact_bolillas_sorteo"
    )
    assert fact_bolillas.isna().sum().sum() == 0, "Existen nulos en fact_bolillas_sorteo"

    # Confirm Nov 2026 cut
    nov_2026 = fact_sorteos[(fact_sorteos["anio"] == 2026) & (fact_sorteos["mes"] == 11)]
    assert len(nov_2026) == 9, f"Se esperaban 9 sorteos en Nov 2026, hallados: {len(nov_2026)}"
    assert fact_sorteos["Fecha"].max() == pd.Timestamp("2026-11-29"), (
        f"Fecha máxima inesperada: {fact_sorteos['Fecha'].max()}"
    )

    # Serialize to Parquet (pyarrow + snappy)
    fact_sorteos.to_parquet(FACT_SORTEOS_PATH, engine="pyarrow", compression="snappy", index=False)
    fact_bolillas.to_parquet(FACT_BOLILLAS_PATH, engine="pyarrow", compression="snappy", index=False)

    sorteos_bytes = FACT_SORTEOS_PATH.stat().st_size
    bolillas_bytes = FACT_BOLILLAS_PATH.stat().st_size
    total_processed_bytes = sorteos_bytes + bolillas_bytes
    assert total_processed_bytes < 5 * 1024 * 1024, (
        f"Peso de data/processed/ excede 5 MB: {total_processed_bytes} bytes"
    )

    # Regime summary
    regime_summary = []
    for reg_id, reg_label, k, _, _ in REGIME_SPECS:
        sub = fact_sorteos[fact_sorteos["regimen_id"] == reg_id]
        regime_summary.append({
            "regimen_id": reg_id,
            "regimen_label": reg_label,
            "universo_k": k,
            "sorteos_unicos": int(len(sub)),
            "sorteo_min": int(sub["Sorteo"].min()),
            "sorteo_max": int(sub["Sorteo"].max()),
            "fecha_min": sub["Fecha"].min().strftime("%Y-%m-%d"),
            "fecha_max": sub["Fecha"].max().strftime("%Y-%m-%d"),
            "bolilla_max_observada": int(sub["b6"].max()),
            "yapa_nulos": int(sub["yapa"].isna().sum()),
        })

    brechas = fact_sorteos[fact_sorteos["flag_brecha_historica"]]
    brechas_list = [
        {
            "sorteo": int(r.Sorteo),
            "fecha": r.Fecha.strftime("%Y-%m-%d"),
            "dias_desde_anterior": int(r.dias_desde_sorteo_anterior),
        }
        for r in brechas.itertuples(index=False)
    ]

    metrics = {
        "cross_check_csv_vs_xlsx": cross_check,
        "deduplication": dedup_stats,
        "date_range": {
            "min_date": fact_sorteos["Fecha"].min().strftime("%Y-%m-%d"),
            "max_date": fact_sorteos["Fecha"].max().strftime("%Y-%m-%d"),
            "nov_2026_draws": int(len(nov_2026)),
            "historical_gaps_gt_7_days": brechas_list,
        },
        "regimes": regime_summary,
        "era_flags": {
            "es_era_moderna_6_50_plus_count": int(fact_sorteos["es_era_moderna_6_50_plus"].sum()),
            "es_regimen_vigente_6_53_count": int(fact_sorteos["es_regimen_vigente_6_53"].sum()),
        },
        "outputs": {
            "fact_sorteos_tinka": {
                "path": "data/processed/fact_sorteos_tinka.parquet",
                "rows": int(len(fact_sorteos)),
                "columns": int(len(fact_sorteos.columns)),
                "schema": {col: str(dtype) for col, dtype in fact_sorteos.dtypes.items()},
                "size_bytes": int(sorteos_bytes),
                "size_kb": round(sorteos_bytes / 1024.0, 2),
            },
            "fact_bolillas_sorteo": {
                "path": "data/processed/fact_bolillas_sorteo.parquet",
                "rows": int(len(fact_bolillas)),
                "columns": int(len(fact_bolillas.columns)),
                "schema": {col: str(dtype) for col, dtype in fact_bolillas.dtypes.items()},
                "size_bytes": int(bolillas_bytes),
                "size_kb": round(bolillas_bytes / 1024.0, 2),
            },
            "total_processed_bytes": int(total_processed_bytes),
            "total_processed_kb": round(total_processed_bytes / 1024.0, 2),
        },
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    result = build_datasets()
    print(json.dumps(result, indent=2, ensure_ascii=False))
