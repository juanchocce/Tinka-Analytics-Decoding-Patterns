"""Automated pytest validation suite for Phase 1 ETL Parquet outputs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_INFO_DIR = ROOT_DIR / "base_informativa"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
INTERIM_DIR = ROOT_DIR / "data" / "interim"

FACT_SORTEOS_PATH = PROCESSED_DIR / "fact_sorteos_tinka.parquet"
FACT_BOLILLAS_PATH = PROCESSED_DIR / "fact_bolillas_sorteo.parquet"
METRICS_PATH = INTERIM_DIR / "etl_phase1_metrics.json"


@pytest.fixture(scope="module")
def df_sorteos() -> pd.DataFrame:
    assert FACT_SORTEOS_PATH.exists(), "No existe fact_sorteos_tinka.parquet"
    return pd.read_parquet(FACT_SORTEOS_PATH)


@pytest.fixture(scope="module")
def df_bolillas() -> pd.DataFrame:
    assert FACT_BOLILLAS_PATH.exists(), "No existe fact_bolillas_sorteo.parquet"
    return pd.read_parquet(FACT_BOLILLAS_PATH)


def test_base_informativa_immutable_sources_exist() -> None:
    expected_files = [
        "data historica.csv",
        "data historica.xlsx",
        "guia tinka.txt",
        "formato para apostar.png",
        "premios.png",
    ]
    for fname in expected_files:
        fpath = BASE_INFO_DIR / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Falta archivo en base_informativa/: {fname}"


def test_processed_storage_budget_under_5mb() -> None:
    parquet_files = list(PROCESSED_DIR.glob("*.parquet"))
    assert len(parquet_files) == 2, f"Se esperaban 2 archivos parquet, encontrados: {len(parquet_files)}"
    total_bytes = sum(p.stat().st_size for p in parquet_files)
    assert total_bytes < 5 * 1024 * 1024, f"data/processed/ supera 5 MB: {total_bytes} bytes"
    assert METRICS_PATH.exists(), "Falta data/interim/etl_phase1_metrics.json"
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["deduplication"]["raw_rows"] == 2637
    assert metrics["deduplication"]["unique_sorteos"] == 1355
    assert metrics["deduplication"]["conflicting_sorteos"] == 0


def test_exact_row_counts_and_zero_duplicates(df_sorteos: pd.DataFrame, df_bolillas: pd.DataFrame) -> None:
    assert len(df_sorteos) == 1355
    assert len(df_bolillas) == 8130
    assert df_sorteos["Sorteo"].is_unique
    assert df_sorteos["Fecha"].is_unique
    assert df_sorteos["Fecha"].is_monotonic_increasing
    assert not df_bolillas.duplicated(subset=["Sorteo", "bolilla"]).any()
    assert not df_bolillas.duplicated(subset=["Sorteo", "posicion_asc"]).any()


def test_zero_nulls_in_critical_keys(df_sorteos: pd.DataFrame, df_bolillas: pd.DataFrame) -> None:
    critical_cols = [
        "Sorteo",
        "Fecha",
        "anio",
        "mes",
        "dia_semana",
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
    for col in critical_cols:
        assert df_sorteos[col].isna().sum() == 0, f"Nulos detectados en fact_sorteos_tinka.{col}"

    assert df_bolillas.isna().sum().sum() == 0, "Nulos detectados en fact_bolillas_sorteo"
    # yapa solo puede ser nula en REGIMEN_1_6_36 (16 sorteos)
    assert df_sorteos["yapa"].isna().sum() == 16
    assert (df_sorteos.loc[df_sorteos["yapa"].isna(), "regimen_id"] == "REGIMEN_1_6_36").all()


def test_five_historical_regimes_exact_counts(df_sorteos: pd.DataFrame) -> None:
    expected_counts = {
        "REGIMEN_1_6_36": (16, 36),
        "REGIMEN_2_6_45": (840, 45),
        "REGIMEN_3_6_48": (254, 48),
        "REGIMEN_4_6_50": (169, 50),
        "REGIMEN_5_6_53": (76, 53),
    }
    actual_counts = df_sorteos["regimen_id"].value_counts().to_dict()
    for reg_id, (exp_n, exp_k) in expected_counts.items():
        assert actual_counts.get(reg_id) == exp_n, f"Conteo incorrecto en {reg_id}: {actual_counts.get(reg_id)}"
        sub = df_sorteos[df_sorteos["regimen_id"] == reg_id]
        assert (sub["universo_k"] == exp_k).all()


def test_ball_ranges_strict_ascending_and_zero_yapa_overlap(
    df_sorteos: pd.DataFrame, df_bolillas: pd.DataFrame
) -> None:
    # Strict range [1, universo_k] in exploded table
    assert ((df_bolillas["bolilla"] >= 1) & (df_bolillas["bolilla"] <= df_bolillas["universo_k"])).all()
    assert set(df_bolillas["posicion_asc"].unique()) == {1, 2, 3, 4, 5, 6}
    assert (~df_bolillas["es_yapa"]).all()

    # Strict ascending b1 < b2 < b3 < b4 < b5 < b6 and zero overlap with yapa
    ball_cols = ["b1", "b2", "b3", "b4", "b5", "b6"]
    for i in range(5):
        assert (df_sorteos[ball_cols[i]] < df_sorteos[ball_cols[i + 1]]).all()

    assert (df_sorteos["b1"] >= 1).all()
    assert (df_sorteos["b6"] <= df_sorteos["universo_k"]).all()

    non_null_yapa = df_sorteos.dropna(subset=["yapa"])
    assert ((non_null_yapa["yapa"] >= 1) & (non_null_yapa["yapa"] <= non_null_yapa["universo_k"])).all()
    for row in non_null_yapa.itertuples(index=False):
        main_set = {row.b1, row.b2, row.b3, row.b4, row.b5, row.b6}
        assert int(row.yapa) not in main_set, f"Traslape yapa en Sorteo {row.Sorteo}"


def test_november_2026_cut_and_historical_gaps(df_sorteos: pd.DataFrame) -> None:
    assert df_sorteos["Fecha"].min() == pd.Timestamp("1994-10-16")
    assert df_sorteos["Fecha"].max() == pd.Timestamp("2026-11-29")
    nov_2026 = df_sorteos[(df_sorteos["anio"] == 2026) & (df_sorteos["mes"] == 11)]
    assert len(nov_2026) == 9
    assert int(nov_2026["Sorteo"].min()) == 1347
    assert int(nov_2026["Sorteo"].max()) == 1355
    assert int(df_sorteos["es_era_moderna_6_50_plus"].sum()) == 435
    assert int(df_sorteos["es_regimen_vigente_6_53"].sum()) == 76

    brechas = df_sorteos[df_sorteos["flag_brecha_historica"]]
    assert list(brechas["Sorteo"]) == [17, 689]


def test_referential_and_metric_integrity(df_sorteos: pd.DataFrame, df_bolillas: pd.DataFrame) -> None:
    assert (df_sorteos["cant_pares"] + df_sorteos["cant_impares"] == 6).all()
    assert (df_sorteos["cant_bajos"] + df_sorteos["cant_altos"] == 6).all()
    assert ((df_sorteos["consecutivos_adyacentes"] >= 0) & (df_sorteos["consecutivos_adyacentes"] <= 5)).all()
    assert (df_sorteos["amplitud_rango"] == (df_sorteos["b6"] - df_sorteos["b1"])).all()

    grouped = df_bolillas.groupby("Sorteo")["bolilla"].agg(["count", "sum"]).reset_index()
    assert (grouped["count"] == 6).all()
    merged = df_sorteos[["Sorteo", "suma_bolillas"]].merge(grouped, on="Sorteo", how="inner")
    assert len(merged) == 1355
    assert (merged["suma_bolillas"] == merged["sum"]).all()


def test_no_absolute_os_paths_in_src_and_tests() -> None:
    pattern = re.compile(r"([A-Za-z]:\\|" + "/" + "Users/" + "|" + "/" + "home/)")
    for folder in (ROOT_DIR / "src", ROOT_DIR / "tests"):
        for py_file in folder.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert not pattern.search(content), f"Ruta absoluta detectada en {py_file}"
