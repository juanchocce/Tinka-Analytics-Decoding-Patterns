"""Phase 0 Non-Destructive Data Audit Script for Tinka Analytics.

Inspects all data files in the repository without modifying any source data,
and writes a detailed JSON summary to `data/interim/phase0_audit_summary.json`.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
INTERIM_DIR = ROOT_DIR / "data" / "interim"
DOCS_DIR = ROOT_DIR / "docs"


def detect_csv_delimiter(filepath: Path, encoding: str = "utf-8") -> str:
    with filepath.open("r", encoding=encoding, errors="replace") as f:
        sample = "".join([f.readline() for _ in range(10)])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,\t|")
        return dialect.delimiter
    except csv.Error:
        return ";" if sample.count(";") > sample.count(",") else ","


def classify_date_format(val: Any) -> str:
    if pd.isna(val):
        return "null"
    s = str(val).strip()
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", s):
        return "D/M/YYYY"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}:\d{2})?", s):
        return "YYYY-MM-DD"
    if re.fullmatch(r"\d{1,2}-\d{1,2}-\d{4}", s):
        return "D-M-YYYY"
    return f"other:{s}"


def parse_date_series(series: pd.Series) -> pd.Series:
    def _parse_one(val: Any) -> pd.Timestamp:
        if pd.isna(val):
            return pd.NaT
        if isinstance(val, pd.Timestamp):
            return val
        s = str(val).strip()
        for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y"):
            try:
                return pd.to_datetime(s, format=fmt)
            except (ValueError, TypeError):
                continue
        return pd.to_datetime(s, dayfirst=True, errors="coerce")

    return series.apply(_parse_one)


def parse_ball_list(val: Any) -> list[int]:
    if pd.isna(val):
        return []
    tokens = re.findall(r"\d+", str(val))
    return [int(t) for t in tokens]


def audit_dataframe(df: pd.DataFrame, name: str) -> dict[str, Any]:
    report: dict[str, Any] = {
        "name": name,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": {str(col): int(df[col].isna().sum()) for col in df.columns},
    }

    # Date audit
    date_col = "Fecha" if "Fecha" in df.columns else None
    if date_col:
        fmt_counts = df[date_col].apply(classify_date_format).value_counts().to_dict()
        dates = parse_date_series(df[date_col])
        nat_count = int(dates.isna().sum())
        valid_dates = dates.dropna().sort_values()

        df_work = df.copy()
        df_work["_fecha_dt"] = dates
        df_work["_sorteo_num"] = pd.to_numeric(df_work.get("Sorteo"), errors="coerce")

        dup_dates = df_work[df_work["_fecha_dt"].duplicated(keep=False)]
        dup_sorteos = df_work[df_work["_sorteo_num"].duplicated(keep=False)]
        exact_full_row_dups = int(df.duplicated().sum())
        unique_sorteos = int(df_work["_sorteo_num"].nunique(dropna=True))
        unique_dates = int(df_work["_fecha_dt"].nunique(dropna=True))

        # Check if duplicate Sorteos have identical Bolillas/Fecha or conflicts
        conflicting_sorteos = 0
        if not dup_sorteos.empty:
            for _, grp in dup_sorteos.groupby("_sorteo_num"):
                if grp["Bolillas"].nunique() > 1 or grp["_fecha_dt"].nunique() > 1:
                    conflicting_sorteos += 1

        # Deduplicated view for true draw-level continuity & eras
        df_dedup = df_work.drop_duplicates(subset=["_sorteo_num"]).dropna(subset=["_fecha_dt"]).sort_values("_fecha_dt").reset_index(drop=True)
        df_dedup["_balls"] = df_dedup["Bolillas"].apply(parse_ball_list)
        df_dedup["_max_ball"] = df_dedup["_balls"].apply(lambda b: max(b) if b else None)

        # Continuity check (Wednesday=2, Sunday=6) on deduplicated draws
        df_sorted = df_work.dropna(subset=["_fecha_dt"]).sort_values("_fecha_dt").reset_index(drop=True)
        weekday_counts = df_dedup["_fecha_dt"].dt.day_name().value_counts().to_dict()

        # Check gaps > 4 days in modern era (>= 2022-10-01) on deduplicated draws
        df_modern = df_dedup[df_dedup["_fecha_dt"] >= pd.Timestamp("2022-10-01")].copy().reset_index(drop=True)
        modern_diffs = df_modern["_fecha_dt"].diff().dt.days
        modern_gaps = []
        for idx in modern_diffs[modern_diffs > 4].index:
            modern_gaps.append({
                "prev_date": df_modern.loc[idx - 1, "_fecha_dt"].strftime("%Y-%m-%d"),
                "curr_date": df_modern.loc[idx, "_fecha_dt"].strftime("%Y-%m-%d"),
                "gap_days": int(modern_diffs.loc[idx]),
            })

        # Also check expected Wed/Sun schedule in >= 2022-10-01
        if not df_modern.empty:
            all_days = pd.date_range(df_modern["_fecha_dt"].min(), df_modern["_fecha_dt"].max(), freq="D")
            expected_wed_sun = set(all_days[all_days.weekday.isin([2, 6])].strftime("%Y-%m-%d"))
            actual_modern_dates = set(df_modern["_fecha_dt"].dt.strftime("%Y-%m-%d"))
            missing_wed_sun = sorted(expected_wed_sun - actual_modern_dates)
            extra_non_wed_sun = sorted(actual_modern_dates - expected_wed_sun)
        else:
            missing_wed_sun = []
            extra_non_wed_sun = []

        # Overall gaps > 7 days on deduplicated draws
        all_diffs = df_dedup["_fecha_dt"].diff().dt.days
        large_gaps_all = []
        for idx in all_diffs[all_diffs > 7].index:
            large_gaps_all.append({
                "prev_date": df_dedup.loc[idx - 1, "_fecha_dt"].strftime("%Y-%m-%d"),
                "curr_date": df_dedup.loc[idx, "_fecha_dt"].strftime("%Y-%m-%d"),
                "gap_days": int(all_diffs.loc[idx]),
            })

        # Eras on deduplicated draws
        dedup_pre_oct2022 = df_dedup[df_dedup["_fecha_dt"] < pd.Timestamp("2022-10-01")]
        dedup_post_oct2022 = df_dedup[df_dedup["_fecha_dt"] >= pd.Timestamp("2022-10-01")]
        dedup_6_50_window = df_dedup[(df_dedup["_fecha_dt"] >= pd.Timestamp("2022-10-01")) & (df_dedup["_fecha_dt"] < pd.Timestamp("2026-03-11"))]
        dedup_6_53_window = df_dedup[df_dedup["_fecha_dt"] >= pd.Timestamp("2026-03-11")]

        report["dates"] = {
            "format_counts": {str(k): int(v) for k, v in fmt_counts.items()},
            "unparseable_count": nat_count,
            "min_date": valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None,
            "max_date": valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None,
            "nov_2026_rows": int(((dates >= "2026-11-01") & (dates <= "2026-11-30")).sum()),
            "nov_2026_unique_draws": int(((df_dedup["_fecha_dt"] >= "2026-11-01") & (df_dedup["_fecha_dt"] <= "2026-11-30")).sum()),
            "exact_full_row_duplicates": exact_full_row_dups,
            "unique_sorteos": unique_sorteos,
            "unique_dates": unique_dates,
            "duplicate_dates_rows": int(len(dup_dates)),
            "duplicate_sorteo_rows": int(len(dup_sorteos)),
            "conflicting_duplicate_sorteos": conflicting_sorteos,
            "weekday_distribution_unique": {str(k): int(v) for k, v in weekday_counts.items()},
            "modern_era_gaps_gt_4_days": modern_gaps,
            "modern_era_missing_wed_sun": missing_wed_sun,
            "modern_era_extra_non_wed_sun": extra_non_wed_sun,
            "historical_gaps_gt_7_days_count": len(large_gaps_all),
            "historical_gaps_gt_7_days_sample": large_gaps_all[:10],
        }

        # Historical segmentation
        pre_oct2022 = df_sorted[df_sorted["_fecha_dt"] < pd.Timestamp("2022-10-01")]
        post_oct2022 = df_sorted[df_sorted["_fecha_dt"] >= pd.Timestamp("2022-10-01")]

        # Ball integrity on deduplicated draws (and raw count)
        df_dedup["_n_balls"] = df_dedup["_balls"].apply(len)
        df_dedup["_unique_balls"] = df_dedup["_balls"].apply(lambda b: len(set(b)))
        df_dedup["_min_ball"] = df_dedup["_balls"].apply(lambda b: min(b) if b else None)
        df_dedup["_max_ball"] = df_dedup["_balls"].apply(lambda b: max(b) if b else None)

        df_sorted["_balls"] = df_sorted["Bolillas"].apply(parse_ball_list)
        df_sorted["_max_ball"] = df_sorted["_balls"].apply(lambda b: max(b) if b else None)

        post_df = df_dedup[df_dedup["_fecha_dt"] >= pd.Timestamp("2022-10-01")].copy()
        gt50_in_post = post_df[post_df["_max_ball"] > 50]
        gt50_details = []
        for _, r in gt50_in_post.iterrows():
            gt50_details.append({
                "fecha": r["_fecha_dt"].strftime("%Y-%m-%d"),
                "sorteo": int(r["_sorteo_num"]) if pd.notna(r["_sorteo_num"]) else None,
                "bolillas": r["_balls"],
                "max_ball": int(r["_max_ball"]),
            })

        # Check yapa range on deduplicated draws
        yapa_col = "yapa" if "yapa" in df_dedup.columns else None
        yapa_stats = {}
        if yapa_col:
            yapa_num = pd.to_numeric(df_dedup[yapa_col], errors="coerce")
            yapa_post = pd.to_numeric(post_df[yapa_col], errors="coerce")
            overlap_yapa = 0
            for _, r in df_dedup.iterrows():
                y_val = pd.to_numeric(r[yapa_col], errors="coerce")
                if pd.notna(y_val) and int(y_val) in r["_balls"]:
                    overlap_yapa += 1
            yapa_stats = {
                "unique_draws_null_count": int(yapa_num.isna().sum()),
                "min_all": int(yapa_num.min()) if yapa_num.notna().any() else None,
                "max_all": int(yapa_num.max()) if yapa_num.notna().any() else None,
                "post_oct2022_nulls": int(yapa_post.isna().sum()),
                "post_oct2022_gt50_count": int((yapa_post > 50).sum()),
                "post_oct2022_max": int(yapa_post.max()) if yapa_post.notna().any() else None,
                "overlap_with_main_balls_count": overlap_yapa,
            }

        # Check Adicionales (Sí o Sí) on deduplicated draws
        adic_stats = {}
        if "Adicionales" in df_dedup.columns:
            adic_lists = df_dedup["Adicionales"].apply(parse_ball_list)
            adic_all_nums = [n for sub in adic_lists for n in sub]
            adic_post_lists = post_df["Adicionales"].apply(parse_ball_list)
            adic_post_nums = [n for sub in adic_post_lists for n in sub]
            adic_stats = {
                "unique_draws_null_count": int(df_dedup["Adicionales"].isna().sum()),
                "post_oct2022_nulls": int(post_df["Adicionales"].isna().sum()),
                "min_all": min(adic_all_nums) if adic_all_nums else None,
                "max_all": max(adic_all_nums) if adic_all_nums else None,
                "post_oct2022_max": max(adic_post_nums) if adic_post_nums else None,
                "post_oct2022_gt50_values_count": sum(1 for n in adic_post_nums if n > 50),
            }

        # Check eras of max ball in dedup
        first_46 = df_dedup[df_dedup["_max_ball"] >= 46]["_fecha_dt"].min()
        first_49 = df_dedup[df_dedup["_max_ball"] >= 49]["_fecha_dt"].min()
        first_51 = df_dedup[df_dedup["_max_ball"] >= 51]["_fecha_dt"].min()

        sorteo_min = int(df_dedup["_sorteo_num"].min()) if df_dedup["_sorteo_num"].notna().any() else None
        sorteo_max = int(df_dedup["_sorteo_num"].max()) if df_dedup["_sorteo_num"].notna().any() else None
        missing_sorteo_ids = []
        if sorteo_min is not None and sorteo_max is not None:
            actual_ids = set(df_dedup["_sorteo_num"].dropna().astype(int))
            expected_ids = set(range(sorteo_min, sorteo_max + 1))
            missing_sorteo_ids = sorted(expected_ids - actual_ids)

        report["segmentation"] = {
            "raw_rows_total": int(len(df_sorted)),
            "raw_pre_2022_10_01_rows": int((df_sorted["_fecha_dt"] < pd.Timestamp("2022-10-01")).sum()),
            "raw_post_2022_10_01_rows": int((df_sorted["_fecha_dt"] >= pd.Timestamp("2022-10-01")).sum()),
            "unique_draws_total": int(len(df_dedup)),
            "unique_pre_2022_10_01_draws": int(len(dedup_pre_oct2022)),
            "unique_post_2022_10_01_draws": int(len(dedup_post_oct2022)),
            "unique_era_6_50_2022_10_to_2026_03_08": int(len(dedup_6_50_window)),
            "unique_era_6_53_from_2026_03_11": int(len(dedup_6_53_window)),
            "first_draw_with_ball_ge_46": first_46.strftime("%Y-%m-%d") if pd.notna(first_46) else None,
            "first_draw_with_ball_ge_49": first_49.strftime("%Y-%m-%d") if pd.notna(first_49) else None,
            "first_draw_with_ball_ge_51": first_51.strftime("%Y-%m-%d") if pd.notna(first_51) else None,
            "sorteo_id_min": sorteo_min,
            "sorteo_id_max": sorteo_max,
            "missing_sorteo_ids_count": len(missing_sorteo_ids),
            "missing_sorteo_ids_sample": missing_sorteo_ids[:20],
        }

        report["balls_integrity"] = {
            "all_unique_draws_have_6_balls": bool((df_dedup["_n_balls"] == 6).all()),
            "draws_not_6_balls_count": int((df_dedup["_n_balls"] != 6).sum()),
            "all_unique_draws_6_unique_balls": bool((df_dedup["_unique_balls"] == 6).all()),
            "draws_with_duplicate_balls_count": int((df_dedup["_unique_balls"] != 6).sum()),
            "global_min_ball": int(df_dedup["_min_ball"].min()),
            "global_max_ball": int(df_dedup["_max_ball"].max()),
            "post_oct2022_min_ball": int(post_df["_min_ball"].min()) if not post_df.empty else None,
            "post_oct2022_max_ball": int(post_df["_max_ball"].max()) if not post_df.empty else None,
            "post_oct2022_unique_draws_outside_1_50_count": int(len(gt50_in_post)),
            "post_oct2022_unique_draws_outside_1_50": gt50_details,
            "yapa_stats": yapa_stats,
            "adicionales_stats": adic_stats,
            "sorteo_extra_value_counts_unique": {
                str(k): int(v) for k, v in df_dedup["Sorteo Extra"].fillna("NULL").value_counts().items()
            } if "Sorteo Extra" in df_dedup.columns else {},
        }

    return report


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    discovered_files: list[Path] = []
    candidate_dirs = [
        ROOT_DIR,
        ROOT_DIR / "data",
        ROOT_DIR / "data" / "raw",
        ROOT_DIR / "tinka-analytics" / "data",
        ROOT_DIR / "base_informativa",
    ]
    for d in candidate_dirs:
        if d.exists() and d.is_dir():
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls", ".parquet"}:
                    if p not in discovered_files:
                        discovered_files.append(p)

    summary: dict[str, Any] = {
        "discovered_data_files": [
            {
                "relative_path": str(p.relative_to(ROOT_DIR)).replace("\\", "/"),
                "size_bytes": p.stat().st_size,
            }
            for p in sorted(discovered_files)
        ],
        "audits": {},
        "cross_file_comparison": {},
    }

    csv_df = None
    xlsx_df = None

    for p in sorted(discovered_files):
        rel = str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        if p.suffix.lower() == ".csv":
            # Detect encoding and delimiter
            raw_bytes = p.read_bytes()
            has_utf8_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
            try:
                raw_bytes.decode("utf-8")
                encoding_detected = "utf-8-sig" if has_utf8_bom else "utf-8"
            except UnicodeDecodeError:
                encoding_detected = "latin1"
            delim = detect_csv_delimiter(p, encoding=encoding_detected)
            df = pd.read_csv(p, sep=delim, encoding=encoding_detected, dtype=str)
            audit = audit_dataframe(df, rel)
            audit["encoding_detected"] = encoding_detected
            audit["delimiter_detected"] = delim
            summary["audits"][rel] = audit
            csv_df = df
        elif p.suffix.lower() in {".xlsx", ".xls"}:
            wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
            sheets = wb.sheetnames
            wb.close()
            df = pd.read_excel(p, sheet_name=sheets[0], dtype=str)
            audit = audit_dataframe(df, rel)
            audit["sheets"] = sheets
            summary["audits"][rel] = audit
            xlsx_df = df

    if csv_df is not None and xlsx_df is not None:
        summary["cross_file_comparison"] = {
            "same_row_count": len(csv_df) == len(xlsx_df),
            "csv_rows": int(len(csv_df)),
            "xlsx_rows": int(len(xlsx_df)),
            "same_columns": list(csv_df.columns) == list(xlsx_df.columns),
            "sorteo_sets_equal": set(csv_df["Sorteo"].astype(str).str.strip()) == set(xlsx_df["Sorteo"].astype(str).str.strip())
            if "Sorteo" in csv_df.columns and "Sorteo" in xlsx_df.columns else None,
        }

    out_path = INTERIM_DIR / "phase0_audit_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audit summary written to {out_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
