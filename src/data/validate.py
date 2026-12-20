"""Validate processed Paris 2024 datasets and write reports/data_quality.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data import PROJECT_ROOT, load_config


def run_validation(config_path: Path | str | None = None) -> dict:
    cfg = load_config(config_path)
    proc_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    report_path = PROJECT_ROOT / cfg["paths"]["data_quality_report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)

    athletes = pd.read_parquet(proc_dir / "athletes.parquet")
    medals = pd.read_parquet(proc_dir / "medals.parquet")
    medals_total = pd.read_parquet(proc_dir / "medals_total.parquet")
    schedules = pd.read_parquet(proc_dir / "schedules.parquet")
    venues = pd.read_parquet(proc_dir / "venues.parquet")

    audit_path = proc_dir / "_preprocess_audit.json"
    preprocess_audit = {}
    if audit_path.exists():
        with audit_path.open("r", encoding="utf-8") as fh:
            preprocess_audit = json.load(fh)

    # Optional feature table checks if already built
    noc_features_path = proc_dir / "noc_features.parquet"
    archetypes_path = proc_dir / "athlete_archetypes.parquet"

    checks: dict[str, dict] = {}

    # 1. Duplicate primary keys
    dup_athlete_codes = int(athletes["code"].duplicated().sum())
    checks["unique_athlete_codes"] = {
        "passed": dup_athlete_codes == 0,
        "duplicates": dup_athlete_codes,
    }

    # 2. Zero sentinel check after preprocessing
    rem_h_zero = int((athletes["height_cm"] == 0).sum())
    rem_w_zero = int((athletes["weight_kg"] == 0).sum())
    checks["no_zero_physical_sentinels"] = {
        "passed": rem_h_zero == 0 and rem_w_zero == 0,
        "remaining_height_zero": rem_h_zero,
        "remaining_weight_zero": rem_w_zero,
    }

    # 3. Physical and age range checks on non-null values
    h_vals = athletes["height_cm"].dropna()
    w_vals = athletes["weight_kg"].dropna()
    a_vals = athletes["age"].dropna()
    bad_h = int(((h_vals < 120) | (h_vals > 240)).sum())
    bad_w = int(((w_vals < 25) | (w_vals > 200)).sum())
    bad_a = int(((a_vals < 10) | (a_vals > 80)).sum())
    checks["physical_and_age_ranges"] = {
        "passed": bad_h == 0 and bad_w == 0 and bad_a == 0,
        "height_cm_range": [float(h_vals.min()), float(h_vals.max())] if len(h_vals) else None,
        "weight_kg_range": [float(w_vals.min()), float(w_vals.max())] if len(w_vals) else None,
        "age_range": [float(a_vals.min()), float(a_vals.max())] if len(a_vals) else None,
        "out_of_range_counts": {"height_cm": bad_h, "weight_kg": bad_w, "age": bad_a},
    }

    # 4. Date bounds check on schedules
    sched_dates_valid = int(schedules["start_date"].notna().sum())
    bad_order = int(
        (
            schedules["start_date"].notna()
            & schedules["end_date"].notna()
            & (schedules["end_date"] < schedules["start_date"])
        ).sum()
    )
    checks["schedule_dates"] = {
        "passed": bad_order == 0,
        "rows_with_start_date": sched_dates_valid,
        "end_before_start_count": bad_order,
        "min_start_utc": str(schedules["start_date"].min()),
        "max_end_utc": str(schedules["end_date"].max()),
    }

    # 5. NOC -> ISO3 and Continent mapping coverage
    noc_df = athletes[["country_code", "iso3", "continent"]].drop_duplicates()
    total_nocs = int(len(noc_df))
    mapped_iso3_nocs = int(noc_df["iso3"].notna().sum())
    unmapped_iso3_nocs = sorted(noc_df.loc[noc_df["iso3"].isna(), "country_code"].tolist())

    med_nocs = medals_total[["country_code", "iso3", "continent"]].drop_duplicates()
    med_total_nocs = int(len(med_nocs))
    med_mapped_iso3 = int(med_nocs["iso3"].notna().sum())
    unmapped_cont = sorted(noc_df.loc[noc_df["continent"] == "Unknown", "country_code"].tolist())

    checks["noc_iso3_coverage"] = {
        "passed": (med_mapped_iso3 / max(med_total_nocs, 1)) >= 0.95 and len(unmapped_cont) == 0,
        "all_nocs_total": total_nocs,
        "all_nocs_mapped_iso3": mapped_iso3_nocs,
        "all_nocs_iso3_pct": round(100.0 * mapped_iso3_nocs / max(total_nocs, 1), 2),
        "medalling_nocs_total": med_total_nocs,
        "medalling_nocs_mapped_iso3": med_mapped_iso3,
        "medalling_nocs_iso3_pct": round(100.0 * med_mapped_iso3 / max(med_total_nocs, 1), 2),
        "unmapped_iso3_codes": unmapped_iso3_nocs,
        "unmapped_continent_codes": unmapped_cont,
    }

    # 6. Referential integrity
    athlete_nocs = set(athletes["country_code"].dropna().unique())
    medal_nocs_orphan = sorted(set(medals["country_code"].dropna().unique()) - athlete_nocs)
    venue_names = set(venues["venue"].dropna().unique())
    sched_venue_orphan = sorted(
        v for v in set(schedules["venue"].dropna().unique()) - venue_names if v
    )
    med_sum_match = int(medals_total["total_medals"].sum()) == int(len(medals))
    checks["referential_integrity"] = {
        "passed": len(medal_nocs_orphan) == 0 and len(sched_venue_orphan) == 0 and med_sum_match,
        "orphan_medal_nocs": medal_nocs_orphan,
        "orphan_schedule_venues": sched_venue_orphan,
        "medals_total_sum": int(medals_total["total_medals"].sum()),
        "medals_rows": int(len(medals)),
        "medals_sum_matches_rows": med_sum_match,
    }

    # Null rates for key columns
    null_rates = {
        "athletes": {
            col: round(float(athletes[col].isna().mean()) * 100.0, 2)
            for col in ("height_cm", "weight_kg", "age", "country_code", "iso3", "primary_discipline")
        },
        "medals": {
            col: round(float(medals[col].isna().mean()) * 100.0, 2)
            for col in ("medal_date", "medal_type", "country_code", "discipline", "event")
        },
        "schedules": {
            col: round(float(schedules[col].isna().mean()) * 100.0, 2)
            for col in ("start_date", "end_date", "venue", "lat", "lon")
        },
    }

    feature_checks = {}
    if noc_features_path.exists():
        nf = pd.read_parquet(noc_features_path)
        feature_checks["noc_features"] = {
            "rows": int(len(nf)),
            "nan_targets": int(nf["total_medals"].isna().sum() + nf["gold_medals"].isna().sum()),
            "total_medals_sum": int(nf["total_medals"].sum()),
        }
    if archetypes_path.exists():
        af = pd.read_parquet(archetypes_path)
        feature_checks["athlete_archetypes"] = {
            "rows": int(len(af)),
            "non_positive_height": int((af["height_cm"] <= 0).sum()),
            "non_positive_weight": int((af["weight_kg"] <= 0).sum()),
            "by_source": af["source"].value_counts().to_dict(),
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall_passed": all(c["passed"] for c in checks.values()),
        "row_counts": {
            "athletes": int(len(athletes)),
            "medals": int(len(medals)),
            "medals_total": int(len(medals_total)),
            "schedules": int(len(schedules)),
            "venues": int(len(venues)),
        },
        "preprocess_audit": preprocess_audit,
        "checks": checks,
        "null_rates_pct": null_rates,
        "feature_tables": feature_checks,
    }

    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    status = "PASSED" if report["overall_passed"] else "FAILED"
    print(f"Data validation {status}: wrote {report_path}")
    return report


if __name__ == "__main__":
    run_validation()
