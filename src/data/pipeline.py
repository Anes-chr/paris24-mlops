"""Run preprocess, feature generation, validation, and W&B dataset artifact logging."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.data import PROJECT_ROOT, load_config
from src.data.features import run_features
from src.data.ingest import run_ingest
from src.data.preprocess import build_processed_tables
from src.data.validate import run_validation


def log_datasets_to_wandb(config_path: Path | str | None = None) -> dict[str, str]:
    import wandb

    cfg = load_config(config_path)
    wcfg = cfg["wandb"]
    paths = cfg["paths"]
    project = wcfg["project"]
    entity = wcfg.get("entity") or os.getenv("WANDB_ENTITY") or None

    raw_dir = PROJECT_ROOT / paths["raw_dir"]
    proc_dir = PROJECT_ROOT / paths["processed_dir"]
    dq_path = PROJECT_ROOT / paths["data_quality_report"]

    run = wandb.init(
        project=project,
        entity=entity,
        job_type="data-pipeline",
        name="data-ingest-preprocess-validate",
        tags=["data", "paris2024"],
    )
    logged: dict[str, str] = {}
    try:
        # Raw manifest + top-level metadata CSVs (skip duplicating huge athlete_events if desired,
        # or include manifest + reference files cleanly)
        raw_art = wandb.Artifact(
            name=wcfg["raw_artifact"],
            type="dataset",
            description="Raw dataset manifest and Paris 2024 / Olympic history checksums",
        )
        manifest_path = raw_dir / "manifest.json"
        if manifest_path.exists():
            raw_art.add_file(str(manifest_path), name="manifest.json")
        p24_dir = raw_dir / "paris2024"
        if p24_dir.exists():
            for csv_file in sorted(p24_dir.glob("*.csv")):
                raw_art.add_file(str(csv_file), name=f"paris2024/{csv_file.name}")
        hist_noc = raw_dir / "history" / "noc_regions.csv"
        if hist_noc.exists():
            raw_art.add_file(str(hist_noc), name="history/noc_regions.csv")
        run.log_artifact(raw_art, aliases=["latest", "v1"])
        logged["raw_artifact"] = f"{wcfg['raw_artifact']}:latest"

        # Processed parquet tables + data quality report
        proc_art = wandb.Artifact(
            name=wcfg["processed_artifact"],
            type="dataset",
            description="Cleaned Paris 2024 parquet tables and ML feature tables",
        )
        for pq_file in sorted(proc_dir.glob("*.parquet")):
            proc_art.add_file(str(pq_file), name=pq_file.name)
        if dq_path.exists():
            proc_art.add_file(str(dq_path), name="data_quality.json")
        run.log_artifact(proc_art, aliases=["latest", "v1"])
        logged["processed_artifact"] = f"{wcfg['processed_artifact']}:latest"

        if dq_path.exists():
            import json

            with dq_path.open("r", encoding="utf-8") as fh:
                dq = json.load(fh)
            audit = dq.get("preprocess_audit", {})
            cov = dq.get("checks", {}).get("noc_iso3_coverage", {})
            run.summary.update(
                {
                    "data_quality_passed": dq.get("overall_passed"),
                    "athletes_rows": dq.get("row_counts", {}).get("athletes"),
                    "medals_rows": dq.get("row_counts", {}).get("medals"),
                    "height_zero_replaced": audit.get("height_zero_replaced"),
                    "weight_zero_replaced": audit.get("weight_zero_replaced"),
                    "all_nocs_iso3_pct": cov.get("all_nocs_iso3_pct"),
                    "medalling_nocs_iso3_pct": cov.get("medalling_nocs_iso3_pct"),
                }
            )
            wandb.save(str(dq_path), base_path=str(PROJECT_ROOT))
        logged["run_url"] = run.url or ""
        print(f"Logged W&B artifacts: {logged}")
    finally:
        run.finish()
    return logged


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Paris 2024 data pipeline")
    parser.add_argument("--skip-ingest", action="store_true", help="Reuse existing raw CSVs")
    parser.add_argument("--log-wandb", action="store_true", help="Log artifacts to W&B")
    args = parser.parse_args()

    if not args.skip_ingest:
        run_ingest()
    build_processed_tables()
    run_features()
    report = run_validation()
    if not report["overall_passed"]:
        raise SystemExit("Data validation failed. Check reports/data_quality.json")
    if args.log_wandb:
        log_datasets_to_wandb()


if __name__ == "__main__":
    main()
