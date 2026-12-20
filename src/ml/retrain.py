from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold

from src.ml.registry import (
    evaluate_promotion_gate,
    init_wandb_run,
    load_config,
    register_model_artifact,
)
from src.monitoring.alerts import send_retrain_alert
from src.monitoring.drift import compute_drift_report


def _medal_tiers(y: np.ndarray) -> np.ndarray:
    tiers = np.zeros(len(y), dtype=int)
    tiers[(y >= 1) & (y <= 2)] = 1
    tiers[(y >= 3) & (y <= 9)] = 2
    tiers[y >= 10] = 3
    return tiers


def _load_live_inference_df(log_path: Path) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event_type") == "prediction" and isinstance(rec.get("inputs"), dict):
                rows.append(rec["inputs"])
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _generate_drifted_batch(
    reference_df: pd.DataFrame,
    numeric_cols: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_rows = min(max(len(reference_df), 60), 120)
    sampled = reference_df[numeric_cols].sample(
        n=n_rows,
        replace=len(reference_df) < n_rows,
        random_state=seed,
    ).copy()

    scale_shift_cols = {
        "n_athletes": 2.4,
        "n_events_entered": 2.6,
        "n_disciplines": 1.8,
        "n_coaches": 2.3,
        "coach_athlete_ratio": 1.6,
        "hist_medals_last3_avg": 2.2,
        "hist_events_avg": 2.1,
    }
    for col in numeric_cols:
        vals = pd.to_numeric(sampled[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        std = float(np.std(vals))
        if col in scale_shift_cols:
            shifted = vals * scale_shift_cols[col] + rng.normal(
                max(std * 1.5, 2.0), max(std * 0.25, 0.5), size=n_rows
            )
            sampled[col] = np.clip(shifted, 0.0, None)
        elif col == "female_share":
            shifted = vals + 0.18 + rng.normal(0.0, 0.03, size=n_rows)
            sampled[col] = np.clip(shifted, 0.0, 1.0)
        elif col == "mean_age":
            sampled[col] = vals + 4.5 + rng.normal(0.0, 0.8, size=n_rows)
        elif col == "is_host":
            sampled[col] = vals
        elif col == "hist_gold_share":
            sampled[col] = np.clip(vals + 0.22, 0.0, 1.0)
        else:
            sampled[col] = vals + max(std * 2.0, 1.0)

    return sampled.reset_index(drop=True)


def _train_challenger_medals(
    noc_df: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    prod_model_name: str,
    target_col: str = "total_medals",
) -> tuple[str, Any, dict[str, float]]:
    if target_col not in noc_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in noc_features")

    df = noc_df.dropna(subset=[target_col]).copy()
    valid_features = [c for c in feature_cols if c in df.columns]
    valid_cats = [c for c in categorical_cols if c in valid_features]

    x_raw = df[valid_features].copy()
    for col in valid_cats:
        x_raw[col] = x_raw[col].astype(str)
    x_enc = pd.get_dummies(x_raw, columns=valid_cats, dummy_na=True, dtype=float)
    for col in x_enc.columns:
        x_enc[col] = pd.to_numeric(x_enc[col], errors="coerce").fillna(0.0)
    y = df[target_col].to_numpy(dtype=float)

    tiers = _medal_tiers(y)
    min_class_count = int(pd.Series(tiers).value_counts().min())
    n_splits = max(2, min(5, min_class_count))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    use_xgb = "lgbm" in prod_model_name.lower() or "lightgbm" in prod_model_name.lower()
    if use_xgb:
        from xgboost import XGBRegressor

        challenger_name = "XGBRegressor_challenger"

        def make_model() -> Any:
            return XGBRegressor(
                objective="count:poisson",
                n_estimators=220,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=101,
                n_jobs=1,
            )
    else:
        from lightgbm import LGBMRegressor

        challenger_name = "LGBMRegressor_challenger"

        def make_model() -> Any:
            return LGBMRegressor(
                objective="poisson",
                n_estimators=220,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=8,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=101,
                verbose=-1,
            )

    oof = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in skf.split(x_enc, tiers):
        model = make_model()
        model.fit(x_enc.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = np.clip(model.predict(x_enc.iloc[va_idx]), 0.0, None)

    mae = float(mean_absolute_error(y, oof))
    rmse = float(math.sqrt(mean_squared_error(y, oof)))
    r2 = float(r2_score(y, oof))
    sp = spearmanr(y, oof)
    spearman = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0

    final_model = make_model()
    final_model.fit(x_enc, y)

    metrics = {
        "cv_mae": round(mae, 4),
        "cv_rmse": round(rmse, 4),
        "cv_spearman": round(spearman, 4),
        "cv_r2": round(r2, 4),
    }
    return challenger_name, final_model, metrics


def _clean_metrics_dict(raw: dict[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not raw:
        return out
    for key in ("cv_mae", "cv_rmse", "cv_spearman", "cv_r2"):
        if key in raw and raw[key] is not None:
            try:
                val = float(raw[key])
                if math.isfinite(val):
                    out[key] = round(val, 4)
            except (TypeError, ValueError):
                continue
    return out


def run_retrain(
    config_path: str | Path = "configs/config.yaml",
    dry_run_email: bool = False,
    simulate_drift: bool = False,
    offline: bool = False,
    min_live_rows: int = 10,
) -> dict[str, Any]:
    """Run drift monitoring, optional challenger retraining, W&B logging, and email alert."""
    cfg = load_config(config_path)
    paths_cfg = cfg.get("paths", {})
    drift_cfg = cfg.get("drift", {})
    wandb_cfg = cfg.get("wandb", {})

    models_dir = Path(paths_cfg.get("models_dir", "models"))
    reports_dir = Path(paths_cfg.get("reports_dir", "reports"))
    alerts_dir = Path(paths_cfg.get("alerts_dir", reports_dir / "alerts"))
    log_path = Path(paths_cfg.get("inference_log_path", "logs/inference_log.jsonl"))
    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    noc_features_path = Path(
        paths_cfg.get("noc_features", processed_dir / "noc_features.parquet")
    )

    bundle_path = models_dir / "medals_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Production model bundle not found: {bundle_path}")

    bundle = joblib.load(bundle_path)
    prod_model_name = str(bundle.get("model_name", "unknown"))
    prod_version = str(bundle.get("model_version", "v1"))
    prod_metrics = _clean_metrics_dict(bundle.get("metrics"))
    feature_cols = list(bundle.get("feature_cols", []))
    categorical_cols = list(bundle.get("categorical_cols", []))
    reference_df = bundle.get("reference_df")
    if reference_df is None or not isinstance(reference_df, pd.DataFrame):
        raise ValueError("models/medals_bundle.joblib is missing reference_df")

    numeric_cols = [
        c
        for c in feature_cols
        if c in reference_df.columns and pd.api.types.is_numeric_dtype(reference_df[c])
    ]
    if not numeric_cols:
        numeric_cols = list(reference_df.select_dtypes(include=[np.number]).columns)

    psi_warn = float(drift_cfg.get("psi_warn", 0.15))
    psi_alert = float(drift_cfg.get("psi_alert", 0.25))
    smoothing_eps = float(drift_cfg.get("smoothing_eps", 1e-4))

    timestamp = datetime.now(timezone.utc).isoformat()
    if simulate_drift:
        current_df = _generate_drifted_batch(reference_df, numeric_cols)
        data_source = "simulated_drift"
    else:
        current_df = _load_live_inference_df(log_path)
        data_source = "inference_log"

    live_rows = len(current_df)
    if not simulate_drift and live_rows < min_live_rows:
        result = {
            "timestamp": timestamp,
            "mode": {
                "simulate_drift": simulate_drift,
                "dry_run_email": dry_run_email,
                "offline": offline,
            },
            "data_source": data_source,
            "live_rows": live_rows,
            "status": "insufficient_live_data",
            "drift_report": {
                "overall_status": "healthy",
                "max_psi": 0.0,
                "drifted_features": [],
                "features": [],
            },
            "retrain_triggered": False,
            "prod_model": f"{prod_model_name} ({prod_version})",
            "prod_metrics": prod_metrics,
            "challenger_model": None,
            "challenger_metrics": None,
            "promotion_gate": None,
            "wandb_url": None,
            "alert_result": None,
        }
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / "retrain_last_run.json"
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        result["report_path"] = str(report_path)
        return result

    drift_report = compute_drift_report(
        reference_df=reference_df,
        current_df=current_df,
        feature_cols=numeric_cols,
        psi_warn=psi_warn,
        psi_alert=psi_alert,
        eps=smoothing_eps,
    )

    should_retrain = drift_report["overall_status"] == "drifted" or simulate_drift
    challenger_name: str | None = None
    challenger_metrics: dict[str, float] | None = None
    gate_result: dict[str, Any] | None = None
    wandb_url: str | None = None
    alert_result: dict[str, str] | None = None
    challenger_path: Path | None = None

    if should_retrain:
        noc_df = pd.read_parquet(noc_features_path)
        challenger_name, challenger_model, challenger_metrics = _train_challenger_medals(
            noc_df=noc_df,
            feature_cols=feature_cols,
            categorical_cols=categorical_cols,
            prod_model_name=prod_model_name,
        )
        gate_result = evaluate_promotion_gate(
            candidate_metrics=challenger_metrics,
            prod_metrics=prod_metrics,
            primary="cv_mae",
            lower_is_better=True,
        )

        # Save challenger separately so simulated drift runs never overwrite production.
        challenger_path = models_dir / "challenger_medals_bundle.joblib"
        joblib.dump(
            {
                "model_name": challenger_name,
                "model_version": "v2-challenger",
                "model": challenger_model,
                "metrics": challenger_metrics,
                "promotion_gate": gate_result,
                "created_at": timestamp,
            },
            challenger_path,
        )

        if not offline:
            run = None
            try:
                import wandb

                stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                run = init_wandb_run(
                    project=str(wandb_cfg.get("project", "paris24-mlops")),
                    name=f"retrain-{stamp}",
                    job_type="retraining",
                    config={
                        "simulate_drift": simulate_drift,
                        "psi_warn": psi_warn,
                        "psi_alert": psi_alert,
                        "prod_model": prod_model_name,
                        "challenger_model": challenger_name,
                    },
                    tags=["retrain", "monitoring"],
                    offline=False,
                    entity=wandb_cfg.get("entity"),
                )
                if run is not None:
                    wandb_url = getattr(run, "url", None)
                    log_payload: dict[str, Any] = {
                        "drift/max_psi": drift_report["max_psi"],
                        "drift/n_drifted": len(drift_report["drifted_features"]),
                        "retrain/promoted": int(bool(gate_result["promote"])),
                    }
                    for feat in drift_report["features"]:
                        log_payload[f"drift/psi/{feat['feature']}"] = feat["psi"]
                    run.log(log_payload)

                    table = wandb.Table(
                        columns=[
                            "version",
                            "model_name",
                            "cv_mae",
                            "cv_rmse",
                            "cv_spearman",
                            "cv_r2",
                            "promoted",
                        ]
                    )
                    table.add_data(
                        prod_version,
                        prod_model_name,
                        prod_metrics.get("cv_mae"),
                        prod_metrics.get("cv_rmse"),
                        prod_metrics.get("cv_spearman"),
                        prod_metrics.get("cv_r2"),
                        False,
                    )
                    table.add_data(
                        "v2-challenger",
                        challenger_name,
                        challenger_metrics.get("cv_mae"),
                        challenger_metrics.get("cv_rmse"),
                        challenger_metrics.get("cv_spearman"),
                        challenger_metrics.get("cv_r2"),
                        bool(gate_result["promote"]),
                    )
                    run.log({"retrain/comparison": table})

                    wandb.alert(
                        title=f"Olympics MLOps Drift Alert ({drift_report['overall_status']})",
                        text=(
                            f"max_psi={drift_report['max_psi']:.4f}, "
                            f"drifted={drift_report['drifted_features']}. "
                            f"Gate decision: {gate_result['reason']}"
                        ),
                        level=wandb.AlertLevel.WARN,
                    )

                    if gate_result["promote"] and not simulate_drift:
                        register_model_artifact(
                            run=run,
                            artifact_name=str(
                                wandb_cfg.get("medals_model_artifact", "paris24-medals-model")
                            ),
                            artifact_path=challenger_path,
                            metadata={"metrics": challenger_metrics, "gate": gate_result},
                            aliases=["challenger", "candidate"],
                            description="Challenger model passing promotion gate after drift.",
                        )
            except Exception as exc:
                print(f"W&B logging skipped: {exc}")
            finally:
                if run is not None:
                    try:
                        run.finish()
                    except Exception:
                        pass

        alert_metrics = {
            "drift_status": drift_report["overall_status"],
            "max_psi": drift_report["max_psi"],
            "live_rows": live_rows,
            "v1_model": prod_model_name,
            "v1_cv_mae": prod_metrics.get("cv_mae"),
            "v1_cv_spearman": prod_metrics.get("cv_spearman"),
            "v2_model": challenger_name,
            "v2_cv_mae": challenger_metrics.get("cv_mae"),
            "v2_cv_spearman": challenger_metrics.get("cv_spearman"),
            "promotion_decision": "PROMOTE" if gate_result["promote"] else "REJECT",
        }
        mode_note = " (simulated drift)" if simulate_drift else ""
        summary = (
            f"Drift check returned status '{drift_report['overall_status']}' "
            f"with max PSI {drift_report['max_psi']:.4f}{mode_note}. "
            f"Challenger {challenger_name} was evaluated against {prod_model_name}. "
            f"{gate_result['reason']}."
        )
        alert_result = send_retrain_alert(
            subject=f"Olympics MLOps Drift Alert (1896-2024): {drift_report['overall_status']}",
            summary=summary,
            metrics=alert_metrics,
            drifted_features=drift_report["drifted_features"],
            wandb_url=wandb_url,
            dry_run=dry_run_email,
            out_dir=alerts_dir,
        )

    result = {
        "timestamp": timestamp,
        "mode": {
            "simulate_drift": simulate_drift,
            "dry_run_email": dry_run_email,
            "offline": offline,
        },
        "data_source": data_source,
        "live_rows": live_rows,
        "status": drift_report["overall_status"],
        "drift_report": drift_report,
        "retrain_triggered": should_retrain,
        "prod_model": f"{prod_model_name} ({prod_version})",
        "prod_metrics": prod_metrics,
        "challenger_model": challenger_name,
        "challenger_metrics": challenger_metrics,
        "challenger_bundle_path": str(challenger_path) if challenger_path else None,
        "promotion_gate": gate_result,
        "wandb_url": wandb_url,
        "alert_result": alert_result,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "retrain_last_run.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["report_path"] = str(report_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Paris 2024 drift monitoring and retraining CLI")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config file")
    parser.add_argument(
        "--dry-run-email",
        action="store_true",
        help="Write rendered .eml and .html alert previews without sending via SMTP",
    )
    parser.add_argument(
        "--simulate-drift",
        action="store_true",
        help="Generate a synthetic drifted batch to exercise retraining and alerting",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip W&B online logging",
    )
    args = parser.parse_args()

    res = run_retrain(
        config_path=args.config,
        dry_run_email=args.dry_run_email,
        simulate_drift=args.simulate_drift,
        offline=args.offline,
    )
    print(f"status: {res['status']}")
    print(f"data_source: {res['data_source']} (rows={res['live_rows']})")
    print(f"max_psi: {res['drift_report']['max_psi']}")
    print(f"drifted_features: {res['drift_report']['drifted_features']}")
    print(f"retrain_triggered: {res['retrain_triggered']}")
    if res.get("promotion_gate"):
        print(f"promotion_gate: {res['promotion_gate']['reason']}")
    if res.get("alert_result"):
        print(
            f"alert: {res['alert_result']['status']} -> {res['alert_result']['artifact_path']}"
        )
    print(f"report: {res['report_path']}")


if __name__ == "__main__":
    main()
