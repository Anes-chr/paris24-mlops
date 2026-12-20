"""Train and benchmark Paris 2024 NOC total medal count forecasters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.ml.explain import save_global_shap_summary
from src.ml.registry import (
    evaluate_promotion_gate,
    init_wandb_run,
    load_config,
    register_model_artifact,
)

# Columns that must never enter the feature matrix (targets, IDs, or post-event outcomes).
FORBIDDEN_COLS = {
    "total_medals",
    "gold_medals",
    "silver_medals",
    "bronze_medals",
    "gold",
    "silver",
    "bronze",
    "total",
    "rank",
    "rank_order",
    "actual_rank",
    "country_code",
    "country",
    "country_long",
    "noc",
    "iso3",
    "iso2",
    "code",
}

EXPECTED_NUMERIC_FEATURES = [
    "n_athletes",
    "n_events_entered",
    "n_disciplines",
    "n_coaches",
    "coach_athlete_ratio",
    "female_share",
    "mean_age",
    "is_host",
    "hist_medals_last3_avg",
    "hist_gold_share",
    "hist_appearances",
    "hist_events_avg",
]

EXPECTED_CATEGORICAL_FEATURES = ["continent"]


def make_medal_tier(y: np.ndarray | pd.Series) -> np.ndarray:
    """Bucket total medals into 4 tiers for stratified CV: 0, 1-2, 3-9, 10+."""
    vals = np.asarray(y, dtype=float)
    tiers = np.zeros(len(vals), dtype=int)
    tiers[(vals >= 1) & (vals <= 2)] = 1
    tiers[(vals >= 3) & (vals <= 9)] = 2
    tiers[vals >= 10] = 3
    return tiers


def select_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Select approved pre-event numeric and categorical feature columns."""
    numeric_cols = [c for c in EXPECTED_NUMERIC_FEATURES if c in df.columns and c not in FORBIDDEN_COLS]
    cat_cols = [c for c in EXPECTED_CATEGORICAL_FEATURES if c in df.columns and c not in FORBIDDEN_COLS]

    if not numeric_cols:
        for col in df.columns:
            if col in FORBIDDEN_COLS or col.startswith("hist_2024") or "medal" in col.lower() and not col.startswith("hist_"):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                numeric_cols.append(col)
    if not cat_cols:
        for col in df.columns:
            if col in FORBIDDEN_COLS or col in numeric_cols:
                continue
            if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_categorical_dtype(df[col]):
                cat_cols.append(col)

    return numeric_cols, cat_cols


def build_preprocessor(numeric_cols: list[str], cat_cols: list[str], scale_numeric: bool = False) -> ColumnTransformer:
    """Build a leak-free preprocessing ColumnTransformer."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", Pipeline(num_steps), numeric_cols),
    ]
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_estimator(model_key: str, params: dict[str, Any] | None = None, random_state: int = 42) -> tuple[Any, bool]:
    """Instantiate an estimator and report whether numeric scaling is needed."""
    p = params or {}
    if model_key == "catboost":
        est = CatBoostRegressor(
            iterations=int(p.get("iterations", 400)),
            depth=int(p.get("depth", 4)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            l2_leaf_reg=float(p.get("l2_leaf_reg", 3.0)),
            loss_function=str(p.get("loss_function", "RMSE")),
            random_seed=random_state,
            verbose=0,
            allow_writing_files=False,
        )
        return est, False

    if model_key == "lightgbm":
        est = LGBMRegressor(
            objective=str(p.get("objective", "poisson")),
            n_estimators=int(p.get("n_estimators", 300)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            num_leaves=int(p.get("num_leaves", 15)),
            max_depth=int(p.get("max_depth", 4)),
            min_child_samples=int(p.get("min_child_samples", 8)),
            subsample=float(p.get("subsample", 0.85)),
            colsample_bytree=float(p.get("colsample_bytree", 0.85)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            random_state=random_state,
            verbosity=-1,
        )
        return est, False

    if model_key == "xgboost_poisson":
        est = XGBRegressor(
            objective="count:poisson",
            n_estimators=int(p.get("n_estimators", 300)),
            learning_rate=float(p.get("learning_rate", 0.04)),
            max_depth=int(p.get("max_depth", 3)),
            min_child_weight=float(p.get("min_child_weight", 2.0)),
            subsample=float(p.get("subsample", 0.85)),
            colsample_bytree=float(p.get("colsample_bytree", 0.85)),
            reg_lambda=float(p.get("reg_lambda", 2.0)),
            random_state=random_state,
            verbosity=0,
            n_jobs=2,
        )
        return est, False

    if model_key == "poisson_regressor":
        est = PoissonRegressor(alpha=float(p.get("alpha", 0.5)), max_iter=1000)
        return est, True

    if model_key == "ridge":
        est = Ridge(alpha=float(p.get("alpha", 10.0)))
        return est, True

    raise ValueError(f"Unknown model key: {model_key}")


def build_pipeline(
    model_key: str,
    numeric_cols: list[str],
    cat_cols: list[str],
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Create a full sklearn Pipeline from raw feature columns to medal predictions."""
    estimator, scale_numeric = build_estimator(model_key, params=params, random_state=random_state)
    prep = build_preprocessor(numeric_cols, cat_cols, scale_numeric=scale_numeric)
    return Pipeline([("prep", prep), ("model", estimator)])


def build_quantile_pipeline(
    alpha: float,
    numeric_cols: list[str],
    cat_cols: list[str],
    random_state: int = 42,
) -> Pipeline:
    """Build a LightGBM quantile regression Pipeline for prediction intervals."""
    prep = build_preprocessor(numeric_cols, cat_cols, scale_numeric=False)
    est = LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=11,
        max_depth=4,
        min_child_samples=6,
        subsample=0.85,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        random_state=random_state,
        verbosity=-1,
    )
    return Pipeline([("prep", prep), ("model", est)])


def evaluate_cv(
    model_key: str,
    X: pd.DataFrame,
    y: np.ndarray,
    numeric_cols: list[str],
    cat_cols: list[str],
    params: dict[str, Any] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, float], np.ndarray]:
    """Run stratified 5-fold CV and return (metrics_dict, oof_preds)."""
    tiers = make_medal_tier(y)
    _, counts = np.unique(tiers, return_counts=True)
    effective_splits = max(2, min(n_splits, int(counts.min())))
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)

    oof = np.zeros(len(y), dtype=float)
    fold_maes: list[float] = []
    fold_rmses: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, tiers)):
        pipe = build_pipeline(
            model_key,
            numeric_cols=numeric_cols,
            cat_cols=cat_cols,
            params=params,
            random_state=random_state + fold_idx,
        )
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        preds = np.clip(pipe.predict(X.iloc[va_idx]), 0.0, None)
        oof[va_idx] = preds
        fold_maes.append(float(mean_absolute_error(y[va_idx], preds)))
        fold_rmses.append(float(np.sqrt(mean_squared_error(y[va_idx], preds))))

    sp_stat = spearmanr(y, oof).statistic
    metrics = {
        "cv_mae": float(mean_absolute_error(y, oof)),
        "cv_mae_std": float(np.std(fold_maes)),
        "cv_rmse": float(np.sqrt(mean_squared_error(y, oof))),
        "cv_rmse_std": float(np.std(fold_rmses)),
        "cv_spearman": float(0.0 if np.isnan(sp_stat) else sp_stat),
        "cv_r2": float(r2_score(y, oof)),
        "n_splits": int(effective_splits),
        "n_samples": int(len(y)),
    }
    return metrics, oof


def evaluate_oof_intervals(
    X: pd.DataFrame,
    y: np.ndarray,
    oof_q50: np.ndarray,
    numeric_cols: list[str],
    cat_cols: list[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute honest out-of-fold 90% prediction intervals and empirical coverage."""
    tiers = make_medal_tier(y)
    _, counts = np.unique(tiers, return_counts=True)
    effective_splits = max(2, min(n_splits, int(counts.min())))
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)

    oof_q05 = np.zeros(len(y), dtype=float)
    oof_q95 = np.zeros(len(y), dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, tiers)):
        m05 = build_quantile_pipeline(0.05, numeric_cols, cat_cols, random_state=random_state + fold_idx)
        m95 = build_quantile_pipeline(0.95, numeric_cols, cat_cols, random_state=random_state + fold_idx)
        m05.fit(X.iloc[tr_idx], y[tr_idx])
        m95.fit(X.iloc[tr_idx], y[tr_idx])
        oof_q05[va_idx] = np.clip(m05.predict(X.iloc[va_idx]), 0.0, None)
        oof_q95[va_idx] = np.clip(m95.predict(X.iloc[va_idx]), 0.0, None)

    q05 = np.minimum(oof_q05, oof_q50)
    q95 = np.maximum(oof_q95, oof_q50)
    coverage = float(np.mean((y >= q05) & (y <= q95)))
    avg_width = float(np.mean(q95 - q05))
    return q05, q95, coverage, avg_width


def predict_with_interval(bundle: dict[str, Any], X_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict medal counts and ordered 90% bounds clipped at >= 0."""
    cols = bundle["feature_cols"]
    X_in = X_df[cols].copy()
    q50 = np.clip(np.asarray(bundle["model"].predict(X_in), dtype=float), 0.0, None)
    q05_raw = np.clip(np.asarray(bundle["q05_model"].predict(X_in), dtype=float), 0.0, None)
    q95_raw = np.clip(np.asarray(bundle["q95_model"].predict(X_in), dtype=float), 0.0, None)
    q05 = np.minimum(q05_raw, q50)
    q95 = np.maximum(q95_raw, q50)
    return {"q05": q05, "q50": q50, "q95": q95}


def compute_reference_stats(df: pd.DataFrame, numeric_cols: list[str], n_bins: int = 10) -> dict[str, dict[str, Any]]:
    """Compute reference quantiles and histogram bin proportions for PSI/KS drift checks."""
    stats: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        vals = series.to_numpy(dtype=float)
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(vals, quantiles))
        if len(edges) < 2:
            edges = np.array([float(vals[0]) - 0.5, float(vals[0]) + 0.5], dtype=float)
        counts, _ = np.histogram(vals, bins=edges)
        eps = 1e-4
        props = (counts.astype(float) + eps) / (counts.sum() + eps * len(counts))
        stats[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "q05": float(np.quantile(vals, 0.05)),
            "q25": float(np.quantile(vals, 0.25)),
            "q50": float(np.quantile(vals, 0.50)),
            "q75": float(np.quantile(vals, 0.75)),
            "q95": float(np.quantile(vals, 0.95)),
            "bin_edges": [float(e) for e in edges],
            "bin_props": [float(p) for p in props],
        }
    return stats


def build_overperformance_df(
    df: pd.DataFrame,
    y: np.ndarray,
    oof_q50: np.ndarray,
    oof_q05: np.ndarray,
    oof_q95: np.ndarray,
) -> pd.DataFrame:
    """Create out-of-fold medal expectation vs actual residual table across NOCs."""
    keep_cols = [c for c in ["country_code", "country", "iso3", "continent", "n_athletes", "n_events_entered", "is_host"] if c in df.columns]
    out = df[keep_cols].copy()
    out["actual_medals"] = y.astype(float)
    out["predicted_medals"] = np.round(oof_q50, 2)
    out["q05"] = np.round(oof_q05, 2)
    out["q95"] = np.round(oof_q95, 2)
    out["residual"] = np.round(y - oof_q50, 2)
    out["in_interval"] = (y >= oof_q05) & (y <= oof_q95)
    out["expected_rank"] = out["predicted_medals"].rank(ascending=False, method="min").astype(int)
    out["actual_rank"] = out["actual_medals"].rank(ascending=False, method="min").astype(int)
    out["rank_diff"] = out["expected_rank"] - out["actual_rank"]
    out = out.sort_values("residual", ascending=False).reset_index(drop=True)
    return out


def build_noc_lookup(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> dict[str, dict[str, Any]]:
    """Build NOC -> feature dictionary (with python scalars) for Gradio What-If presets."""
    code_col = "country_code" if "country_code" in df.columns else ("noc" if "noc" in df.columns else None)
    if code_col is None:
        return {}
    lookup: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        noc = str(row[code_col])
        entry: dict[str, Any] = {}
        for col in feature_cols:
            val = row[col]
            if pd.isna(val):
                entry[col] = "Unknown" if col in EXPECTED_CATEGORICAL_FEATURES else 0.0
            elif isinstance(val, (np.floating, float)):
                entry[col] = float(val)
            elif isinstance(val, (np.integer, int, np.bool_, bool)):
                entry[col] = int(val)
            else:
                entry[col] = str(val)
        if "country" in df.columns and pd.notna(row["country"]):
            entry["country"] = str(row["country"])
        if target_col in df.columns and pd.notna(row[target_col]):
            entry["actual_medals"] = float(row[target_col])
        lookup[noc] = entry
    return lookup


def run_wandb_bayes_sweep(
    X: pd.DataFrame,
    y: np.ndarray,
    numeric_cols: list[str],
    cat_cols: list[str],
    project: str,
    entity: str | None,
    count: int = 12,
    random_state: int = 42,
) -> tuple[str | None, dict[str, Any], dict[str, float]]:
    """Run a W&B Bayesian hyperparameter sweep over XGBoost/LightGBM medal regressors."""
    import wandb

    sweep_config = {
        "name": "medals-xgb-bayes-sweep",
        "method": "bayes",
        "metric": {"name": "cv_mae", "goal": "minimize"},
        "parameters": {
            "n_estimators": {"values": [150, 250, 350, 500]},
            "learning_rate": {"min": 0.02, "max": 0.12},
            "max_depth": {"values": [2, 3, 4, 5]},
            "min_child_weight": {"min": 1.0, "max": 6.0},
            "subsample": {"min": 0.7, "max": 1.0},
            "colsample_bytree": {"min": 0.7, "max": 1.0},
            "reg_lambda": {"min": 0.5, "max": 8.0},
        },
    }

    sweep_id = wandb.sweep(sweep_config, project=project, entity=entity)
    best: dict[str, Any] = {"metrics": {"cv_mae": float("inf")}, "params": {}}

    def _sweep_trial() -> None:
        run = wandb.init(job_type="sweep_trial", tags=["medals", "sweep", "xgboost"])
        try:
            params = dict(wandb.config)
            metrics, _ = evaluate_cv(
                "xgboost_poisson",
                X,
                y,
                numeric_cols=numeric_cols,
                cat_cols=cat_cols,
                params=params,
                n_splits=5,
                random_state=random_state,
            )
            wandb.log(metrics)
            if metrics["cv_mae"] < best["metrics"]["cv_mae"]:
                best["metrics"] = metrics
                best["params"] = params
        finally:
            run.finish()

    wandb.agent(sweep_id, function=_sweep_trial, count=count)
    api = wandb.Api()
    sweep_obj = api.sweep(f"{entity}/{project}/{sweep_id}" if entity else f"{project}/{sweep_id}")
    sweep_url = getattr(sweep_obj, "url", None)
    return sweep_url, best["params"], best["metrics"]


def train_medals_pipeline(
    data_path: str | Path = "data/processed/noc_features.parquet",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    config_path: str | Path = "configs/config.yaml",
    model_version: str = "v1",
    offline: bool = False,
    sweep_count: int = 12,
    random_state: int = 42,
    bundle_filename: str = "medals_bundle.joblib",
) -> dict[str, Any]:
    """Run full 4-family benchmark, quantile interval fit, SHAP summary, and artifact save."""
    cfg = load_config(config_path)
    wandb_project = cfg["wandb"]["project"]
    wandb_entity = cfg["wandb"].get("entity")

    df = pd.read_parquet(data_path)
    target_col = "total_medals"
    if target_col not in df.columns:
        raise KeyError(f"Expected target column '{target_col}' in {data_path}")

    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    numeric_cols, cat_cols = select_feature_columns(df)
    feature_cols = numeric_cols + cat_cols

    # Explicit leakage check against forbidden column names.
    leaked = [c for c in feature_cols if c in FORBIDDEN_COLS]
    if leaked:
        raise ValueError(f"Leakage detected in feature_cols: {leaked}")

    X = df[feature_cols].copy()
    y = df[target_col].to_numpy(dtype=float)

    print(f"Loaded {len(df)} NOCs | {len(numeric_cols)} numeric + {len(cat_cols)} cat features")
    print("Numeric features:", numeric_cols)
    print("Categorical features:", cat_cols)

    model_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("catboost", "CatBoostRegressor", {"iterations": 400, "depth": 4, "learning_rate": 0.04, "loss_function": "RMSE"}),
        ("lightgbm", "LGBMRegressor", {"objective": "poisson", "n_estimators": 260, "learning_rate": 0.04, "num_leaves": 12, "max_depth": 4}),
        ("xgboost_poisson", "XGBRegressor(poisson)", {"n_estimators": 260, "learning_rate": 0.04, "max_depth": 3, "min_child_weight": 2.0}),
        ("poisson_regressor", "PoissonRegressor", {"alpha": 0.5}),
        ("ridge", "Ridge", {"alpha": 10.0}),
    ]

    sweep_url = None
    best_sweep_params: dict[str, Any] = {}
    if not offline and sweep_count > 0:
        try:
            sweep_url, best_sweep_params, best_sweep_metrics = run_wandb_bayes_sweep(
                X,
                y,
                numeric_cols=numeric_cols,
                cat_cols=cat_cols,
                project=wandb_project,
                entity=wandb_entity,
                count=sweep_count,
                random_state=random_state,
            )
            print(f"W&B sweep complete: {sweep_url} | best cv_mae={best_sweep_metrics['cv_mae']:.4f}")
        except Exception as exc:
            print(f"W&B sweep skipped due to error: {exc}")

    if best_sweep_params:
        model_specs.append(("xgboost_poisson", "XGBRegressor(poisson-tuned)", best_sweep_params))

    benchmark_results: list[dict[str, Any]] = []
    oof_store: dict[str, np.ndarray] = {}

    for model_key, display_name, params in model_specs:
        metrics, oof = evaluate_cv(
            model_key,
            X,
            y,
            numeric_cols=numeric_cols,
            cat_cols=cat_cols,
            params=params,
            n_splits=5,
            random_state=random_state,
        )
        row = {
            "model_key": model_key,
            "model_name": display_name,
            "params": params,
            **metrics,
        }
        benchmark_results.append(row)
        oof_store[display_name] = oof
        print(
            f"  {display_name:28s} MAE={metrics['cv_mae']:.3f} "
            f"RMSE={metrics['cv_rmse']:.3f} Spearman={metrics['cv_spearman']:.3f} R2={metrics['cv_r2']:.3f}"
        )

        run = init_wandb_run(
            project=wandb_project,
            name=f"medals-{display_name.lower().replace('(', '-').replace(')', '')}-{model_version}",
            job_type="medal_benchmark",
            config={"model_key": model_key, "model_name": display_name, "params": params, "features": feature_cols},
            tags=["medals", "benchmark", model_version],
            offline=offline,
            entity=wandb_entity,
        )
        try:
            run.log(metrics)
        finally:
            run.finish()

    benchmark_results.sort(key=lambda r: r["cv_mae"])
    winner = benchmark_results[0]
    winner_name = winner["model_name"]
    winner_key = winner["model_key"]
    winner_params = winner["params"]
    oof_q50 = oof_store[winner_name]

    # Out-of-fold 90% prediction intervals via LightGBM quantile regression.
    oof_q05, oof_q95, pi_coverage, pi_width = evaluate_oof_intervals(
        X, y, oof_q50, numeric_cols=numeric_cols, cat_cols=cat_cols, n_splits=5, random_state=random_state
    )
    winner_metrics = {
        "cv_mae": winner["cv_mae"],
        "cv_mae_std": winner["cv_mae_std"],
        "cv_rmse": winner["cv_rmse"],
        "cv_rmse_std": winner["cv_rmse_std"],
        "cv_spearman": winner["cv_spearman"],
        "cv_r2": winner["cv_r2"],
        "pi90_coverage": pi_coverage,
        "pi90_mean_width": pi_width,
        "n_splits": winner["n_splits"],
        "n_samples": winner["n_samples"],
    }
    print(f"Winner: {winner_name} | cv_mae={winner_metrics['cv_mae']:.3f} | pi90_cov={pi_coverage:.3f}")

    # Fit final models on all NOCs.
    final_model = build_pipeline(winner_key, numeric_cols, cat_cols, params=winner_params, random_state=random_state)
    final_model.fit(X, y)

    q05_model = build_quantile_pipeline(0.05, numeric_cols, cat_cols, random_state=random_state)
    q95_model = build_quantile_pipeline(0.95, numeric_cols, cat_cols, random_state=random_state)
    q05_model.fit(X, y)
    q95_model.fit(X, y)

    overperf_df = build_overperformance_df(df, y, oof_q50, oof_q05, oof_q95)
    reference_stats = compute_reference_stats(df, numeric_cols)
    reference_df = df[numeric_cols].copy()
    noc_lookup = build_noc_lookup(df, feature_cols, target_col)

    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    shap_path = save_global_shap_summary(
        final_model,
        X,
        feature_cols=feature_cols,
        out_path=reports_path / "medals_shap_summary.png",
        categorical_cols=cat_cols,
        title=f"Medal Forecaster Global Feature Importance ({winner_name})",
    )

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    bundle_path = models_path / bundle_filename

    # Check promotion gate against previous production bundle if one exists.
    prod_metrics = None
    if bundle_path.exists():
        try:
            old_bundle = joblib.load(bundle_path)
            prod_metrics = old_bundle.get("metrics")
        except Exception:
            prod_metrics = None
    gate = evaluate_promotion_gate(winner_metrics, prod_metrics, primary="cv_mae", lower_is_better=True)

    bundle = {
        "model_name": winner_name,
        "model_key": winner_key,
        "model_version": model_version,
        "model": final_model,
        "q05_model": q05_model,
        "q95_model": q95_model,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": cat_cols,
        "reference_stats": reference_stats,
        "reference_df": reference_df,
        "metrics": winner_metrics,
        "benchmark_results": benchmark_results,
        "overperformance_df": overperf_df,
        "global_shap_path": str(Path("reports") / "medals_shap_summary.png"),
        "noc_table_lookup": noc_lookup,
        "target_col": target_col,
        "sweep_url": sweep_url,
        "promotion_gate": gate,
    }
    joblib.dump(bundle, bundle_path)

    # Log final production run + artifact + tables to W&B.
    final_run = init_wandb_run(
        project=wandb_project,
        name=f"medals-production-{model_version}",
        job_type="train_medals_production",
        config={
            "winner_name": winner_name,
            "winner_params": winner_params,
            "feature_cols": feature_cols,
            "model_version": model_version,
            "sweep_url": sweep_url,
        },
        tags=["medals", "production", model_version],
        offline=offline,
        entity=wandb_entity,
    )
    wandb_url = None
    artifact_name = f"paris24-medals-model:{model_version}"
    try:
        import wandb

        final_run.log(winner_metrics)
        table_cols = ["model_name", "cv_mae", "cv_rmse", "cv_spearman", "cv_r2"]
        bench_table = wandb.Table(
            columns=table_cols,
            data=[[r[c] for c in table_cols] for r in benchmark_results],
        )
        final_run.log({"medals_benchmark_table": bench_table})
        if Path(shap_path).exists():
            final_run.log({"medals_shap_summary": wandb.Image(shap_path)})

        top_over = overperf_df.head(15)
        op_cols = ["country_code", "actual_medals", "predicted_medals", "residual", "expected_rank", "actual_rank"]
        op_cols = [c for c in op_cols if c in top_over.columns]
        final_run.log(
            {
                "medals_top_overperformers": wandb.Table(
                    columns=op_cols,
                    data=top_over[op_cols].values.tolist(),
                )
            }
        )

        logged_art = register_model_artifact(
            final_run,
            artifact_name="paris24-medals-model",
            artifact_path=bundle_path,
            metadata={"model_name": winner_name, "version": model_version, **winner_metrics},
            aliases=["production", model_version],
            description="Paris 2024 NOC total medal count forecaster bundle with 90% quantile intervals.",
        )
        artifact_name = f"{logged_art.name}"
        wandb_url = getattr(final_run, "url", None)
    finally:
        final_run.finish()

    # Persist W&B URLs into bundle and summary JSON.
    bundle["wandb_url"] = wandb_url
    joblib.dump(bundle, bundle_path)

    return {
        "model_name": winner_name,
        "model_version": model_version,
        "bundle_path": str(bundle_path),
        "global_shap_path": str(Path("reports") / "medals_shap_summary.png"),
        "metrics": winner_metrics,
        "benchmark_results": benchmark_results,
        "feature_cols": feature_cols,
        "wandb_url": wandb_url,
        "sweep_url": sweep_url,
        "artifact_name": artifact_name,
        "top_overperformers": overperf_df.head(5).to_dict(orient="records"),
        "top_underperformers": overperf_df.tail(5).sort_values("residual").to_dict(orient="records"),
        "promotion_gate": gate,
    }


def _update_ml_metrics_json(section: str, payload: dict[str, Any], reports_dir: str | Path = "reports") -> None:
    out_path = Path(reports_dir) / "ml_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    current: dict[str, Any] = {}
    if out_path.exists():
        try:
            current = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            current = {}
    current[section] = payload
    out_path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Paris 2024 NOC medal forecasters.")
    parser.add_argument("--data", default="data/processed/noc_features.parquet")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--sweep-count", type=int, default=12)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    summary = train_medals_pipeline(
        data_path=args.data,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        model_version=args.version,
        offline=args.offline,
        sweep_count=args.sweep_count,
    )
    _update_ml_metrics_json("medals", summary, reports_dir=args.reports_dir)
    print(f"Saved {summary['bundle_path']} and updated reports/ml_metrics.json")


if __name__ == "__main__":
    main()
