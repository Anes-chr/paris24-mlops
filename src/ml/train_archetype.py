"""Train Sport DNA classifier and Paris 2024 Olympian Twin Finder index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.ml.registry import init_wandb_run, load_config, register_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEATURE_COLS = ["age", "height_cm", "weight_kg", "bmi", "ponderal_index", "sex"]
NUMERIC_COLS = ["age", "height_cm", "weight_kg", "bmi", "ponderal_index"]
CATEGORICAL_COLS = ["sex"]
NN_FEATURE_COLS = ["age", "height_cm", "weight_kg", "bmi", "ponderal_index", "sex_num"]


def normalize_sex(series: pd.Series) -> pd.Series:
    """Map sex variants ('M', 'Male', 'F', 'Female') to canonical 'M' / 'F'."""
    s = series.astype(str).str.strip().str.upper()
    out = np.where(s.str.startswith("M"), "M", np.where(s.str.startswith("F"), "F", "Unknown"))
    return pd.Series(out, index=series.index)


def compute_body_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure height_cm > 0, weight_kg > 0, canonical sex, bmi, and ponderal_index."""
    out = df.copy()
    out["height_cm"] = pd.to_numeric(out["height_cm"], errors="coerce")
    out["weight_kg"] = pd.to_numeric(out["weight_kg"], errors="coerce")
    out["age"] = pd.to_numeric(out["age"], errors="coerce")

    out = out[(out["height_cm"] > 0) & (out["weight_kg"] > 0) & (out["age"] > 0)].copy()
    # Filter impossible recording errors while keeping real Olympic extremes.
    out = out[(out["height_cm"] >= 120) & (out["height_cm"] <= 240)]
    out = out[(out["weight_kg"] >= 30) & (out["weight_kg"] <= 220)]

    h_m = out["height_cm"] / 100.0
    out["bmi"] = out["weight_kg"] / (h_m ** 2)
    out["ponderal_index"] = out["weight_kg"] / (h_m ** 3)
    out["sex"] = normalize_sex(out["sex"])
    out = out[out["sex"].isin(["M", "F"])].copy()
    out["sex_num"] = (out["sex"] == "M").astype(float)
    return out


def split_history_and_paris(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split athlete_archetypes into historical train and Paris 2024 holdout test."""
    if "source" in df.columns:
        src = df["source"].astype(str).str.lower()
        is_paris = src.str.contains("paris") | src.str.contains("2024")
    elif "dataset" in df.columns:
        ds = df["dataset"].astype(str).str.lower()
        is_paris = ds.str.contains("paris") | ds.str.contains("2024")
    elif "is_paris2024" in df.columns:
        is_paris = df["is_paris2024"].astype(bool)
    elif "year" in df.columns:
        is_paris = pd.to_numeric(df["year"], errors="coerce") >= 2024
    else:
        raise KeyError("Cannot distinguish history vs Paris 2024 rows in athlete_archetypes.parquet")

    hist_df = df[~is_paris].copy()
    paris_df = df[is_paris].copy()

    # Deduplicate repeated event entries per athlete/year/family in historical data
    # so swimmers entering 8 events are not weighted 8x more than marathon runners.
    dedup_keys = [c for c in ["athlete_id", "id", "code", "name", "year", "sport_family"] if c in hist_df.columns]
    if len(dedup_keys) >= 2:
        hist_df = hist_df.drop_duplicates(subset=dedup_keys).reset_index(drop=True)

    # Deduplicate Paris 2024 rows per athlete for honest evaluation and twin search.
    paris_key = "code" if "code" in paris_df.columns else ("athlete_id" if "athlete_id" in paris_df.columns else None)
    if paris_key is not None:
        paris_df = paris_df.drop_duplicates(subset=[paris_key]).reset_index(drop=True)

    return hist_df, paris_df


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_COLS),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def build_classifier(model_key: str, n_classes: int, random_state: int = 42) -> Pipeline:
    """Create a classification Pipeline for Sport DNA."""
    if model_key == "catboost":
        clf = CatBoostClassifier(
            iterations=450,
            depth=6,
            learning_rate=0.08,
            loss_function="MultiClass",
            auto_class_weights="Balanced",
            random_seed=random_state,
            verbose=0,
            allow_writing_files=False,
            thread_count=4,
        )
        return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("model", clf)])

    if model_key == "lightgbm":
        clf = LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            class_weight="balanced",
            n_estimators=300,
            learning_rate=0.06,
            num_leaves=31,
            max_depth=7,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=random_state,
            verbosity=-1,
            n_jobs=4,
        )
        return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("model", clf)])

    if model_key == "logistic_regression":
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=random_state,
        )
        return Pipeline([("prep", build_preprocessor(scale_numeric=True)), ("model", clf)])

    raise ValueError(f"Unknown classifier key: {model_key}")


def evaluate_multiclass(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute macro F1, top-3 accuracy, log loss, and confusion matrix."""
    preds = np.argmax(proba, axis=1)
    labels = list(range(len(class_names)))
    k = min(3, len(class_names))
    cm = confusion_matrix(y_true, preds, labels=labels)
    report = classification_report(
        y_true,
        preds,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "top3_accuracy": float(top_k_accuracy_score(y_true, proba, k=k, labels=labels)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-15, 1.0), labels=labels)),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "per_class_report": report,
    }


def enrich_paris_twins(paris_df: pd.DataFrame, athletes_path: str | Path) -> pd.DataFrame:
    """Attach athlete profile card fields from athletes.parquet when available."""
    twins = paris_df.copy()
    ath_path = Path(athletes_path)
    if not ath_path.exists():
        return twins

    ath = pd.read_parquet(ath_path)
    join_key = None
    for candidate in ["code", "athlete_id"]:
        if candidate in twins.columns and candidate in ath.columns:
            join_key = candidate
            break
    if join_key is None:
        return twins

    ath_dedup = ath.drop_duplicates(subset=[join_key]).copy()
    extra_cols = [c for c in ath_dedup.columns if c not in twins.columns]
    if extra_cols:
        twins = twins.merge(ath_dedup[[join_key, *extra_cols]], on=join_key, how="left")
    return twins


def compute_family_medal_medians(
    hist_df: pd.DataFrame,
    paris_df: pd.DataFrame,
    class_names: list[str],
) -> dict[str, dict[str, float]]:
    """Compute reference physical medians for each sport family (medalists preferred)."""
    medians: dict[str, dict[str, float]] = {}
    medal_col = None
    for cand in ["is_medallist", "is_medalist", "won_medal", "n_medals", "medal"]:
        if cand in paris_df.columns:
            medal_col = cand
            break

    hist_medal_col = None
    for cand in ["is_medallist", "is_medalist", "won_medal", "n_medals", "medal"]:
        if cand in hist_df.columns:
            hist_medal_col = cand
            break

    def _medalist_mask(frame: pd.DataFrame, col: str | None) -> pd.Series:
        if col is None:
            return pd.Series(False, index=frame.index)
        if col == "medal":
            return frame[col].notna() & (frame[col].astype(str).str.strip() != "") & (frame[col].astype(str).str.lower() != "none")
        if col == "n_medals":
            return pd.to_numeric(frame[col], errors="coerce").fillna(0) > 0
        return frame[col].astype(bool)

    paris_med_mask = _medalist_mask(paris_df, medal_col)
    hist_med_mask = _medalist_mask(hist_df, hist_medal_col)

    for fam in class_names:
        sub_p_med = paris_df[(paris_df["sport_family"] == fam) & paris_med_mask]
        sub_h_med = hist_df[(hist_df["sport_family"] == fam) & hist_med_mask]
        sub_p_all = paris_df[paris_df["sport_family"] == fam]
        sub_h_all = hist_df[hist_df["sport_family"] == fam]

        if len(sub_p_med) >= 5:
            ref = sub_p_med
        elif len(sub_h_med) >= 20:
            ref = sub_h_med
        elif len(sub_p_all) >= 5:
            ref = sub_p_all
        else:
            ref = sub_h_all

        medians[fam] = {col: float(ref[col].median()) for col in NUMERIC_COLS}
    return medians


def save_confusion_matrix_plot(
    cm: list[list[int]],
    class_names: list[str],
    out_path: str | Path,
    title: str = "Sport DNA Confusion Matrix (Paris 2024 Holdout)",
) -> str:
    """Save a normalized confusion matrix heatmap for W&B and reporting."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=float)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm = arr / row_sums

    fig, ax = plt.subplots(figsize=(9, 7.5))
    fig.patch.set_facecolor("#F7F6F2")
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=8.5, color="#172033")
    ax.set_yticklabels(class_names, fontsize=8.5, color="#172033")
    ax.set_xlabel("Predicted Sport Family", color="#172033")
    ax.set_ylabel("Actual Sport Family", color="#172033")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color="#172033", pad=10)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = norm[i, j]
            text_color = "#FFFFFF" if val >= 0.55 else "#172033"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=text_color)

    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="#F7F6F2")
    plt.close(fig)
    return str(out)


def train_archetype_pipeline(
    data_path: str | Path = "data/processed/athlete_archetypes.parquet",
    athletes_path: str | Path = "data/processed/athletes.parquet",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    config_path: str | Path = "configs/config.yaml",
    model_version: str = "v1",
    offline: bool = False,
    holdout_year: int = 2016,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Sport DNA classifiers with a full-class temporal holdout and Paris 2024 sanity check."""
    cfg = load_config(config_path)
    wandb_project = cfg["wandb"]["project"]
    wandb_entity = cfg["wandb"].get("entity")

    df = pd.read_parquet(data_path)
    if "sport_family" not in df.columns:
        raise KeyError(f"Expected 'sport_family' column in {data_path}")

    df = df.dropna(subset=["sport_family"]).copy()
    df["sport_family"] = df["sport_family"].astype(str)

    hist_raw, paris_raw = split_history_and_paris(df)
    hist_df = compute_body_ratios(hist_raw)
    paris_df = compute_body_ratios(paris_raw)

    # Check how many sport families actually exist in Paris 2024 reported H/W data.
    paris_families = sorted(paris_df["sport_family"].unique().tolist())
    hist_families = sorted(hist_df["sport_family"].unique().tolist())
    use_temporal_holdout = len(paris_families) < len(hist_families)

    if use_temporal_holdout:
        eval_year = holdout_year if (hist_df["year"] == holdout_year).any() else int(hist_df["year"].max())
        train_df = hist_df[hist_df["year"] < eval_year].reset_index(drop=True)
        test_df = hist_df[hist_df["year"] == eval_year].reset_index(drop=True)
        shared_families = sorted(set(train_df["sport_family"].unique()) & set(test_df["sport_family"].unique()))
        train_df = train_df[train_df["sport_family"].isin(shared_families)].reset_index(drop=True)
        test_df = test_df[test_df["sport_family"].isin(shared_families)].reset_index(drop=True)
        eval_split_name = f"Rio {eval_year} temporal holdout"
        paris_note = (
            f"Paris 2024 dataset reports non-zero height and weight for {len(paris_df)} athletes, "
            f"all in {paris_families}. Multi-class evaluation uses {eval_split_name} "
            f"({len(shared_families)} sport families); Paris 2024 is reported as an external sanity check."
        )
    else:
        shared_families = sorted(set(hist_df["sport_family"].unique()) & set(paris_df["sport_family"].unique()))
        train_df = hist_df[hist_df["sport_family"].isin(shared_families)].reset_index(drop=True)
        test_df = paris_df[paris_df["sport_family"].isin(shared_families)].reset_index(drop=True)
        eval_split_name = "Paris 2024 holdout"
        paris_note = "Paris 2024 covers all sport families."

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["sport_family"])
    y_test = le.transform(test_df["sport_family"])
    class_names = [str(c) for c in le.classes_]

    X_train = train_df[FEATURE_COLS].copy()
    X_test = test_df[FEATURE_COLS].copy()

    print(
        f"Sport DNA split | train={len(X_train)} | {eval_split_name}={len(X_test)} | "
        f"paris2024_sanity={len(paris_df)} ({paris_families}) | classes={len(class_names)}"
    )
    print("Classes:", class_names)

    model_specs = [
        ("catboost", "CatBoostClassifier"),
        ("lightgbm", "LGBMClassifier"),
        ("logistic_regression", "LogisticRegression"),
    ]

    # Select winner via 3-fold stratified CV on training data (no holdout peeking).
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    cv_sample_idx = np.arange(len(X_train))
    if len(X_train) > 40000:
        rng = np.random.default_rng(random_state)
        cv_sample_idx = np.sort(rng.choice(len(X_train), size=40000, replace=False))
    X_cv = X_train.iloc[cv_sample_idx]
    y_cv = y_train[cv_sample_idx]

    benchmark_results: list[dict[str, Any]] = []
    eval_details: dict[str, dict[str, Any]] = {}

    for model_key, display_name in model_specs:
        cv_f1s: list[float] = []
        for f_idx, (tr_i, va_i) in enumerate(skf.split(X_cv, y_cv)):
            cv_pipe = build_classifier(model_key, n_classes=len(class_names), random_state=random_state + f_idx)
            cv_pipe.fit(X_cv.iloc[tr_i], y_cv[tr_i])
            preds_va = cv_pipe.predict(X_cv.iloc[va_i])
            cv_f1s.append(float(f1_score(y_cv[va_i], preds_va, average="macro", zero_division=0)))
        hist_cv_macro_f1 = float(np.mean(cv_f1s))

        pipe = build_classifier(model_key, n_classes=len(class_names), random_state=random_state)
        pipe.fit(X_train, y_train)
        proba_test = pipe.predict_proba(X_test)
        test_metrics = evaluate_multiclass(y_test, proba_test, class_names)
        eval_details[display_name] = test_metrics

        row = {
            "model_key": model_key,
            "model_name": display_name,
            "hist_cv_macro_f1": hist_cv_macro_f1,
            "macro_f1": test_metrics["macro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
            "accuracy": test_metrics["accuracy"],
            "top3_accuracy": test_metrics["top3_accuracy"],
            "log_loss": test_metrics["log_loss"],
        }
        benchmark_results.append(row)
        print(
            f"  {display_name:22s} cv_f1={hist_cv_macro_f1:.3f} | "
            f"holdout_macro_f1={test_metrics['macro_f1']:.3f} "
            f"top3={test_metrics['top3_accuracy']:.3f} "
            f"log_loss={test_metrics['log_loss']:.3f}"
        )

        run = init_wandb_run(
            project=wandb_project,
            name=f"archetype-{model_key}-{model_version}",
            job_type="archetype_benchmark",
            config={
                "model_key": model_key,
                "model_name": display_name,
                "features": FEATURE_COLS,
                "eval_split": eval_split_name,
                "n_train": len(X_train),
                "n_test": len(X_test),
            },
            tags=["archetype", "benchmark", model_version],
            offline=offline,
            entity=wandb_entity,
        )
        try:
            run.log(row)
        finally:
            run.finish()

    # Winner chosen strictly by training CV macro F1 (no holdout test peeking).
    benchmark_results.sort(key=lambda r: r["hist_cv_macro_f1"], reverse=True)
    winner = benchmark_results[0]
    winner_name = winner["model_name"]
    winner_key = winner["model_key"]
    winner_eval = eval_details[winner_name]

    # Refit winning architecture on all historical athletes through 2016 for deployment
    # (still zero Paris 2024 data in training).
    full_hist_df = hist_df[hist_df["sport_family"].isin(shared_families)].reset_index(drop=True)
    y_full_hist = le.transform(full_hist_df["sport_family"])
    winner_model = build_classifier(winner_key, n_classes=len(class_names), random_state=random_state)
    winner_model.fit(full_hist_df[FEATURE_COLS], y_full_hist)

    # Separate Paris 2024 external sanity check (all reported H/W athletes).
    paris_check_df = paris_df[paris_df["sport_family"].isin(shared_families)].reset_index(drop=True)
    paris_sanity: dict[str, Any] = {"n_samples": int(len(paris_check_df)), "families": paris_families, "note": paris_note}
    if len(paris_check_df) > 0:
        y_paris = le.transform(paris_check_df["sport_family"])
        proba_paris = winner_model.predict_proba(paris_check_df[FEATURE_COLS])
        preds_paris = np.argmax(proba_paris, axis=1)
        labels_all = list(range(len(class_names)))
        top3_paris = float(top_k_accuracy_score(y_paris, proba_paris, k=min(3, len(class_names)), labels=labels_all))
        top1_paris = float(accuracy_score(y_paris, preds_paris))
        mean_true_prob = float(np.mean(proba_paris[np.arange(len(y_paris)), y_paris]))
        paris_sanity.update(
            {
                "top1_accuracy": top1_paris,
                "top3_accuracy": top3_paris,
                "mean_true_class_prob": mean_true_prob,
            }
        )
        print(
            f"Paris 2024 external sanity check (n={len(paris_check_df)}, {paris_families}): "
            f"top1={top1_paris:.3f} | top3={top3_paris:.3f} | mean_p={mean_true_prob:.3f}"
        )

    winner_metrics = {
        "eval_split": eval_split_name,
        "hist_cv_macro_f1": winner["hist_cv_macro_f1"],
        "macro_f1": winner_eval["macro_f1"],
        "weighted_f1": winner_eval["weighted_f1"],
        "accuracy": winner_eval["accuracy"],
        "top3_accuracy": winner_eval["top3_accuracy"],
        "log_loss": winner_eval["log_loss"],
        "confusion_matrix": winner_eval["confusion_matrix"],
        "class_names": class_names,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_full_hist_refit": int(len(full_hist_df)),
        "n_classes": int(len(class_names)),
        "paris2024_sanity": paris_sanity,
    }
    print(
        f"Winner (by hist CV macro_f1): {winner_name} | "
        f"{eval_split_name} macro_f1={winner_metrics['macro_f1']:.3f} | top3={winner_metrics['top3_accuracy']:.3f}"
    )

    # Build standardized NearestNeighbors index over real Paris 2024 athletes with reported H/W.
    paris_twins_df = enrich_paris_twins(paris_df, athletes_path).reset_index(drop=True)
    nn_scaler = StandardScaler()
    nn_matrix = nn_scaler.fit_transform(paris_twins_df[NN_FEATURE_COLS].to_numpy(dtype=float))
    nn_index = NearestNeighbors(n_neighbors=min(3, len(paris_twins_df)), metric="euclidean")
    nn_index.fit(nn_matrix)

    family_medal_medians = compute_family_medal_medians(full_hist_df, paris_twins_df, class_names)

    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    cm_path = save_confusion_matrix_plot(
        winner_eval["confusion_matrix"],
        class_names,
        reports_path / "archetype_confusion_matrix.png",
        title=f"Sport DNA Confusion Matrix ({winner_name}, {eval_split_name})",
    )

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    bundle_path = models_path / "archetype_bundle.joblib"

    bundle = {
        "model_name": winner_name,
        "model_key": winner_key,
        "model_version": model_version,
        "model": winner_model,
        "label_encoder": le,
        "feature_cols": FEATURE_COLS,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "nn_feature_cols": NN_FEATURE_COLS,
        "class_names": class_names,
        "metrics": winner_metrics,
        "benchmark_results": benchmark_results,
        "nn_scaler": nn_scaler,
        "nn_index": nn_index,
        "paris_twins_df": paris_twins_df,
        "twins_scope_note": paris_note,
        "family_medal_medians": family_medal_medians,
        "confusion_matrix_path": str(Path("reports") / "archetype_confusion_matrix.png"),
    }
    joblib.dump(bundle, bundle_path)

    final_run = init_wandb_run(
        project=wandb_project,
        name=f"archetype-production-{model_version}",
        job_type="train_archetype_production",
        config={
            "winner_name": winner_name,
            "feature_cols": FEATURE_COLS,
            "nn_feature_cols": NN_FEATURE_COLS,
            "eval_split": eval_split_name,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_full_hist_refit": int(len(full_hist_df)),
            "n_twins": int(len(paris_twins_df)),
            "paris2024_families": paris_families,
        },
        tags=["archetype", "production", model_version],
        offline=offline,
        entity=wandb_entity,
    )
    wandb_url = None
    artifact_name = f"paris24-archetype-model:{model_version}"
    try:
        import wandb

        log_payload: dict[str, Any] = {
            "hist_cv_macro_f1": winner_metrics["hist_cv_macro_f1"],
            "macro_f1": winner_metrics["macro_f1"],
            "weighted_f1": winner_metrics["weighted_f1"],
            "accuracy": winner_metrics["accuracy"],
            "top3_accuracy": winner_metrics["top3_accuracy"],
            "log_loss": winner_metrics["log_loss"],
            "n_train": winner_metrics["n_train"],
            "n_test": winner_metrics["n_test"],
        }
        if "top1_accuracy" in paris_sanity:
            log_payload["paris2024_sanity_top1"] = paris_sanity["top1_accuracy"]
            log_payload["paris2024_sanity_top3"] = paris_sanity["top3_accuracy"]
        final_run.log(log_payload)
        tcols = ["model_name", "hist_cv_macro_f1", "macro_f1", "top3_accuracy", "log_loss", "accuracy"]
        final_run.log(
            {
                "archetype_benchmark_table": wandb.Table(
                    columns=tcols,
                    data=[[r[c] for c in tcols] for r in benchmark_results],
                )
            }
        )
        if Path(cm_path).exists():
            final_run.log({"archetype_confusion_matrix": wandb.Image(cm_path)})

        logged_art = register_model_artifact(
            final_run,
            artifact_name="paris24-archetype-model",
            artifact_path=bundle_path,
            metadata={
                "model_name": winner_name,
                "version": model_version,
                "eval_split": eval_split_name,
                "macro_f1": winner_metrics["macro_f1"],
                "top3_accuracy": winner_metrics["top3_accuracy"],
                "log_loss": winner_metrics["log_loss"],
                "paris2024_sanity_top3": paris_sanity.get("top3_accuracy"),
            },
            aliases=["production", model_version],
            description="Sport DNA multiclass classifier and Paris 2024 NearestNeighbors twin index.",
        )
        artifact_name = f"{logged_art.name}"
        wandb_url = getattr(final_run, "url", None)
    finally:
        final_run.finish()

    bundle["wandb_url"] = wandb_url
    joblib.dump(bundle, bundle_path)

    return {
        "model_name": winner_name,
        "model_version": model_version,
        "bundle_path": str(bundle_path),
        "metrics": {k: v for k, v in winner_metrics.items() if k != "confusion_matrix"},
        "benchmark_results": benchmark_results,
        "class_names": class_names,
        "n_twins": int(len(paris_twins_df)),
        "nn_feature_cols": NN_FEATURE_COLS,
        "twins_scope_note": paris_note,
        "wandb_url": wandb_url,
        "artifact_name": artifact_name,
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
    parser = argparse.ArgumentParser(description="Train Sport DNA classifier and Twin Finder index.")
    parser.add_argument("--data", default="data/processed/athlete_archetypes.parquet")
    parser.add_argument("--athletes", default="data/processed/athletes.parquet")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    summary = train_archetype_pipeline(
        data_path=args.data,
        athletes_path=args.athletes,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        model_version=args.version,
        offline=args.offline,
    )
    _update_ml_metrics_json("archetype", summary, reports_dir=args.reports_dir)
    print(f"Saved {summary['bundle_path']} and updated reports/ml_metrics.json")


if __name__ == "__main__":
    main()
