"""Unsupervised NOC delegation archetype clustering with silhouette-selected KMeans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.ml.registry import init_wandb_run, load_config, register_model_artifact

DEFAULT_CLUSTER_COUNT_COLS = [
    "n_athletes",
    "n_events_entered",
    "n_disciplines",
    "hist_medals_last3_avg",
    "hist_events_avg",
]

DEFAULT_CLUSTER_RATIO_COLS = [
    "female_share",
    "mean_age",
    "coach_athlete_ratio",
    "hist_gold_share",
    "hist_appearances",
]


def select_cluster_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Select structural delegation features (no Paris 2024 medal target leakage)."""
    count_cols = [c for c in DEFAULT_CLUSTER_COUNT_COLS if c in df.columns]
    ratio_cols = [c for c in DEFAULT_CLUSTER_RATIO_COLS if c in df.columns]
    return count_cols, ratio_cols


def build_cluster_scaler(count_cols: list[str], ratio_cols: list[str]) -> Pipeline:
    """Scale count columns via log1p+zscore so giant NOCs do not collapse into singletons."""
    transformers: list[tuple[str, Any, list[str]]] = []
    if count_cols:
        count_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(np.log1p, validate=False)),
            ]
        )
        transformers.append(("counts", count_pipe, count_cols))
    if ratio_cols:
        transformers.append(("ratios", SimpleImputer(strategy="median"), ratio_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("prep", ct), ("scale", StandardScaler())])


def name_clusters_from_centroids(
    df_with_labels: pd.DataFrame,
    cluster_col: str = "cluster",
) -> dict[int, str]:
    """Generate factual, unique names from actual cluster centroid statistics."""
    k_ids = sorted(df_with_labels[cluster_col].unique().tolist())
    stats_rows: list[dict[str, float]] = []
    for cid in k_ids:
        sub = df_with_labels[df_with_labels[cluster_col] == cid]
        row = {
            "cluster": int(cid),
            "n_nocs": float(len(sub)),
            "med_athletes": float(sub["n_athletes"].median()) if "n_athletes" in sub.columns else 0.0,
            "med_disc": float(sub["n_disciplines"].median()) if "n_disciplines" in sub.columns else 0.0,
            "med_hist_medals": float(sub["hist_medals_last3_avg"].median()) if "hist_medals_last3_avg" in sub.columns else 0.0,
            "med_female": float(sub["female_share"].median()) if "female_share" in sub.columns else 0.5,
            "med_events_per_ath": float(
                (sub["n_events_entered"] / np.maximum(sub["n_athletes"], 1.0)).median()
            )
            if {"n_events_entered", "n_athletes"}.issubset(sub.columns)
            else 1.0,
        }
        stats_rows.append(row)

    stats = pd.DataFrame(stats_rows).sort_values(
        ["med_athletes", "med_hist_medals", "med_disc"],
        ascending=True,
    ).reset_index(drop=True)

    n = len(stats)
    size_tiers: list[str]
    if n == 3:
        size_tiers = ["Small Delegations", "Mid-Size Delegations", "Multi-Sport Powers"]
    elif n == 4:
        size_tiers = ["Micro Delegations", "Focused Squads", "Developing Contenders", "Multi-Sport Powers"]
    elif n == 5:
        size_tiers = [
            "Micro Delegations",
            "Small Specialist Squads",
            "Mid-Size Teams",
            "Broad Contenders",
            "Multi-Sport Powers",
        ]
    else:
        size_tiers = [f"Tier {i + 1} Delegations" for i in range(n)]

    names: dict[int, str] = {}
    used: set[str] = set()
    for idx, r in stats.iterrows():
        cid = int(r["cluster"])
        base = size_tiers[idx]
        # Add one crisp factual descriptor based on actual centroid stats.
        med_ath = r["med_athletes"]
        med_hist = r["med_hist_medals"]
        med_disc = r["med_disc"]
        if med_hist >= 8.0:
            detail = f"median {med_ath:.0f} athletes, {med_hist:.1f} hist medals"
        elif med_disc >= 1.0:
            detail = f"median {med_ath:.0f} athletes, {med_disc:.0f} sports"
        else:
            detail = f"median {med_ath:.0f} athletes"

        label = f"{base} ({detail})"
        if label in used:
            label = f"{base} (C{cid}: {detail})"
        used.add(label)
        names[cid] = label

    return names


def cluster_nocs_pipeline(
    data_path: str | Path = "data/processed/noc_features.parquet",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    config_path: str | Path = "configs/config.yaml",
    model_version: str = "v1",
    offline: bool = False,
    k_range: tuple[int, ...] = (3, 4, 5, 6),
    random_state: int = 42,
) -> dict[str, Any]:
    """Run silhouette-selected KMeans clustering and 2D PCA on NOC delegations."""
    cfg = load_config(config_path)
    wandb_project = cfg["wandb"]["project"]
    wandb_entity = cfg["wandb"].get("entity")

    df = pd.read_parquet(data_path).reset_index(drop=True)
    count_cols, ratio_cols = select_cluster_columns(df)
    feature_cols = count_cols + ratio_cols
    if len(feature_cols) < 3:
        raise ValueError(f"Insufficient clustering columns found in {data_path}: {feature_cols}")

    scaler = build_cluster_scaler(count_cols, ratio_cols)
    X_scaled = scaler.fit_transform(df[feature_cols])

    sil_scores: dict[int, float] = {}
    km_models: dict[int, KMeans] = {}
    for k in k_range:
        if k >= len(df):
            continue
        km = KMeans(n_clusters=k, n_init=25, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        score = float(silhouette_score(X_scaled, labels))
        sil_scores[int(k)] = score
        km_models[int(k)] = km
        print(f"  KMeans k={k}: silhouette={score:.4f}")

    best_k = max(sil_scores, key=lambda k: sil_scores[k])
    best_sil = sil_scores[best_k]
    best_km = km_models[best_k]
    labels = best_km.labels_.astype(int)

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)

    keep_meta = [c for c in ["country_code", "country", "iso3", "continent", "total_medals", "gold_medals", "is_host"] if c in df.columns]
    noc_clusters_df = df[list(dict.fromkeys(keep_meta + feature_cols))].copy()
    noc_clusters_df["cluster"] = labels
    noc_clusters_df["pca_1"] = coords[:, 0]
    noc_clusters_df["pca_2"] = coords[:, 1]

    cluster_names = name_clusters_from_centroids(noc_clusters_df, cluster_col="cluster")
    noc_clusters_df["cluster_name"] = noc_clusters_df["cluster"].map(cluster_names)

    summary_rows: list[dict[str, Any]] = []
    for cid in sorted(cluster_names):
        sub = noc_clusters_df[noc_clusters_df["cluster"] == cid]
        row: dict[str, Any] = {
            "cluster": int(cid),
            "cluster_name": cluster_names[cid],
            "n_nocs": int(len(sub)),
        }
        for col in ["n_athletes", "n_disciplines", "n_events_entered", "female_share", "hist_medals_last3_avg", "total_medals"]:
            if col in sub.columns:
                row[f"median_{col}"] = float(sub[col].median())
        if "country_code" in sub.columns:
            sort_col = "n_athletes" if "n_athletes" in sub.columns else feature_cols[0]
            examples = sub.sort_values(sort_col, ascending=False)["country_code"].head(5).astype(str).tolist()
            row["example_nocs"] = ", ".join(examples)
        summary_rows.append(row)
    cluster_summary_df = pd.DataFrame(summary_rows)

    print(f"Selected k={best_k} (silhouette={best_sil:.4f}) | PCA var={pca.explained_variance_ratio_.sum():.3f}")
    for cid, cname in cluster_names.items():
        cnt = int((noc_clusters_df["cluster"] == cid).sum())
        print(f"  Cluster {cid} (n={cnt}): {cname}")

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    bundle_path = models_path / "clusters_bundle.joblib"

    bundle = {
        "k": int(best_k),
        "silhouette": float(best_sil),
        "silhouette_scores": sil_scores,
        "scaler": scaler,
        "pca": pca,
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "kmeans": best_km,
        "cluster_names": cluster_names,
        "cluster_feature_cols": feature_cols,
        "noc_clusters_df": noc_clusters_df,
        "cluster_summary_df": cluster_summary_df,
        "model_version": model_version,
    }
    joblib.dump(bundle, bundle_path)

    run = init_wandb_run(
        project=wandb_project,
        name=f"clusters-nocs-{model_version}",
        job_type="cluster_nocs",
        config={"k_range": list(k_range), "best_k": int(best_k), "feature_cols": feature_cols},
        tags=["clusters", "unsupervised", model_version],
        offline=offline,
        entity=wandb_entity,
    )
    wandb_url = None
    artifact_name = f"paris24-noc-clusters:{model_version}"
    try:
        import wandb

        run.log(
            {
                "best_k": int(best_k),
                "silhouette": float(best_sil),
                "pca_var_pc1": float(pca.explained_variance_ratio_[0]),
                "pca_var_pc2": float(pca.explained_variance_ratio_[1]),
                "pca_var_total": float(pca.explained_variance_ratio_.sum()),
                **{f"silhouette_k{k}": v for k, v in sil_scores.items()},
            }
        )
        run.log(
            {
                "noc_cluster_summary": wandb.Table(
                    columns=list(cluster_summary_df.columns),
                    data=cluster_summary_df.values.tolist(),
                )
            }
        )
        logged_art = register_model_artifact(
            run,
            artifact_name="paris24-noc-clusters",
            artifact_path=bundle_path,
            metadata={"best_k": int(best_k), "silhouette": float(best_sil), "version": model_version},
            aliases=["production", model_version],
            description="KMeans + PCA NOC delegation archetype clustering bundle.",
        )
        artifact_name = f"{logged_art.name}"
        wandb_url = getattr(run, "url", None)
    finally:
        run.finish()

    bundle["wandb_url"] = wandb_url
    joblib.dump(bundle, bundle_path)

    return {
        "k": int(best_k),
        "silhouette": float(best_sil),
        "silhouette_scores": {str(k): v for k, v in sil_scores.items()},
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "cluster_names": {str(k): v for k, v in cluster_names.items()},
        "cluster_sizes": {str(r["cluster"]): int(r["n_nocs"]) for r in summary_rows},
        "feature_cols": feature_cols,
        "bundle_path": str(bundle_path),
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
    parser = argparse.ArgumentParser(description="Cluster Paris 2024 NOC delegations.")
    parser.add_argument("--data", default="data/processed/noc_features.parquet")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    summary = cluster_nocs_pipeline(
        data_path=args.data,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        model_version=args.version,
        offline=args.offline,
    )
    _update_ml_metrics_json("clusters", summary, reports_dir=args.reports_dir)
    print(f"Saved {summary['bundle_path']} and updated reports/ml_metrics.json")


if __name__ == "__main__":
    main()
