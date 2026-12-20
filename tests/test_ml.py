"""ML bundle, prediction interval, promotion gate, and clustering tests."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.ml.registry import evaluate_promotion_gate
from src.ml.train_medals import predict_with_interval


def test_medals_bundle_loads_and_intervals_valid(
    models_dir: Path, noc_features_df: pd.DataFrame
) -> None:
    path = models_dir / "medals_bundle.joblib"
    assert path.exists(), f"Missing medals bundle: {path}"
    bundle = joblib.load(path)

    required_keys = {
        "model_name",
        "model_version",
        "model",
        "q05_model",
        "q95_model",
        "feature_cols",
        "reference_stats",
        "reference_df",
        "metrics",
        "benchmark_results",
        "overperformance_df",
        "noc_table_lookup",
    }
    missing = required_keys - set(bundle.keys())
    assert not missing, f"Missing keys in medals_bundle: {sorted(missing)}"

    feat_cols = bundle["feature_cols"]
    sample = noc_features_df[feat_cols].head(25).copy()

    preds = predict_with_interval(bundle, sample)
    q05, q50, q95 = preds["q05"], preds["q50"], preds["q95"]

    assert (q50 >= 0).all()
    assert (q05 >= 0).all()
    assert (q05 <= q50).all()
    assert (q50 <= q95).all()
    assert np.isfinite(q50).all()

    over_df = bundle["overperformance_df"]
    assert isinstance(over_df, pd.DataFrame) and len(over_df) > 0
    if {"q05", "predicted_medals", "q95"}.issubset(over_df.columns):
        assert (over_df["q05"] >= 0).all()
        assert (over_df["q05"] <= over_df["predicted_medals"] + 1e-6).all()
        assert (over_df["predicted_medals"] <= over_df["q95"] + 1e-6).all()


def test_evaluate_promotion_gate_pass_and_fail() -> None:
    passed = evaluate_promotion_gate(
        candidate_metrics={"cv_mae": 1.8},
        prod_metrics={"cv_mae": 2.1},
        primary="cv_mae",
        lower_is_better=True,
    )
    failed = evaluate_promotion_gate(
        candidate_metrics={"cv_mae": 2.5},
        prod_metrics={"cv_mae": 2.1},
        primary="cv_mae",
        lower_is_better=True,
    )
    assert passed["promote"] is True
    assert failed["promote"] is False

    passed_high = evaluate_promotion_gate(
        candidate_metrics={"macro_f1": 0.72},
        prod_metrics={"macro_f1": 0.65},
        primary="macro_f1",
        lower_is_better=False,
    )
    failed_high = evaluate_promotion_gate(
        candidate_metrics={"macro_f1": 0.60},
        prod_metrics={"macro_f1": 0.65},
        primary="macro_f1",
        lower_is_better=False,
    )
    assert passed_high["promote"] is True
    assert failed_high["promote"] is False


def test_archetype_bundle_top3_probs(models_dir: Path) -> None:
    path = models_dir / "archetype_bundle.joblib"
    assert path.exists(), f"Missing archetype bundle: {path}"
    bundle = joblib.load(path)

    required_keys = {
        "model_name",
        "model_version",
        "model",
        "label_encoder",
        "feature_cols",
        "metrics",
        "nn_scaler",
        "nn_index",
        "paris_twins_df",
        "family_medal_medians",
    }
    missing = required_keys - set(bundle.keys())
    assert not missing, f"Missing keys in archetype_bundle: {sorted(missing)}"

    twins_df = bundle["paris_twins_df"]
    assert isinstance(twins_df, pd.DataFrame) and len(twins_df) >= 3

    sample = pd.DataFrame(
        [
            {
                "age": 24.0,
                "height_cm": 182.0,
                "weight_kg": 75.0,
                "bmi": 75.0 / (1.82**2),
                "ponderal_index": 75.0 / (1.82**3),
                "sex": "M",
            },
            {
                "age": 21.0,
                "height_cm": 165.0,
                "weight_kg": 58.0,
                "bmi": 58.0 / (1.65**2),
                "ponderal_index": 58.0 / (1.65**3),
                "sex": "F",
            },
        ]
    )[bundle["feature_cols"]]

    probs = np.asarray(bundle["model"].predict_proba(sample), dtype=float)
    classes = list(bundle["label_encoder"].classes_)
    assert probs.shape == (2, len(classes))
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    for row in probs:
        top3_idx = np.argsort(row)[::-1][:3]
        top3_sum = float(row[top3_idx].sum())
        assert top3_sum <= 1.0 + 1e-6
        top3_labels = [classes[i] for i in top3_idx]
        assert all(label in classes for label in top3_labels)


def test_clusters_bundle_valid(models_dir: Path) -> None:
    path = models_dir / "clusters_bundle.joblib"
    assert path.exists(), f"Missing clusters bundle: {path}"
    bundle = joblib.load(path)

    required_keys = {
        "k",
        "silhouette",
        "scaler",
        "pca",
        "kmeans",
        "cluster_names",
        "noc_clusters_df",
    }
    missing = required_keys - set(bundle.keys())
    assert not missing, f"Missing keys in clusters_bundle: {sorted(missing)}"

    assert int(bundle["k"]) >= 3
    assert float(bundle["silhouette"]) > 0.0
    assert len(bundle["cluster_names"]) == int(bundle["k"])
    assert isinstance(bundle["noc_clusters_df"], pd.DataFrame)
    assert len(bundle["noc_clusters_df"]) > 0
