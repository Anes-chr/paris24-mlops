"""Data drift monitoring (PSI and KS-test) tests."""

import numpy as np
import pandas as pd

from src.monitoring.drift import compute_drift_report


def test_psi_zero_on_identical_distributions() -> None:
    rng = np.random.default_rng(42)
    ref = pd.DataFrame(
        {
            "n_athletes": rng.normal(50, 15, 200),
            "mean_age": rng.normal(26, 2.5, 200),
        }
    )
    report = compute_drift_report(ref, ref.copy(), ["n_athletes", "mean_age"])

    assert report["overall_status"] == "healthy"
    assert report["drifted_features"] == []
    assert report["max_psi"] < 1e-3
    for feat in report["features"]:
        assert feat["psi"] < 1e-3
        assert feat["ks_pvalue"] > 0.99
        assert feat["status"] == "healthy"


def test_psi_and_ks_detect_shifted_distribution() -> None:
    rng = np.random.default_rng(7)
    ref = pd.DataFrame(
        {
            "n_athletes": rng.normal(40, 10, 300),
            "n_events_entered": rng.normal(35, 8, 300),
        }
    )
    cur = pd.DataFrame(
        {
            "n_athletes": rng.normal(95, 10, 300),
            "n_events_entered": rng.normal(35, 8, 300),
        }
    )
    report = compute_drift_report(
        ref, cur, ["n_athletes", "n_events_entered"], psi_warn=0.15, psi_alert=0.25
    )

    assert report["overall_status"] == "drifted"
    assert "n_athletes" in report["drifted_features"]
    assert report["max_psi"] > 0.25

    by_name = {f["feature"]: f for f in report["features"]}
    assert by_name["n_athletes"]["psi"] > 0.25
    assert by_name["n_athletes"]["ks_pvalue"] < 1e-5
    assert by_name["n_athletes"]["status"] == "drifted"
    assert by_name["n_events_entered"]["status"] == "healthy"


def test_zero_variance_column_does_not_crash() -> None:
    ref = pd.DataFrame({"const_col": np.ones(50), "normal_col": np.linspace(0, 10, 50)})
    cur = pd.DataFrame({"const_col": np.ones(50), "normal_col": np.linspace(0, 10, 50)})
    report = compute_drift_report(ref, cur, ["const_col", "normal_col"])

    assert report["overall_status"] in {"healthy", "warning", "drifted"}
    by_name = {f["feature"]: f for f in report["features"]}
    assert np.isfinite(by_name["const_col"]["psi"])
    assert by_name["const_col"]["psi"] < 1e-2
