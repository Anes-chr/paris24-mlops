from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def _clean_numeric(series: pd.Series) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return vals[np.isfinite(vals)]


def _compute_feature_drift(
    ref_vals: np.ndarray,
    cur_vals: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> tuple[float, float, float]:
    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0, 0.0, 1.0

    ref_min = float(np.min(ref_vals))
    ref_max = float(np.max(ref_vals))

    if ref_min == ref_max:
        cur_eq = int(np.sum(cur_vals == ref_min))
        cur_neq = len(cur_vals) - cur_eq
        if cur_neq == 0:
            return 0.0, 0.0, 1.0
        ref_counts = np.array([len(ref_vals), 0], dtype=float)
        cur_counts = np.array([cur_eq, cur_neq], dtype=float)
    else:
        quantiles = np.linspace(0.0, 1.0, max(2, n_bins) + 1)
        edges = np.unique(np.quantile(ref_vals, quantiles))
        if len(edges) < 2:
            cur_eq = int(np.sum(cur_vals == ref_vals[0]))
            cur_neq = len(cur_vals) - cur_eq
            if cur_neq == 0:
                return 0.0, 0.0, 1.0
            ref_counts = np.array([len(ref_vals), 0], dtype=float)
            cur_counts = np.array([cur_eq, cur_neq], dtype=float)
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
            ref_counts, _ = np.histogram(ref_vals, bins=edges)
            cur_counts, _ = np.histogram(cur_vals, bins=edges)
            ref_counts = ref_counts.astype(float)
            cur_counts = cur_counts.astype(float)

    ref_props = (ref_counts / ref_counts.sum()) + eps
    ref_props = ref_props / ref_props.sum()
    cur_props = (cur_counts / cur_counts.sum()) + eps
    cur_props = cur_props / cur_props.sum()

    psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    if psi < 0.0 and abs(psi) < 1e-12:
        psi = 0.0

    ks_result = ks_2samp(ref_vals, cur_vals)
    return psi, float(ks_result.statistic), float(ks_result.pvalue)


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_cols: list[str],
    psi_warn: float = 0.15,
    psi_alert: float = 0.25,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> dict:
    """Compute per-feature PSI and two-sample KS drift statistics."""
    features: list[dict] = []
    drifted_features: list[str] = []
    has_warning = False

    for col in feature_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            features.append(
                {
                    "feature": col,
                    "psi": 0.0,
                    "ks_stat": 0.0,
                    "ks_pvalue": 1.0,
                    "status": "healthy",
                }
            )
            continue

        ref_vals = _clean_numeric(reference_df[col])
        cur_vals = _clean_numeric(current_df[col])
        psi, ks_stat, ks_pvalue = _compute_feature_drift(
            ref_vals, cur_vals, n_bins=n_bins, eps=eps
        )

        if psi >= psi_alert:
            status = "drifted"
            drifted_features.append(col)
        elif psi >= psi_warn:
            status = "warning"
            has_warning = True
        else:
            status = "healthy"

        features.append(
            {
                "feature": col,
                "psi": round(psi, 6),
                "ks_stat": round(ks_stat, 6),
                "ks_pvalue": round(ks_pvalue, 6),
                "status": status,
            }
        )

    if drifted_features:
        overall_status = "drifted"
    elif has_warning:
        overall_status = "warning"
    else:
        overall_status = "healthy"

    max_psi = max((entry["psi"] for entry in features), default=0.0)
    return {
        "overall_status": overall_status,
        "max_psi": round(max_psi, 6),
        "drifted_features": drifted_features,
        "features": features,
    }
