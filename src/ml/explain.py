"""Local and global SHAP explainability helpers for regression and classification."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE_COLOR = "#F7F6F2"
INK_COLOR = "#172033"
MUTED_COLOR = "#5C6475"
BORDER_COLOR = "#E2E0D8"
POS_COLOR = "#0B4F9C"
NEG_COLOR = "#A96B3D"
TOTAL_COLOR = "#C99A2E"


def _unwrap_pipeline(
    model: Any,
    X_df: pd.DataFrame,
    preprocessor: Any = None,
) -> tuple[Any, Any, list[str], Any]:
    """Split a sklearn Pipeline into (estimator, matrix, transformed_names, fitted_prep)."""
    if isinstance(model, Pipeline):
        prep = model[:-1]
        estimator = model.steps[-1][1]
        X_mat = prep.transform(X_df)
        if hasattr(prep, "get_feature_names_out"):
            names = [str(n) for n in prep.get_feature_names_out()]
        else:
            names = [f"f{i}" for i in range(X_mat.shape[1])]
        return estimator, X_mat, names, prep

    if preprocessor is not None:
        X_mat = preprocessor.transform(X_df)
        if hasattr(preprocessor, "get_feature_names_out"):
            names = [str(n) for n in preprocessor.get_feature_names_out()]
        else:
            names = [f"f{i}" for i in range(X_mat.shape[1])]
        return model, X_mat, names, preprocessor

    return model, X_df, list(X_df.columns), None


def _base_feature_name(encoded_name: str, original_cols: list[str]) -> str:
    """Map ColumnTransformer/OneHotEncoder output names back to original feature names."""
    clean = encoded_name.split("__", 1)[-1]
    if clean in original_cols:
        return clean
    for col in sorted(original_cols, key=len, reverse=True):
        if clean.startswith(f"{col}_"):
            return col
    return clean


def _to_scalar(val: Any) -> float:
    arr = np.asarray(val, dtype=float).ravel()
    return float(arr[0]) if arr.size else 0.0


def _raw_shap_matrix(
    estimator: Any,
    X_mat: Any,
    class_idx: int | None = None,
    cat_cols: list[str] | None = None,
    background_mat: Any = None,
) -> tuple[float, np.ndarray]:
    """Return (base_value, shap_matrix) of shape (n_samples, n_features)."""
    cls_name = estimator.__class__.__name__

    if "CatBoost" in cls_name:
        from catboost import Pool

        cat_indices: list[int] | None = None
        if isinstance(X_mat, pd.DataFrame) and cat_cols:
            cat_indices = [X_mat.columns.get_loc(c) for c in cat_cols if c in X_mat.columns]
            X_work = X_mat.copy()
            for c in cat_cols:
                if c in X_work.columns:
                    X_work[c] = X_work[c].astype(str)
        else:
            X_work = X_mat

        pool = Pool(X_work, cat_features=cat_indices)
        raw = np.asarray(estimator.get_feature_importance(pool, type="ShapValues"), dtype=float)
        if raw.ndim == 3:
            c_idx = 0 if class_idx is None else int(class_idx)
            sv = raw[:, c_idx, :-1]
            base = float(raw[0, c_idx, -1])
        else:
            sv = raw[:, :-1]
            base = float(raw[0, -1])
        return base, sv

    if "XGB" in cls_name:
        import xgboost as xgb

        dmat = xgb.DMatrix(np.asarray(X_mat, dtype=float))
        raw = np.asarray(estimator.get_booster().predict(dmat, pred_contribs=True), dtype=float)
        if raw.ndim == 3:
            c_idx = 0 if class_idx is None else int(class_idx)
            sv = raw[:, c_idx, :-1]
            base = float(raw[0, c_idx, -1])
        else:
            sv = raw[:, :-1]
            base = float(raw[0, -1])
        return base, sv

    if cls_name in {"Ridge", "Lasso", "ElasticNet", "LinearRegression", "PoissonRegressor", "LogisticRegression"}:
        X_arr = np.asarray(X_mat, dtype=float)
        coef = np.asarray(estimator.coef_, dtype=float)
        intercept = np.asarray(estimator.intercept_, dtype=float).ravel()
        if coef.ndim == 2:
            c_idx = 0 if class_idx is None else int(class_idx)
            if coef.shape[0] == 1:
                w = coef[0]
                b = float(intercept[0]) if intercept.size else 0.0
                if c_idx == 0:
                    w = -w
                    b = -b
            else:
                w = coef[c_idx]
                b = float(intercept[c_idx]) if intercept.size > c_idx else 0.0
        else:
            w = coef
            b = float(intercept[0]) if intercept.size else 0.0

        if background_mat is not None:
            ref = np.asarray(background_mat, dtype=float)
            ref_mean = np.nanmean(ref, axis=0)
            sv = (X_arr - ref_mean) * w
            base = b + float(np.dot(ref_mean, w))
        else:
            sv = X_arr * w
            base = b
        return base, sv

    explainer = shap.TreeExplainer(estimator)
    expected = explainer.expected_value
    raw_sv = explainer.shap_values(X_mat)

    if isinstance(raw_sv, list):
        c_idx = 0 if class_idx is None else int(class_idx)
        sv = np.asarray(raw_sv[c_idx], dtype=float)
        base = _to_scalar(expected[c_idx] if np.ndim(expected) > 0 else expected)
        return base, sv

    sv_arr = np.asarray(raw_sv, dtype=float)
    if sv_arr.ndim == 3:
        c_idx = 0 if class_idx is None else int(class_idx)
        sv = sv_arr[:, :, c_idx]
        base = _to_scalar(expected[c_idx] if np.ndim(expected) > 0 else expected)
        return base, sv

    if np.ndim(expected) > 0 and class_idx is not None and len(np.ravel(expected)) > class_idx:
        base = _to_scalar(np.ravel(expected)[class_idx])
    else:
        base = _to_scalar(expected)
    return base, sv_arr


def compute_local_shap(
    model: Any,
    X_row: pd.DataFrame | dict[str, Any],
    feature_cols: list[str],
    class_idx: int | None = None,
    preprocessor: Any = None,
    categorical_cols: list[str] | None = None,
    reference_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute aggregated local SHAP values for a single input row."""
    if isinstance(X_row, dict):
        row_df = pd.DataFrame([X_row])
    else:
        row_df = X_row.iloc[[0]].copy()

    row_df = row_df[feature_cols].copy()
    estimator, X_mat, encoded_names, prep = _unwrap_pipeline(model, row_df, preprocessor=preprocessor)

    bg_mat = None
    if reference_df is not None and len(reference_df) > 0:
        shared_cols = [c for c in feature_cols if c in reference_df.columns]
        if len(shared_cols) == len(feature_cols):
            bg_df = reference_df[feature_cols]
            bg_mat = prep.transform(bg_df) if prep is not None else bg_df

    base_val, sv_mat = _raw_shap_matrix(
        estimator,
        X_mat,
        class_idx=class_idx,
        cat_cols=None if prep is not None else categorical_cols,
        background_mat=bg_mat,
    )

    row_sv = sv_mat[0]
    grouped: dict[str, float] = defaultdict(float)
    for enc_name, contrib in zip(encoded_names, row_sv, strict=True):
        orig = _base_feature_name(enc_name, feature_cols)
        grouped[orig] += float(contrib)

    ordered_values = {col: float(grouped.get(col, 0.0)) for col in feature_cols}
    feat_vals = {col: row_df.iloc[0][col] for col in feature_cols}

    raw_sum = base_val + sum(ordered_values.values())
    cls_name = estimator.__class__.__name__
    is_poisson_link = (
        cls_name == "PoissonRegressor"
        or (cls_name == "XGBRegressor" and getattr(estimator, "objective", "") in {"count:poisson", "reg:tweedie"})
        or (cls_name == "LGBMRegressor" and getattr(estimator, "objective", "") in {"poisson", "tweedie"})
        or (cls_name == "CatBoostRegressor" and str(estimator.get_params().get("loss_function", "")).lower() in {"poisson", "tweedie"})
    )
    output_space = "link" if is_poisson_link else "model"

    try:
        pred_arr = model.predict_proba(row_df) if class_idx is not None else model.predict(row_df)
        if class_idx is not None:
            pred_val = float(pred_arr[0, class_idx])
        else:
            pred_val = float(np.ravel(pred_arr)[0])
    except Exception:
        pred_val = float(np.exp(raw_sum) if is_poisson_link else raw_sum)

    return {
        "base_value": float(base_val),
        "values": ordered_values,
        "feature_values": feat_vals,
        "shap_sum": float(raw_sum),
        "prediction": float(pred_val),
        "output_space": output_space,
    }


def plot_shap_waterfall_from_values(
    base_value: float,
    shap_values: dict[str, float],
    feature_values: dict[str, Any] | None = None,
    title: str = "Local SHAP Explanation",
    max_display: int = 10,
    x_label: str = "Contribution",
) -> go.Figure:
    """Build a Plotly horizontal waterfall chart from precomputed SHAP contributions."""
    if not shap_values:
        fig = go.Figure()
        fig.add_annotation(
            text="No SHAP values available for this input",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color=MUTED_COLOR, size=13),
        )
        fig.update_layout(
            paper_bgcolor=SURFACE_COLOR,
            plot_bgcolor=SURFACE_COLOR,
            height=340,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    sorted_items = sorted(shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_items = sorted_items[:max_display]
    remainder = sum(v for _, v in sorted_items[max_display:])

    labels: list[str] = ["Base value"]
    measures: list[str] = ["absolute"]
    vals: list[float] = [float(base_value)]
    text_labels: list[str] = [f"{base_value:.2f}"]

    for feat, val in top_items:
        if feature_values is not None and feat in feature_values:
            fv = feature_values[feat]
            if isinstance(fv, (float, np.floating)) and np.isfinite(fv):
                fv_str = f"{float(fv):.2f}"
            else:
                fv_str = str(fv)
            label = f"{feat} = {fv_str}"
        else:
            label = feat
        labels.append(label)
        measures.append("relative")
        vals.append(float(val))
        text_labels.append(f"{val:+.2f}")

    if len(sorted_items) > max_display and abs(remainder) > 1e-6:
        labels.append(f"Other ({len(sorted_items) - max_display} features)")
        measures.append("relative")
        vals.append(float(remainder))
        text_labels.append(f"{remainder:+.2f}")

    total_val = float(base_value) + sum(float(v) for v in shap_values.values())
    labels.append("Model output")
    measures.append("total")
    vals.append(total_val)
    text_labels.append(f"{total_val:.2f}")

    # Reverse order so Base value sits at the top and Model output at the bottom.
    labels_rev = labels[::-1]
    measures_rev = measures[::-1]
    vals_rev = vals[::-1]
    text_rev = text_labels[::-1]

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures_rev,
            y=labels_rev,
            x=vals_rev,
            text=text_rev,
            textposition="outside",
            connector=dict(line=dict(color=BORDER_COLOR, width=1)),
            increasing=dict(marker=dict(color=POS_COLOR)),
            decreasing=dict(marker=dict(color=NEG_COLOR)),
            totals=dict(marker=dict(color=TOTAL_COLOR)),
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=INK_COLOR), x=0.02),
        xaxis=dict(
            title=dict(text=x_label, font=dict(color=MUTED_COLOR, size=12)),
            gridcolor=BORDER_COLOR,
            zerolinecolor=MUTED_COLOR,
            tickfont=dict(color=INK_COLOR, size=11),
        ),
        yaxis=dict(
            automargin=True,
            tickfont=dict(color=INK_COLOR, size=11),
        ),
        paper_bgcolor=SURFACE_COLOR,
        plot_bgcolor="#FFFFFF",
        height=max(320, 34 * len(labels_rev) + 90),
        margin=dict(l=16, r=56, t=48, b=44),
        showlegend=False,
    )
    return fig


def build_shap_waterfall_fig(
    model: Any,
    X_row: pd.DataFrame | dict[str, Any],
    feature_cols: list[str],
    title: str = "Local SHAP Explanation",
    max_display: int = 10,
    class_idx: int | None = None,
    class_label: str | None = None,
    preprocessor: Any = None,
    categorical_cols: list[str] | None = None,
    reference_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Compute local SHAP values for one row and return a Plotly waterfall figure."""
    result = compute_local_shap(
        model=model,
        X_row=X_row,
        feature_cols=feature_cols,
        class_idx=class_idx,
        preprocessor=preprocessor,
        categorical_cols=categorical_cols,
        reference_df=reference_df,
    )
    full_title = title
    if class_label:
        full_title = f"{title} ({class_label})"
    if result["output_space"] == "link":
        x_label = "Log-scale contribution (Poisson link)"
        if class_idx is None:
            full_title = f"{full_title} | pred={result['prediction']:.2f} medals"
    elif class_idx is not None:
        x_label = "Class score contribution (margin)"
    else:
        x_label = "Predicted medal contribution"

    return plot_shap_waterfall_from_values(
        base_value=result["base_value"],
        shap_values=result["values"],
        feature_values=result["feature_values"],
        title=full_title,
        max_display=max_display,
        x_label=x_label,
    )


def save_global_shap_summary(
    model: Any,
    X_sample: pd.DataFrame,
    feature_cols: list[str],
    out_path: str | Path,
    categorical_cols: list[str] | None = None,
    title: str = "Global Feature Importance (Mean |SHAP|)",
) -> str:
    """Save a global SHAP summary figure (aggregated to original features) as PNG."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    df_sub = X_sample[feature_cols].copy()
    estimator, X_mat, encoded_names, prep = _unwrap_pipeline(model, df_sub)
    _, sv_mat = _raw_shap_matrix(
        estimator,
        X_mat,
        class_idx=None,
        cat_cols=None if prep is not None else categorical_cols,
        background_mat=X_mat if prep is not None else None,
    )

    # Aggregate one-hot columns back to original feature names per row.
    agg: dict[str, np.ndarray] = {col: np.zeros(len(df_sub), dtype=float) for col in feature_cols}
    for j, enc_name in enumerate(encoded_names):
        orig = _base_feature_name(enc_name, feature_cols)
        if orig not in agg:
            agg[orig] = np.zeros(len(df_sub), dtype=float)
        agg[orig] += sv_mat[:, j]

    agg_cols = list(agg.keys())
    agg_matrix = np.column_stack([agg[c] for c in agg_cols])
    mean_abs = np.mean(np.abs(agg_matrix), axis=0)
    order = np.argsort(mean_abs)

    fig, ax = plt.subplots(figsize=(8.5, max(4.2, 0.36 * len(agg_cols) + 1.4)))
    fig.patch.set_facecolor(SURFACE_COLOR)
    ax.set_facecolor("#FFFFFF")

    y_pos = np.arange(len(agg_cols))
    ax.barh(y_pos, mean_abs[order], color=POS_COLOR, edgecolor="none", height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([agg_cols[i] for i in order], color=INK_COLOR, fontsize=10)
    ax.set_xlabel("Mean |SHAP value|", color=MUTED_COLOR, fontsize=10)
    ax.set_title(title, color=INK_COLOR, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.grid(axis="x", color=BORDER_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(BORDER_COLOR)

    for idx, val in enumerate(mean_abs[order]):
        ax.text(val + max(mean_abs.max() * 0.015, 0.005), idx, f"{val:.3f}", va="center", fontsize=9, color=INK_COLOR)

    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE_COLOR)
    plt.close(fig)
    return str(out)
