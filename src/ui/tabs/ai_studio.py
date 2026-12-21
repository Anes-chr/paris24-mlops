"""Tab 5: AI Studio (Medal Forecaster, Sport DNA & Twins, Delegation Clusters)."""

from __future__ import annotations

import html
import math
import time
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd

from src.ui.charts import (
    make_clusters_pca_scatter,
    make_overperformance_bar,
    make_physical_radar,
    make_shap_waterfall,
)
from src.ui.components import (
    render_athlete_card,
    render_metric_cards,
    render_section_head,
    render_sport_prob_bars,
)


def _compute_bmi_ponderal(height_cm: float, weight_kg: float) -> tuple[float, float]:
    h_m = max(height_cm, 1.0) / 100.0
    bmi = weight_kg / (h_m ** 2)
    ponderal = weight_kg / (h_m ** 3)
    return bmi, ponderal


def _bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "lean / underweight range"
    if bmi < 25.0:
        return "standard athletic range"
    if bmi < 30.0:
        return "muscular / heavy range"
    return "power / heavyweight range"


def _local_shap_contributions(
    model: Any,
    row_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    class_idx: int | None = None,
    reference_df: pd.DataFrame | None = None,
) -> tuple[float | None, list[tuple[str, float]]]:
    """Compute local SHAP contributions via src.ml.explain with graceful fallback."""
    cols = list(feature_cols or row_df.columns)
    try:
        from src.ml.explain import compute_local_shap

        res = compute_local_shap(
            model=model,
            X_row=row_df,
            feature_cols=cols,
            class_idx=class_idx,
            categorical_cols=categorical_cols,
            reference_df=reference_df,
        )
        values = res.get("values") or {}
        base = res.get("base_value")
        pairs = [(k, float(v)) for k, v in values.items()]
        return (float(base) if base is not None else None), pairs
    except Exception:
        return None, []


def _extract_noc_lookup(
    medals_bundle: dict[str, Any] | None,
    noc_features_df: pd.DataFrame | None,
) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    if medals_bundle and isinstance(medals_bundle.get("noc_table_lookup"), dict):
        lookup.update(medals_bundle["noc_table_lookup"])
    if not lookup and noc_features_df is not None and not noc_features_df.empty:
        key_col = "country_code" if "country_code" in noc_features_df.columns else None
        if key_col:
            for _, row in noc_features_df.iterrows():
                lookup[str(row[key_col])] = row.to_dict()
    return lookup


def _noc_choices(lookup: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    items = []
    for code, vals in lookup.items():
        country = str(vals.get("country", code))
        items.append((f"{code} - {country}", code))
    items.sort(key=lambda x: x[0])
    return items


def _slider_defaults(lookup: dict[str, dict[str, Any]], noc_code: str | None) -> tuple[float, ...]:
    row = lookup.get(noc_code or "", {})
    fem = float(row.get("female_share", 0.5) if row.get("female_share") is not None else 0.5)
    age = float(row.get("mean_age", 26.0) or 26.0)
    return (
        float(round(float(row.get("n_athletes", 40) or 40))),
        float(round(float(row.get("n_events_entered", 45) or 45))),
        float(round(float(row.get("n_disciplines", 10) or 10))),
        float(round(float(row.get("n_coaches", 8) or 8))),
        round(fem, 2),
        round(age, 1),
        bool(row.get("is_host", 0)),
    )


def _overperf_leaderboard(overperf_df: pd.DataFrame | None, top_n: int = 20) -> pd.DataFrame:
    if overperf_df is None or overperf_df.empty:
        return pd.DataFrame(columns=["NOC", "Country", "Actual", "Predicted", "Residual", "Actual Rank", "Expected Rank"])
    df = overperf_df.copy()
    rename_map = {
        "country_code": "NOC",
        "country": "Country",
        "actual_medals": "Actual",
        "actual": "Actual",
        "total_medals": "Actual",
        "predicted_medals": "Predicted",
        "predicted": "Predicted",
        "pred_medals": "Predicted",
        "residual": "Residual",
        "overperformance": "Residual",
        "actual_rank": "Actual Rank",
        "expected_rank": "Expected Rank",
    }
    cols_keep = []
    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})
        if dst in df.columns and dst not in cols_keep:
            cols_keep.append(dst)
    if "Residual" in df.columns:
        df["Residual"] = pd.to_numeric(df["Residual"], errors="coerce")
        df = df.reindex(df["Residual"].abs().sort_values(ascending=False).index)
    for num_col in ("Predicted", "Residual"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce").round(2)
    return df[cols_keep].head(top_n) if cols_keep else df.head(top_n)


def _cluster_summary_table(clusters_df: pd.DataFrame | None) -> pd.DataFrame:
    if clusters_df is None or clusters_df.empty:
        return pd.DataFrame(columns=["Cluster", "NOCs", "Avg Athletes", "Avg Disciplines", "Avg Medals", "Examples"])
    label_col = "cluster_name" if "cluster_name" in clusters_df.columns else "cluster"
    if label_col not in clusters_df.columns:
        return pd.DataFrame()
    rows = []
    for cname, grp in clusters_df.groupby(label_col):
        examples_col = "country_code" if "country_code" in grp.columns else ("country" if "country" in grp.columns else None)
        if examples_col and "total_medals" in grp.columns:
            ex = grp.sort_values("total_medals", ascending=False)[examples_col].head(4).astype(str).tolist()
        elif examples_col:
            ex = grp[examples_col].head(4).astype(str).tolist()
        else:
            ex = []
        rows.append({
            "Cluster": str(cname),
            "NOCs": int(len(grp)),
            "Avg Athletes": round(float(grp["n_athletes"].mean()), 1) if "n_athletes" in grp.columns else None,
            "Avg Disciplines": round(float(grp["n_disciplines"].mean()), 1) if "n_disciplines" in grp.columns else None,
            "Avg Medals": round(float(grp["total_medals"].mean()), 1) if "total_medals" in grp.columns else None,
            "Examples": ", ".join(ex),
        })
    return pd.DataFrame(rows).sort_values("Avg Medals", ascending=False, na_position="last")


def _build_medal_feature_row(
    feature_cols: list[str],
    categorical_cols: list[str],
    base_row: dict[str, Any],
    n_athletes: float,
    n_events: float,
    n_disciplines: float,
    n_coaches: float,
    female_share: float,
    mean_age: float,
    is_host: bool,
) -> pd.DataFrame:
    row = dict(base_row)
    row["n_athletes"] = float(n_athletes)
    row["n_events_entered"] = float(n_events)
    row["n_disciplines"] = float(n_disciplines)
    row["n_coaches"] = float(n_coaches)
    row["coach_athlete_ratio"] = float(n_coaches) / max(float(n_athletes), 1.0)
    row["female_share"] = float(female_share)
    row["mean_age"] = float(mean_age)
    row["is_host"] = int(bool(is_host))

    ordered = {}
    for col in feature_cols:
        val = row.get(col)
        if col in categorical_cols:
            ordered[col] = "Other" if val is None or (isinstance(val, float) and math.isnan(val)) else str(val)
        else:
            ordered[col] = 0.0 if val is None or (isinstance(val, float) and math.isnan(val)) else float(val)
    return pd.DataFrame([ordered])


def _predict_medals(
    medals_bundle: dict[str, Any] | None,
    lookup: dict[str, dict[str, Any]],
    noc_features_df: pd.DataFrame | None,
    logger: Any | None,
    noc_code: str,
    n_athletes: float,
    n_events: float,
    n_disciplines: float,
    n_coaches: float,
    female_share: float,
    mean_age: float,
    is_host: bool,
) -> tuple[str, Any, str]:
    if not medals_bundle or "model" not in medals_bundle:
        empty_cards = render_metric_cards([("Predicted Medals", "N/A", "Model bundle missing"), ("90% Interval", "N/A", ""), ("Expected Rank", "N/A", "")])
        return empty_cards, make_shap_waterfall(None, None), ""

    t0 = time.perf_counter()
    feature_cols = list(medals_bundle.get("feature_cols", []))
    cat_cols = list(medals_bundle.get("categorical_cols", []))
    base_row = lookup.get(noc_code, {})
    X = _build_medal_feature_row(
        feature_cols, cat_cols, base_row,
        n_athletes, n_events, n_disciplines, n_coaches, female_share, mean_age, is_host,
    )

    model = medals_bundle["model"]
    try:
        from src.ml.train_medals import predict_with_interval

        pred_dict = predict_with_interval(medals_bundle, X)
        pred = float(np.asarray(pred_dict["q50"]).ravel()[0])
        q05 = float(np.asarray(pred_dict["q05"]).ravel()[0])
        q95 = float(np.asarray(pred_dict["q95"]).ravel()[0])
    except Exception:
        q05_model = medals_bundle.get("q05_model")
        q95_model = medals_bundle.get("q95_model")
        pred = max(0.0, float(np.asarray(model.predict(X)).ravel()[0]))
        if q05_model is not None and q95_model is not None:
            q05_raw = float(np.asarray(q05_model.predict(X)).ravel()[0])
            q95_raw = float(np.asarray(q95_model.predict(X)).ravel()[0])
            q05 = max(0.0, min(q05_raw, pred))
            q95 = max(pred, q95_raw)
        else:
            q05 = max(0.0, pred * 0.7)
            q95 = max(pred, pred * 1.3 + 1.0)

    # Expected rank relative to all NOCs in overperformance_df
    overperf_df = medals_bundle.get("overperformance_df")
    rank_txt = "N/A"
    rank_sub = "Among 200+ NOCs"
    if isinstance(overperf_df, pd.DataFrame) and not overperf_df.empty:
        p_col = "predicted_medals" if "predicted_medals" in overperf_df.columns else ("predicted" if "predicted" in overperf_df.columns else None)
        if p_col:
            other_preds = pd.to_numeric(overperf_df[p_col], errors="coerce").dropna()
            rank = int((other_preds > pred).sum()) + 1
            rank_txt = f"#{rank}"
            rank_sub = f"of {len(other_preds)} NOCs"

    latency_ms = (time.perf_counter() - t0) * 1000.0
    event_id = ""
    if logger is not None:
        try:
            event_id = logger.log_prediction(
                model_name=str(medals_bundle.get("model_name", "medals_model")),
                model_version=str(medals_bundle.get("model_version", "v1")),
                inputs={"noc": noc_code, "n_athletes": n_athletes, "n_events_entered": n_events, "n_disciplines": n_disciplines, "n_coaches": n_coaches, "female_share": female_share, "mean_age": mean_age, "is_host": int(is_host)},
                prediction={"pred_medals": round(pred, 2), "q05": round(q05, 2), "q95": round(q95, 2)},
                latency_ms=latency_ms,
            )
        except Exception:
            event_id = ""

    cards_html = render_metric_cards([
        ("Predicted Medals", f"{pred:.1f}", f"Preset: {noc_code or 'Custom'}"),
        ("90% Interval (q05..q95)", f"{q05:.1f} to {q95:.1f}", "Quantile bounds"),
        ("Expected Rank", rank_txt, rank_sub),
    ])

    bg_df = noc_features_df if (isinstance(noc_features_df, pd.DataFrame) and not noc_features_df.empty) else None
    base_val, contribs = _local_shap_contributions(
        model,
        X,
        feature_cols=feature_cols,
        categorical_cols=cat_cols,
        reference_df=bg_df,
    )
    shap_fig = make_shap_waterfall(base_val, contribs, title=f"Medal Forecast Drivers ({noc_code or 'Custom'})")
    return cards_html, shap_fig, event_id


TWIN_POOL_CHOICES = [
    ("All History 1896-2024 (85k+)", "all_history"),
    ("Olympic Medallists (1896-2024)", "medallists"),
    ("Paris 2024 (316 Rugby 7s)", "paris2024"),
]


def _twin_scope_note(pool: str, archetype_bundle: dict[str, Any] | None = None) -> str:
    if pool == "paris2024":
        bundle_note = str(archetype_bundle.get("twins_scope_note", "")) if archetype_bundle else ""
        text = bundle_note or "Paris 2024 dataset reports non-zero height and weight for 316 athletes, all in Ball/Court Team (Rugby Sevens)."
    elif pool == "medallists":
        text = "Searching 13,697 Olympic medallists across all 10 sport families (1896-2024, non-zero height and weight)."
    else:
        text = "Searching 85,458 deduplicated Summer Olympians across all 10 sport families (1896-2024, Tokyo 2020 omitted from Kaggle history)."
    return f'<div class="p24-callout" style="margin-bottom:12px;"><strong>Pool scope:</strong> {html.escape(text)}</div>'


def _lookup_paris_row(twins_df: pd.DataFrame | None, name: str) -> dict[str, Any] | None:
    if not isinstance(twins_df, pd.DataFrame) or twins_df.empty or "name" not in twins_df.columns:
        return None
    hit = twins_df[twins_df["name"].astype(str) == str(name)]
    if hit.empty:
        return None
    return hit.iloc[0].to_dict()


def _find_twins_html(
    archetype_bundle: dict[str, Any] | None,
    age: float,
    height_cm: float,
    weight_kg: float,
    sex_code: str,
    pool: str = "all_history",
) -> str:
    """Query fast vectorized historical Twin Finder and render 3 athlete profile cards."""
    paris_df = archetype_bundle.get("paris_twins_df") if archetype_bundle else None
    try:
        from src.ml.historical_twins import find_twins_by_pool

        matches = find_twins_by_pool(
            age=float(age),
            height_cm=float(height_cm),
            weight_kg=float(weight_kg),
            sex=sex_code,
            pool=pool,
            k=3,
        )
    except Exception as exc:
        return f'<div class="p24-empty-card">Could not query twin pool ({html.escape(pool)}): {html.escape(str(exc))}</div>'

    if not matches:
        return '<div class="p24-empty-card">No matching Olympians found for the selected pool.</div>'

    cards = []
    for item in matches:
        yr = int(item.get("year") or 0)
        fam = str(item.get("sport_family") or "Unknown")
        disc = str(item.get("primary_discipline") or fam)
        dist = float(item.get("distance") or 0.0)
        n_med = int(item.get("n_medals") or 0)
        source = str(item.get("source") or "")
        subtitle = f"Year: {yr} | Family: {fam} | Medals: {n_med} | Distance: {dist:.2f}"

        row_dict: dict[str, Any]
        if source == "paris2024":
            enriched = _lookup_paris_row(paris_df, str(item.get("name", "")))
            row_dict = enriched if enriched is not None else dict(item)
        else:
            row_dict = dict(item)
            row_dict["country"] = f"Summer Olympics {yr}"
            row_dict["disciplines_str"] = f"{disc} ({fam})"
            row_dict["events_str"] = f"{yr} edition ({fam})"
            row_dict["coach"] = "Not recorded in historical feed"
            row_dict["gold"] = 0
            row_dict["silver"] = 0
            row_dict["bronze"] = 0
            row_dict["n_medals"] = n_med
        cards.append(render_athlete_card(row_dict, subtitle_note=subtitle))
    return f'<div class="athlete-card-grid">{"".join(cards)}</div>'


def _predict_sport_dna(
    archetype_bundle: dict[str, Any] | None,
    logger: Any | None,
    age: float,
    height_cm: float,
    weight_kg: float,
    sex: str,
    pool: str = "all_history",
) -> tuple[str, str, Any, Any, str, str, str]:
    if not archetype_bundle or "model" not in archetype_bundle:
        empty_note = '<div class="p24-empty-card">Sport DNA model bundle is not loaded yet.</div>'
        return empty_note, empty_note, make_physical_radar(None, None), make_shap_waterfall(None, None), _twin_scope_note(pool, archetype_bundle), empty_note, ""

    t0 = time.perf_counter()
    bmi, ponderal = _compute_bmi_ponderal(height_cm, weight_kg)
    sex_code = "M" if str(sex).lower().startswith("m") else "F"
    sex_num = 1.0 if sex_code == "M" else 0.0

    feature_cols = list(archetype_bundle.get("feature_cols", ["age", "height_cm", "weight_kg", "bmi", "ponderal_index", "sex"]))
    cat_cols = list(archetype_bundle.get("categorical_cols", ["sex"]))
    raw_map = {
        "age": float(age),
        "height_cm": float(height_cm),
        "weight_kg": float(weight_kg),
        "bmi": float(bmi),
        "ponderal_index": float(ponderal),
        "sex": sex_num,
        "sex_num": sex_num,
        "sex_code": sex_code,
    }

    row_dict = {}
    for col in feature_cols:
        if col == "sex":
            model = archetype_bundle["model"]
            row_dict[col] = sex_code if _expects_string_sex(model, archetype_bundle) else sex_num
        else:
            row_dict[col] = raw_map.get(col, 0.0)
    X = pd.DataFrame([row_dict])

    model = archetype_bundle["model"]
    label_enc = archetype_bundle.get("label_encoder")
    probs = np.asarray(model.predict_proba(X))[0]
    if archetype_bundle.get("class_names"):
        classes = [str(c) for c in archetype_bundle["class_names"]]
    elif label_enc is not None and hasattr(label_enc, "classes_"):
        classes = [str(c) for c in label_enc.classes_]
    elif hasattr(model, "classes_"):
        classes = [str(c) for c in model.classes_]
    else:
        classes = [f"Class {i}" for i in range(len(probs))]

    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    top_family = classes[top_idx]
    top3 = [(classes[int(i)], float(probs[int(i)])) for i in order[:3]]

    # Medalist medians for radar chart
    medians_map = archetype_bundle.get("family_medal_medians") or {}
    ref_metrics = medians_map.get(top_family)
    if isinstance(ref_metrics, pd.Series):
        ref_metrics = ref_metrics.to_dict()
    user_metrics = {"age": age, "height_cm": height_cm, "weight_kg": weight_kg, "bmi": bmi, "ponderal_index": ponderal}
    radar_fig = make_physical_radar(user_metrics, ref_metrics, family_name=top_family)

    base_val, contribs = _local_shap_contributions(
        model,
        X,
        feature_cols=feature_cols,
        categorical_cols=cat_cols,
        class_idx=top_idx,
    )
    shap_fig = make_shap_waterfall(base_val, contribs, title=f"Drivers for {top_family}")

    # Nearest Olympian Twins from selected pool (default: all_history 1896-2024)
    twins_html = _find_twins_html(archetype_bundle, age, height_cm, weight_kg, sex_code, pool=pool)
    scope_html = _twin_scope_note(pool, archetype_bundle)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    event_id = ""
    if logger is not None:
        try:
            event_id = logger.log_prediction(
                model_name=str(archetype_bundle.get("model_name", "archetype_model")),
                model_version=str(archetype_bundle.get("model_version", "v1")),
                inputs={"age": age, "height_cm": height_cm, "weight_kg": weight_kg, "sex": sex_code, "pool": pool},
                prediction={"top_family": top_family, "top_prob": round(float(probs[top_idx]), 4)},
                latency_ms=latency_ms,
            )
        except Exception:
            event_id = ""

    note_html = (
        f'<div class="p24-callout">'
        f"<strong>BMI:</strong> {bmi:.1f} ({html.escape(_bmi_category(bmi))}) &nbsp;|&nbsp; "
        f"<strong>Ponderal Index:</strong> {ponderal:.2f} kg/m<sup>3</sup> &nbsp;|&nbsp; "
        f"<strong>Top Match:</strong> {html.escape(top_family)} ({float(probs[top_idx]) * 100:.1f}%)"
        f"</div>"
    )
    return render_sport_prob_bars(top3), note_html, radar_fig, shap_fig, scope_html, twins_html, event_id


def _expects_string_sex(model: Any, bundle: dict[str, Any]) -> bool:
    cat_cols = bundle.get("categorical_cols", [])
    if "sex" in cat_cols:
        return True
    if "CatBoost" in type(model).__name__:
        return True
    return False


def build_ai_studio_tab(
    medals_bundle: dict[str, Any] | None,
    archetype_bundle: dict[str, Any] | None,
    clusters_bundle: dict[str, Any] | None,
    noc_features_df: pd.DataFrame | None,
    logger: Any | None,
) -> dict[str, Any]:
    """Mount Tab 5 with 3 AI Studio sub-tabs and a shared feedback bar."""
    lookup = _extract_noc_lookup(medals_bundle, noc_features_df)
    noc_opts = _noc_choices(lookup)
    default_noc = "FRA" if "FRA" in lookup else (noc_opts[0][1] if noc_opts else "")
    d_ath, d_evt, d_disc, d_coach, d_fem, d_age, d_host = _slider_defaults(lookup, default_noc)

    last_event_id = gr.State(value="")

    # Precompute initial views BEFORE instantiating Gradio components so gr.Plot
    # serializes Plotly JSON properly in Gradio 6 (without inflating inference logs).
    init_cards, init_shap, _ = _predict_medals(
        medals_bundle, lookup, noc_features_df, None, default_noc, d_ath, d_evt, d_disc, d_coach, d_fem, d_age, d_host
    )
    init_probs, init_note, init_radar, init_dna_shap, init_scope_html, init_twins, _ = _predict_sport_dna(
        archetype_bundle, None, 23, 185, 78, "Male", pool="all_history"
    )

    with gr.Tabs():
        with gr.Tab("NOC Medal Forecaster & What-If"):
            gr.HTML(
                value=render_section_head(
                    "Delegation What-If Simulator",
                    "Load any country preset, adjust delegation levers, and inspect the 90% interval and SHAP drivers.",
                ),
                elem_classes=["p24-bare-html"],
            )
            with gr.Row():
                with gr.Column(scale=4):
                    noc_preset = gr.Dropdown(
                        choices=noc_opts,
                        value=default_noc if default_noc else None,
                        label="Country Preset (NOC)",
                    )
                    s_athletes = gr.Slider(1, 700, value=d_ath, step=1, label="Athletes (n_athletes)")
                    s_events = gr.Slider(1, 600, value=d_evt, step=1, label="Events Entered (n_events_entered)")
                    s_disciplines = gr.Slider(1, 45, value=d_disc, step=1, label="Disciplines (n_disciplines)")
                    s_coaches = gr.Slider(0, 200, value=d_coach, step=1, label="Coaches (n_coaches)")
                    s_female = gr.Slider(0.0, 1.0, value=d_fem, step=0.01, label="Female Share")
                    s_age = gr.Slider(16.0, 42.0, value=d_age, step=0.1, label="Mean Athlete Age")
                    c_host = gr.Checkbox(value=d_host, label="Host Nation (is_host)")
                    predict_btn = gr.Button("Predict Medals", variant="primary")
                with gr.Column(scale=8):
                    medal_kpis = gr.HTML(value=init_cards, elem_classes=["p24-bare-html"])
                    medal_shap_plot = gr.Plot(value=init_shap, show_label=False)

            gr.HTML(
                value=render_section_head(
                    "Overperformance Leaderboard (Actual - Predicted)",
                    "Out-of-fold CV residuals (actual minus predicted). Simulator forecasts above use the full refit model, so the sole host nation France can differ from its held-out fold.",
                ),
                elem_classes=["p24-bare-html"],
            )
            overperf_df = medals_bundle.get("overperformance_df") if medals_bundle else None
            overperf_plot = gr.Plot(value=make_overperformance_bar(overperf_df, top_n=10), show_label=False)
            overperf_table = gr.Dataframe(
                value=_overperf_leaderboard(overperf_df, top_n=25),
                interactive=False,
                wrap=False,
                show_search="filter",
                buttons=["copy"],
            )

        with gr.Tab("Sport DNA & Athlete Twin Finder"):
            gr.HTML(
                value=render_section_head(
                    "Physical Profile Matcher",
                    "Predicts top Olympic sport families and retrieves the 3 closest Olympians across 1896-2024 or Paris 2024.",
                ),
                elem_classes=["p24-bare-html"],
            )
            with gr.Row():
                with gr.Column(scale=4):
                    dna_age = gr.Slider(14, 50, value=23, step=1, label="Age (years)")
                    dna_height = gr.Slider(140, 225, value=185, step=1, label="Height (cm)")
                    dna_weight = gr.Slider(38, 150, value=78, step=0.5, label="Weight (kg)")
                    dna_sex = gr.Radio(choices=["Male", "Female"], value="Male", label="Sex")
                    dna_pool = gr.Radio(choices=TWIN_POOL_CHOICES, value="all_history", label="Twin Search Pool")
                    dna_btn = gr.Button("Find Sport DNA & Twins", variant="primary")
                with gr.Column(scale=8):
                    dna_note = gr.HTML(value=init_note, elem_classes=["p24-bare-html"])
                    dna_probs = gr.HTML(value=init_probs, elem_classes=["p24-bare-html"])
            with gr.Row():
                with gr.Column(scale=6):
                    dna_radar = gr.Plot(value=init_radar, show_label=False)
                with gr.Column(scale=6):
                    dna_shap = gr.Plot(value=init_dna_shap, show_label=False)

            gr.HTML(
                value=render_section_head("Closest Olympian Twins"),
                elem_classes=["p24-bare-html"],
            )
            dna_scope_note = gr.HTML(value=init_scope_html, elem_classes=["p24-bare-html"])
            dna_twins = gr.HTML(value=init_twins, elem_classes=["p24-bare-html"])

        with gr.Tab("Delegation Strategy Clusters"):
            gr.HTML(
                value=render_section_head(
                    "Unsupervised NOC Strategy Groups",
                    "Clusters derived from delegation scale, gender balance, coaching density, and discipline breadth.",
                ),
                elem_classes=["p24-bare-html"],
            )
            c_df = clusters_bundle.get("noc_clusters_df") if clusters_bundle else None
            if clusters_bundle:
                k_val = clusters_bundle.get("k", "N/A")
                sil_val = clusters_bundle.get("silhouette")
                sil_str = f"{float(sil_val):.3f}" if sil_val is not None else "N/A"
                gr.HTML(
                    value=render_metric_cards([
                        ("Selected Clusters (k)", str(k_val), "Silhouette-chosen"),
                        ("Silhouette Score", sil_str, "Cluster separation"),
                        ("Clustered NOCs", str(len(c_df)) if isinstance(c_df, pd.DataFrame) else "0", "Paris 2024"),
                    ]),
                    elem_classes=["p24-bare-html"],
                )
            clusters_plot = gr.Plot(value=make_clusters_pca_scatter(c_df), show_label=False)
            raw_summary = (
                clusters_bundle.get("cluster_summary_df")
                if clusters_bundle and isinstance(clusters_bundle.get("cluster_summary_df"), pd.DataFrame)
                else _cluster_summary_table(c_df)
            )
            clusters_summary = raw_summary.copy()
            rename_cols = {
                "cluster": "ID",
                "cluster_name": "Cluster",
                "n_nocs": "NOCs",
                "median_n_athletes": "Med Athletes",
                "median_n_disciplines": "Med Sports",
                "median_n_events_entered": "Med Events",
                "median_female_share": "Female Share",
                "median_hist_medals_last3_avg": "Hist Medals",
                "median_total_medals": "Paris Medals",
                "example_nocs": "Examples",
            }
            clusters_summary = clusters_summary.rename(
                columns={k: v for k, v in rename_cols.items() if k in clusters_summary.columns}
            )
            for col in clusters_summary.columns:
                if pd.api.types.is_float_dtype(clusters_summary[col]):
                    decimals = 2 if "Share" in col else 1
                    clusters_summary[col] = clusters_summary[col].round(decimals)
            clusters_table = gr.Dataframe(
                value=clusters_summary,
                interactive=False,
                wrap=False,
                buttons=["copy"],
            )

    # Shared Feedback Panel
    with gr.Column(elem_classes=["p24-feedback-box"]):
        gr.HTML(
            value=render_section_head(
                "Prediction Feedback",
                "Rate the latest prediction from either forecaster to feed the monitoring log.",
            ),
            elem_classes=["p24-bare-html"],
        )
        with gr.Row():
            fb_comment = gr.Textbox(
                label="Optional note",
                placeholder="Share a quick observation about this forecast or twin match",
                buttons=["copy"],
                scale=7,
            )
            fb_helpful = gr.Button("Helpful", variant="secondary", scale=2)
            fb_off = gr.Button("Off target", variant="secondary", scale=2)
        fb_status = gr.HTML(value="", elem_classes=["p24-bare-html"])

    def _on_preset_change(code: str):
        ath, evt, disc, coach, fem, age, host = _slider_defaults(lookup, code)
        cards, fig, eid = _predict_medals(
            medals_bundle, lookup, noc_features_df, logger, code, ath, evt, disc, coach, fem, age, host
        )
        return ath, evt, disc, coach, fem, age, host, cards, fig, eid

    def _on_predict_medals(code, ath, evt, disc, coach, fem, age, host):
        return _predict_medals(
            medals_bundle, lookup, noc_features_df, logger, code, ath, evt, disc, coach, fem, age, host
        )

    def _on_predict_dna(age, height, weight, sex, pool):
        return _predict_sport_dna(archetype_bundle, logger, age, height, weight, sex, pool=pool)

    def _on_pool_change(age, height, weight, sex, pool):
        sex_code = "M" if str(sex).lower().startswith("m") else "F"
        return (
            _twin_scope_note(pool, archetype_bundle),
            _find_twins_html(archetype_bundle, age, height, weight, sex_code, pool=pool),
        )

    def _on_feedback(event_id: str, comment: str, helpful: bool) -> str:
        if logger is None:
            return '<div class="p24-callout">Inference logger is offline; feedback not persisted.</div>'
        target_id = event_id or "manual-session"
        try:
            logger.log_feedback(target_id, helpful=helpful, comment=comment or "")
            label = "Helpful" if helpful else "Off target"
            return f'<div class="p24-callout"><strong>Recorded:</strong> {label} feedback logged for event <code>{html.escape(target_id[:8])}</code>.</div>'
        except Exception as exc:
            return f'<div class="p24-callout">Could not log feedback: {html.escape(str(exc))}</div>'

    noc_preset.change(
        fn=_on_preset_change,
        inputs=[noc_preset],
        outputs=[s_athletes, s_events, s_disciplines, s_coaches, s_female, s_age, c_host, medal_kpis, medal_shap_plot, last_event_id],
    )
    predict_btn.click(
        fn=_on_predict_medals,
        inputs=[noc_preset, s_athletes, s_events, s_disciplines, s_coaches, s_female, s_age, c_host],
        outputs=[medal_kpis, medal_shap_plot, last_event_id],
    )
    dna_btn.click(
        fn=_on_predict_dna,
        inputs=[dna_age, dna_height, dna_weight, dna_sex, dna_pool],
        outputs=[dna_probs, dna_note, dna_radar, dna_shap, dna_scope_note, dna_twins, last_event_id],
    )
    dna_pool.change(
        fn=_on_pool_change,
        inputs=[dna_age, dna_height, dna_weight, dna_sex, dna_pool],
        outputs=[dna_scope_note, dna_twins],
    )
    fb_helpful.click(
        fn=lambda eid, cmt: _on_feedback(eid, cmt, True),
        inputs=[last_event_id, fb_comment],
        outputs=[fb_status],
    )
    fb_off.click(
        fn=lambda eid, cmt: _on_feedback(eid, cmt, False),
        inputs=[last_event_id, fb_comment],
        outputs=[fb_status],
    )

    return {
        "last_event_id": last_event_id,
        "overperf_plot": overperf_plot,
        "overperf_table": overperf_table,
        "clusters_plot": clusters_plot,
        "clusters_table": clusters_table,
    }
