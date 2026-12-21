"""Paris 2024 Olympic Games Analytics & MLOps Gradio application entrypoint."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gradio as gr
import joblib
import pandas as pd

from src.ui.components import render_masthead
from src.ui.tabs.ai_studio import build_ai_studio_tab
from src.ui.tabs.athletes import build_athletes_tab, refresh_athletes_tab
from src.ui.tabs.global_view import build_global_tab, refresh_global_tab
from src.ui.tabs.history import build_history_tab, refresh_history_tab
from src.ui.tabs.mlops_health import build_mlops_tab
from src.ui.tabs.overview import build_overview_tab, refresh_overview_tab
from src.ui.tabs.schedule import build_schedule_tab, refresh_schedule_tab
from src.ui.theme import CUSTOM_CSS, HEAD_HTML, build_theme

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def _load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _load_joblib(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = joblib.load(path)
        return obj if isinstance(obj, dict) else {"model": obj}
    except Exception:
        return None


def _init_logger() -> Any | None:
    try:
        from src.monitoring.logger import InferenceLogger

        return InferenceLogger(
            project="paris24-mlops",
            log_path=str(PROJECT_ROOT / "logs" / "inference_log.jsonl"),
            enable_wandb=bool(os.getenv("WANDB_API_KEY") or os.getenv("ENABLE_WANDB_LOGGING") == "1"),
        )
    except Exception:
        return None


def _normalize_medal_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(" Medal", "", regex=False)
        .str.strip()
        .str.title()
    )


def apply_global_filters(
    athletes_df: pd.DataFrame,
    medals_df: pd.DataFrame,
    medals_total_df: pd.DataFrame,
    schedules_df: pd.DataFrame,
    venues_df: pd.DataFrame,
    selected_nocs: list[str] | None,
    selected_sports: list[str] | None,
    selected_medals: list[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter all analytical datasets consistently using the top global filter bar."""
    nocs = set(selected_nocs or [])
    sports = set(selected_sports or [])
    medals_keep = set(selected_medals or [])

    f_ath = athletes_df.copy() if athletes_df is not None else pd.DataFrame()
    f_med = medals_df.copy() if medals_df is not None else pd.DataFrame()
    f_sched = schedules_df.copy() if schedules_df is not None else pd.DataFrame()
    f_ven = venues_df.copy() if venues_df is not None else pd.DataFrame()

    if nocs:
        if not f_ath.empty and "country_code" in f_ath.columns:
            f_ath = f_ath[f_ath["country_code"].astype(str).isin(nocs)]
        if not f_med.empty and "country_code" in f_med.columns:
            f_med = f_med[f_med["country_code"].astype(str).isin(nocs)]

    if sports:
        if not f_ath.empty:
            if "primary_discipline" in f_ath.columns:
                mask = f_ath["primary_discipline"].astype(str).isin(sports)
                if "disciplines_str" in f_ath.columns:
                    for sp in sports:
                        mask = mask | f_ath["disciplines_str"].fillna("").astype(str).str.contains(sp, regex=False)
                f_ath = f_ath[mask]
        if not f_med.empty and "discipline" in f_med.columns:
            f_med = f_med[f_med["discipline"].astype(str).isin(sports)]
        if not f_sched.empty and "discipline" in f_sched.columns:
            f_sched = f_sched[f_sched["discipline"].astype(str).isin(sports)]
        if not f_ven.empty:
            sp_col = "disciplines_str" if "disciplines_str" in f_ven.columns else ("sports" if "sports" in f_ven.columns else None)
            if sp_col:
                mask = pd.Series(False, index=f_ven.index)
                for sp in sports:
                    mask = mask | f_ven[sp_col].fillna("").astype(str).str.contains(sp, regex=False)
                f_ven = f_ven[mask]

    if not f_med.empty and "medal_type" in f_med.columns:
        if medals_keep:
            f_med = f_med[_normalize_medal_series(f_med["medal_type"]).isin(medals_keep)]
        else:
            f_med = f_med.iloc[0:0]

    # Recompute filtered medals_total cleanly from filtered medals so Gold/Silver/Bronze stay consistent
    if not f_med.empty and "country_code" in f_med.columns and "medal_type" in f_med.columns:
        norm = _normalize_medal_series(f_med["medal_type"])
        piv = pd.crosstab(f_med["country_code"].astype(str), norm)
        for col in ("Gold", "Silver", "Bronze"):
            if col not in piv.columns:
                piv[col] = 0
        f_tot = pd.DataFrame({
            "country_code": piv.index,
            "gold": piv["Gold"].values,
            "silver": piv["Silver"].values,
            "bronze": piv["Bronze"].values,
        })
        f_tot["total"] = f_tot["gold"] + f_tot["silver"] + f_tot["bronze"]

        meta_cols = [c for c in ("country_code", "country", "iso3", "continent") if c in medals_total_df.columns]
        if "country_code" in meta_cols:
            meta = medals_total_df[meta_cols].drop_duplicates(subset=["country_code"])
            f_tot = f_tot.merge(meta, on="country_code", how="left")
        if "country" not in f_tot.columns:
            f_tot["country"] = f_tot["country_code"]
        if not athletes_df.empty and "country_code" in athletes_df.columns:
            ath_counts = f_ath.groupby("country_code").size().rename("n_athletes") if not f_ath.empty else pd.Series(dtype=int)
            f_tot = f_tot.merge(ath_counts, on="country_code", how="left")
            f_tot["n_athletes"] = f_tot["n_athletes"].fillna(0)
            denom = f_tot["n_athletes"].replace(0, float("nan"))
            f_tot["medals_per_10_athletes"] = ((f_tot["total"] / denom) * 10.0).fillna(0.0)
    elif medals_total_df is not None and not medals_total_df.empty and not sports and len(medals_keep) == 3:
        f_tot = medals_total_df.copy()
        if nocs and "country_code" in f_tot.columns:
            f_tot = f_tot[f_tot["country_code"].astype(str).isin(nocs)]
    else:
        f_tot = pd.DataFrame(columns=["country_code", "country", "iso3", "continent", "gold", "silver", "bronze", "total"])

    return f_ath, f_med, f_tot, f_sched, f_ven


def load_assets() -> dict[str, Any]:
    """Load processed parquet datasets and trained joblib bundles once at startup."""
    athletes = _load_parquet(PROCESSED_DIR / "athletes.parquet")
    medals = _load_parquet(PROCESSED_DIR / "medals.parquet")
    medals_total = _load_parquet(PROCESSED_DIR / "medals_total.parquet")
    schedules = _load_parquet(PROCESSED_DIR / "schedules.parquet")
    venues = _load_parquet(PROCESSED_DIR / "venues.parquet")
    noc_features = _load_parquet(PROCESSED_DIR / "noc_features.parquet")
    history_editions = _load_parquet(PROCESSED_DIR / "history_editions.parquet")
    history_noc_editions = _load_parquet(PROCESSED_DIR / "history_noc_editions.parquet")
    history_sport_trends = _load_parquet(PROCESSED_DIR / "history_sport_trends.parquet")

    # Ensure medals_total has total, n_athletes, and medals_per_10_athletes ready on initial load
    if not medals_total.empty:
        medals_total = medals_total.copy()
        if "total" not in medals_total.columns and "total_medals" in medals_total.columns:
            medals_total["total"] = medals_total["total_medals"]
        if not athletes.empty and "country_code" in athletes.columns and "country_code" in medals_total.columns:
            ath_counts = athletes.groupby("country_code").size().rename("n_athletes")
            medals_total = medals_total.merge(ath_counts, on="country_code", how="left")
            medals_total["n_athletes"] = medals_total["n_athletes"].fillna(0)
            denom = medals_total["n_athletes"].replace(0, float("nan"))
            medals_total["medals_per_10_athletes"] = ((medals_total["total"] / denom) * 10.0).fillna(0.0)

    return {
        "athletes": athletes,
        "medals": medals,
        "medals_total": medals_total,
        "schedules": schedules,
        "venues": venues,
        "noc_features": noc_features,
        "history_editions": history_editions,
        "history_noc_editions": history_noc_editions,
        "history_sport_trends": history_sport_trends,
        "medals_bundle": _load_joblib(MODELS_DIR / "medals_bundle.joblib"),
        "archetype_bundle": _load_joblib(MODELS_DIR / "archetype_bundle.joblib"),
        "clusters_bundle": _load_joblib(MODELS_DIR / "clusters_bundle.joblib"),
        "logger": _init_logger(),
    }


def _missing_pipeline_notice() -> str:
    return (
        '<div class="p24-callout">'
        "<strong>Processed data not found.</strong> Run the data and training pipeline first: "
        "<code>python -m src.data.ingest &amp;&amp; python -m src.data.preprocess &amp;&amp; "
        "python -m src.data.features</code>."
        "</div>"
    )


def build_app(assets: dict[str, Any] | None = None) -> gr.Blocks:
    """Construct the full Paris 2024 Gradio Blocks interface."""
    data = assets if assets is not None else load_assets()
    athletes_df: pd.DataFrame = data["athletes"]
    medals_df: pd.DataFrame = data["medals"]
    medals_total_df: pd.DataFrame = data["medals_total"]
    schedules_df: pd.DataFrame = data["schedules"]
    venues_df: pd.DataFrame = data["venues"]
    noc_features_df: pd.DataFrame = data["noc_features"]
    history_editions_df: pd.DataFrame = data.get("history_editions", pd.DataFrame())
    history_noc_editions_df: pd.DataFrame = data.get("history_noc_editions", pd.DataFrame())
    history_sport_trends_df: pd.DataFrame = data.get("history_sport_trends", pd.DataFrame())
    medals_bundle = data["medals_bundle"]
    archetype_bundle = data["archetype_bundle"]
    clusters_bundle = data["clusters_bundle"]
    logger = data["logger"]

    noc_choices = []
    if not athletes_df.empty and "country_code" in athletes_df.columns:
        meta_col = "country" if "country" in athletes_df.columns else "country_code"
        pairs = athletes_df[["country_code", meta_col]].dropna().drop_duplicates()
        noc_choices = sorted(
            [(f"{row['country_code']} - {row[meta_col]}", str(row["country_code"])) for _, row in pairs.iterrows()],
            key=lambda x: x[0],
        )

    sport_set: set[str] = set()
    if not athletes_df.empty and "primary_discipline" in athletes_df.columns:
        sport_set.update(athletes_df["primary_discipline"].dropna().astype(str).tolist())
    if not medals_df.empty and "discipline" in medals_df.columns:
        sport_set.update(medals_df["discipline"].dropna().astype(str).tolist())
    sport_choices = sorted(sport_set)

    model_version = str(medals_bundle.get("model_version", "v1")) if medals_bundle else "pending"
    has_data = not athletes_df.empty or not medals_df.empty

    with gr.Blocks(title="Olympics Analytics & MLOps (1896-2024)") as demo:
        gr.HTML(
            value=render_masthead(model_version=model_version, status="healthy" if has_data else "warning"),
            elem_classes=["p24-bare-html"],
        )
        if not has_data:
            gr.HTML(value=_missing_pipeline_notice(), elem_classes=["p24-bare-html"])

        # Global filter bar affecting analytical tabs 1-4
        with gr.Row(elem_classes=["p24-filters-row"]):
            noc_filter = gr.Dropdown(
                choices=noc_choices,
                value=[],
                multiselect=True,
                label="Country (NOC)",
                scale=4,
            )
            sport_filter = gr.Dropdown(
                choices=sport_choices,
                value=[],
                multiselect=True,
                label="Sport / Discipline",
                scale=4,
            )
            medal_filter = gr.CheckboxGroup(
                choices=["Gold", "Silver", "Bronze"],
                value=["Gold", "Silver", "Bronze"],
                label="Medal Type",
                scale=3,
            )
            reset_btn = gr.Button("Reset", variant="secondary", scale=1, min_width=90)

        with gr.Tabs():
            with gr.Tab("Overview & KPIs"):
                ov = build_overview_tab(athletes_df, medals_df, medals_total_df, history_noc_editions_df)
            with gr.Tab("Global & Continental"):
                gv = build_global_tab(medals_df, medals_total_df, history_noc_editions_df)
            with gr.Tab("Athletes"):
                at = build_athletes_tab(athletes_df, history_editions_df)
            with gr.Tab("Schedule & Venues"):
                sc = build_schedule_tab(schedules_df, venues_df)
            with gr.Tab("Historical Trends"):
                hi = build_history_tab(history_editions_df, history_noc_editions_df, history_sport_trends_df)
            with gr.Tab("AI Studio"):
                build_ai_studio_tab(
                    medals_bundle=medals_bundle,
                    archetype_bundle=archetype_bundle,
                    clusters_bundle=clusters_bundle,
                    noc_features_df=noc_features_df,
                    logger=logger,
                )
            with gr.Tab("MLOps & Model Health") as mlops_tab:
                mlops = build_mlops_tab(
                    project_root=PROJECT_ROOT,
                    medals_bundle=medals_bundle,
                    archetype_bundle=archetype_bundle,
                    logger=logger,
                )

        mlops_tab.select(
            fn=mlops["refresh_telemetry_fn"],
            outputs=[mlops["telemetry_html"]],
        )
        demo.load(
            fn=mlops["refresh_telemetry_fn"],
            outputs=[mlops["telemetry_html"]],
        )

        gr.HTML(
            value=(
                '<footer class="p24-footer">'
                '<span>Data: Paris 2024 Olympic Summer Games &amp; 120 Years of Olympic History</span>'
                '<span>Built with Gradio 6, Plotly, CatBoost/LightGBM, SHAP, and Weights &amp; Biases</span>'
                "</footer>"
            ),
            elem_classes=["p24-bare-html"],
        )

        # Reactive handler updating analytical tabs together
        def _sync_analytical_tabs(
            nocs,
            sports,
            medals_sel,
            map_scope,
            map_metric,
            hierarchy_type,
            compare_by,
            ath_query,
            ath_med_only,
            ath_max_cards,
            venue_zoom,
            sched_date,
            sched_venues,
            hist_growth_metric,
            hist_sport_family,
            hist_body_metric,
        ):
            f_ath, f_med, f_tot, f_sched, f_ven = apply_global_filters(
                athletes_df, medals_df, medals_total_df, schedules_df, venues_df,
                nocs, sports, medals_sel,
            )
            ov_out = refresh_overview_tab(f_ath, f_med, f_tot, history_noc_editions_df, nocs)
            gv_out = refresh_global_tab(
                f_med, f_tot, map_metric, hierarchy_type, compare_by,
                scope=map_scope,
                history_noc_editions_df=history_noc_editions_df,
                selected_nocs=nocs,
                selected_medals=medals_sel,
            )
            at_out = refresh_athletes_tab(f_ath, ath_query, ath_med_only, ath_max_cards)
            sc_out = refresh_schedule_tab(f_sched, f_ven, venue_zoom, sched_date, sched_venues)
            hi_out = refresh_history_tab(
                history_editions_df, history_noc_editions_df, history_sport_trends_df,
                nocs, hist_growth_metric, hist_sport_family, hist_body_metric,
            )
            return ov_out + gv_out + at_out + sc_out + hi_out

        def _reset_filters():
            return [], [], ["Gold", "Silver", "Bronze"]

        all_filter_inputs = [
            noc_filter,
            sport_filter,
            medal_filter,
            gv["scope_radio"],
            gv["metric_radio"],
            gv["hierarchy_radio"],
            gv["compare_radio"],
            at["search_box"],
            at["medallists_toggle"],
            at["max_cards"],
            sc["zoom_radio"],
            sc["date_dropdown"],
            sc["venue_dropdown"],
            hi["growth_radio"],
            hi["sport_family_dd"],
            hi["body_metric_radio"],
        ]
        all_filter_outputs = [
            ov["kpi_html"],
            ov["history_strip"],
            ov["donut_plot"],
            ov["standings_plot"],
            ov["race_plot"],
            ov["standings_table"],
            gv["choropleth_plot"],
            gv["hierarchy_plot"],
            gv["comparison_plot"],
            at["cards_html"],
            at["age_plot"],
            at["parity_plot"],
            at["roster_table"],
            sc["venue_map"],
            sc["gantt_plot"],
            sc["schedule_tbl"],
            hi["kpis_html"],
            hi["growth_plot"],
            hi["trajectory_plot"],
            hi["body_plot"],
            hi["leaders_table"],
        ]

        for comp in (noc_filter, sport_filter, medal_filter):
            comp.change(fn=_sync_analytical_tabs, inputs=all_filter_inputs, outputs=all_filter_outputs)

        # Local tab controls also respect active global filters
        for comp in (gv["scope_radio"], gv["metric_radio"], gv["hierarchy_radio"], gv["compare_radio"]):
            comp.change(
                fn=lambda nocs, sports, msel, sc_mode, m, h, g: refresh_global_tab(
                    *apply_global_filters(athletes_df, medals_df, medals_total_df, schedules_df, venues_df, nocs, sports, msel)[1:3],
                    m, h, g,
                    scope=sc_mode,
                    history_noc_editions_df=history_noc_editions_df,
                    selected_nocs=nocs,
                    selected_medals=msel,
                ),
                inputs=[noc_filter, sport_filter, medal_filter, gv["scope_radio"], gv["metric_radio"], gv["hierarchy_radio"], gv["compare_radio"]],
                outputs=[gv["choropleth_plot"], gv["hierarchy_plot"], gv["comparison_plot"]],
            )

        for comp in (hi["growth_radio"], hi["sport_family_dd"], hi["body_metric_radio"]):
            comp.change(
                fn=lambda nocs, gm, sf, bm: refresh_history_tab(
                    history_editions_df, history_noc_editions_df, history_sport_trends_df,
                    nocs, gm, sf, bm,
                ),
                inputs=[noc_filter, hi["growth_radio"], hi["sport_family_dd"], hi["body_metric_radio"]],
                outputs=[hi["kpis_html"], hi["growth_plot"], hi["trajectory_plot"], hi["body_plot"], hi["leaders_table"]],
            )

        for comp in (at["search_box"], at["medallists_toggle"], at["max_cards"]):
            comp.change(
                fn=lambda nocs, sports, msel, q, mo, mc: refresh_athletes_tab(
                    apply_global_filters(athletes_df, medals_df, medals_total_df, schedules_df, venues_df, nocs, sports, msel)[0],
                    q, mo, mc,
                ),
                inputs=[noc_filter, sport_filter, medal_filter, at["search_box"], at["medallists_toggle"], at["max_cards"]],
                outputs=[at["cards_html"], at["age_plot"], at["parity_plot"], at["roster_table"]],
            )

        for comp in (sc["zoom_radio"], sc["date_dropdown"], sc["venue_dropdown"]):
            comp.change(
                fn=lambda nocs, sports, msel, z, d, v: refresh_schedule_tab(
                    *apply_global_filters(athletes_df, medals_df, medals_total_df, schedules_df, venues_df, nocs, sports, msel)[3:5],
                    z, d, v,
                ),
                inputs=[noc_filter, sport_filter, medal_filter, sc["zoom_radio"], sc["date_dropdown"], sc["venue_dropdown"]],
                outputs=[sc["venue_map"], sc["gantt_plot"], sc["schedule_tbl"]],
            )

        reset_btn.click(
            fn=_reset_filters,
            outputs=[noc_filter, sport_filter, medal_filter],
        ).then(
            fn=_sync_analytical_tabs,
            inputs=all_filter_inputs,
            outputs=all_filter_outputs,
        )

    return demo


theme = build_theme()
demo = build_app()

if __name__ == "__main__":
    raw_port = os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860"
    default_host = "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", default_host),
        server_port=int(raw_port),
        theme=theme,
        css=CUSTOM_CSS,
        head=HEAD_HTML,
    )
