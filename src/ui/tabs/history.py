"""Tab 5: Historical Summer Olympics Trends (1896-2024)."""

from __future__ import annotations

from typing import Any

import gradio as gr
import pandas as pd

from src.ui.charts import (
    make_history_gender_parity_chart,
    make_history_growth_chart,
    make_history_noc_trajectory,
    make_history_sport_evolution,
)
from src.ui.components import render_metric_cards, render_section_head

GROWTH_CHOICES = [
    ("Athletes", "n_athletes"),
    ("Events", "n_events"),
    ("Countries (NOCs)", "n_nocs"),
    ("Total Medals", "total_medals"),
]

BODY_METRIC_CHOICES = [
    ("Height (cm)", "mean_height_cm"),
    ("Weight (kg)", "mean_weight_kg"),
    ("Age (yrs)", "mean_age"),
]


def _compute_history_kpis(
    editions_df: pd.DataFrame | None,
    noc_editions_df: pd.DataFrame | None,
    selected_nocs: list[str] | None,
) -> str:
    n_editions = int(len(editions_df)) if (editions_df is not None and not editions_df.empty) else 0
    if editions_df is not None and not editions_df.empty and "year" in editions_df.columns:
        yrs = pd.to_numeric(editions_df["year"], errors="coerce").dropna()
        span = f"{int(yrs.min())}-{int(yrs.max())}" if not yrs.empty else "N/A"
    else:
        span = "N/A"

    f_rise = "N/A"
    if editions_df is not None and not editions_df.empty and "female_share" in editions_df.columns:
        ordered = editions_df.sort_values("year")
        first_pct = float(pd.to_numeric(ordered["female_share"].iloc[0], errors="coerce") or 0.0) * 100.0
        last_pct = float(pd.to_numeric(ordered["female_share"].iloc[-1], errors="coerce") or 0.0) * 100.0
        f_rise = f"{first_pct:.1f}% to {last_pct:.1f}%"

    total_medals = 0
    med_sub = "All NOCs (1896-2024)"
    if noc_editions_df is not None and not noc_editions_df.empty and "total" in noc_editions_df.columns:
        sub = noc_editions_df
        if selected_nocs and "country_code" in sub.columns:
            sub = sub[sub["country_code"].astype(str).isin(selected_nocs)]
            med_sub = f"Filtered: {', '.join(selected_nocs[:4])}" + ("..." if len(selected_nocs) > 4 else "")
        total_medals = int(pd.to_numeric(sub["total"], errors="coerce").fillna(0).sum())

    return render_metric_cards(
        [
            ("Summer Editions", f"{n_editions:,}", "Incl. 1906 Intercalated"),
            ("Games Span", span, "Tokyo 2020 omitted"),
            ("Female Share Rise", f_rise, "1896 to 2024"),
            ("All-Time Medals (Filter)", f"{total_medals:,}", med_sub),
        ],
        columns=4,
    )


def _all_time_noc_leaders(
    noc_editions_df: pd.DataFrame | None,
    selected_nocs: list[str] | None,
    top_n: int = 40,
) -> pd.DataFrame:
    cols = ["NOC", "Country", "Continent", "Editions", "Gold", "Silver", "Bronze", "Total", "Peak Year", "Peak Medals"]
    if noc_editions_df is None or noc_editions_df.empty:
        return pd.DataFrame(columns=cols)

    df = noc_editions_df.copy()
    if selected_nocs and "country_code" in df.columns:
        df = df[df["country_code"].astype(str).isin(selected_nocs)]
    if df.empty:
        return pd.DataFrame(columns=cols)

    for num_col in ("gold", "silver", "bronze", "total"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0).astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)

    # Latest metadata name/continent per NOC
    meta = (
        df.sort_values("year")
        .groupby("country_code", as_index=False)
        .agg(Country=("country", "last"), Continent=("continent", "last"))
    )
    totals = (
        df.groupby("country_code", as_index=False)
        .agg(
            Editions=("year", "nunique"),
            Gold=("gold", "sum"),
            Silver=("silver", "sum"),
            Bronze=("bronze", "sum"),
            Total=("total", "sum"),
        )
    )
    peak_idx = df.sort_values(["total", "year"], ascending=[False, False]).groupby("country_code").head(1)
    peaks = peak_idx[["country_code", "year", "total"]].rename(
        columns={"year": "Peak Year", "total": "Peak Medals"}
    )

    out = totals.merge(meta, on="country_code", how="left").merge(peaks, on="country_code", how="left")
    out = out.rename(columns={"country_code": "NOC"})
    out = out.sort_values(["Total", "Gold", "Silver", "Bronze"], ascending=False).head(top_n)
    return out[cols].reset_index(drop=True)


def build_history_tab(
    history_editions_df: pd.DataFrame | None,
    history_noc_editions_df: pd.DataFrame | None,
    history_sport_trends_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Mount Historical Trends (1896-2024) tab with precomputed Plotly values."""
    families: list[str] = []
    if history_sport_trends_df is not None and not history_sport_trends_df.empty and "sport_family" in history_sport_trends_df.columns:
        families = sorted(history_sport_trends_df["sport_family"].dropna().astype(str).unique().tolist())
    default_family = "Aquatics" if "Aquatics" in families else (families[0] if families else "")

    init_kpis = _compute_history_kpis(history_editions_df, history_noc_editions_df, None)
    init_growth = make_history_growth_chart(history_editions_df, metric="n_athletes")
    init_parity = make_history_gender_parity_chart(history_editions_df)
    init_traj = make_history_noc_trajectory(history_noc_editions_df, selected_nocs=None, top_n=5)
    init_body = make_history_sport_evolution(history_sport_trends_df, sport_family=default_family, metric="mean_height_cm")
    init_leaders = _all_time_noc_leaders(history_noc_editions_df, selected_nocs=None, top_n=40)

    kpis_html = gr.HTML(value=init_kpis, elem_classes=["p24-bare-html"])
    gr.HTML(
        value=(
            '<div class="p24-callout" style="margin-bottom:14px;">'
            "<strong>Historical scope note:</strong> Historical Kaggle data covers Summer Games from 1896 to 2016 "
            "(including the 1906 Intercalated Games) and omits <strong>Tokyo 2020</strong>. "
            "Paris 2024 counts disciplines separately (45 vs 34 in 2016). Team medals are deduplicated per event and NOC."
            "</div>"
        ),
        elem_classes=["p24-bare-html"],
    )

    gr.HTML(
        value=render_section_head(
            "Growth Timeline & Gender Parity",
            "Track scale expansion and female participation across 30 Summer Olympic editions.",
        ),
        elem_classes=["p24-bare-html"],
    )
    growth_radio = gr.Radio(
        choices=GROWTH_CHOICES,
        value="n_athletes",
        label="Growth Metric",
    )
    with gr.Row():
        with gr.Column(scale=7):
            growth_plot = gr.Plot(value=init_growth, show_label=False)
        with gr.Column(scale=5):
            parity_plot = gr.Plot(value=init_parity, show_label=False)

    gr.HTML(
        value=render_section_head(
            "Country Medal Trajectory",
            "Controlled by the global Country (NOC) selector at the top. Defaults to the top 5 all-time powers when unfiltered.",
        ),
        elem_classes=["p24-bare-html"],
    )
    trajectory_plot = gr.Plot(value=init_traj, show_label=False)

    gr.HTML(
        value=render_section_head(
            "Athlete Body Evolution by Sport Family",
            "Uses non-zero historical height and weight observations. In 2024, only Ball/Court Team (316 Rugby Sevens athletes) reported both height and weight.",
        ),
        elem_classes=["p24-bare-html"],
    )
    with gr.Row():
        sport_family_dd = gr.Dropdown(
            choices=families,
            value=default_family if default_family else None,
            label="Sport Family",
            scale=5,
        )
        body_metric_radio = gr.Radio(
            choices=BODY_METRIC_CHOICES,
            value="mean_height_cm",
            label="Physical Metric",
            scale=7,
        )
    body_plot = gr.Plot(value=init_body, show_label=False)

    gr.HTML(
        value=render_section_head(
            "All-Time NOC Leaders (1896-2024)",
            "Deduplicated medal counts across all editions present in the combined dataset.",
        ),
        elem_classes=["p24-bare-html"],
    )
    leaders_table = gr.Dataframe(
        value=init_leaders,
        interactive=False,
        wrap=False,
        show_search="filter",
        buttons=["copy"],
    )

    return {
        "kpis_html": kpis_html,
        "growth_radio": growth_radio,
        "growth_plot": growth_plot,
        "parity_plot": parity_plot,
        "trajectory_plot": trajectory_plot,
        "sport_family_dd": sport_family_dd,
        "body_metric_radio": body_metric_radio,
        "body_plot": body_plot,
        "leaders_table": leaders_table,
    }


def refresh_history_tab(
    history_editions_df: pd.DataFrame | None,
    history_noc_editions_df: pd.DataFrame | None,
    history_sport_trends_df: pd.DataFrame | None,
    selected_nocs: list[str] | None,
    growth_metric: str,
    sport_family: str,
    body_metric: str,
) -> tuple[Any, ...]:
    """Recompute reactive Historical Trends outputs."""
    return (
        _compute_history_kpis(history_editions_df, history_noc_editions_df, selected_nocs),
        make_history_growth_chart(history_editions_df, metric=growth_metric),
        make_history_noc_trajectory(history_noc_editions_df, selected_nocs=selected_nocs, top_n=5),
        make_history_sport_evolution(history_sport_trends_df, sport_family=sport_family, metric=body_metric),
        _all_time_noc_leaders(history_noc_editions_df, selected_nocs=selected_nocs, top_n=40),
    )
