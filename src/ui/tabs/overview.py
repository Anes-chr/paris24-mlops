"""Tab 1: Overview KPIs, medal breakdown, standings, and cumulative race."""

from __future__ import annotations

from typing import Any

import gradio as gr
import pandas as pd

from src.ui.charts import (
    make_cumulative_medal_race,
    make_medal_donut,
    make_top_standings_bar,
)
from src.ui.components import render_kpi_strip, render_section_head


def compute_overview_kpis(
    athletes_df: pd.DataFrame,
    medals_df: pd.DataFrame,
    medals_total_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute filtered KPI summary values for the top strip."""
    n_athletes = int(athletes_df["code"].nunique()) if (athletes_df is not None and not athletes_df.empty and "code" in athletes_df.columns) else (len(athletes_df) if athletes_df is not None else 0)
    if athletes_df is not None and not athletes_df.empty and "country_code" in athletes_df.columns:
        n_countries = int(athletes_df["country_code"].nunique())
    elif medals_total_df is not None and not medals_total_df.empty and "country_code" in medals_total_df.columns:
        n_countries = int(medals_total_df["country_code"].nunique())
    else:
        n_countries = 0

    if athletes_df is not None and not athletes_df.empty and "primary_discipline" in athletes_df.columns:
        n_sports = int(athletes_df["primary_discipline"].dropna().nunique())
    elif medals_df is not None and not medals_df.empty and "discipline" in medals_df.columns:
        n_sports = int(medals_df["discipline"].dropna().nunique())
    else:
        n_sports = 0

    if medals_df is not None and not medals_df.empty and "event" in medals_df.columns:
        if "discipline" in medals_df.columns:
            n_events = int(medals_df[["discipline", "event"]].dropna().drop_duplicates().shape[0])
        else:
            n_events = int(medals_df["event"].dropna().nunique())
    else:
        n_events = 0

    if medals_df is not None and not medals_df.empty:
        total_medals = len(medals_df)
        gold = 0
        silver = 0
        bronze = 0
        if "medal_type" in medals_df.columns:
            norm = medals_df["medal_type"].astype(str).str.replace(" Medal", "", regex=False).str.strip().str.title()
            gold = int((norm == "Gold").sum())
            silver = int((norm == "Silver").sum())
            bronze = int((norm == "Bronze").sum())
        medals_sub = f"G {gold:,} / S {silver:,} / B {bronze:,}"
    else:
        total_medals = 0
        medals_sub = "No medals in filter"

    height_note = ""
    if athletes_df is not None and not athletes_df.empty and "height_cm" in athletes_df.columns:
        reported = int(athletes_df["height_cm"].notna().sum())
        pct = (reported / len(athletes_df)) * 100.0 if len(athletes_df) else 0.0
        height_note = f"{pct:.0f}% height reported"

    return {
        "athletes": n_athletes,
        "athletes_sub": height_note,
        "countries": n_countries,
        "countries_sub": "Active delegations",
        "sports": n_sports,
        "sports_sub": "Primary disciplines",
        "events": n_events,
        "events_sub": "Medal events",
        "total_medals": total_medals,
        "medals_sub": medals_sub,
    }


def _standings_preview(medals_total_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    if medals_total_df is None or medals_total_df.empty:
        return pd.DataFrame(columns=["Rank", "NOC", "Country", "Continent", "Gold", "Silver", "Bronze", "Total"])
    df = medals_total_df.copy()
    for col in ("gold", "silver", "bronze", "total", "total_medals"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    if "total" not in df.columns:
        if "total_medals" in df.columns:
            df["total"] = df["total_medals"]
        else:
            df["total"] = df.get("gold", 0) + df.get("silver", 0) + df.get("bronze", 0)
    df = df.sort_values(["total", "gold", "silver", "bronze"], ascending=False).head(top_n)
    out = pd.DataFrame()
    out["Rank"] = range(1, len(df) + 1)
    out["NOC"] = df["country_code"].values if "country_code" in df.columns else ""
    out["Country"] = df["country"].values if "country" in df.columns else ""
    out["Continent"] = df["continent"].values if "continent" in df.columns else "Other"
    out["Gold"] = df["gold"].values if "gold" in df.columns else 0
    out["Silver"] = df["silver"].values if "silver" in df.columns else 0
    out["Bronze"] = df["bronze"].values if "bronze" in df.columns else 0
    out["Total"] = df["total"].values
    return out


def build_overview_tab(
    athletes_df: pd.DataFrame,
    medals_df: pd.DataFrame,
    medals_total_df: pd.DataFrame,
) -> dict[str, Any]:
    """Mount Tab 1 components and return output handles for global filtering."""
    kpis = compute_overview_kpis(athletes_df, medals_df, medals_total_df)
    kpi_html = gr.HTML(value=render_kpi_strip(kpis), elem_classes=["p24-bare-html"])

    with gr.Row():
        with gr.Column(scale=5):
            donut_plot = gr.Plot(value=make_medal_donut(medals_df), show_label=False)
        with gr.Column(scale=7):
            standings_plot = gr.Plot(value=make_top_standings_bar(medals_total_df, top_n=10), show_label=False)

    gr.HTML(
        value=render_section_head(
            "Daily Medal Progression",
            "Use the play button beneath the timeline to step through cumulative medals by day.",
        ),
        elem_classes=["p24-bare-html"],
    )
    race_plot = gr.Plot(value=make_cumulative_medal_race(medals_df, top_n=10), show_label=False)

    gr.HTML(
        value=render_section_head("Leading Delegations"),
        elem_classes=["p24-bare-html"],
    )
    standings_table = gr.Dataframe(
        value=_standings_preview(medals_total_df, top_n=15),
        interactive=False,
        wrap=False,
        show_search="filter",
        buttons=["copy"],
    )

    return {
        "kpi_html": kpi_html,
        "donut_plot": donut_plot,
        "standings_plot": standings_plot,
        "race_plot": race_plot,
        "standings_table": standings_table,
    }


def refresh_overview_tab(
    athletes_df: pd.DataFrame,
    medals_df: pd.DataFrame,
    medals_total_df: pd.DataFrame,
) -> tuple[Any, ...]:
    """Recompute all Tab 1 outputs from filtered dataframes."""
    kpis = compute_overview_kpis(athletes_df, medals_df, medals_total_df)
    return (
        render_kpi_strip(kpis),
        make_medal_donut(medals_df),
        make_top_standings_bar(medals_total_df, top_n=10),
        make_cumulative_medal_race(medals_df, top_n=10),
        _standings_preview(medals_total_df, top_n=15),
    )
