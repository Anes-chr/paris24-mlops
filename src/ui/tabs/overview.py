"""Tab 1: Overview KPIs, medal breakdown, standings, and cumulative race."""

from __future__ import annotations

import html
from typing import Any

import gradio as gr
import pandas as pd

from src.ui.charts import (
    make_medal_donut,
    make_top_standings_bar,
)
from src.ui.components import (
    MEDAL_RACE_CSS,
    MEDAL_RACE_JS,
    render_animated_medal_race,
    render_kpi_strip,
    render_section_head,
)


def render_history_context_strip(
    history_noc_editions_df: pd.DataFrame | None,
    selected_nocs: list[str] | None = None,
) -> str:
    """Render a compact 1-line 1896-2024 historical context bar under the KPI strip."""
    if history_noc_editions_df is None or history_noc_editions_df.empty:
        return ""
    df = history_noc_editions_df.copy()
    df["total"] = pd.to_numeric(df["total"], errors="coerce").fillna(0).astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)

    if selected_nocs and "country_code" in df.columns:
        sub = df[df["country_code"].astype(str).isin(selected_nocs)]
        if sub.empty:
            lead = "Paris 2024 shown here."
            text = "No 1896-2024 historical records found for the selected NOC filter (Tokyo 2020 omitted from Kaggle history)."
        else:
            parts = []
            for code in selected_nocs[:4]:
                c_df = sub[sub["country_code"].astype(str) == str(code)]
                if not c_df.empty:
                    med = int(c_df["total"].sum())
                    eds = int(c_df["year"].nunique())
                    parts.append(f"{code}: {med:,} medals across {eds} editions")
            if len(selected_nocs) > 4:
                parts.append(f"+{len(selected_nocs) - 4} more NOCs")
            lead = "Paris 2024 shown here."
            text = "All-time totals in the Historical Trends tab (1896-2024, excl. Tokyo 2020): " + " | ".join(parts) + "."
    else:
        n_ed = int(df["year"].nunique())
        total_hist = int(df["total"].sum())
        lead = "All charts on this tab show Paris 2024 only."
        text = (
            f"See the Historical Trends tab for 1896-2024 data "
            f"({n_ed} editions, incl. 1906, {total_hist:,} deduplicated medals; Tokyo 2020 omitted)."
        )
    return (
        '<div class="p24-callout" style="margin:-4px 0 14px 0;padding:8px 14px;font-size:12.5px;">'
        f"<strong>{html.escape(lead)}</strong> {html.escape(text)}"
        "</div>"
    )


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
        medals_sub = f"G {gold:,} / S {silver:,} / B {bronze:,} · Paris 2024"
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
    history_noc_editions_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Mount Tab 1 components and return output handles for global filtering."""
    kpis = compute_overview_kpis(athletes_df, medals_df, medals_total_df)
    kpi_html = gr.HTML(value=render_kpi_strip(kpis), elem_classes=["p24-bare-html"])
    history_strip = gr.HTML(
        value=render_history_context_strip(history_noc_editions_df, None),
        elem_classes=["p24-bare-html"],
    )

    with gr.Row():
        with gr.Column(scale=5):
            donut_plot = gr.Plot(value=make_medal_donut(medals_df), show_label=False)
        with gr.Column(scale=7):
            standings_plot = gr.Plot(value=make_top_standings_bar(medals_total_df, top_n=10), show_label=False)

    gr.HTML(
        value=render_section_head(
            "Daily Medal Progression",
            "Press Play or drag the slider to animate cumulative medals day by day.",
        ),
        elem_classes=["p24-bare-html"],
    )
    race_plot = gr.HTML(
        value=render_animated_medal_race(medals_df, top_n=10),
        css_template=MEDAL_RACE_CSS,
        js_on_load=MEDAL_RACE_JS,
        elem_classes=["p24-bare-html"],
    )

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
        "history_strip": history_strip,
        "donut_plot": donut_plot,
        "standings_plot": standings_plot,
        "race_plot": race_plot,
        "standings_table": standings_table,
    }


def refresh_overview_tab(
    athletes_df: pd.DataFrame,
    medals_df: pd.DataFrame,
    medals_total_df: pd.DataFrame,
    history_noc_editions_df: pd.DataFrame | None = None,
    selected_nocs: list[str] | None = None,
) -> tuple[Any, ...]:
    """Recompute all Tab 1 outputs from filtered dataframes."""
    kpis = compute_overview_kpis(athletes_df, medals_df, medals_total_df)
    return (
        render_kpi_strip(kpis),
        render_history_context_strip(history_noc_editions_df, selected_nocs),
        make_medal_donut(medals_df),
        make_top_standings_bar(medals_total_df, top_n=10),
        render_animated_medal_race(medals_df, top_n=10),
        _standings_preview(medals_total_df, top_n=15),
    )
