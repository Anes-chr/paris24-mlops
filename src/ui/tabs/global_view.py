"""Tab 2: Global choropleth map, medal hierarchy, and side-by-side comparisons."""

from __future__ import annotations

from typing import Any

import gradio as gr
import pandas as pd

from src.ui.charts import (
    make_choropleth_map,
    make_comparison_bar,
    make_hierarchy_chart,
)
from src.ui.components import render_section_head

METRIC_CHOICES = [
    ("Total medals", "total"),
    ("Gold medals", "gold"),
    ("Medals per 10 athletes", "medals_per_10_athletes"),
]

SCOPE_CHOICES = [
    ("Paris 2024", "paris2024"),
    ("All-Time (1896-2024)", "all_time"),
]


def aggregate_all_time_nocs(
    history_noc_editions_df: pd.DataFrame | None,
    selected_nocs: list[str] | None = None,
    selected_medals: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate 1896-2024 NOC totals cleanly for choropleth and comparison bars."""
    cols = ["country_code", "country", "iso3", "continent", "gold", "silver", "bronze", "total", "n_athletes", "medals_per_10_athletes"]
    if history_noc_editions_df is None or history_noc_editions_df.empty:
        return pd.DataFrame(columns=cols)
    df = history_noc_editions_df.copy()
    if selected_nocs and "country_code" in df.columns:
        df = df[df["country_code"].astype(str).isin(selected_nocs)]
    if df.empty:
        return pd.DataFrame(columns=cols)

    for col in ("gold", "silver", "bronze", "n_athletes"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    keep = set(selected_medals) if selected_medals is not None else {"Gold", "Silver", "Bronze"}
    if "Gold" not in keep:
        df["gold"] = 0
    if "Silver" not in keep:
        df["silver"] = 0
    if "Bronze" not in keep:
        df["bronze"] = 0
    df["total"] = df["gold"] + df["silver"] + df["bronze"]

    meta = (
        df.sort_values("year")
        .groupby("country_code", as_index=False)
        .agg(country=("country", "last"), iso3=("iso3", "last"), continent=("continent", "last"))
    )
    agg = (
        df.groupby("country_code", as_index=False)[["gold", "silver", "bronze", "total", "n_athletes"]]
        .sum()
    )
    out = agg.merge(meta, on="country_code", how="left")
    denom = out["n_athletes"].replace(0, float("nan"))
    out["medals_per_10_athletes"] = ((out["total"] / denom) * 10.0).fillna(0.0)
    return out[cols]


def build_global_tab(
    medals_df: pd.DataFrame,
    medals_total_df: pd.DataFrame,
    history_noc_editions_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Mount Tab 2 components and return handles for reactive updates."""
    del history_noc_editions_df
    gr.HTML(
        value=render_section_head(
            "World Medal Geography",
            "Toggle Dataset Scope to compare Paris 2024 against all-time 1896-2024 totals (hierarchy remains Paris 2024 disciplines).",
        ),
        elem_classes=["p24-bare-html"],
    )
    with gr.Row():
        scope_radio = gr.Radio(
            choices=SCOPE_CHOICES,
            value="paris2024",
            label="Dataset Scope",
            scale=3,
        )
        metric_radio = gr.Radio(
            choices=METRIC_CHOICES,
            value="total",
            label="Map Metric",
            scale=4,
        )
        hierarchy_radio = gr.Radio(
            choices=[("Sunburst", "sunburst"), ("Treemap", "treemap")],
            value="sunburst",
            label="Hierarchy View",
            scale=2,
        )
        compare_radio = gr.Radio(
            choices=[("By Country", "country"), ("By Continent", "continent")],
            value="country",
            label="Comparison Grouping",
            scale=3,
        )

    with gr.Row():
        with gr.Column(scale=7):
            choropleth_plot = gr.Plot(
                value=make_choropleth_map(medals_total_df, metric="total"),
                show_label=False,
            )
        with gr.Column(scale=5):
            hierarchy_plot = gr.Plot(
                value=make_hierarchy_chart(medals_df, chart_type="sunburst"),
                show_label=False,
            )

    gr.HTML(
        value=render_section_head(
            "Side-by-Side Medal Comparison",
            "Compares Gold, Silver, and Bronze counts across the leading filtered delegations or continents.",
        ),
        elem_classes=["p24-bare-html"],
    )
    comparison_plot = gr.Plot(
        value=make_comparison_bar(medals_total_df, group_by="country", top_n=10),
        show_label=False,
    )

    return {
        "scope_radio": scope_radio,
        "metric_radio": metric_radio,
        "hierarchy_radio": hierarchy_radio,
        "compare_radio": compare_radio,
        "choropleth_plot": choropleth_plot,
        "hierarchy_plot": hierarchy_plot,
        "comparison_plot": comparison_plot,
    }


def refresh_global_tab(
    medals_df: pd.DataFrame,
    medals_total_df: pd.DataFrame,
    metric: str,
    hierarchy_type: str,
    group_by: str,
    scope: str = "paris2024",
    history_noc_editions_df: pd.DataFrame | None = None,
    selected_nocs: list[str] | None = None,
    selected_medals: list[str] | None = None,
) -> tuple[Any, ...]:
    """Recompute all Tab 2 figures when global or local controls change."""
    if scope == "all_time" and history_noc_editions_df is not None and not history_noc_editions_df.empty:
        map_df = aggregate_all_time_nocs(
            history_noc_editions_df,
            selected_nocs=selected_nocs,
            selected_medals=selected_medals,
        )
    else:
        map_df = medals_total_df
    return (
        make_choropleth_map(map_df, metric=metric),
        make_hierarchy_chart(medals_df, chart_type=hierarchy_type),
        make_comparison_bar(map_df, group_by=group_by, top_n=10),
    )
