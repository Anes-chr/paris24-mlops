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


def build_global_tab(
    medals_df: pd.DataFrame,
    medals_total_df: pd.DataFrame,
) -> dict[str, Any]:
    """Mount Tab 2 components and return handles for reactive updates."""
    gr.HTML(
        value=render_section_head(
            "World Medal Geography",
            "Switch the shading metric to compare raw totals against delegation efficiency.",
        ),
        elem_classes=["p24-bare-html"],
    )
    with gr.Row():
        metric_radio = gr.Radio(
            choices=METRIC_CHOICES,
            value="total",
            label="Map Metric",
            scale=6,
        )
        hierarchy_radio = gr.Radio(
            choices=[("Sunburst", "sunburst"), ("Treemap", "treemap")],
            value="sunburst",
            label="Hierarchy View",
            scale=3,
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
) -> tuple[Any, ...]:
    """Recompute all Tab 2 figures when global or local controls change."""
    return (
        make_choropleth_map(medals_total_df, metric=metric),
        make_hierarchy_chart(medals_df, chart_type=hierarchy_type),
        make_comparison_bar(medals_total_df, group_by=group_by, top_n=10),
    )
