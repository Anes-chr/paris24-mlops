"""Tab 4: Competition schedule Gantt timeline and Paris 2024 venue map."""

from __future__ import annotations

from typing import Any

import gradio as gr
import pandas as pd

from src.ui.charts import make_schedule_gantt, make_venue_map
from src.ui.components import render_section_head


def _unique_dates(schedules_df: pd.DataFrame) -> list[str]:
    if schedules_df is None or schedules_df.empty:
        return []
    col = "start_date" if "start_date" in schedules_df.columns else ("date" if "date" in schedules_df.columns else None)
    if not col:
        return []
    dates = pd.to_datetime(schedules_df[col], errors="coerce").dropna().dt.strftime("%Y-%m-%d").unique()
    return sorted(dates.tolist())


def _unique_venues(schedules_df: pd.DataFrame, venues_df: pd.DataFrame) -> list[str]:
    vals: set[str] = set()
    if venues_df is not None and not venues_df.empty and "venue" in venues_df.columns:
        vals.update(venues_df["venue"].dropna().astype(str).tolist())
    elif schedules_df is not None and not schedules_df.empty and "venue" in schedules_df.columns:
        vals.update(schedules_df["venue"].dropna().astype(str).tolist())
    return sorted(vals)


def filter_schedule(
    schedules_df: pd.DataFrame,
    date_choice: str,
    venue_choices: list[str] | None,
) -> pd.DataFrame:
    """Apply date and venue filters to the schedule dataframe."""
    if schedules_df is None or schedules_df.empty:
        return pd.DataFrame() if schedules_df is None else schedules_df.copy()
    df = schedules_df
    if date_choice and date_choice != "All dates":
        col = "start_date" if "start_date" in df.columns else ("date" if "date" in df.columns else None)
        if col:
            d_str = pd.to_datetime(df[col], errors="coerce").dt.strftime("%Y-%m-%d")
            df = df[d_str == date_choice]
    if venue_choices and "venue" in df.columns:
        df = df[df["venue"].astype(str).isin(venue_choices)]
    return df


def _schedule_table(df: pd.DataFrame, limit: int = 120) -> pd.DataFrame:
    cols = [
        ("start_date", "Start"),
        ("end_date", "End"),
        ("discipline", "Discipline"),
        ("event", "Event"),
        ("venue", "Venue"),
        ("status", "Status"),
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=[lbl for _, lbl in cols])
    work = df.head(limit)
    out = pd.DataFrame()
    for src, lbl in cols:
        if src in work.columns:
            out[lbl] = work[src].fillna("").astype(str)
        else:
            out[lbl] = ""
    return out


def build_schedule_tab(
    schedules_df: pd.DataFrame,
    venues_df: pd.DataFrame,
) -> dict[str, Any]:
    """Mount Tab 4 schedule timeline and interactive Paris venue map."""
    date_choices = ["All dates"] + _unique_dates(schedules_df)
    venue_choices = _unique_venues(schedules_df, venues_df)

    gr.HTML(
        value=render_section_head(
            "Venues & Map",
            "Rendered with MapLibre OpenStreetMap tiles; no API token required.",
        ),
        elem_classes=["p24-bare-html"],
    )
    with gr.Row():
        zoom_radio = gr.Radio(
            choices=["Paris Metro", "Ile-de-France", "All France + Tahiti"],
            value="Paris Metro",
            label="Map Extent",
            scale=5,
        )
        date_dropdown = gr.Dropdown(
            choices=date_choices,
            value="All dates",
            label="Session Date",
            scale=3,
        )
        venue_dropdown = gr.Dropdown(
            choices=venue_choices,
            value=[],
            multiselect=True,
            label="Venue Filter",
            scale=4,
        )

    venue_map = gr.Plot(
        value=make_venue_map(venues_df, zoom_mode="Paris Metro"),
        show_label=False,
    )

    gr.HTML(
        value=render_section_head(
            "Competition Schedule Timeline",
            "Filtered by the global sport selector plus session date and venue controls above.",
        ),
        elem_classes=["p24-bare-html"],
    )
    gantt_plot = gr.Plot(
        value=make_schedule_gantt(schedules_df),
        show_label=False,
    )
    schedule_tbl = gr.Dataframe(
        value=_schedule_table(schedules_df, limit=120),
        interactive=False,
        wrap=False,
        show_search="filter",
        buttons=["copy"],
    )

    return {
        "zoom_radio": zoom_radio,
        "date_dropdown": date_dropdown,
        "venue_dropdown": venue_dropdown,
        "venue_map": venue_map,
        "gantt_plot": gantt_plot,
        "schedule_tbl": schedule_tbl,
    }


def refresh_schedule_tab(
    schedules_df: pd.DataFrame,
    venues_df: pd.DataFrame,
    zoom_mode: str,
    date_choice: str,
    venue_choices: list[str] | None,
) -> tuple[Any, ...]:
    """Recompute venue map, schedule timeline, and session table."""
    filtered_sched = filter_schedule(schedules_df, date_choice, venue_choices)
    filtered_venues = venues_df
    if venue_choices and venues_df is not None and not venues_df.empty and "venue" in venues_df.columns:
        filtered_venues = venues_df[venues_df["venue"].astype(str).isin(venue_choices)]
    return (
        make_venue_map(filtered_venues, zoom_mode=zoom_mode),
        make_schedule_gantt(filtered_sched),
        _schedule_table(filtered_sched, limit=120),
    )
