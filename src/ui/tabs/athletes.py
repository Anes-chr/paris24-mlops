"""Tab 3: Athlete search, profile cards, age distribution, and gender parity."""

from __future__ import annotations

import html
from typing import Any

import gradio as gr
import pandas as pd

from src.ui.charts import make_age_distribution, make_gender_parity_bar
from src.ui.components import render_athlete_card, render_section_head


def _render_female_share_milestones(history_editions_df: pd.DataFrame | None) -> str:
    if history_editions_df is None or history_editions_df.empty or "female_share" not in history_editions_df.columns:
        return ""
    milestones = [1896, 1960, 2000, 2016, 2024]
    cards = []
    for yr in milestones:
        row = history_editions_df[pd.to_numeric(history_editions_df["year"], errors="coerce") == yr]
        if row.empty:
            continue
        pct = float(pd.to_numeric(row["female_share"].iloc[0], errors="coerce") or 0.0) * 100.0
        city = str(row["city"].iloc[0]) if "city" in row.columns else ""
        cards.append((f"{yr} {city}".strip(), f"{pct:.1f}%", "Female athletes"))
    if not cards:
        return ""
    # Reuse compact 5-column KPI grid directly
    html_cards = []
    for label, value, sub in cards:
        html_cards.append(
            f'<div class="kpi-card" style="padding:10px 14px;">'
            f'<p class="kpi-label">{html.escape(label)}</p>'
            f'<p class="kpi-value" style="font-size:21px;">{html.escape(value)}</p>'
            f'<p class="kpi-sub">{html.escape(sub)}</p>'
            f"</div>"
        )
    return (
        render_section_head(
            "Historical Female Participation Milestones",
            "Long-run share of female Summer Olympians from the 1896-2024 dataset.",
        )
        + f'<div class="kpi-grid">{"".join(html_cards)}</div>'
    )


def _render_cards_grid(df: pd.DataFrame, limit: int = 6) -> str:
    if df is None or df.empty:
        return '<div class="p24-empty-card">No athletes match the current search and global filters.</div>'
    work = df.copy()
    if "n_medals" in work.columns:
        work["_m"] = pd.to_numeric(work["n_medals"], errors="coerce").fillna(0)
        work = work.sort_values(["_m", "gold"] if "gold" in work.columns else ["_m"], ascending=False)
    sample = work.head(limit)
    cards = [render_athlete_card(row.to_dict()) for _, row in sample.iterrows()]
    return f'<div class="athlete-card-grid">{"".join(cards)}</div>'


def _athletes_table(df: pd.DataFrame, limit: int = 120) -> pd.DataFrame:
    cols_map = [
        ("name", "Athlete"),
        ("country_code", "NOC"),
        ("country", "Country"),
        ("primary_discipline", "Discipline"),
        ("gender", "Gender"),
        ("age", "Age"),
        ("height_cm", "Height (cm)"),
        ("weight_kg", "Weight (kg)"),
        ("n_medals", "Medals"),
        ("coach", "Coach"),
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=[label for _, label in cols_map])
    work = df.copy()
    if "n_medals" in work.columns:
        work["_m"] = pd.to_numeric(work["n_medals"], errors="coerce").fillna(0)
        work = work.sort_values("_m", ascending=False)
    work = work.head(limit)
    out = pd.DataFrame()
    for src, label in cols_map:
        if src in work.columns:
            series = work[src]
            if src in ("height_cm", "weight_kg", "age"):
                out[label] = series.apply(lambda v: "Not reported" if pd.isna(v) or float(v) <= 0 else f"{float(v):.1f}".rstrip("0").rstrip("."))
            elif src == "n_medals":
                out[label] = pd.to_numeric(series, errors="coerce").fillna(0).astype(int)
            else:
                out[label] = series.fillna("Not reported").astype(str)
        else:
            out[label] = "Not reported"
    return out


def filter_athletes_by_query(
    athletes_df: pd.DataFrame,
    query: str,
    medallists_only: bool,
) -> pd.DataFrame:
    """Filter athletes dataframe by free-text search and medallist toggle."""
    if athletes_df is None or athletes_df.empty:
        return pd.DataFrame() if athletes_df is None else athletes_df.copy()
    df = athletes_df
    if medallists_only and "n_medals" in df.columns:
        df = df[pd.to_numeric(df["n_medals"], errors="coerce").fillna(0) > 0]
    q = (query or "").strip().lower()
    if q:
        mask = pd.Series(False, index=df.index)
        for col in ("name", "country", "country_code", "disciplines_str", "events_str", "coach"):
            if col in df.columns:
                mask = mask | df[col].fillna("").astype(str).str.lower().str.contains(q, regex=False)
        df = df[mask]
    return df


def build_athletes_tab(
    athletes_df: pd.DataFrame,
    history_editions_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Mount Tab 3 components and return handles for reactive updates."""
    gr.HTML(
        value=render_section_head(
            "Athlete Profiles",
            "Missing or zero physical measurements in the official feed are flagged as Not reported.",
        ),
        elem_classes=["p24-bare-html"],
    )
    with gr.Row():
        search_box = gr.Textbox(
            label="Search Athlete, Country, Discipline, or Coach",
            placeholder="e.g., Leon Marchand, Algeria, Swimming",
            buttons=["copy"],
            scale=7,
        )
        medallists_toggle = gr.Checkbox(
            label="Medallists only",
            value=False,
            scale=2,
        )
        max_cards = gr.Slider(
            minimum=3,
            maximum=12,
            step=3,
            value=6,
            label="Profile cards shown",
            scale=3,
        )

    cards_html = gr.HTML(
        value=_render_cards_grid(athletes_df, limit=6),
        elem_classes=["p24-bare-html"],
    )

    gr.HTML(
        value=render_section_head("Demographics & Gender Parity"),
        elem_classes=["p24-bare-html"],
    )
    with gr.Row():
        with gr.Column(scale=6):
            age_plot = gr.Plot(value=make_age_distribution(athletes_df), show_label=False)
        with gr.Column(scale=6):
            parity_plot = gr.Plot(value=make_gender_parity_bar(athletes_df), show_label=False)

    milestones_html = _render_female_share_milestones(history_editions_df)
    if milestones_html:
        gr.HTML(value=milestones_html, elem_classes=["p24-bare-html"])

    gr.HTML(
        value=render_section_head("Roster Explorer (up to 120 rows shown)"),
        elem_classes=["p24-bare-html"],
    )
    roster_table = gr.Dataframe(
        value=_athletes_table(athletes_df, limit=120),
        interactive=False,
        wrap=False,
        show_search="filter",
        buttons=["copy"],
    )

    return {
        "search_box": search_box,
        "medallists_toggle": medallists_toggle,
        "max_cards": max_cards,
        "cards_html": cards_html,
        "age_plot": age_plot,
        "parity_plot": parity_plot,
        "roster_table": roster_table,
    }


def refresh_athletes_tab(
    athletes_df: pd.DataFrame,
    query: str,
    medallists_only: bool,
    max_cards: int,
) -> tuple[Any, ...]:
    """Update athlete cards, demographic plots, and table."""
    searched = filter_athletes_by_query(athletes_df, query, medallists_only)
    return (
        _render_cards_grid(searched, limit=int(max_cards)),
        make_age_distribution(searched),
        make_gender_parity_bar(searched),
        _athletes_table(searched, limit=120),
    )
