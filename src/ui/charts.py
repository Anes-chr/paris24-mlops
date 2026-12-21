"""Pure Plotly chart builders for the Paris 2024 Olympic dashboard."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.ui.theme import FONT_STACK, PALETTE

MEDAL_COLORS = {
    "Gold": PALETTE["gold"],
    "Silver": PALETTE["silver"],
    "Bronze": PALETTE["bronze"],
}

CONTINENT_COLORS = {
    "Europe": "#0B4F9C",
    "Asia": "#C99A2E",
    "North America": "#2E7D6F",
    "South America": "#A96B3D",
    "Africa": "#6A4C93",
    "Oceania": "#4C7A9E",
    "Other": "#8D99AE",
}

CLUSTER_PALETTE = [
    "#0B4F9C",
    "#C99A2E",
    "#1B6B4A",
    "#A96B3D",
    "#6B7A94",
    "#7A3B69",
]


def _base_layout(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply consistent editorial styling to any Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "x": 0.01,
            "xanchor": "left",
            "font": {"family": FONT_STACK, "size": 15, "color": PALETTE["ink"]},
        }
        if title
        else None,
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font={"family": FONT_STACK, "size": 12, "color": PALETTE["ink"]},
        margin={"l": 44, "r": 24, "t": 48 if title else 24, "b": 44},
        hoverlabel={
            "bgcolor": PALETTE["ink"],
            "bordercolor": PALETTE["ink"],
            "font": {"family": FONT_STACK, "size": 12, "color": "#FFFFFF"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"size": 11.5, "color": PALETTE["ink_muted"]},
        },
    )
    fig.update_xaxes(
        gridcolor="#ECEAE3",
        linecolor=PALETTE["border"],
        zerolinecolor=PALETTE["border_strong"],
        tickfont={"color": PALETTE["ink_muted"]},
        title_font={"color": PALETTE["ink_muted"], "size": 12},
    )
    fig.update_yaxes(
        gridcolor="#ECEAE3",
        linecolor=PALETTE["border"],
        zerolinecolor=PALETTE["border_strong"],
        tickfont={"color": PALETTE["ink_muted"]},
        title_font={"color": PALETTE["ink_muted"], "size": 12},
    )
    return fig


def _empty_figure(message: str = "No data matches the current filters.", height: int = 360) -> go.Figure:
    """Return a clean placeholder figure instead of raising on empty data."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"family": FONT_STACK, "size": 13.5, "color": PALETTE["ink_muted"]},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base_layout(fig, height=height)


def _normalize_medal_label(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(" Medal", "", regex=False)
        .str.strip()
        .str.title()
    )


def _pick_col(df: pd.DataFrame, *candidates: str) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def make_medal_donut(medals_df: pd.DataFrame | None) -> go.Figure:
    """Build Gold, Silver, Bronze distribution donut chart."""
    if medals_df is None or medals_df.empty:
        return _empty_figure("No medals match the current filters.", height=360)

    medal_col = _pick_col(medals_df, "medal_type", "medal")
    if medal_col is None:
        return _empty_figure("Medal type column is unavailable.", height=360)

    counts = _normalize_medal_label(medals_df[medal_col]).value_counts()
    order = [m for m in ["Gold", "Silver", "Bronze"] if m in counts.index]
    if not order:
        return _empty_figure("No Gold, Silver, or Bronze medals in selection.", height=360)

    values = [int(counts[m]) for m in order]
    colors = [MEDAL_COLORS[m] for m in order]
    total = sum(values)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=order,
                values=values,
                hole=0.62,
                marker={"colors": colors, "line": {"color": PALETTE["surface"], "width": 2}},
                textinfo="label+percent",
                textposition="outside",
                hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
                sort=False,
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#647084'>Medals</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"family": FONT_STACK, "size": 22, "color": PALETTE["ink"]},
    )
    fig = _base_layout(fig, title="Medal Breakdown", height=360)
    fig.update_layout(showlegend=False, margin={"l": 24, "r": 24, "t": 50, "b": 24})
    return fig


def make_top_standings_bar(medals_total_df: pd.DataFrame | None, top_n: int = 10) -> go.Figure:
    """Build horizontal stacked bar chart for top N medal standings."""
    if medals_total_df is None or medals_total_df.empty:
        return _empty_figure("No country standings match the current filters.", height=390)

    df = medals_total_df.copy()
    name_col = _pick_col(df, "country", "country_code", "noc")
    g_col = _pick_col(df, "gold", "Gold Medal", "gold_medals")
    s_col = _pick_col(df, "silver", "Silver Medal", "silver_medals")
    b_col = _pick_col(df, "bronze", "Bronze Medal", "bronze_medals")
    t_col = _pick_col(df, "total", "Total", "total_medals")

    if not name_col or not (g_col or s_col or b_col):
        return _empty_figure("Medal standings columns are unavailable.", height=390)

    for col in (g_col, s_col, b_col):
        if col:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    g_vals = df[g_col] if g_col else pd.Series(0, index=df.index)
    s_vals = df[s_col] if s_col else pd.Series(0, index=df.index)
    b_vals = df[b_col] if b_col else pd.Series(0, index=df.index)
    df["_gold"] = g_vals
    df["_silver"] = s_vals
    df["_bronze"] = b_vals
    df["_total"] = pd.to_numeric(df[t_col], errors="coerce").fillna(0) if t_col else (g_vals + s_vals + b_vals)

    df = df[df["_total"] > 0]
    if df.empty:
        return _empty_figure("No medals recorded for the selected filters.", height=390)

    df = df.sort_values(["_total", "_gold", "_silver", "_bronze"], ascending=False).head(top_n)
    df = df.iloc[::-1]

    fig = go.Figure()
    for label, col, color in [
        ("Gold", "_gold", PALETTE["gold"]),
        ("Silver", "_silver", PALETTE["silver"]),
        ("Bronze", "_bronze", PALETTE["bronze"]),
    ]:
        if df[col].sum() > 0:
            fig.add_trace(
                go.Bar(
                    name=label,
                    y=df[name_col].astype(str),
                    x=df[col],
                    orientation="h",
                    marker_color=color,
                    hovertemplate="<b>%{y}</b><br>" + label + ": %{x:,}<extra></extra>",
                )
            )

    fig.update_layout(barmode="stack")
    fig = _base_layout(fig, title=f"Top {len(df)} Medal Standings", height=max(360, 32 * len(df) + 100))
    fig.update_layout(
        margin={"l": 130, "r": 24, "t": 54, "b": 40},
        legend={"traceorder": "normal", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    fig.update_xaxes(title="Medals")
    fig.update_yaxes(title="", showgrid=False)
    return fig


def make_cumulative_medal_race(medals_df: pd.DataFrame | None, top_n: int = 10) -> go.Figure:
    """Build animated daily cumulative medal tally for the leading countries."""
    if medals_df is None or medals_df.empty:
        return _empty_figure("No dated medal records match the current filters.", height=420)

    date_col = _pick_col(medals_df, "medal_date", "date")
    country_col = _pick_col(medals_df, "country", "country_code", "noc")
    if not date_col or not country_col:
        return _empty_figure("Medal date or country column is unavailable.", height=420)

    df = medals_df[[date_col, country_col]].copy()
    df["_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    df = df.dropna(subset=["_date", country_col])
    if df.empty:
        return _empty_figure("No valid medal dates in the current selection.", height=420)

    top_countries = (
        df[country_col].value_counts().head(top_n).index.tolist()
    )
    df = df[df[country_col].isin(top_countries)]
    daily = df.groupby(["_date", country_col]).size().rename("daily").reset_index()

    all_dates = sorted(daily["_date"].unique())
    if len(all_dates) == 0:
        return _empty_figure("No daily medal timeline available.", height=420)

    idx = pd.MultiIndex.from_product([all_dates, top_countries], names=["_date", country_col])
    full = daily.set_index(["_date", country_col]).reindex(idx, fill_value=0).reset_index()
    full = full.sort_values(["_date", country_col])
    full["cumulative"] = full.groupby(country_col)["daily"].cumsum()
    full["date_label"] = full["_date"].dt.strftime("%Y-%m-%d")

    max_val = max(1, int(full["cumulative"].max() * 1.12))
    palette = px.colors.qualitative.Safe

    fig = px.bar(
        full,
        x="cumulative",
        y=country_col,
        color=country_col,
        orientation="h",
        animation_frame="date_label",
        animation_group=country_col,
        range_x=[0, max_val],
        color_discrete_sequence=palette,
        labels={"cumulative": "Cumulative Medals", country_col: "", "date_label": "Date"},
    )
    fig.update_yaxes(categoryorder="total ascending", showgrid=False)
    fig.update_layout(showlegend=False)
    fig = _base_layout(fig, title=f"Daily Cumulative Medal Race (Top {len(top_countries)})", height=430)
    fig.update_layout(margin={"l": 130, "r": 24, "t": 54, "b": 60})
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 550
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 300
    return fig


def make_choropleth_map(medals_total_df: pd.DataFrame | None, metric: str = "total") -> go.Figure:
    """Build ISO-3 world choropleth colored by total, gold, or medals per 10 athletes."""
    if medals_total_df is None or medals_total_df.empty:
        return _empty_figure("No country data matches the current filters.", height=450)

    df = medals_total_df.copy()
    iso_col = _pick_col(df, "iso3", "ISO3")
    name_col = _pick_col(df, "country", "country_code", "noc")
    if not iso_col or not name_col:
        return _empty_figure("ISO-3 mapping is unavailable for the choropleth map.", height=450)

    df = df.dropna(subset=[iso_col]).copy()
    df[iso_col] = df[iso_col].astype(str).str.strip().str.upper()
    df = df[df[iso_col].str.len() == 3]
    if df.empty:
        return _empty_figure("No countries with valid ISO-3 codes in selection.", height=450)

    metric_key = metric.lower().strip()
    if metric_key == "gold":
        val_col = _pick_col(df, "gold", "Gold Medal", "gold_medals")
        label = "Gold Medals"
        scale = [[0.0, "#FAF6E9"], [0.4, "#E2BE63"], [1.0, "#9E7415"]]
    elif metric_key == "medals_per_10_athletes":
        if "medals_per_10_athletes" not in df.columns:
            t_col = _pick_col(df, "total", "total_medals")
            a_col = _pick_col(df, "n_athletes", "athletes")
            if t_col and a_col:
                denom = pd.to_numeric(df[a_col], errors="coerce").replace(0, np.nan)
                df["medals_per_10_athletes"] = (pd.to_numeric(df[t_col], errors="coerce") / denom) * 10.0
            else:
                df["medals_per_10_athletes"] = 0.0
        val_col = "medals_per_10_athletes"
        label = "Medals per 10 Athletes"
        scale = [[0.0, "#EAF1F8"], [0.5, "#4E82BC"], [1.0, "#0B4F9C"]]
    else:
        val_col = _pick_col(df, "total", "Total", "total_medals")
        label = "Total Medals"
        scale = [[0.0, "#EAF1F8"], [0.5, "#4E82BC"], [1.0, "#0B4F9C"]]

    if not val_col:
        return _empty_figure(f"Metric '{metric}' is unavailable.", height=450)

    df["_val"] = pd.to_numeric(df[val_col], errors="coerce").fillna(0)

    fig = px.choropleth(
        df,
        locations=iso_col,
        color="_val",
        hover_name=name_col,
        color_continuous_scale=scale,
        labels={"_val": label},
    )
    fig.update_geos(
        showframe=False,
        showcoastlines=True,
        coastlinecolor="#D5D2C8",
        landcolor="#ECEAE2",
        oceancolor=PALETTE["surface"],
        showcountries=True,
        countrycolor="#DFDDD4",
        projection_type="natural earth",
    )
    fig.update_layout(
        coloraxis_colorbar={
            "title": label,
            "thickness": 12,
            "len": 0.65,
            "outlinewidth": 0,
        }
    )
    fig = _base_layout(fig, title=f"Global Medal Distribution ({label})", height=460)
    fig.update_layout(margin={"l": 12, "r": 12, "t": 48, "b": 12})
    return fig


def make_hierarchy_chart(medals_df: pd.DataFrame | None, chart_type: str = "sunburst") -> go.Figure:
    """Build Continent -> Country -> Sport -> Medals sunburst or treemap."""
    if medals_df is None or medals_df.empty:
        return _empty_figure("No medal hierarchy matches the current filters.", height=450)

    cont_col = _pick_col(medals_df, "continent")
    country_col = _pick_col(medals_df, "country", "country_code")
    sport_col = _pick_col(medals_df, "discipline", "sport", "sport_family")
    if not cont_col or not country_col or not sport_col:
        return _empty_figure("Hierarchy columns (continent, country, discipline) are missing.", height=450)

    df = medals_df[[cont_col, country_col, sport_col]].copy()
    for col in (cont_col, country_col, sport_col):
        df[col] = df[col].fillna("Other").astype(str)

    agg = df.groupby([cont_col, country_col, sport_col]).size().rename("medals").reset_index()
    if agg.empty:
        return _empty_figure("No medal hierarchy available.", height=450)

    common = {
        "path": [cont_col, country_col, sport_col],
        "values": "medals",
        "color": cont_col,
        "color_discrete_map": CONTINENT_COLORS,
    }
    if chart_type.lower().strip() == "treemap":
        fig = px.treemap(agg, **common)
        title = "Medal Hierarchy: Continent, Country, Sport (Treemap)"
    else:
        fig = px.sunburst(agg, **common)
        title = "Medal Hierarchy: Continent, Country, Sport (Sunburst)"

    fig.update_traces(
        hovertemplate="<b>%{label}</b><br>Medals: %{value:,}<extra></extra>"
    )
    fig = _base_layout(fig, title=title, height=460)
    fig.update_layout(margin={"l": 12, "r": 12, "t": 48, "b": 12})
    return fig


def make_comparison_bar(
    medals_total_df: pd.DataFrame | None,
    group_by: str = "country",
    top_n: int = 8,
) -> go.Figure:
    """Build side-by-side grouped comparison bar chart by NOC or continent."""
    if medals_total_df is None or medals_total_df.empty:
        return _empty_figure("No data matches the current comparison selection.", height=380)

    df = medals_total_df.copy()
    g_col = _pick_col(df, "gold", "gold_medals")
    s_col = _pick_col(df, "silver", "silver_medals")
    b_col = _pick_col(df, "bronze", "bronze_medals")
    if not (g_col and s_col and b_col):
        return _empty_figure("Gold, Silver, Bronze columns are required for comparison.", height=380)

    for col in (g_col, s_col, b_col):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if group_by == "continent" and "continent" in df.columns:
        grp_col = "continent"
        label = "Continent"
    else:
        grp_col = _pick_col(df, "country", "country_code", "noc") or df.columns[0]
        label = "Country"

    grouped = (
        df.assign(_g=df[g_col], _s=df[s_col], _b=df[b_col])
        .groupby(grp_col, as_index=False)[["_g", "_s", "_b"]]
        .sum()
    )
    grouped["_total"] = grouped["_g"] + grouped["_s"] + grouped["_b"]
    grouped = grouped[grouped["_total"] > 0].sort_values("_total", ascending=False).head(top_n)
    if grouped.empty:
        return _empty_figure("No medals to compare for the current selection.", height=380)

    fig = go.Figure()
    for name, col, color in [
        ("Gold", "_g", PALETTE["gold"]),
        ("Silver", "_s", PALETTE["silver"]),
        ("Bronze", "_b", PALETTE["bronze"]),
    ]:
        fig.add_trace(
            go.Bar(
                name=name,
                x=grouped[grp_col].astype(str),
                y=grouped[col],
                marker_color=color,
                hovertemplate="<b>%{x}</b><br>" + name + ": %{y:,}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    fig = _base_layout(fig, title=f"Medal Comparison by {label}", height=380)
    fig.update_yaxes(title="Medals")
    fig.update_xaxes(title="", showgrid=False)
    return fig


def make_age_distribution(athletes_df: pd.DataFrame | None) -> go.Figure:
    """Build athlete age distribution violin/box plot by gender and medal status."""
    if athletes_df is None or athletes_df.empty:
        return _empty_figure("No athletes match the current filters.", height=390)

    age_col = _pick_col(athletes_df, "age")
    gender_col = _pick_col(athletes_df, "gender", "sex")
    if not age_col or not gender_col:
        return _empty_figure("Age or gender column is unavailable.", height=390)

    df = athletes_df.copy()
    df["_age"] = pd.to_numeric(df[age_col], errors="coerce")
    df = df.dropna(subset=["_age", gender_col])
    df = df[(df["_age"] >= 10) & (df["_age"] <= 80)]
    if df.empty:
        return _empty_figure("No valid age observations in the current selection.", height=390)

    med_col = _pick_col(df, "n_medals", "medals")
    if med_col:
        df["_status"] = np.where(pd.to_numeric(df[med_col], errors="coerce").fillna(0) > 0, "Medallist", "Non-medallist")
    else:
        df["_status"] = "All athletes"

    df["_gender"] = df[gender_col].astype(str).replace({"M": "Male", "F": "Female"})

    fig = px.violin(
        df,
        x="_gender",
        y="_age",
        color="_status",
        box=True,
        points=False,
        color_discrete_map={
            "Medallist": PALETTE["gold"],
            "Non-medallist": PALETTE["cobalt"],
            "All athletes": PALETTE["cobalt"],
        },
        labels={"_gender": "Gender", "_age": "Age (years)", "_status": "Outcome"},
    )
    fig = _base_layout(fig, title="Age Distribution by Gender & Medal", height=400)
    fig.update_layout(
        margin={"l": 44, "r": 24, "t": 72, "b": 44},
        legend={"title": {"text": ""}, "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
    )
    fig.update_xaxes(showgrid=False)
    return fig


def make_gender_parity_bar(athletes_df: pd.DataFrame | None, top_n: int = 18) -> go.Figure:
    """Build diverging gender parity bar chart by sport discipline."""
    if athletes_df is None or athletes_df.empty:
        return _empty_figure("No athletes match the current filters.", height=430)

    disc_col = _pick_col(athletes_df, "primary_discipline", "discipline", "sport_family")
    gender_col = _pick_col(athletes_df, "gender", "sex")
    if not disc_col or not gender_col:
        return _empty_figure("Discipline or gender column is unavailable.", height=430)

    df = athletes_df[[disc_col, gender_col]].dropna().copy()
    if df.empty:
        return _empty_figure("No gender parity records available.", height=430)

    df["_gender"] = df[gender_col].astype(str).str.strip().replace({"M": "Male", "F": "Female"})
    df = df[df["_gender"].isin(["Female", "Male"])]
    if df.empty:
        return _empty_figure("No Male/Female gender labels found.", height=430)

    counts = df.groupby([disc_col, "_gender"]).size().unstack(fill_value=0)
    for col in ("Female", "Male"):
        if col not in counts.columns:
            counts[col] = 0
    counts["total"] = counts["Female"] + counts["Male"]
    counts = counts.sort_values("total", ascending=False).head(top_n).sort_values("total", ascending=True)
    counts["female_pct"] = (counts["Female"] / counts["total"]) * 100.0
    counts["male_pct"] = (counts["Male"] / counts["total"]) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Female",
            y=counts.index.astype(str),
            x=-counts["female_pct"],
            orientation="h",
            marker_color=PALETTE["cobalt"],
            customdata=np.column_stack([counts["female_pct"], counts["Female"]]),
            hovertemplate="<b>%{y}</b><br>Female: %{customdata[0]:.1f}% (%{customdata[1]:,})<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Male",
            y=counts.index.astype(str),
            x=counts["male_pct"],
            orientation="h",
            marker_color=PALETTE["silver"],
            customdata=np.column_stack([counts["male_pct"], counts["Male"]]),
            hovertemplate="<b>%{y}</b><br>Male: %{customdata[0]:.1f}% (%{customdata[1]:,})<extra></extra>",
        )
    )
    fig.update_layout(barmode="relative")
    fig.add_vline(x=0, line_width=1, line_color=PALETTE["ink_muted"])
    fig = _base_layout(fig, title="Gender Share by Discipline (Female left, Male right)", height=max(390, 24 * len(counts) + 95))
    fig.update_xaxes(
        title="Share of Athletes (%)",
        range=[-100, 100],
        tickvals=[-100, -50, 0, 50, 100],
        ticktext=["100%", "50%", "0%", "50%", "100%"],
    )
    fig.update_yaxes(title="", showgrid=False)
    fig.update_layout(margin={"l": 145, "r": 24, "t": 54, "b": 42})
    return fig


def make_schedule_gantt(schedules_df: pd.DataFrame | None, max_rows: int = 80) -> go.Figure:
    """Build event schedule Gantt timeline using Plotly Express."""
    if schedules_df is None or schedules_df.empty:
        return _empty_figure("No scheduled sessions match the current filters.", height=480)

    start_col = _pick_col(schedules_df, "start_date", "start_time", "start")
    end_col = _pick_col(schedules_df, "end_date", "end_time", "end")
    disc_col = _pick_col(schedules_df, "discipline", "sport")
    event_col = _pick_col(schedules_df, "event", "title")
    venue_col = _pick_col(schedules_df, "venue")

    if not start_col or not disc_col:
        return _empty_figure("Schedule start date or discipline column is unavailable.", height=480)

    df = schedules_df.copy()
    df["_start"] = pd.to_datetime(df[start_col], errors="coerce", utc=True).dt.tz_localize(None)
    if end_col:
        df["_end"] = pd.to_datetime(df[end_col], errors="coerce", utc=True).dt.tz_localize(None)
    else:
        df["_end"] = df["_start"] + pd.Timedelta(hours=2)

    df = df.dropna(subset=["_start"])
    df["_end"] = df["_end"].fillna(df["_start"] + pd.Timedelta(hours=2))
    # Guarantee positive duration so bars stay visible in the timeline
    same_mask = df["_end"] <= df["_start"]
    df.loc[same_mask, "_end"] = df.loc[same_mask, "_start"] + pd.Timedelta(minutes=90)
    if df.empty:
        return _empty_figure("No valid session timestamps in the current selection.", height=480)

    df = df.sort_values("_start").head(max_rows)
    df["_label"] = df[disc_col].astype(str)
    hover_data = {}
    if event_col:
        hover_data[event_col] = True
    if venue_col:
        hover_data[venue_col] = True

    fig = px.timeline(
        df,
        x_start="_start",
        x_end="_end",
        y="_label",
        color="_label",
        hover_data=hover_data,
        color_discrete_sequence=px.colors.qualitative.Safe,
        labels={"_label": "Discipline"},
    )
    fig.update_yaxes(autorange="reversed", title="", showgrid=False)
    fig.update_xaxes(title="Date / Time")
    fig.update_layout(showlegend=False)
    n_disc = max(1, df["_label"].nunique())
    height = max(400, min(680, 26 * n_disc + 110))
    fig = _base_layout(fig, title=f"Competition Schedule Timeline (showing {len(df)} sessions)", height=height)
    fig.update_layout(margin={"l": 145, "r": 24, "t": 50, "b": 44})
    return fig


def make_venue_map(venues_df: pd.DataFrame | None, zoom_mode: str = "Paris Metro") -> go.Figure:
    """Build Paris 2024 venue map with MapLibre OpenStreetMap tiles (zero API key)."""
    if venues_df is None or venues_df.empty:
        return _empty_figure("No venue coordinates match the current filters.", height=470)

    lat_col = _pick_col(venues_df, "lat", "latitude")
    lon_col = _pick_col(venues_df, "lon", "longitude", "lng")
    name_col = _pick_col(venues_df, "venue", "name")
    zone_col = _pick_col(venues_df, "zone", "region")
    size_col = _pick_col(venues_df, "n_events_scheduled", "n_events", "n_sessions", "event_count")
    sports_col = _pick_col(venues_df, "disciplines_str", "sports", "disciplines")

    if not lat_col or not lon_col or not name_col:
        return _empty_figure("Venue coordinates (lat, lon, venue) are unavailable.", height=470)

    df = venues_df.copy()
    df["_lat"] = pd.to_numeric(df[lat_col], errors="coerce")
    df["_lon"] = pd.to_numeric(df[lon_col], errors="coerce")
    df = df.dropna(subset=["_lat", "_lon"])
    if df.empty:
        return _empty_figure("No venues with valid coordinates.", height=470)

    mode = zoom_mode.strip().lower()
    if "metro" in mode:
        center = {"lat": 48.862, "lon": 2.332}
        zoom = 11.1
        if zone_col:
            metro = df[df[zone_col].astype(str).str.contains("Paris", case=False, na=False)]
            if not metro.empty:
                df = metro
    elif "ile" in mode or "idf" in mode:
        center = {"lat": 48.84, "lon": 2.35}
        zoom = 9.0
        if zone_col:
            idf = df[df[zone_col].astype(str).str.contains("Paris|Ile|France Metro", case=False, na=False)]
            if not idf.empty:
                df = idf
    else:
        center = {"lat": 30.0, "lon": -25.0}
        zoom = 1.6

    hover_data: dict[str, Any] = {"_lat": False, "_lon": False}
    if zone_col:
        hover_data[zone_col] = True
    if sports_col:
        hover_data[sports_col] = True
    if size_col:
        df["_size"] = pd.to_numeric(df[size_col], errors="coerce").fillna(8).clip(lower=8)
        hover_data[size_col] = True
    else:
        df["_size"] = 12

    color_arg = zone_col if zone_col else None
    fig = px.scatter_map(
        df,
        lat="_lat",
        lon="_lon",
        hover_name=name_col,
        hover_data=hover_data,
        color=color_arg,
        size="_size",
        size_max=22,
        center=center,
        zoom=zoom,
        map_style="open-street-map",
        color_discrete_map={
            "Paris Metro": PALETTE["cobalt"],
            "Ile-de-France": PALETTE["gold"],
            "Regional France": "#1B6B4A",
            "Tahiti": "#A96B3D",
        },
    )
    fig = _base_layout(fig, title=f"Paris 2024 Venues ({zoom_mode})", height=470)
    fig.update_layout(margin={"l": 10, "r": 10, "t": 48, "b": 10})
    return fig


def make_overperformance_bar(overperf_df: pd.DataFrame | None, top_n: int = 10) -> go.Figure:
    """Build diverging bar chart of top overperforming and underperforming NOCs."""
    if overperf_df is None or overperf_df.empty:
        return _empty_figure("No overperformance residual data is available.", height=400)

    df = overperf_df.copy()
    name_col = _pick_col(df, "country", "country_code", "noc")
    res_col = _pick_col(df, "residual", "overperformance", "diff")
    actual_col = _pick_col(df, "actual", "total_medals", "actual_medals")
    pred_col = _pick_col(df, "predicted", "pred_medals", "predicted_medals")

    if not name_col:
        return _empty_figure("NOC column is missing from residuals table.", height=400)
    if not res_col and actual_col and pred_col:
        df["_res"] = pd.to_numeric(df[actual_col], errors="coerce") - pd.to_numeric(df[pred_col], errors="coerce")
        res_col = "_res"
    if not res_col:
        return _empty_figure("Residual column is unavailable.", height=400)

    df["_res"] = pd.to_numeric(df[res_col], errors="coerce").fillna(0)
    pos = df.nlargest(top_n, "_res")
    neg = df.nsmallest(top_n, "_res")
    both = pd.concat([neg, pos]).drop_duplicates(subset=[name_col]).sort_values("_res", ascending=True)
    if both.empty:
        return _empty_figure("No residual entries found.", height=400)

    colors = [PALETTE["cobalt"] if v >= 0 else PALETTE["bronze"] for v in both["_res"]]
    custom = None
    hover = "<b>%{y}</b><br>Actual - Predicted: %{x:+.1f} medals<extra></extra>"
    if actual_col and pred_col:
        custom = np.column_stack([
            pd.to_numeric(both[actual_col], errors="coerce").fillna(0),
            pd.to_numeric(both[pred_col], errors="coerce").fillna(0),
        ])
        hover = (
            "<b>%{y}</b><br>Actual - Predicted: %{x:+.1f}<br>"
            "Actual: %{customdata[0]:.0f} | Predicted: %{customdata[1]:.1f}<extra></extra>"
        )

    fig = go.Figure(
        go.Bar(
            x=both["_res"],
            y=both[name_col].astype(str),
            orientation="h",
            marker_color=colors,
            customdata=custom,
            hovertemplate=hover,
        )
    )
    fig.add_vline(x=0, line_width=1, line_color=PALETTE["ink_muted"])
    fig = _base_layout(fig, title="Medal Overperformance vs Delegation Forecast (Actual - Predicted)", height=440)
    fig.update_layout(margin={"l": 135, "r": 24, "t": 50, "b": 40})
    fig.update_xaxes(title="Medals Residual (Actual - Predicted)")
    fig.update_yaxes(title="", showgrid=False)
    return fig


def make_shap_waterfall(
    base_value: float | None,
    contributions: Sequence[tuple[str, float]] | Mapping[str, float] | None,
    title: str = "Local SHAP Explanation",
    max_features: int = 8,
) -> go.Figure:
    """Build horizontal Plotly waterfall showing base value, top SHAP pushes, and final output."""
    if base_value is None or not contributions:
        return _empty_figure("No SHAP explanation available for this prediction.", height=360)

    if isinstance(contributions, Mapping):
        items = [(str(k), float(v)) for k, v in contributions.items() if v is not None and not math.isnan(float(v))]
    else:
        items = [(str(k), float(v)) for k, v in contributions if v is not None and not math.isnan(float(v))]

    if not items:
        return _empty_figure("No non-empty SHAP contributions.", height=360)

    items_sorted = sorted(items, key=lambda pair: abs(pair[1]), reverse=True)
    top = items_sorted[:max_features]
    remainder = sum(v for _, v in items_sorted[max_features:])

    labels = ["Base value"]
    measures = ["absolute"]
    vals = [float(base_value)]
    text_labels = [f"{float(base_value):.1f}"]
    for name, val in top:
        labels.append(name.replace("_", " "))
        measures.append("relative")
        vals.append(float(val))
        text_labels.append(f"{float(val):+.1f}")
    if abs(remainder) > 1e-6:
        labels.append("Other features")
        measures.append("relative")
        vals.append(float(remainder))
        text_labels.append(f"{float(remainder):+.1f}")

    final_val = float(base_value) + sum(v for _, v in items_sorted)
    labels.append("Prediction")
    measures.append("total")
    vals.append(final_val)
    text_labels.append(f"{final_val:.1f}")

    # Keep forward order so Plotly accumulates Base value -> features -> Prediction accurately,
    # and reverse only the y-axis display so Base value stays at the top.
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=labels,
            x=vals,
            measure=measures,
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            connector={"line": {"color": PALETTE["border_strong"], "width": 1}},
            increasing={"marker": {"color": PALETTE["cobalt"]}},
            decreasing={"marker": {"color": PALETTE["bronze"]}},
            totals={"marker": {"color": PALETTE["ink"]}},
            hovertemplate="<b>%{y}</b><br>Value: %{x:+.2f}<extra></extra>",
        )
    )
    fig = _base_layout(fig, title=title, height=max(320, 32 * len(labels) + 90))
    fig.update_layout(margin={"l": 165, "r": 60, "t": 48, "b": 40})
    fig.update_yaxes(showgrid=False, autorange="reversed")
    fig.update_xaxes(title="Model Output Scale")
    return fig


def make_physical_radar(
    user_metrics: Mapping[str, float] | None,
    reference_metrics: Mapping[str, float] | None,
    family_name: str = "Top Sport Family",
) -> go.Figure:
    """Build normalized radar chart comparing user profile against sport family medalist medians."""
    if not user_metrics or not reference_metrics:
        return _empty_figure("Enter physical inputs to compare against medalist medians.", height=360)

    axes = [
        ("height_cm", "Height (cm)", 140.0, 220.0),
        ("weight_kg", "Weight (kg)", 40.0, 140.0),
        ("age", "Age (yrs)", 15.0, 45.0),
        ("bmi", "BMI", 16.0, 36.0),
        ("ponderal_index", "Ponderal Index", 9.0, 18.0),
    ]

    categories: list[str] = []
    user_norm: list[float] = []
    ref_norm: list[float] = []
    user_raw: list[float] = []
    ref_raw: list[float] = []

    for key, label, lo, hi in axes:
        if key in user_metrics and key in reference_metrics:
            uv = float(user_metrics[key])
            rv = float(reference_metrics[key])
            if math.isnan(uv) or math.isnan(rv):
                continue
            categories.append(label)
            user_raw.append(uv)
            ref_raw.append(rv)
            user_norm.append(max(0.0, min(1.0, (uv - lo) / (hi - lo))) * 100.0)
            ref_norm.append(max(0.0, min(1.0, (rv - lo) / (hi - lo))) * 100.0)

    if len(categories) < 3:
        return _empty_figure("Insufficient physical features to draw comparison radar.", height=360)

    categories_closed = categories + [categories[0]]
    user_norm_closed = user_norm + [user_norm[0]]
    ref_norm_closed = ref_norm + [ref_norm[0]]
    user_raw_closed = user_raw + [user_raw[0]]
    ref_raw_closed = ref_raw + [ref_raw[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=ref_norm_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(201, 154, 46, 0.16)",
            line={"color": PALETTE["gold"], "width": 2},
            name=f"{family_name} medalists (median)",
            customdata=ref_raw_closed,
            hovertemplate="<b>%{theta}</b><br>Median: %{customdata:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=user_norm_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(11, 79, 156, 0.18)",
            line={"color": PALETTE["cobalt"], "width": 2.2},
            name="Input profile",
            customdata=user_raw_closed,
            hovertemplate="<b>%{theta}</b><br>Input: %{customdata:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        polar={
            "bgcolor": PALETTE["surface"],
            "radialaxis": {"visible": True, "range": [0, 100], "showticklabels": False, "gridcolor": "#E5E2D9"},
            "angularaxis": {"gridcolor": "#E5E2D9", "tickfont": {"color": PALETTE["ink"], "size": 11.5}},
        }
    )
    fig = _base_layout(fig, title=f"Physical Profile vs {family_name} Medalists", height=370)
    fig.update_layout(margin={"l": 44, "r": 44, "t": 62, "b": 34})
    return fig


def make_clusters_pca_scatter(clusters_df: pd.DataFrame | None) -> go.Figure:
    """Build 2D PCA scatter plot of NOC delegation strategy clusters."""
    if clusters_df is None or clusters_df.empty:
        return _empty_figure("No clustering results available.", height=440)

    x_col = _pick_col(clusters_df, "pc1", "pca_1", "pca1")
    y_col = _pick_col(clusters_df, "pc2", "pca_2", "pca2")
    label_col = _pick_col(clusters_df, "cluster_name", "cluster")
    name_col = _pick_col(clusters_df, "country", "country_code", "noc")
    size_col = _pick_col(clusters_df, "total_medals", "n_athletes")

    if not x_col or not y_col or not label_col:
        return _empty_figure("PCA coordinates or cluster labels are unavailable.", height=440)

    df = clusters_df.copy()
    df["_size"] = pd.to_numeric(df[size_col], errors="coerce").fillna(1).clip(lower=1) + 4 if size_col else 8
    df["_cluster"] = df[label_col].astype(str)

    hover_data: dict[str, Any] = {"_size": False}
    for opt in ("country_code", "n_athletes", "total_medals", "n_disciplines"):
        if opt in df.columns:
            hover_data[opt] = True

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color="_cluster",
        size="_size",
        size_max=28,
        hover_name=name_col if name_col else None,
        hover_data=hover_data,
        color_discrete_sequence=CLUSTER_PALETTE,
        labels={x_col: "PCA Component 1", y_col: "PCA Component 2", "_cluster": "Cluster"},
    )
    fig = _base_layout(fig, title="NOC Delegation Strategy Clusters (2D PCA)", height=450)
    fig.update_layout(legend={"orientation": "h", "yanchor": "top", "y": -0.18, "x": 0.0, "xanchor": "left"})
    fig.update_layout(margin={"l": 48, "r": 24, "t": 50, "b": 88})
    return fig


def make_drift_psi_bar(
    drift_report: Mapping[str, Any] | None,
    psi_warn: float = 0.15,
    psi_alert: float = 0.25,
) -> go.Figure:
    """Build feature-level PSI drift bar chart with warn and alert threshold lines."""
    features = drift_report.get("features", []) if isinstance(drift_report, Mapping) else []
    if not features:
        return _empty_figure("Run a drift check to inspect feature PSI values.", height=360)

    df = pd.DataFrame(features)
    if "feature" not in df.columns or "psi" not in df.columns:
        return _empty_figure("Drift report is missing feature or PSI columns.", height=360)

    df["psi"] = pd.to_numeric(df["psi"], errors="coerce").fillna(0.0)
    df = df.sort_values("psi", ascending=True)

    colors = []
    for val in df["psi"]:
        if val >= psi_alert:
            colors.append(PALETTE["drifted"])
        elif val >= psi_warn:
            colors.append(PALETTE["warning"])
        else:
            colors.append(PALETTE["healthy"])

    ks_col = "ks_stat" if "ks_stat" in df.columns else None
    pval_col = "ks_pvalue" if "ks_pvalue" in df.columns else None
    custom = None
    hover = "<b>%{y}</b><br>PSI: %{x:.4f}<extra></extra>"
    if ks_col and pval_col:
        custom = np.column_stack([
            pd.to_numeric(df[ks_col], errors="coerce").fillna(0.0),
            pd.to_numeric(df[pval_col], errors="coerce").fillna(1.0),
        ])
        hover = (
            "<b>%{y}</b><br>PSI: %{x:.4f}<br>"
            "KS stat: %{customdata[0]:.3f} | p-value: %{customdata[1]:.4g}<extra></extra>"
        )

    fig = go.Figure(
        go.Bar(
            x=df["psi"],
            y=df["feature"].astype(str),
            orientation="h",
            marker_color=colors,
            customdata=custom,
            hovertemplate=hover,
        )
    )
    fig.add_vline(
        x=psi_warn,
        line_dash="dash",
        line_color=PALETTE["warning"],
        line_width=1.5,
    )
    fig.add_vline(
        x=psi_alert,
        line_dash="dash",
        line_color=PALETTE["drifted"],
        line_width=1.5,
    )
    fig.add_annotation(
        x=psi_warn,
        y=1.0,
        xref="x",
        yref="paper",
        text=f"Warn ({psi_warn:.2f})",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        yshift=18,
        font={"color": PALETTE["warning"], "size": 10.5},
    )
    fig.add_annotation(
        x=psi_alert,
        y=1.0,
        xref="x",
        yref="paper",
        text=f"Alert ({psi_alert:.2f})",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        yshift=2,
        font={"color": PALETTE["drifted"], "size": 10.5},
    )

    x_max = max(psi_alert * 1.25, float(df["psi"].max()) * 1.18, 0.30)
    fig = _base_layout(fig, title="Feature Drift Monitor (Population Stability Index)", height=max(350, 30 * len(df) + 120))
    fig.update_layout(margin={"l": 160, "r": 24, "t": 78, "b": 42})
    fig.update_xaxes(title="PSI", range=[0, x_max])
    fig.update_yaxes(title="", showgrid=False)
    return fig


def make_history_growth_chart(
    editions_df: pd.DataFrame | None,
    metric: str = "n_athletes",
) -> go.Figure:
    """Build 1896-2024 Summer Olympics growth timeline with Tokyo 2020 gap marker."""
    if editions_df is None or editions_df.empty:
        return _empty_figure("Historical edition data is unavailable.", height=380)

    metric_meta = {
        "n_athletes": ("Athletes", "Competitors per edition"),
        "n_events": ("Events", "Medal events per edition"),
        "n_nocs": ("Countries (NOCs)", "Participating delegations"),
        "total_medals": ("Total Medals", "Deduplicated medals awarded"),
    }
    col = metric if metric in editions_df.columns else "n_athletes"
    label, subtitle = metric_meta.get(col, (col, col))

    df = editions_df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["_val"] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["year", "_val"]).sort_values("year")
    if df.empty:
        return _empty_figure("No valid edition rows for selected metric.", height=380)

    city_vals = df["city"].fillna("").astype(str).tolist() if "city" in df.columns else [""] * len(df)

    fig = go.Figure(
        go.Scatter(
            x=df["year"],
            y=df["_val"],
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(11, 79, 156, 0.08)",
            line={"color": PALETTE["cobalt"], "width": 2.4},
            marker={"size": 6, "color": PALETTE["cobalt"]},
            customdata=city_vals,
            hovertemplate="<b>%{x:.0f} %{customdata}</b><br>" + label + ": %{y:,.0f}<extra></extra>",
            name=label,
        )
    )
    fig.add_vline(
        x=2020,
        line_dash="dot",
        line_color=PALETTE["bronze"],
        line_width=1.4,
    )
    fig.add_annotation(
        x=2020,
        y=1.0,
        xref="x",
        yref="paper",
        text="Tokyo 2020 omitted",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        xshift=-4,
        yshift=4,
        font={"color": PALETTE["bronze"], "size": 10.5},
    )
    fig = _base_layout(fig, title=f"Summer Olympics Growth: {label} (1896-2024)", height=390)
    fig.update_layout(showlegend=False, margin={"l": 56, "r": 24, "t": 62, "b": 44})
    fig.update_xaxes(title="Edition Year", dtick=12)
    fig.update_yaxes(title=subtitle)
    return fig


def make_history_gender_parity_chart(editions_df: pd.DataFrame | None) -> go.Figure:
    """Build female participation share chart across Summer editions (1896-2024)."""
    if editions_df is None or editions_df.empty or "female_share" not in editions_df.columns:
        return _empty_figure("Historical gender parity data is unavailable.", height=370)

    df = editions_df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["_pct"] = pd.to_numeric(df["female_share"], errors="coerce") * 100.0
    df = df.dropna(subset=["year", "_pct"]).sort_values("year")
    if df.empty:
        return _empty_figure("No valid female share records available.", height=370)

    city_vals = df["city"].fillna("").astype(str).tolist() if "city" in df.columns else [""] * len(df)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["_pct"],
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(201, 154, 46, 0.12)",
            line={"color": PALETTE["gold"], "width": 2.4},
            marker={"size": 6, "color": PALETTE["gold"]},
            customdata=city_vals,
            hovertemplate="<b>%{x:.0f} %{customdata}</b><br>Female share: %{y:.1f}%<extra></extra>",
            name="Female share",
        )
    )
    fig.add_hline(
        y=50.0,
        line_dash="dash",
        line_color=PALETTE["ink_muted"],
        line_width=1.2,
        annotation_text="50% parity",
        annotation_position="top left",
        annotation_font={"color": PALETTE["ink_muted"], "size": 10.5},
    )
    fig = _base_layout(fig, title="Female Athlete Share (1896-2024)", height=370)
    fig.update_layout(showlegend=False, margin={"l": 56, "r": 24, "t": 54, "b": 44})
    fig.update_xaxes(title="Edition Year", dtick=12)
    fig.update_yaxes(title="Female Athletes (%)", range=[0, 58])
    return fig


def make_history_noc_trajectory(
    noc_editions_df: pd.DataFrame | None,
    selected_nocs: Sequence[str] | None = None,
    top_n: int = 5,
) -> go.Figure:
    """Build per-edition medal trajectory lines for selected NOCs or top all-time powers."""
    if noc_editions_df is None or noc_editions_df.empty:
        return _empty_figure("Historical NOC medal data is unavailable.", height=400)

    df = noc_editions_df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["total"] = pd.to_numeric(df["total"], errors="coerce").fillna(0)
    df = df.dropna(subset=["year", "country_code"])

    chosen = [str(c) for c in (selected_nocs or []) if c]
    if chosen:
        sub = df[df["country_code"].astype(str).isin(chosen)].copy()
        title = f"Medal Trajectory by Edition ({', '.join(chosen[:6])})"
    else:
        top_codes = (
            df.groupby("country_code")["total"].sum().sort_values(ascending=False).head(top_n).index.tolist()
        )
        sub = df[df["country_code"].astype(str).isin(top_codes)].copy()
        title = f"Medal Trajectory by Edition (Top {len(top_codes)} All-Time NOCs)"

    if sub.empty:
        return _empty_figure("No historical medal records match the selected NOC filter.", height=400)

    if "country" in sub.columns:
        sub["_label"] = sub["country_code"].astype(str) + " - " + sub["country"].fillna(sub["country_code"]).astype(str)
    else:
        sub["_label"] = sub["country_code"].astype(str)

    sub = sub.sort_values(["_label", "year"])
    colors = [PALETTE["cobalt"], PALETTE["gold"], "#1B6B4A", PALETTE["bronze"], "#6B4E71", "#4C7A9E", "#8D99AE"]

    fig = px.line(
        sub,
        x="year",
        y="total",
        color="_label",
        markers=True,
        color_discrete_sequence=colors,
        labels={"year": "Edition Year", "total": "Total Medals", "_label": "NOC"},
    )
    fig.add_vline(x=2020, line_dash="dot", line_color=PALETTE["silver"], line_width=1.2)
    fig.update_traces(line={"width": 2.2}, marker={"size": 5.5})
    fig = _base_layout(fig, title=title, height=410)
    fig.update_layout(
        margin={"l": 56, "r": 24, "t": 62, "b": 82},
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "left", "x": 0.0, "title": {"text": ""}},
    )
    fig.update_xaxes(dtick=12)
    return fig


def make_history_sport_evolution(
    sport_trends_df: pd.DataFrame | None,
    sport_family: str = "Aquatics",
    metric: str = "mean_height_cm",
) -> go.Figure:
    """Build historical body size or age trend chart for one sport family."""
    if sport_trends_df is None or sport_trends_df.empty:
        return _empty_figure("Historical sport trend data is unavailable.", height=380)

    metric_meta = {
        "mean_height_cm": ("Mean Height (cm)", "cm"),
        "mean_weight_kg": ("Mean Weight (kg)", "kg"),
        "mean_age": ("Mean Age (years)", "yrs"),
    }
    col = metric if metric in sport_trends_df.columns else "mean_height_cm"
    label, unit = metric_meta.get(col, (col, ""))

    df = sport_trends_df.copy()
    if sport_family and "sport_family" in df.columns:
        df = df[df["sport_family"].astype(str) == str(sport_family)]
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["_val"] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["year", "_val"]).sort_values("year")
    if df.empty:
        return _empty_figure(f"No historical records for {sport_family}.", height=380)

    counts = df["n_athletes"].fillna(0).astype(int).tolist() if "n_athletes" in df.columns else [0] * len(df)
    fig = go.Figure(
        go.Scatter(
            x=df["year"],
            y=df["_val"],
            mode="lines+markers",
            line={"color": PALETTE["cobalt"], "width": 2.3},
            marker={"size": 6, "color": PALETTE["cobalt"]},
            customdata=counts,
            hovertemplate="<b>%{x:.0f}</b><br>" + label + ": %{y:.1f} " + unit + "<br>Athletes (H/W): %{customdata:,}<extra></extra>",
            name=sport_family,
        )
    )
    fig = _base_layout(fig, title=f"{sport_family}: {label} Over Time", height=380)
    fig.update_layout(showlegend=False, margin={"l": 56, "r": 24, "t": 54, "b": 44})
    fig.update_xaxes(title="Edition Year", dtick=12)
    fig.update_yaxes(title=label)
    return fig
