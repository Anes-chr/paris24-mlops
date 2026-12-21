"""UI chart builders and HTML component safety tests."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.ui import charts
from src.ui.components import render_athlete_card, render_kpi_strip, render_status_badge


def test_all_chart_builders_real_and_empty(processed_dir: Path, models_dir: Path) -> None:
    athletes = pd.read_parquet(processed_dir / "athletes.parquet")
    medals = pd.read_parquet(processed_dir / "medals.parquet")
    medals_total = pd.read_parquet(processed_dir / "medals_total.parquet")
    schedules = pd.read_parquet(processed_dir / "schedules.parquet")
    venues = pd.read_parquet(processed_dir / "venues.parquet")
    medals_bundle = joblib.load(models_dir / "medals_bundle.joblib")
    archetype_bundle = joblib.load(models_dir / "archetype_bundle.joblib")
    clusters_bundle = joblib.load(models_dir / "clusters_bundle.joblib")

    empty_df = pd.DataFrame()
    sample_family = next(iter(archetype_bundle["family_medal_medians"].keys()))
    ref_medians = archetype_bundle["family_medal_medians"][sample_family]
    user_metrics = {
        "age": 24.0,
        "height_cm": 182.0,
        "weight_kg": 75.0,
        "bmi": 22.6,
        "ponderal_index": 12.4,
    }
    sample_drift = {
        "overall_status": "warning",
        "max_psi": 0.19,
        "features": [
            {"feature": "n_athletes", "psi": 0.19, "status": "warning"},
            {"feature": "mean_age", "psi": 0.04, "status": "healthy"},
        ],
    }
    sample_shap = [("n_athletes", 4.2), ("hist_medals_last3_avg", 3.1), ("mean_age", -0.4)]

    cases = [
        (charts.make_medal_donut, (medals,), (empty_df,)),
        (charts.make_top_standings_bar, (medals_total,), (empty_df,)),
        (charts.make_cumulative_medal_race, (medals,), (empty_df,)),
        (charts.make_choropleth_map, (medals_total, "total"), (empty_df, "total")),
        (charts.make_hierarchy_chart, (medals, "sunburst"), (empty_df, "sunburst")),
        (charts.make_hierarchy_chart, (medals, "treemap"), (empty_df, "treemap")),
        (charts.make_comparison_bar, (medals_total, "country"), (empty_df, "country")),
        (charts.make_age_distribution, (athletes,), (empty_df,)),
        (charts.make_gender_parity_bar, (athletes,), (empty_df,)),
        (charts.make_schedule_gantt, (schedules.head(60),), (empty_df,)),
        (charts.make_venue_map, (venues, "Paris Metro"), (empty_df, "Paris Metro")),
        (
            charts.make_overperformance_bar,
            (medals_bundle["overperformance_df"],),
            (empty_df,),
        ),
        (charts.make_shap_waterfall, (2.5, sample_shap), (None, [])),
        (
            charts.make_physical_radar,
            (user_metrics, ref_medians, sample_family),
            ({}, {}, sample_family),
        ),
        (charts.make_clusters_pca_scatter, (clusters_bundle["noc_clusters_df"],), (empty_df,)),
        (charts.make_drift_psi_bar, (sample_drift,), ({},)),
    ]

    for fn, real_args, empty_args in cases:
        fig_real = fn(*real_args)
        fig_empty = fn(*empty_args)
        assert isinstance(fig_real, go.Figure), f"{fn.__name__} did not return go.Figure on real data"
        assert isinstance(fig_empty, go.Figure), f"{fn.__name__} did not return go.Figure on empty data"


def test_historical_chart_builders_real_and_empty(processed_dir: Path) -> None:
    editions = pd.read_parquet(processed_dir / "history_editions.parquet")
    noc_editions = pd.read_parquet(processed_dir / "history_noc_editions.parquet")
    sport_trends = pd.read_parquet(processed_dir / "history_sport_trends.parquet")
    empty_df = pd.DataFrame()

    cases = [
        (charts.make_history_growth_chart, (editions, "n_athletes"), (empty_df, "n_athletes")),
        (charts.make_history_gender_parity_chart, (editions,), (empty_df,)),
        (charts.make_history_noc_trajectory, (noc_editions, ["FRA", "ALG"]), (empty_df, None)),
        (
            charts.make_history_sport_evolution,
            (sport_trends, "Aquatics", "mean_height_cm"),
            (empty_df, "Aquatics", "mean_height_cm"),
        ),
    ]
    for fn, real_args, empty_args in cases:
        fig_real = fn(*real_args)
        fig_empty = fn(*empty_args)
        assert isinstance(fig_real, go.Figure), f"{fn.__name__} failed on real data"
        assert isinstance(fig_empty, go.Figure), f"{fn.__name__} failed on empty data"


def test_render_athlete_card_handles_nan_and_escapes_html() -> None:
    row = {
        "name": "<script>alert(1)</script> Alice",
        "country_code": "ALG",
        "country": "<b>Algeria</b>",
        "height_cm": np.nan,
        "weight_kg": 0.0,
        "age": 23.0,
        "coach": "<img src=x onerror=alert(2)> Coach",
        "disciplines_str": "Boxing",
        "events_str": "Women's 66kg",
        "gold": 1,
        "silver": 0,
        "bronze": 0,
    }
    html_out = render_athlete_card(row)

    assert "Not reported" in html_out
    assert "nan" not in html_out.lower()
    assert "<script>" not in html_out.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "<img src=x onerror=" not in html_out.lower()
    assert "&lt;img src=x onerror=alert(2)&gt;" in html_out
    assert "<b>Algeria</b>" not in html_out
    assert "Gold: 1" in html_out


def test_kpi_strip_and_status_badge() -> None:
    kpi_html = render_kpi_strip(
        {"athletes": 11113, "countries": 206, "sports": 45, "events": 329, "total_medals": 1044}
    )
    assert "11,113" in kpi_html
    assert "1,044" in kpi_html
    assert "status-healthy" in render_status_badge("healthy")
    assert "status-warning" in render_status_badge("warning")
    assert "status-drifted" in render_status_badge("drifted")
