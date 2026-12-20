"""Data pipeline integrity and quality audit tests."""

import json
from pathlib import Path

import pandas as pd
import pytest

EXPECTED_PROCESSED_FILES = [
    "athletes.parquet",
    "medals.parquet",
    "medals_total.parquet",
    "schedules.parquet",
    "venues.parquet",
    "noc_features.parquet",
    "athlete_archetypes.parquet",
]


@pytest.mark.parametrize("filename", EXPECTED_PROCESSED_FILES)
def test_processed_files_exist_and_nonempty(processed_dir: Path, filename: str) -> None:
    path = processed_dir / filename
    assert path.exists(), f"Missing expected parquet file: {path}"
    df = pd.read_parquet(path)
    assert len(df) > 0, f"Processed file is empty: {path}"


def test_zero_height_weight_converted_to_nan(athletes_df: pd.DataFrame) -> None:
    assert "height_cm" in athletes_df.columns
    assert "weight_kg" in athletes_df.columns

    zero_heights = (athletes_df["height_cm"] == 0).sum()
    zero_weights = (athletes_df["weight_kg"] == 0).sum()
    assert zero_heights == 0, f"Found {zero_heights} athletes with height_cm == 0"
    assert zero_weights == 0, f"Found {zero_weights} athletes with weight_kg == 0"

    assert athletes_df["height_cm"].isna().sum() > 0
    assert athletes_df["weight_kg"].isna().sum() > 0

    valid_h = athletes_df["height_cm"].dropna()
    valid_w = athletes_df["weight_kg"].dropna()
    assert (valid_h >= 100).all() and (valid_h <= 250).all()
    assert (valid_w >= 25).all() and (valid_w <= 250).all()


def test_athletes_no_duplicate_codes(athletes_df: pd.DataFrame) -> None:
    assert "code" in athletes_df.columns
    assert athletes_df["code"].isna().sum() == 0
    dup_count = athletes_df["code"].duplicated().sum()
    assert dup_count == 0, f"Found {dup_count} duplicate athlete codes"


def test_noc_iso3_coverage_medalling_countries(medals_total_df: pd.DataFrame) -> None:
    assert "iso3" in medals_total_df.columns
    total_col = next(
        (c for c in ("total", "total_medals", "Total") if c in medals_total_df.columns),
        None,
    )
    assert total_col is not None, f"No total medals column in {list(medals_total_df.columns)}"

    medalling = medals_total_df[medals_total_df[total_col] > 0]
    assert len(medalling) > 0
    valid_iso3 = medalling["iso3"].dropna().astype(str).str.match(r"^[A-Z]{3}$")
    coverage = valid_iso3.mean()
    assert coverage >= 0.95, f"ISO3 coverage for medalling countries is {coverage:.3f} < 0.95"


def test_data_quality_json_schema(reports_dir: Path) -> None:
    path = reports_dir / "data_quality.json"
    assert path.exists(), f"Missing data quality report: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert len(data) > 0

    raw_text = json.dumps(data).lower()
    assert "height" in raw_text, "data_quality.json should report height audit stats"
    assert "weight" in raw_text, "data_quality.json should report weight audit stats"
    assert "iso3" in raw_text, "data_quality.json should report ISO3 mapping coverage"


def test_noc_features_no_nan_targets(noc_features_df: pd.DataFrame) -> None:
    required_cols = [
        "n_athletes",
        "n_events_entered",
        "n_disciplines",
        "n_coaches",
        "coach_athlete_ratio",
        "female_share",
        "mean_age",
        "is_host",
        "continent",
        "hist_medals_last3_avg",
        "hist_gold_share",
        "hist_appearances",
        "hist_events_avg",
        "total_medals",
        "gold_medals",
    ]
    missing = [c for c in required_cols if c not in noc_features_df.columns]
    assert not missing, f"Missing columns in noc_features: {missing}"

    for target in ("total_medals", "gold_medals"):
        assert noc_features_df[target].isna().sum() == 0, f"NaN values in {target}"
        assert (noc_features_df[target] >= 0).all(), f"Negative values in {target}"


def test_athlete_archetypes_positive_physicals(athlete_archetypes_df: pd.DataFrame) -> None:
    for col in ("height_cm", "weight_kg", "sport_family"):
        assert col in athlete_archetypes_df.columns, f"Missing column {col}"

    assert athlete_archetypes_df["height_cm"].isna().sum() == 0
    assert athlete_archetypes_df["weight_kg"].isna().sum() == 0
    assert (athlete_archetypes_df["height_cm"] > 0).all()
    assert (athlete_archetypes_df["weight_kg"] > 0).all()
    assert athlete_archetypes_df["sport_family"].isna().sum() == 0


def test_venues_coordinates_valid(processed_dir: Path) -> None:
    venues = pd.read_parquet(processed_dir / "venues.parquet")
    assert "lat" in venues.columns and "lon" in venues.columns
    assert venues["lat"].isna().sum() == 0
    assert venues["lon"].isna().sum() == 0
    assert venues["lat"].between(-90, 90).all()
    assert venues["lon"].between(-180, 180).all()
