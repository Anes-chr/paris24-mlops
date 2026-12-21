"""Tests for historical Twin Finder pools and 1896-2024 history parquet tables."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pandas as pd
import pytest

from src.ml.historical_twins import VALID_POOLS, find_twins_by_pool, get_pool_sizes

REQUIRED_TWIN_KEYS = {
    "name",
    "country_code",
    "year",
    "source",
    "sex",
    "age",
    "height_cm",
    "weight_kg",
    "primary_discipline",
    "sport_family",
    "is_medallist",
    "n_medals",
    "distance",
}

HISTORY_DIR = Path("data/processed")


def _synthetic_archetypes() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Duplicate athlete in same year/sport: row with higher medals must win.
            {
                "source": "history",
                "code": "A1",
                "name": "Alex Swimmer",
                "country_code": "USA",
                "year": 2008,
                "sex": "Male",
                "age": 23.0,
                "height_cm": 190.0,
                "weight_kg": 84.0,
                "primary_discipline": "Swimming",
                "sport_family": "Aquatics",
                "is_medallist": False,
                "n_medals": 0,
            },
            {
                "source": "history",
                "code": "A1",
                "name": "Alex Swimmer",
                "country_code": "USA",
                "year": 2008,
                "sex": "Male",
                "age": 23.0,
                "height_cm": 190.0,
                "weight_kg": 84.0,
                "primary_discipline": "Swimming",
                "sport_family": "Aquatics",
                "is_medallist": True,
                "n_medals": 3,
            },
            # Same athlete across another year should not appear twice in top-k.
            {
                "source": "history",
                "code": "A1",
                "name": "Alex Swimmer",
                "country_code": "USA",
                "year": 2012,
                "sex": "Male",
                "age": 23.0,
                "height_cm": 190.0,
                "weight_kg": 84.0,
                "primary_discipline": "Swimming",
                "sport_family": "Aquatics",
                "is_medallist": True,
                "n_medals": 2,
            },
            {
                "source": "history",
                "code": "B2",
                "name": "Sam Runner",
                "country_code": "FRA",
                "year": 2016,
                "sex": "Male",
                "age": 23.0,
                "height_cm": 186.0,
                "weight_kg": 79.0,
                "primary_discipline": "Athletics",
                "sport_family": "Athletics",
                "is_medallist": True,
                "n_medals": 1,
            },
            {
                "source": "history",
                "code": "C3",
                "name": "Nadia Boxer",
                "country_code": "ALG",
                "year": 2016,
                "sex": "Female",
                "age": 24.0,
                "height_cm": 175.0,
                "weight_kg": 66.0,
                "primary_discipline": "Boxing",
                "sport_family": "Combat",
                "is_medallist": False,
                "n_medals": 0,
            },
            {
                "source": "paris2024",
                "code": "P1",
                "name": "Leo Seven",
                "country_code": "FRA",
                "year": 2024,
                "sex": "Male",
                "age": 23.0,
                "height_cm": 185.0,
                "weight_kg": 78.0,
                "primary_discipline": "Rugby Sevens",
                "sport_family": "Ball/Court Team",
                "is_medallist": True,
                "n_medals": 1,
            },
            {
                "source": "paris2024",
                "code": "P2",
                "name": "Marc Seven",
                "country_code": "RSA",
                "year": 2024,
                "sex": "Male",
                "age": 25.0,
                "height_cm": 188.0,
                "weight_kg": 86.0,
                "primary_discipline": "Rugby Sevens",
                "sport_family": "Ball/Court Team",
                "is_medallist": False,
                "n_medals": 0,
            },
        ]
    )


def test_synthetic_dedup_and_pools() -> None:
    df = _synthetic_archetypes()

    all_twins = find_twins_by_pool(23, 190, 84, "Male", pool="all_history", k=3, archetypes_df=df)
    assert len(all_twins) == 3
    names = [t["name"] for t in all_twins]
    assert len(names) == len(set(names))
    alex = next(t for t in all_twins if t["name"] == "Alex Swimmer")
    assert alex["is_medallist"] is True
    assert alex["n_medals"] == 3
    assert math.isclose(alex["distance"], 0.0, abs_tol=1e-5)

    paris_twins = find_twins_by_pool(23, 185, 78, "M", pool="paris2024", k=2, archetypes_df=df)
    assert len(paris_twins) == 2
    assert all(t["source"] == "paris2024" for t in paris_twins)

    med_twins = find_twins_by_pool(23, 185, 78, "Male", pool="medallists", k=3, archetypes_df=df)
    assert len(med_twins) == 3
    assert all(t["is_medallist"] is True for t in med_twins)


def test_zero_variance_column_has_no_nan_distances() -> None:
    df = _synthetic_archetypes().iloc[:3].copy()
    df["age"] = 23.0
    df["sex"] = "Male"
    twins = find_twins_by_pool(23, 190, 84, "Male", pool="all_history", k=1, archetypes_df=df)
    assert len(twins) == 1
    assert math.isfinite(twins[0]["distance"])


def test_invalid_inputs_raise() -> None:
    df = _synthetic_archetypes()
    with pytest.raises(ValueError, match="Unknown pool"):
        find_twins_by_pool(23, 185, 78, "Male", pool="invalid_pool", archetypes_df=df)
    with pytest.raises(ValueError, match="height_cm"):
        find_twins_by_pool(23, 0, 78, "Male", archetypes_df=df)
    with pytest.raises(ValueError, match="weight_kg"):
        find_twins_by_pool(23, 185, -5, "Male", archetypes_df=df)
    assert find_twins_by_pool(23, 185, 78, "Male", k=0, archetypes_df=df) == []


def test_real_pools_and_latency() -> None:
    arch_path = HISTORY_DIR / "athlete_archetypes.parquet"
    if not arch_path.exists():
        pytest.skip("athlete_archetypes.parquet not present")

    sizes = get_pool_sizes(arch_path)
    assert sizes["paris2024"] == 316
    assert sizes["all_history"] > 80000
    assert sizes["medallists"] > 10000

    for pool in VALID_POOLS:
        # Warm cache before timing query path.
        find_twins_by_pool(23, 185, 78, "Male", pool=pool, k=3)
        t0 = time.perf_counter()
        twins = find_twins_by_pool(23, 185, 78, "Male", pool=pool, k=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert len(twins) == 3
        assert len({t["name"] for t in twins}) == 3
        dists = [t["distance"] for t in twins]
        assert all(math.isfinite(d) and d >= 0.0 for d in dists)
        assert dists == sorted(dists)
        assert elapsed_ms < 50.0, f"{pool} query took {elapsed_ms:.2f}ms"
        for t in twins:
            assert REQUIRED_TWIN_KEYS.issubset(t.keys())
            if pool == "paris2024":
                assert t["source"] == "paris2024"
            elif pool == "medallists":
                assert t["is_medallist"] is True


def test_history_parquet_schemas() -> None:
    ed_path = HISTORY_DIR / "history_editions.parquet"
    noc_path = HISTORY_DIR / "history_noc_editions.parquet"
    sp_path = HISTORY_DIR / "history_sport_trends.parquet"
    if not (ed_path.exists() and noc_path.exists() and sp_path.exists()):
        pytest.skip("history_*.parquet not generated yet")

    ed = pd.read_parquet(ed_path)
    noc = pd.read_parquet(noc_path)
    sp = pd.read_parquet(sp_path)

    assert {"year", "city", "n_athletes", "n_nocs", "n_sports", "n_events", "female_share", "mean_age", "total_medals", "source"}.issubset(ed.columns)
    assert ed["year"].notna().all()
    row_2024 = ed.loc[ed["year"] == 2024]
    assert len(row_2024) == 1
    assert int(row_2024["total_medals"].iloc[0]) == 1044
    assert int(row_2024["n_athletes"].iloc[0]) == 11113

    assert {"year", "country_code", "country", "iso3", "continent", "n_athletes", "n_sports", "female_share", "gold", "silver", "bronze", "total"}.issubset(noc.columns)
    assert noc["year"].notna().all()
    assert int(noc.loc[noc["year"] == 2024, "total"].sum()) == 1044

    assert {"year", "sport_family", "n_athletes", "female_share", "mean_age", "mean_height_cm", "mean_weight_kg"}.issubset(sp.columns)
    assert sp["year"].notna().all()
    assert sp["sport_family"].nunique() >= 10
