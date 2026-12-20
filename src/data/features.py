"""Build ML-ready feature tables for medal forecasting and athlete archetype classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, load_config
from src.data.preprocess import map_sport_family


def build_noc_features(
    athletes: pd.DataFrame,
    coaches: pd.DataFrame,
    medals_total: pd.DataFrame,
    history_summer: pd.DataFrame,
    cutoff_year: int = 2016,
) -> pd.DataFrame:
    # Pre-event delegation features aggregated from Paris 2024 rosters
    ath = athletes.copy()
    ath["is_female"] = (ath["gender"] == "Female").astype(float)

    agg_rows = []
    for noc, grp in ath.groupby("country_code"):
        events_set: set[str] = set()
        disc_set: set[str] = set()
        for val in grp["events_str"].dropna():
            if val:
                events_set.update(x.strip() for x in val.split(",") if x.strip())
        for val in grp["disciplines_str"].dropna():
            if val:
                disc_set.update(x.strip() for x in val.split(",") if x.strip())
        agg_rows.append(
            {
                "country_code": noc,
                "country": grp["country"].iloc[0],
                "iso3": grp["iso3"].iloc[0],
                "continent": grp["continent"].iloc[0],
                "n_athletes": int(len(grp)),
                "n_events_entered": int(len(events_set)),
                "n_disciplines": int(len(disc_set)),
                "female_share": float(grp["is_female"].mean()),
                "mean_age": float(grp["age"].mean()) if grp["age"].notna().any() else np.nan,
                "athlete_event_entries": int(grp["n_events_athlete"].sum()),
            }
        )
    df = pd.DataFrame(agg_rows)

    coach_counts = (
        coaches.assign(country_code=coaches["country_code"].astype(str).str.strip())
        .groupby("country_code")["code"]
        .nunique()
        .rename("n_coaches")
        .reset_index()
    )
    df = df.merge(coach_counts, on="country_code", how="left")
    df["n_coaches"] = df["n_coaches"].fillna(0).astype(int)
    df["coach_athlete_ratio"] = df["n_coaches"] / df["n_athletes"].clip(lower=1)
    df["is_host"] = (df["country_code"] == "FRA").astype(int)

    # Historical rolling features from athlete_events.csv through cutoff_year (2016)
    # Count event-level medals by deduplicating on (Year, NOC, Event, Medal) so team medals count once.
    hist = history_summer[history_summer["Year"] <= cutoff_year].copy()
    hist["NOC"] = hist["NOC"].astype(str).str.strip()

    # Appearances and average events entered per Summer Games
    noc_year_events = (
        hist.groupby(["NOC", "Year"])["Event"].nunique().rename("events_in_year").reset_index()
    )
    hist_app = (
        noc_year_events.groupby("NOC")
        .agg(
            hist_appearances=("Year", "nunique"),
            hist_events_avg=("events_in_year", "mean"),
        )
        .reset_index()
    )

    # Last 3 Summer Games medals (2008, 2012, 2016)
    recent_years = sorted(hist["Year"].unique())[-3:]
    med_hist = hist[hist["Medal"].notna()].drop_duplicates(subset=["Year", "NOC", "Event", "Medal"])
    med_by_year = med_hist.groupby(["NOC", "Year"]).size().rename("medals").reset_index()
    med_recent = (
        med_by_year[med_by_year["Year"].isin(recent_years)]
        .groupby("NOC")["medals"]
        .sum()
        .div(len(recent_years))
        .rename("hist_medals_last3_avg")
        .reset_index()
    )

    gold_hist = med_hist[med_hist["Medal"] == "Gold"].groupby("NOC").size().rename("hist_gold")
    tot_hist = med_hist.groupby("NOC").size().rename("hist_total")
    gold_share = pd.concat([gold_hist, tot_hist], axis=1).fillna(0)
    gold_share["hist_gold_share"] = np.where(
        gold_share["hist_total"] > 0,
        gold_share["hist_gold"] / gold_share["hist_total"],
        0.0,
    )
    gold_share = gold_share[["hist_gold_share"]].reset_index()

    hist_feats = (
        hist_app.merge(med_recent, on="NOC", how="left")
        .merge(gold_share, on="NOC", how="left")
        .rename(columns={"NOC": "country_code"})
    )
    df = df.merge(hist_feats, on="country_code", how="left")
    for col in ("hist_medals_last3_avg", "hist_gold_share", "hist_appearances", "hist_events_avg"):
        df[col] = df[col].fillna(0.0)
    df["hist_appearances"] = df["hist_appearances"].astype(int)

    # Fill any remaining missing mean_age with median (defensive)
    if df["mean_age"].isna().any():
        df["mean_age"] = df["mean_age"].fillna(df["mean_age"].median())

    # Targets from Paris 2024 medals_total (0 for non-medalling NOCs)
    targets = medals_total[["country_code", "total_medals", "gold", "silver", "bronze"]].rename(
        columns={
            "gold": "gold_medals",
            "silver": "silver_medals",
            "bronze": "bronze_medals",
        }
    )
    df = df.merge(targets, on="country_code", how="left")
    for col in ("total_medals", "gold_medals", "silver_medals", "bronze_medals"):
        df[col] = df[col].fillna(0).astype(int)

    df = df.sort_values(["total_medals", "n_athletes"], ascending=[False, False]).reset_index(
        drop=True
    )
    return df


def build_athlete_archetypes(
    athletes_paris: pd.DataFrame,
    history_summer: pd.DataFrame,
    cutoff_year: int = 2016,
) -> pd.DataFrame:
    # Historical Summer Olympians (latest appearance per athlete-sport, positive H/W/Age)
    hist = history_summer[history_summer["Year"] <= cutoff_year].copy()
    hist = hist.dropna(subset=["Age", "Height", "Weight", "Sex", "Sport"])
    hist = hist[(hist["Height"] > 0) & (hist["Weight"] > 0) & (hist["Age"] > 0)].copy()
    hist["sport_family"] = hist["Sport"].apply(map_sport_family)
    hist = hist[hist["sport_family"] != "Other"].copy()

    hist["is_medallist"] = hist["Medal"].notna()
    # Deduplicate athlete x sport keeping their latest games row (preferring medallist row)
    hist = hist.sort_values(["ID", "Sport", "Year", "is_medallist"], ascending=[True, True, False, False])
    hist = hist.drop_duplicates(subset=["ID", "Sport"], keep="first")

    hist_out = pd.DataFrame(
        {
            "source": "history",
            "code": hist["ID"].astype(str),
            "name": hist["Name"].astype(str),
            "country_code": hist["NOC"].astype(str).str.strip(),
            "year": hist["Year"].astype(int),
            "sex": hist["Sex"].map({"M": "Male", "F": "Female"}).fillna(hist["Sex"]),
            "age": hist["Age"].astype(float),
            "height_cm": hist["Height"].astype(float),
            "weight_kg": hist["Weight"].astype(float),
            "primary_discipline": hist["Sport"].astype(str),
            "sport_family": hist["sport_family"].astype(str),
            "is_medallist": hist["is_medallist"].astype(bool),
            "n_medals": hist["is_medallist"].astype(int),
        }
    )

    # Paris 2024 athletes with strictly positive reported height and weight
    p24 = athletes_paris.copy()
    p24 = p24.dropna(subset=["age", "height_cm", "weight_kg", "gender", "primary_discipline"])
    p24 = p24[(p24["height_cm"] > 0) & (p24["weight_kg"] > 0) & (p24["age"] > 0)].copy()
    p24 = p24[p24["sport_family"] != "Other"].copy()

    p24_out = pd.DataFrame(
        {
            "source": "paris2024",
            "code": p24["code"].astype(str),
            "name": p24["name"].astype(str),
            "country_code": p24["country_code"].astype(str).str.strip(),
            "year": 2024,
            "sex": p24["gender"].astype(str),
            "age": p24["age"].astype(float),
            "height_cm": p24["height_cm"].astype(float),
            "weight_kg": p24["weight_kg"].astype(float),
            "primary_discipline": p24["primary_discipline"].astype(str),
            "sport_family": p24["sport_family"].astype(str),
            "is_medallist": p24["is_medallist"].astype(bool),
            "n_medals": p24["n_medals"].astype(int),
        }
    )

    combined = pd.concat([hist_out, p24_out], ignore_index=True)
    height_m = combined["height_cm"] / 100.0
    combined["bmi"] = combined["weight_kg"] / (height_m ** 2)
    combined["ponderal_index"] = combined["weight_kg"] / (height_m ** 3)

    # Sanity check: parse_list_field import kept honest; unused? Let's remove unused import!
    return combined


def run_features(config_path: Path | str | None = None) -> dict:
    cfg = load_config(config_path)
    proc_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    raw_p24 = PROJECT_ROOT / cfg["paths"]["raw_paris2024_dir"]
    raw_hist = PROJECT_ROOT / cfg["paths"]["raw_history_dir"]
    cutoff_year = int(cfg["datasets"]["history_cutoff_year"])

    athletes = pd.read_parquet(proc_dir / "athletes.parquet")
    medals_total = pd.read_parquet(proc_dir / "medals_total.parquet")
    coaches = pd.read_csv(raw_p24 / "coaches.csv")
    history = pd.read_csv(raw_hist / "athlete_events.csv")
    history_summer = history[history["Season"] == "Summer"].copy()

    noc_df = build_noc_features(athletes, coaches, medals_total, history_summer, cutoff_year)
    noc_df.to_parquet(proc_dir / "noc_features.parquet", index=False)

    arch_df = build_athlete_archetypes(athletes, history_summer, cutoff_year)
    arch_df.to_parquet(proc_dir / "athlete_archetypes.parquet", index=False)

    summary = {
        "noc_features_rows": int(len(noc_df)),
        "noc_features_cols": list(noc_df.columns),
        "noc_total_medals_sum": int(noc_df["total_medals"].sum()),
        "archetypes_total_rows": int(len(arch_df)),
        "archetypes_by_source": arch_df["source"].value_counts().to_dict(),
        "archetypes_sport_families": arch_df["sport_family"].value_counts().to_dict(),
    }
    print(
        f"Features built: noc_features={len(noc_df)} rows, "
        f"athlete_archetypes={len(arch_df)} rows "
        f"(history={(arch_df['source'] == 'history').sum()}, "
        f"paris2024={(arch_df['source'] == 'paris2024').sum()})"
    )
    return summary


if __name__ == "__main__":
    run_features()
