"""Build compact aggregated 1896-2024 Summer Olympics parquet tables for the UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, load_config
from src.data.preprocess import resolve_iso3_and_continent

# Explicit metadata (country display name, ISO3 or None, continent) for historical
# NOC codes present in athlete_events.csv that are not active in Paris 2024.
HISTORICAL_NOC_META: dict[str, tuple[str, str | None, str]] = {
    "AHO": ("Netherlands Antilles", "CUW", "Americas"),
    "ANZ": ("Australasia", "AUS", "Oceania"),
    "BLR": ("Belarus", "BLR", "Europe"),
    "BOH": ("Bohemia", "CZE", "Europe"),
    "CRT": ("Crete", "GRC", "Europe"),
    "EUN": ("Unified Team", None, "Europe"),
    "FRG": ("West Germany", "DEU", "Europe"),
    "GDR": ("East Germany", "DEU", "Europe"),
    "IOA": ("Individual Olympic Athletes", None, "Neutral"),
    "LIB": ("Lebanon", "LBN", "Asia"),
    "MAL": ("Malaya", "MYS", "Asia"),
    "NBO": ("North Borneo", "MYS", "Asia"),
    "NFL": ("Newfoundland", "CAN", "Americas"),
    "RHO": ("Rhodesia", "ZWE", "Africa"),
    "ROT": ("Refugee Olympic Team", None, "Refugee Team"),
    "RUS": ("Russia", "RUS", "Europe"),
    "SAA": ("Saar", "DEU", "Europe"),
    "SCG": ("Serbia and Montenegro", "SRB", "Europe"),
    "TCH": ("Czechoslovakia", None, "Europe"),
    "UAR": ("United Arab Republic", "EGY", "Africa"),
    "UNK": ("Unknown", None, "Unknown"),
    "URS": ("Soviet Union", None, "Europe"),
    "VNM": ("South Vietnam", "VNM", "Asia"),
    "WIF": ("West Indies Federation", None, "Americas"),
    "YAR": ("North Yemen", "YEM", "Asia"),
    "YMD": ("South Yemen", "YEM", "Asia"),
    "YUG": ("Yugoslavia", None, "Europe"),
}


def _build_noc_lookup(athletes_p24: pd.DataFrame) -> dict[str, tuple[str, str | None, str]]:
    lookup: dict[str, tuple[str, str | None, str]] = {}
    for row in athletes_p24[["country_code", "country", "iso3", "continent"]].drop_duplicates(
        subset=["country_code"]
    ).itertuples(index=False):
        iso3_val = None if pd.isna(row.iso3) else str(row.iso3)
        lookup[str(row.country_code)] = (str(row.country), iso3_val, str(row.continent))
    for code, meta in HISTORICAL_NOC_META.items():
        lookup.setdefault(code, meta)
    return lookup


def _resolve_noc(
    code: str,
    lookup: dict[str, tuple[str, str | None, str]],
    region_fallback: dict[str, str],
) -> tuple[str, str | None, str]:
    c = str(code).strip().upper()
    if c in lookup:
        return lookup[c]
    iso3, cont = resolve_iso3_and_continent(c)
    name = region_fallback.get(c, c)
    return (name, iso3, cont)


def _format_city(cities: pd.Series) -> str:
    unique = [str(c).strip() for c in cities.dropna().unique() if str(c).strip()]
    if not unique:
        return "Unknown"
    if len(unique) == 1:
        return unique[0]
    return " / ".join(sorted(unique))


def _unique_disciplines_count(series: pd.Series) -> int:
    discs: set[str] = set()
    for val in series.dropna():
        for part in str(val).split(","):
            s = part.strip()
            if s:
                discs.add(s)
    return len(discs)


def build_history_editions(
    hist_summer: pd.DataFrame,
    athletes_p24: pd.DataFrame,
    medals_p24: pd.DataFrame,
) -> pd.DataFrame:
    hist_ath = hist_summer.drop_duplicates(subset=["Year", "ID"]).copy()
    hist_ath["is_female"] = (hist_ath["Sex"] == "F").astype(float)

    ed_base = (
        hist_ath.groupby("Year", as_index=False)
        .agg(
            city=("City", _format_city),
            n_athletes=("ID", "nunique"),
            n_nocs=("NOC", "nunique"),
            female_share=("is_female", "mean"),
            mean_age=("Age", "mean"),
        )
        .rename(columns={"Year": "year"})
    )
    ed_counts = (
        hist_summer.groupby("Year", as_index=False)
        .agg(n_sports=("Sport", "nunique"), n_events=("Event", "nunique"))
        .rename(columns={"Year": "year"})
    )
    hist_med = hist_summer[hist_summer["Medal"].notna()].drop_duplicates(
        subset=["Year", "Event", "NOC", "Medal"]
    )
    ed_med = hist_med.groupby("Year").size().rename("total_medals").reset_index().rename(
        columns={"Year": "year"}
    )

    ed_hist = ed_base.merge(ed_counts, on="year", how="left").merge(ed_med, on="year", how="left")
    ed_hist["total_medals"] = ed_hist["total_medals"].fillna(0).astype(int)
    ed_hist["source"] = "history"

    p24_row = pd.DataFrame(
        [
            {
                "year": 2024,
                "city": "Paris",
                "n_athletes": int(athletes_p24["code"].nunique()),
                "n_nocs": int(athletes_p24["country_code"].nunique()),
                "n_sports": int(_unique_disciplines_count(athletes_p24["disciplines_str"])),
                "n_events": int(medals_p24[["discipline", "event"]].drop_duplicates().shape[0]),
                "female_share": float((athletes_p24["gender"] == "Female").mean()),
                "mean_age": float(athletes_p24["age"].mean()),
                "total_medals": int(len(medals_p24)),
                "source": "paris2024",
            }
        ]
    )

    cols = [
        "year",
        "city",
        "n_athletes",
        "n_nocs",
        "n_sports",
        "n_events",
        "female_share",
        "mean_age",
        "total_medals",
        "source",
    ]
    out = pd.concat([ed_hist[cols], p24_row[cols]], ignore_index=True)
    out["year"] = out["year"].astype(int)
    out["n_athletes"] = out["n_athletes"].astype(int)
    out["n_nocs"] = out["n_nocs"].astype(int)
    out["n_sports"] = out["n_sports"].astype(int)
    out["n_events"] = out["n_events"].astype(int)
    out["total_medals"] = out["total_medals"].astype(int)
    out["female_share"] = out["female_share"].astype(float).round(4)
    out["mean_age"] = out["mean_age"].astype(float).round(2)
    return out.sort_values("year").reset_index(drop=True)


def build_history_noc_editions(
    hist_summer: pd.DataFrame,
    athletes_p24: pd.DataFrame,
    medals_total_p24: pd.DataFrame,
    noc_regions: pd.DataFrame,
) -> pd.DataFrame:
    lookup = _build_noc_lookup(athletes_p24)
    region_fallback = {
        str(r.NOC).strip().upper(): str(r.region).strip()
        for r in noc_regions.itertuples(index=False)
        if pd.notna(r.region) and str(r.region).strip()
    }

    hist_ath = hist_summer.drop_duplicates(subset=["Year", "ID"]).copy()
    hist_ath["is_female"] = (hist_ath["Sex"] == "F").astype(float)

    ath_agg = (
        hist_ath.groupby(["Year", "NOC"], as_index=False)
        .agg(
            n_athletes=("ID", "nunique"),
            female_share=("is_female", "mean"),
        )
        .rename(columns={"Year": "year", "NOC": "country_code"})
    )
    sp_agg = (
        hist_summer.groupby(["Year", "NOC"], as_index=False)
        .agg(n_sports=("Sport", "nunique"))
        .rename(columns={"Year": "year", "NOC": "country_code"})
    )

    hist_med = hist_summer[hist_summer["Medal"].notna()].drop_duplicates(
        subset=["Year", "Event", "NOC", "Medal"]
    )
    med_agg = (
        hist_med.assign(
            gold=(hist_med["Medal"] == "Gold").astype(int),
            silver=(hist_med["Medal"] == "Silver").astype(int),
            bronze=(hist_med["Medal"] == "Bronze").astype(int),
        )
        .groupby(["Year", "NOC"], as_index=False)[["gold", "silver", "bronze"]]
        .sum()
        .rename(columns={"Year": "year", "NOC": "country_code"})
    )

    h_noc = ath_agg.merge(sp_agg, on=["year", "country_code"], how="left").merge(
        med_agg, on=["year", "country_code"], how="left"
    )
    for col in ("gold", "silver", "bronze"):
        h_noc[col] = h_noc[col].fillna(0).astype(int)
    h_noc["total"] = h_noc["gold"] + h_noc["silver"] + h_noc["bronze"]

    meta = h_noc["country_code"].map(lambda c: _resolve_noc(c, lookup, region_fallback))
    h_noc["country"] = meta.map(lambda m: m[0])
    h_noc["iso3"] = meta.map(lambda m: m[1])
    h_noc["continent"] = meta.map(lambda m: m[2])

    # Paris 2024 rows across all 206 active NOCs
    p24_rows = []
    for noc, grp in athletes_p24.groupby("country_code"):
        iso3_val = grp["iso3"].iloc[0]
        p24_rows.append(
            {
                "year": 2024,
                "country_code": str(noc),
                "country": str(grp["country"].iloc[0]),
                "iso3": None if pd.isna(iso3_val) else str(iso3_val),
                "continent": str(grp["continent"].iloc[0]),
                "n_athletes": int(grp["code"].nunique()),
                "n_sports": int(_unique_disciplines_count(grp["disciplines_str"])),
                "female_share": float((grp["gender"] == "Female").mean()),
            }
        )
    p24_df = pd.DataFrame(p24_rows).merge(
        medals_total_p24[["country_code", "gold", "silver", "bronze", "total_medals"]].rename(
            columns={"total_medals": "total"}
        ),
        on="country_code",
        how="left",
    )
    for col in ("gold", "silver", "bronze", "total"):
        p24_df[col] = p24_df[col].fillna(0).astype(int)

    cols = [
        "year",
        "country_code",
        "country",
        "iso3",
        "continent",
        "n_athletes",
        "n_sports",
        "female_share",
        "gold",
        "silver",
        "bronze",
        "total",
    ]
    out = pd.concat([h_noc[cols], p24_df[cols]], ignore_index=True)
    out["year"] = out["year"].astype(int)
    out["n_athletes"] = out["n_athletes"].astype(int)
    out["n_sports"] = out["n_sports"].astype(int)
    out["female_share"] = out["female_share"].astype(float).round(4)
    for col in ("gold", "silver", "bronze", "total"):
        out[col] = out[col].astype(int)
    out = out.sort_values(["year", "total", "gold", "n_athletes", "country_code"], ascending=[True, False, False, False, True]).reset_index(drop=True)
    return out


def build_history_sport_trends(archetypes: pd.DataFrame) -> pd.DataFrame:
    df = archetypes.copy()
    df["is_female"] = (df["sex"] == "Female").astype(float)
    out = (
        df.groupby(["year", "sport_family"], as_index=False)
        .agg(
            n_athletes=("code", "count"),
            female_share=("is_female", "mean"),
            mean_age=("age", "mean"),
            mean_height_cm=("height_cm", "mean"),
            mean_weight_kg=("weight_kg", "mean"),
        )
    )
    out["year"] = out["year"].astype(int)
    out["n_athletes"] = out["n_athletes"].astype(int)
    out["female_share"] = out["female_share"].astype(float).round(4)
    out["mean_age"] = out["mean_age"].astype(float).round(2)
    out["mean_height_cm"] = out["mean_height_cm"].astype(float).round(2)
    out["mean_weight_kg"] = out["mean_weight_kg"].astype(float).round(2)
    return out.sort_values(["year", "sport_family"]).reset_index(drop=True)


def run_build_history_tables(config_path: Path | str | None = None) -> dict[str, Path]:
    cfg = load_config(config_path)
    raw_hist = PROJECT_ROOT / cfg["paths"]["raw_history_dir"]
    proc_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]

    hist = pd.read_csv(raw_hist / "athlete_events.csv")
    hist_summer = hist[hist["Season"] == "Summer"].copy()
    noc_regions = pd.read_csv(raw_hist / "noc_regions.csv")

    athletes_p24 = pd.read_parquet(proc_dir / "athletes.parquet")
    medals_p24 = pd.read_parquet(proc_dir / "medals.parquet")
    medals_total_p24 = pd.read_parquet(proc_dir / "medals_total.parquet")
    archetypes = pd.read_parquet(proc_dir / "athlete_archetypes.parquet")

    editions = build_history_editions(hist_summer, athletes_p24, medals_p24)
    noc_editions = build_history_noc_editions(
        hist_summer, athletes_p24, medals_total_p24, noc_regions
    )
    sport_trends = build_history_sport_trends(archetypes)

    # Verification checks
    for name, df in (
        ("history_editions", editions),
        ("history_noc_editions", noc_editions),
        ("history_sport_trends", sport_trends),
    ):
        if df["year"].isna().any():
            raise ValueError(f"{name} contains NaN years")
    p24_ed = editions[editions["year"] == 2024].iloc[0]
    if int(p24_ed["total_medals"]) != 1044 or int(p24_ed["n_athletes"]) != 11113:
        raise ValueError(
            f"Paris 2024 mismatch in history_editions: "
            f"total_medals={p24_ed['total_medals']}, n_athletes={p24_ed['n_athletes']}"
        )
    p24_noc = noc_editions[noc_editions["year"] == 2024]
    if int(p24_noc["total"].sum()) != 1044 or int(p24_noc["n_athletes"].sum()) != 11113:
        raise ValueError(
            f"Paris 2024 mismatch in history_noc_editions: "
            f"total={p24_noc['total'].sum()}, n_athletes={p24_noc['n_athletes'].sum()}"
        )
    if np.isinf(sport_trends[["mean_age", "mean_height_cm", "mean_weight_kg"]].to_numpy()).any():
        raise ValueError("Infinite values found in history_sport_trends")

    paths = {
        "history_editions": proc_dir / "history_editions.parquet",
        "history_noc_editions": proc_dir / "history_noc_editions.parquet",
        "history_sport_trends": proc_dir / "history_sport_trends.parquet",
    }
    editions.to_parquet(paths["history_editions"], index=False)
    noc_editions.to_parquet(paths["history_noc_editions"], index=False)
    sport_trends.to_parquet(paths["history_sport_trends"], index=False)

    total_bytes = sum(p.stat().st_size for p in paths.values())
    print(f"Built 3 historical parquet tables ({total_bytes / 1024:.1f} KB total):")
    for key, p in paths.items():
        rows = {"history_editions": len(editions), "history_noc_editions": len(noc_editions), "history_sport_trends": len(sport_trends)}[key]
        print(f"  {p.relative_to(PROJECT_ROOT).as_posix()}: {rows} rows, {p.stat().st_size / 1024:.1f} KB")
    return paths


if __name__ == "__main__":
    run_build_history_tables()
