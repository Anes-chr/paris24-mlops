"""Clean and normalize Paris 2024 raw CSVs into analysis-ready parquet tables."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry
import pycountry_convert as pc

from src.data import PROJECT_ROOT, load_config

# Explicit IOC -> ISO-3166 alpha-3 overrides where IOC codes differ from ISO3
# or represent special territories/teams.
IOC_TO_ISO3: dict[str, str | None] = {
    "AFG": "AFG",
    "AIN": None,
    "ALB": "ALB",
    "ALG": "DZA",
    "AND": "AND",
    "ANG": "AGO",
    "ANT": "ATG",
    "ARG": "ARG",
    "ARM": "ARM",
    "ARU": "ABW",
    "ASA": "ASM",
    "AUS": "AUS",
    "AUT": "AUT",
    "AZE": "AZE",
    "BAH": "BHS",
    "BAN": "BGD",
    "BAR": "BRB",
    "BDI": "BDI",
    "BEL": "BEL",
    "BEN": "BEN",
    "BER": "BMU",
    "BHU": "BTN",
    "BIH": "BIH",
    "BIZ": "BLZ",
    "BOL": "BOL",
    "BOT": "BWA",
    "BRA": "BRA",
    "BRN": "BHR",
    "BRU": "BRN",
    "BUL": "BGR",
    "BUR": "BFA",
    "CAF": "CAF",
    "CAM": "KHM",
    "CAN": "CAN",
    "CAY": "CYM",
    "CGO": "COG",
    "CHA": "TCD",
    "CHI": "CHL",
    "CHN": "CHN",
    "CIV": "CIV",
    "CMR": "CMR",
    "COD": "COD",
    "COK": "COK",
    "COL": "COL",
    "COM": "COM",
    "CPV": "CPV",
    "CRC": "CRI",
    "CRO": "HRV",
    "CUB": "CUB",
    "CYP": "CYP",
    "CZE": "CZE",
    "DEN": "DNK",
    "DJI": "DJI",
    "DMA": "DMA",
    "DOM": "DOM",
    "ECU": "ECU",
    "EGY": "EGY",
    "EOR": None,
    "ERI": "ERI",
    "ESA": "SLV",
    "ESP": "ESP",
    "EST": "EST",
    "ETH": "ETH",
    "FIJ": "FJI",
    "FIN": "FIN",
    "FRA": "FRA",
    "FSM": "FSM",
    "GAB": "GAB",
    "GAM": "GMB",
    "GBR": "GBR",
    "GBS": "GNB",
    "GEO": "GEO",
    "GEQ": "GNQ",
    "GER": "DEU",
    "GHA": "GHA",
    "GRE": "GRC",
    "GRN": "GRD",
    "GUA": "GTM",
    "GUI": "GIN",
    "GUM": "GUM",
    "GUY": "GUY",
    "HAI": "HTI",
    "HKG": "HKG",
    "HON": "HND",
    "HUN": "HUN",
    "INA": "IDN",
    "IND": "IND",
    "IRI": "IRN",
    "IRL": "IRL",
    "IRQ": "IRQ",
    "ISL": "ISL",
    "ISR": "ISR",
    "ISV": "VIR",
    "ITA": "ITA",
    "IVB": "VGB",
    "JAM": "JAM",
    "JOR": "JOR",
    "JPN": "JPN",
    "KAZ": "KAZ",
    "KEN": "KEN",
    "KGZ": "KGZ",
    "KIR": "KIR",
    "KOR": "KOR",
    "KOS": "XKX",
    "KSA": "SAU",
    "KUW": "KWT",
    "LAO": "LAO",
    "LAT": "LVA",
    "LBA": "LBY",
    "LBN": "LBN",
    "LBR": "LBR",
    "LCA": "LCA",
    "LES": "LSO",
    "LIE": "LIE",
    "LTU": "LTU",
    "LUX": "LUX",
    "MAD": "MDG",
    "MAR": "MAR",
    "MAS": "MYS",
    "MAW": "MWI",
    "MDA": "MDA",
    "MDV": "MDV",
    "MEX": "MEX",
    "MGL": "MNG",
    "MHL": "MHL",
    "MKD": "MKD",
    "MLI": "MLI",
    "MLT": "MLT",
    "MNE": "MNE",
    "MON": "MCO",
    "MOZ": "MOZ",
    "MRI": "MUS",
    "MTN": "MRT",
    "MYA": "MMR",
    "NAM": "NAM",
    "NCA": "NIC",
    "NED": "NLD",
    "NEP": "NPL",
    "NGR": "NGA",
    "NIG": "NER",
    "NOR": "NOR",
    "NRU": "NRU",
    "NZL": "NZL",
    "OMA": "OMN",
    "PAK": "PAK",
    "PAN": "PAN",
    "PAR": "PRY",
    "PER": "PER",
    "PHI": "PHL",
    "PLE": "PSE",
    "PLW": "PLW",
    "PNG": "PNG",
    "POL": "POL",
    "POR": "PRT",
    "PRK": "PRK",
    "PUR": "PRI",
    "QAT": "QAT",
    "ROU": "ROU",
    "RSA": "ZAF",
    "RWA": "RWA",
    "SAM": "WSM",
    "SEN": "SEN",
    "SEY": "SYC",
    "SGP": "SGP",
    "SKN": "KNA",
    "SLE": "SLE",
    "SLO": "SVN",
    "SMR": "SMR",
    "SOL": "SLB",
    "SOM": "SOM",
    "SRB": "SRB",
    "SRI": "LKA",
    "SSD": "SSD",
    "STP": "STP",
    "SUD": "SDN",
    "SUI": "CHE",
    "SUR": "SUR",
    "SVK": "SVK",
    "SWE": "SWE",
    "SWZ": "SWZ",
    "SYR": "SYR",
    "TAN": "TZA",
    "TGA": "TON",
    "THA": "THA",
    "TJK": "TJK",
    "TKM": "TKM",
    "TLS": "TLS",
    "TOG": "TGO",
    "TPE": "TWN",
    "TTO": "TTO",
    "TUN": "TUN",
    "TUR": "TUR",
    "TUV": "TUV",
    "UAE": "ARE",
    "UGA": "UGA",
    "UKR": "UKR",
    "URU": "URY",
    "USA": "USA",
    "UZB": "UZB",
    "VAN": "VUT",
    "VEN": "VEN",
    "VIE": "VNM",
    "VIN": "VCT",
    "YEM": "YEM",
    "ZAM": "ZMB",
    "ZIM": "ZWE",
}

CONTINENT_OVERRIDES: dict[str, str] = {
    "AIN": "Neutral",
    "EOR": "Refugee Team",
    "KOS": "Europe",
    "TPE": "Asia",
    "TLS": "Asia",
    "FSM": "Oceania",
    "MHL": "Oceania",
    "PLW": "Oceania",
    "NRU": "Oceania",
    "TUV": "Oceania",
    "KIR": "Oceania",
    "COK": "Oceania",
    "ASA": "Oceania",
    "GUM": "Oceania",
    "ISV": "Americas",
    "IVB": "Americas",
    "BER": "Americas",
    "CAY": "Americas",
    "ARU": "Americas",
    "PUR": "Americas",
    "HKG": "Asia",
    "PLE": "Asia",
}

# Verified GPS coordinates (WGS84) and geographic zone for all 35 Paris 2024 venues.
VENUE_COORDS: dict[str, tuple[float, float, str]] = {
    "Aquatics Centre": (48.9235, 2.3556, "Ile-de-France"),
    "Bercy Arena": (48.8386, 2.3785, "Paris Metro"),
    "Bordeaux Stadium": (44.8974, -0.5616, "Regional France"),
    "Champ de Mars Arena": (48.8532, 2.3025, "Paris Metro"),
    "Château de Versailles": (48.8152, 2.1190, "Ile-de-France"),
    "Chateauroux Shooting Centre": (46.8174, 1.7510, "Regional France"),
    "Eiffel Tower Stadium": (48.8562, 2.2974, "Paris Metro"),
    "Elancourt Hill": (48.7885, 1.9675, "Ile-de-France"),
    "Geoffroy-Guichard Stadium": (45.4608, 4.3901, "Regional France"),
    "Grand Palais": (48.8661, 2.3125, "Paris Metro"),
    "Hôtel de Ville": (48.8566, 2.3522, "Paris Metro"),
    "Invalides": (48.8602, 2.3128, "Paris Metro"),
    "La Beaujoire Stadium": (47.2560, -1.5247, "Regional France"),
    "La Concorde": (48.8656, 2.3212, "Paris Metro"),
    "Le Bourget Sport Climbing Venue": (48.9369, 2.4237, "Ile-de-France"),
    "Golf National": (48.7547, 2.0758, "Ile-de-France"),
    "Lyon Stadium": (45.7653, 4.9820, "Regional France"),
    "Marseille Marina": (43.2647, 5.3672, "Regional France"),
    "Marseille Stadium": (43.2698, 5.3959, "Regional France"),
    "Nice Stadium": (43.7051, 7.1926, "Regional France"),
    "North Paris Arena": (48.9708, 2.5186, "Ile-de-France"),
    "Parc des Princes": (48.8414, 2.2530, "Paris Metro"),
    "Paris La Defense Arena": (48.8957, 2.2297, "Ile-de-France"),
    "Pierre Mauroy Stadium": (50.6119, 3.1304, "Regional France"),
    "Pont Alexandre III": (48.8639, 2.3136, "Paris Metro"),
    "Porte de La Chapelle Arena": (48.8996, 2.3607, "Paris Metro"),
    "Stade Roland-Garros": (48.8469, 2.2473, "Paris Metro"),
    "Saint-Quentin-en-Yvelines BMX Stadium": (48.7870, 2.0354, "Ile-de-France"),
    "Saint-Quentin-en-Yvelines Velodrome": (48.7883, 2.0348, "Ile-de-France"),
    "South Paris Arena": (48.8323, 2.2869, "Paris Metro"),
    "Stade de France": (48.9245, 2.3601, "Ile-de-France"),
    "Teahupo'o, Tahiti": (-17.8669, -149.2577, "Tahiti"),
    "Trocadéro": (48.8616, 2.2893, "Paris Metro"),
    "Vaires-sur-Marne Nautical Stadium": (48.8618, 2.6378, "Ile-de-France"),
    "Yves-du-Manoir Stadium": (48.9293, 2.2479, "Ile-de-France"),
}

# Maps variant venue labels from schedules.csv to canonical names in venues.csv.
SCHEDULE_VENUE_ALIASES: dict[str, str] = {
    "BMX Stadium": "Saint-Quentin-en-Yvelines BMX Stadium",
    "Champ-de-Mars Arena": "Champ de Mars Arena",
    "Chateauroux Shooting Ctr": "Chateauroux Shooting Centre",
    "La Chapelle Arena": "Porte de La Chapelle Arena",
    "La Concorde 1": "La Concorde",
    "La Concorde 2": "La Concorde",
    "La Concorde 3": "La Concorde",
    "La Concorde 4": "La Concorde",
    "Le Bourget Climbing Venue": "Le Bourget Sport Climbing Venue",
    "Le Golf National": "Golf National",
    "National Velodrome": "Saint-Quentin-en-Yvelines Velodrome",
    "Nautical St - Flat water": "Vaires-sur-Marne Nautical Stadium",
    "Nautical St - White water": "Vaires-sur-Marne Nautical Stadium",
    "Roland-Garros Stadium": "Stade Roland-Garros",
    "South Paris Arena 1": "South Paris Arena",
    "South Paris Arena 4": "South Paris Arena",
    "South Paris Arena 6": "South Paris Arena",
}

SPORT_FAMILY_MAP: dict[str, str] = {
    # Aquatics
    "Swimming": "Aquatics",
    "Diving": "Aquatics",
    "Artistic Swimming": "Aquatics",
    "Synchronized Swimming": "Aquatics",
    "Water Polo": "Aquatics",
    "Marathon Swimming": "Aquatics",
    # Athletics & endurance multisport
    "Athletics": "Athletics",
    "Triathlon": "Athletics",
    "Modern Pentathlon": "Athletics",
    # Ball / Court Team
    "Basketball": "Ball/Court Team",
    "3x3 Basketball": "Ball/Court Team",
    "Football": "Ball/Court Team",
    "Handball": "Ball/Court Team",
    "Hockey": "Ball/Court Team",
    "Rugby": "Ball/Court Team",
    "Rugby Sevens": "Ball/Court Team",
    "Volleyball": "Ball/Court Team",
    "Beach Volleyball": "Ball/Court Team",
    "Baseball": "Ball/Court Team",
    "Softball": "Ball/Court Team",
    # Combat
    "Boxing": "Combat",
    "Judo": "Combat",
    "Taekwondo": "Combat",
    "Wrestling": "Combat",
    "Fencing": "Combat",
    # Cycling
    "Cycling": "Cycling",
    "Cycling Road": "Cycling",
    "Cycling Track": "Cycling",
    "Cycling Mountain Bike": "Cycling",
    "Cycling BMX Racing": "Cycling",
    "Cycling BMX Freestyle": "Cycling",
    # Gymnastics & Acrobatics
    "Gymnastics": "Gymnastics",
    "Artistic Gymnastics": "Gymnastics",
    "Rhythmic Gymnastics": "Gymnastics",
    "Trampoline Gymnastics": "Gymnastics",
    "Trampolining": "Gymnastics",
    "Breaking": "Gymnastics",
    "Skateboarding": "Gymnastics",
    "Sport Climbing": "Gymnastics",
    # Racket
    "Badminton": "Racket",
    "Table Tennis": "Racket",
    "Tennis": "Racket",
    # Rowing / Paddling / Sailing / Board
    "Rowing": "Rowing/Paddling/Sailing",
    "Canoeing": "Rowing/Paddling/Sailing",
    "Canoe Slalom": "Rowing/Paddling/Sailing",
    "Canoe Sprint": "Rowing/Paddling/Sailing",
    "Sailing": "Rowing/Paddling/Sailing",
    "Surfing": "Rowing/Paddling/Sailing",
    # Strength
    "Weightlifting": "Strength/Weightlifting",
    # Precision / Target / Equestrian
    "Archery": "Precision/Target",
    "Shooting": "Precision/Target",
    "Golf": "Precision/Target",
    "Equestrian": "Precision/Target",
    "Equestrianism": "Precision/Target",
}

CONTINENT_NAME_MAP = {
    "AF": "Africa",
    "AS": "Asia",
    "EU": "Europe",
    "NA": "Americas",
    "SA": "Americas",
    "OC": "Oceania",
    "AN": "Antarctica",
}


def map_sport_family(discipline: str | None) -> str:
    if not isinstance(discipline, str) or not discipline.strip():
        return "Other"
    return SPORT_FAMILY_MAP.get(discipline.strip(), "Other")


def parse_list_field(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text or text == "[]":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(v).strip() for v in parsed if str(v).strip()]
        return [str(parsed).strip()]
    except (ValueError, SyntaxError):
        cleaned = text.strip("[]")
        return [item.strip().strip("'\"") for item in cleaned.split(",") if item.strip().strip("'\"")]


def resolve_iso3_and_continent(noc: str) -> tuple[str | None, str]:
    code = str(noc).strip().upper()
    if code in IOC_TO_ISO3:
        iso3 = IOC_TO_ISO3[code]
    else:
        country = pycountry.countries.get(alpha_3=code)
        iso3 = country.alpha_3 if country else None

    if code in CONTINENT_OVERRIDES:
        return iso3, CONTINENT_OVERRIDES[code]

    if iso3:
        try:
            alpha2 = pc.country_alpha3_to_country_alpha2(iso3)
            cont_code = pc.country_alpha2_to_continent_code(alpha2)
            return iso3, CONTINENT_NAME_MAP.get(cont_code, "Unknown")
        except (KeyError, ValueError):
            pass

    return iso3, "Unknown"


def compute_age(birth_dates: pd.Series, ref_date: pd.Timestamp) -> pd.Series:
    parsed = pd.to_datetime(birth_dates, errors="coerce")
    years = ref_date.year - parsed.dt.year
    before_birthday = (parsed.dt.month > ref_date.month) | (
        (parsed.dt.month == ref_date.month) & (parsed.dt.day > ref_date.day)
    )
    age = years - before_birthday.astype("Int64")
    return age.astype("Float64")


def build_processed_tables(config_path: Path | str | None = None) -> dict:
    cfg = load_config(config_path)
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_paris2024_dir"]
    out_dir = PROJECT_ROOT / cfg["paths"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_date = pd.Timestamp(cfg["project"]["reference_date"])

    ath_raw = pd.read_csv(raw_dir / "athletes.csv")
    med_raw = pd.read_csv(raw_dir / "medals.csv")
    mlist_raw = pd.read_csv(raw_dir / "medallists.csv")
    mtot_raw = pd.read_csv(raw_dir / "medals_total.csv")
    sch_raw = pd.read_csv(raw_dir / "schedules.csv")
    ven_raw = pd.read_csv(raw_dir / "venues.csv")

    # Audit zero and missing height/weight values BEFORE replacement
    height_zero_count = int((ath_raw["height"] == 0).sum())
    height_na_raw = int(ath_raw["height"].isna().sum())
    weight_zero_count = int((ath_raw["weight"] == 0).sum())
    weight_na_raw = int(ath_raw["weight"].isna().sum())
    both_pos_raw = int(((ath_raw["height"] > 0) & (ath_raw["weight"] > 0)).sum())
    both_pos_disciplines = (
        ath_raw.loc[(ath_raw["height"] > 0) & (ath_raw["weight"] > 0), "disciplines"]
        .value_counts()
        .to_dict()
    )

    ath = ath_raw.copy()
    ath["code"] = ath["code"].astype(str).str.strip()
    ath["height_cm"] = pd.to_numeric(ath["height"], errors="coerce").replace(0, np.nan)
    ath["weight_kg"] = pd.to_numeric(ath["weight"], errors="coerce").replace(0, np.nan)
    ath["birth_date"] = pd.to_datetime(ath["birth_date"], errors="coerce")
    ath["age"] = compute_age(ath["birth_date"], ref_date)

    disc_lists = ath["disciplines"].apply(parse_list_field)
    ev_lists = ath["events"].apply(parse_list_field)
    ath["disciplines_str"] = disc_lists.apply(lambda xs: ", ".join(xs))
    ath["primary_discipline"] = disc_lists.apply(lambda xs: xs[0] if xs else "Unknown")
    ath["n_disciplines_athlete"] = disc_lists.apply(len)
    ath["events_str"] = ev_lists.apply(lambda xs: ", ".join(xs))
    ath["n_events_athlete"] = ev_lists.apply(len)
    ath["sport_family"] = ath["primary_discipline"].apply(map_sport_family)

    # NOC -> ISO3 -> Continent lookup
    all_nocs = sorted(set(ath["country_code"].dropna().astype(str).str.strip().unique()))
    noc_map = {code: resolve_iso3_and_continent(code) for code in all_nocs}
    ath["country_code"] = ath["country_code"].astype(str).str.strip()
    ath["iso3"] = ath["country_code"].map(lambda c: noc_map.get(c, (None, "Unknown"))[0])
    ath["continent"] = ath["country_code"].map(lambda c: noc_map.get(c, (None, "Unknown"))[1])

    # Join athlete-level medals from medallists.csv (keep is_medallist == True only)
    mlist = mlist_raw.copy()
    non_medallist_rows = int((~mlist["is_medallist"].fillna(False)).sum())
    mlist_valid = mlist[mlist["is_medallist"].fillna(False)].copy()
    mlist_valid["code_athlete"] = mlist_valid["code_athlete"].astype(str).str.strip()
    med_pivot = (
        mlist_valid.assign(
            gold=(mlist_valid["medal_type"] == "Gold Medal").astype(int),
            silver=(mlist_valid["medal_type"] == "Silver Medal").astype(int),
            bronze=(mlist_valid["medal_type"] == "Bronze Medal").astype(int),
        )
        .groupby("code_athlete", as_index=False)[["gold", "silver", "bronze"]]
        .sum()
    )
    med_pivot["n_medals"] = med_pivot["gold"] + med_pivot["silver"] + med_pivot["bronze"]
    med_pivot = med_pivot.rename(columns={"code_athlete": "code"})

    ath = ath.merge(med_pivot, on="code", how="left")
    for col in ("gold", "silver", "bronze", "n_medals"):
        ath[col] = ath[col].fillna(0).astype(int)
    ath["is_medallist"] = ath["n_medals"] > 0

    ath_cols = [
        "code",
        "name",
        "name_short",
        "gender",
        "function",
        "country_code",
        "country",
        "country_long",
        "iso3",
        "continent",
        "nationality",
        "height_cm",
        "weight_kg",
        "birth_date",
        "age",
        "disciplines_str",
        "primary_discipline",
        "sport_family",
        "n_disciplines_athlete",
        "events_str",
        "n_events_athlete",
        "coach",
        "birth_place",
        "birth_country",
        "residence_place",
        "residence_country",
        "nickname",
        "hobbies",
        "occupation",
        "is_medallist",
        "n_medals",
        "gold",
        "silver",
        "bronze",
    ]
    athletes_out = ath[ath_cols].copy()
    athletes_out["coach"] = athletes_out["coach"].fillna("")
    athletes_out.to_parquet(out_dir / "athletes.parquet", index=False)

    # Medals table (event-level awards, 1044 rows)
    med = med_raw.copy()
    med["code"] = med["code"].astype(str).str.strip()
    med["country_code"] = med["country_code"].astype(str).str.strip()
    med["medal_date"] = pd.to_datetime(med["medal_date"], errors="coerce")
    med["medal_short"] = med["medal_type"].str.replace(" Medal", "", regex=False)
    med["iso3"] = med["country_code"].map(lambda c: noc_map.get(c, resolve_iso3_and_continent(c))[0])
    med["continent"] = med["country_code"].map(
        lambda c: noc_map.get(c, resolve_iso3_and_continent(c))[1]
    )
    med["sport_family"] = med["discipline"].apply(map_sport_family)
    med_cols = [
        "medal_date",
        "medal_type",
        "medal_short",
        "medal_code",
        "name",
        "gender",
        "discipline",
        "sport_family",
        "event",
        "event_type",
        "code",
        "country_code",
        "country",
        "country_long",
        "iso3",
        "continent",
    ]
    medals_out = med[med_cols].copy()
    medals_out.to_parquet(out_dir / "medals.parquet", index=False)

    # Derive medals_total from medals.csv so totals stay consistent (catches INA 3 vs 2 gap)
    mt_calc = (
        medals_out.assign(
            gold=(medals_out["medal_short"] == "Gold").astype(int),
            silver=(medals_out["medal_short"] == "Silver").astype(int),
            bronze=(medals_out["medal_short"] == "Bronze").astype(int),
        )
        .groupby(["country_code", "country", "country_long", "iso3", "continent"], dropna=False)[
            ["gold", "silver", "bronze"]
        ]
        .sum()
        .reset_index()
    )
    mt_calc["total_medals"] = mt_calc["gold"] + mt_calc["silver"] + mt_calc["bronze"]
    mt_calc = mt_calc.sort_values(
        ["gold", "silver", "bronze", "country_code"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    mt_calc["rank"] = np.arange(1, len(mt_calc) + 1)
    mt_calc.to_parquet(out_dir / "medals_total.parquet", index=False)

    # Record discrepancy between raw medals_total.csv and event-level medals.csv
    raw_tot_map = mtot_raw.set_index("country_code")["Total"].to_dict()
    calc_tot_map = mt_calc.set_index("country_code")["total_medals"].to_dict()
    medal_total_diffs = {
        k: {"medals_csv": int(v), "medals_total_csv": int(raw_tot_map.get(k, 0))}
        for k, v in calc_tot_map.items()
        if int(raw_tot_map.get(k, 0)) != int(v)
    }

    # Venues table with verified coordinates
    ven = ven_raw.copy()
    ven["date_start"] = pd.to_datetime(ven["date_start"], errors="coerce", utc=True)
    ven["date_end"] = pd.to_datetime(ven["date_end"], errors="coerce", utc=True)
    missing_coords = [v for v in ven["venue"].dropna().unique() if v not in VENUE_COORDS]
    if missing_coords:
        raise ValueError(f"Missing GPS coordinates for venues: {missing_coords}")
    ven["lat"] = ven["venue"].map(lambda v: VENUE_COORDS[v][0])
    ven["lon"] = ven["venue"].map(lambda v: VENUE_COORDS[v][1])
    ven["zone"] = ven["venue"].map(lambda v: VENUE_COORDS[v][2])

    # Schedules table with canonical venue join
    sch = sch_raw.copy()
    sch["start_date"] = pd.to_datetime(sch["start_date"], errors="coerce", utc=True)
    sch["end_date"] = pd.to_datetime(sch["end_date"], errors="coerce", utc=True)
    sch["day"] = pd.to_datetime(sch["day"], errors="coerce")
    sch["venue_raw"] = sch["venue"].fillna("")
    sch["venue"] = sch["venue_raw"].replace(SCHEDULE_VENUE_ALIASES)
    sch["lat"] = sch["venue"].map(lambda v: VENUE_COORDS[v][0] if v in VENUE_COORDS else np.nan)
    sch["lon"] = sch["venue"].map(lambda v: VENUE_COORDS[v][1] if v in VENUE_COORDS else np.nan)
    sch["zone"] = sch["venue"].map(lambda v: VENUE_COORDS[v][2] if v in VENUE_COORDS else "Unknown")
    sch["sport_family"] = sch["discipline"].apply(map_sport_family)
    sch_cols = [
        "start_date",
        "end_date",
        "day",
        "status",
        "discipline",
        "discipline_code",
        "sport_family",
        "event",
        "event_medal",
        "phase",
        "gender",
        "event_type",
        "venue_raw",
        "venue",
        "venue_code",
        "location_description",
        "lat",
        "lon",
        "zone",
    ]
    schedules_out = sch[sch_cols].copy()
    schedules_out.to_parquet(out_dir / "schedules.parquet", index=False)

    sched_counts = schedules_out.groupby("venue").size().rename("n_events_scheduled")
    ven = ven.merge(sched_counts, on="venue", how="left")
    ven["n_events_scheduled"] = ven["n_events_scheduled"].fillna(0).astype(int)
    ven.to_parquet(out_dir / "venues.parquet", index=False)

    # Save audit facts captured during preprocessing for validate.py
    audit = {
        "height_zero_replaced": height_zero_count,
        "height_na_raw": height_na_raw,
        "weight_zero_replaced": weight_zero_count,
        "weight_na_raw": weight_na_raw,
        "both_height_weight_positive_paris24": both_pos_raw,
        "both_height_weight_positive_disciplines": both_pos_disciplines,
        "medallists_is_medallist_false_excluded": non_medallist_rows,
        "medal_total_csv_discrepancies": medal_total_diffs,
        "schedule_venue_aliases_applied": int((sch["venue_raw"] != sch["venue"]).sum()),
        "unmatched_schedule_venues": sorted(
            set(schedules_out.loc[schedules_out["lat"].isna(), "venue"].unique())
        ),
    }
    audit_path = out_dir / "_preprocess_audit.json"
    with audit_path.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    print(
        f"Processed: athletes={len(athletes_out)}, medals={len(medals_out)}, "
        f"medals_total={len(mt_calc)}, schedules={len(schedules_out)}, venues={len(ven)}"
    )
    print(
        f"Zero values replaced with NaN: height={height_zero_count}, weight={weight_zero_count}"
    )
    return audit


if __name__ == "__main__":
    build_processed_tables()
