"""Fast, memory-safe Olympian Twin Finder across historical and Paris 2024 pools."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DEFAULT_ARCHETYPES_PATH = Path("data/processed/athlete_archetypes.parquet")
VALID_POOLS = ("paris2024", "all_history", "medallists")
NUMERIC_FEATURES = ("age", "height_cm", "weight_kg", "bmi", "ponderal_index", "sex_num")

_CACHE_LOCK = threading.Lock()
_CACHE_KEY: tuple[str, int] | None = None
_CACHE_POOLS: dict[str, dict[str, Any]] = {}


def _normalize_sex_to_num(value: Any) -> float:
    text = str(value).strip().upper()
    if text.startswith("M"):
        return 1.0
    if text.startswith("F"):
        return 0.0
    raise ValueError(f"Unsupported sex value: {value!r}. Expected Male/M or Female/F.")


def _canonical_sex_label(sex_num: float) -> str:
    return "Male" if sex_num >= 0.5 else "Female"


def _compute_sex_num_series(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip().str.upper()
    return pd.Series(
        np.where(text.str.startswith("M"), 1.0, np.where(text.str.startswith("F"), 0.0, np.nan)),
        index=series.index,
        dtype=float,
    )


def _as_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        return numeric.fillna(0) > 0
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _prepare_clean_pool(df: pd.DataFrame, pool: str) -> pd.DataFrame:
    if pool not in VALID_POOLS:
        raise ValueError(f"Unknown pool {pool!r}. Expected one of {VALID_POOLS}.")

    out = df.copy()
    for col in ("age", "height_cm", "weight_kg"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["sex_num"] = _compute_sex_num_series(out["sex"])
    valid_mask = (
        out["age"].notna()
        & (out["age"] > 0)
        & out["height_cm"].notna()
        & (out["height_cm"] > 0)
        & out["weight_kg"].notna()
        & (out["weight_kg"] > 0)
        & out["sex_num"].notna()
    )
    out = out.loc[valid_mask].copy()

    h_m = out["height_cm"] / 100.0
    if "bmi" not in out.columns:
        out["bmi"] = out["weight_kg"] / (h_m ** 2)
    else:
        bmi_num = pd.to_numeric(out["bmi"], errors="coerce")
        out["bmi"] = bmi_num.where(np.isfinite(bmi_num), out["weight_kg"] / (h_m ** 2))

    if "ponderal_index" not in out.columns:
        out["ponderal_index"] = out["weight_kg"] / (h_m ** 3)
    else:
        pi_num = pd.to_numeric(out["ponderal_index"], errors="coerce")
        out["ponderal_index"] = pi_num.where(np.isfinite(pi_num), out["weight_kg"] / (h_m ** 3))

    out["is_medallist"] = _as_bool_series(out["is_medallist"]) if "is_medallist" in out.columns else False
    out["n_medals"] = (
        pd.to_numeric(out["n_medals"], errors="coerce").fillna(0).astype(np.int32)
        if "n_medals" in out.columns
        else out["is_medallist"].astype(np.int32)
    )
    out["year"] = pd.to_numeric(out["year"], errors="coerce").fillna(0).astype(np.int32)

    if pool == "paris2024":
        src = out["source"].astype(str).str.lower()
        out = out.loc[src == "paris2024"].copy()
    elif pool == "medallists":
        out = out.loc[out["is_medallist"]].copy()

    if out.empty:
        return out

    # Keep the best medal entry when duplicate (name, year, sport_family) rows exist.
    out["_name_norm"] = out["name"].astype(str).str.strip().str.lower()
    out = out.sort_values(["is_medallist", "n_medals", "year"], ascending=[False, False, False])
    dedup_cols = [c for c in ("_name_norm", "year", "sport_family") if c in out.columns]
    if dedup_cols:
        out = out.drop_duplicates(subset=dedup_cols, keep="first")
    out = out.drop(columns=["_name_norm"]).reset_index(drop=True)
    return out


def _build_pool_index(pool_df: pd.DataFrame) -> dict[str, Any]:
    if pool_df.empty:
        return {
            "size": 0,
            "mean": np.zeros(len(NUMERIC_FEATURES), dtype=np.float32),
            "scale": np.ones(len(NUMERIC_FEATURES), dtype=np.float32),
            "X_scaled": np.empty((0, len(NUMERIC_FEATURES)), dtype=np.float32),
            "name": np.array([], dtype=object),
            "name_norm": np.array([], dtype=object),
            "country_code": np.array([], dtype=object),
            "year": np.array([], dtype=np.int32),
            "source": np.array([], dtype=object),
            "sex": np.array([], dtype=object),
            "age": np.array([], dtype=np.float32),
            "height_cm": np.array([], dtype=np.float32),
            "weight_kg": np.array([], dtype=np.float32),
            "bmi": np.array([], dtype=np.float32),
            "ponderal_index": np.array([], dtype=np.float32),
            "primary_discipline": np.array([], dtype=object),
            "sport_family": np.array([], dtype=object),
            "is_medallist": np.array([], dtype=bool),
            "n_medals": np.array([], dtype=np.int32),
        }

    raw_X = pool_df[list(NUMERIC_FEATURES)].to_numpy(dtype=np.float64, copy=False)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(raw_X).astype(np.float32, copy=False)
    mean = scaler.mean_.astype(np.float32, copy=False)
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float32, copy=False)

    names = pool_df["name"].fillna("Unknown").astype(str).to_numpy(dtype=object)
    name_norms = np.array([n.strip().lower() for n in names], dtype=object)

    def _str_col(col: str) -> np.ndarray:
        if col not in pool_df.columns:
            return np.full(len(pool_df), "", dtype=object)
        return pool_df[col].fillna("").astype(str).to_numpy(dtype=object)

    sex_vals = np.array([_canonical_sex_label(v) for v in pool_df["sex_num"].to_numpy(dtype=np.float32)], dtype=object)

    return {
        "size": int(len(pool_df)),
        "mean": mean,
        "scale": scale,
        "X_scaled": np.ascontiguousarray(scaled, dtype=np.float32),
        "name": names,
        "name_norm": name_norms,
        "country_code": _str_col("country_code"),
        "year": pool_df["year"].to_numpy(dtype=np.int32, copy=True),
        "source": _str_col("source"),
        "sex": sex_vals,
        "age": pool_df["age"].to_numpy(dtype=np.float32, copy=True),
        "height_cm": pool_df["height_cm"].to_numpy(dtype=np.float32, copy=True),
        "weight_kg": pool_df["weight_kg"].to_numpy(dtype=np.float32, copy=True),
        "bmi": pool_df["bmi"].to_numpy(dtype=np.float32, copy=True),
        "ponderal_index": pool_df["ponderal_index"].to_numpy(dtype=np.float32, copy=True),
        "primary_discipline": _str_col("primary_discipline"),
        "sport_family": _str_col("sport_family"),
        "is_medallist": pool_df["is_medallist"].to_numpy(dtype=bool, copy=True),
        "n_medals": pool_df["n_medals"].to_numpy(dtype=np.int32, copy=True),
    }


def _get_cached_pool_index(pool: str, path: Path = DEFAULT_ARCHETYPES_PATH) -> dict[str, Any]:
    global _CACHE_KEY, _CACHE_POOLS
    resolved = path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns
    cache_key = (str(resolved), mtime_ns)

    with _CACHE_LOCK:
        if _CACHE_KEY != cache_key:
            _CACHE_KEY = cache_key
            _CACHE_POOLS = {}
        if pool not in _CACHE_POOLS:
            raw_df = pd.read_parquet(resolved)
            pool_df = _prepare_clean_pool(raw_df, pool)
            _CACHE_POOLS[pool] = _build_pool_index(pool_df)
        return _CACHE_POOLS[pool]


def get_pool_sizes(archetypes_path: str | Path = DEFAULT_ARCHETYPES_PATH) -> dict[str, int]:
    """Return deduplicated candidate counts for each Twin Finder pool."""
    path = Path(archetypes_path)
    return {pool: int(_get_cached_pool_index(pool, path)["size"]) for pool in VALID_POOLS}


def find_twins_by_pool(
    age: float,
    height_cm: float,
    weight_kg: float,
    sex: str,
    pool: str = "all_history",
    k: int = 3,
    archetypes_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Find the top-k closest Olympian physical matches in the requested pool.

    Pools:
        - ``"paris2024"``: Paris 2024 athletes with reported height and weight.
        - ``"all_history"``: Deduplicated 1896-2024 Olympians across all sport families.
        - ``"medallists"``: Deduplicated 1896-2024 Olympic medallists.
    """
    if pool not in VALID_POOLS:
        raise ValueError(f"Unknown pool {pool!r}. Expected one of {VALID_POOLS}.")
    if k <= 0:
        return []

    age_f = float(age)
    height_f = float(height_cm)
    weight_f = float(weight_kg)
    if not (math.isfinite(age_f) and age_f > 0):
        raise ValueError(f"age must be positive and finite, got {age!r}")
    if not (math.isfinite(height_f) and height_f > 0):
        raise ValueError(f"height_cm must be positive and finite, got {height_cm!r}")
    if not (math.isfinite(weight_f) and weight_f > 0):
        raise ValueError(f"weight_kg must be positive and finite, got {weight_kg!r}")

    sex_num = _normalize_sex_to_num(sex)
    h_m = height_f / 100.0
    bmi = weight_f / (h_m ** 2)
    ponderal_index = weight_f / (h_m ** 3)

    if archetypes_df is not None:
        index = _build_pool_index(_prepare_clean_pool(archetypes_df, pool))
    else:
        index = _get_cached_pool_index(pool)

    size = index["size"]
    if size == 0:
        return []

    query = np.array([age_f, height_f, weight_f, bmi, ponderal_index, sex_num], dtype=np.float32)
    query_scaled = (query - index["mean"]) / index["scale"]
    diff = index["X_scaled"] - query_scaled
    dists = np.sqrt(np.einsum("ij,ij->i", diff, diff), dtype=np.float32)

    # Pull a slightly larger slice so skipping repeated names across years still fills k.
    candidate_count = min(size, max(k * 8, k + 16))
    if candidate_count < size:
        part_idx = np.argpartition(dists, candidate_count - 1)[:candidate_count]
        order = part_idx[np.argsort(dists[part_idx], kind="stable")]
    else:
        order = np.argsort(dists, kind="stable")

    results: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for idx in order:
        dist_val = float(dists[idx])
        if not math.isfinite(dist_val):
            continue
        norm_name = str(index["name_norm"][idx])
        if norm_name in seen_names:
            continue
        seen_names.add(norm_name)
        results.append(
            {
                "name": str(index["name"][idx]),
                "country_code": str(index["country_code"][idx]),
                "year": int(index["year"][idx]),
                "source": str(index["source"][idx]),
                "sex": str(index["sex"][idx]),
                "age": float(index["age"][idx]),
                "height_cm": float(index["height_cm"][idx]),
                "weight_kg": float(index["weight_kg"][idx]),
                "bmi": float(index["bmi"][idx]),
                "ponderal_index": float(index["ponderal_index"][idx]),
                "primary_discipline": str(index["primary_discipline"][idx]),
                "sport_family": str(index["sport_family"][idx]),
                "is_medallist": bool(index["is_medallist"][idx]),
                "n_medals": int(index["n_medals"][idx]),
                "distance": dist_val,
            }
        )
        if len(results) >= k:
            break

    # If unique names were fewer than k (rare synthetic pool), fall back to remaining rows.
    if len(results) < k:
        picked = {
            (r["name"], r["year"], r["sport_family"], r["country_code"])
            for r in results
        }
        for idx in order:
            if len(results) >= k:
                break
            dist_val = float(dists[idx])
            if not math.isfinite(dist_val):
                continue
            key = (
                str(index["name"][idx]),
                int(index["year"][idx]),
                str(index["sport_family"][idx]),
                str(index["country_code"][idx]),
            )
            if key in picked:
                continue
            picked.add(key)
            results.append(
                {
                    "name": str(index["name"][idx]),
                    "country_code": str(index["country_code"][idx]),
                    "year": int(index["year"][idx]),
                    "source": str(index["source"][idx]),
                    "sex": str(index["sex"][idx]),
                    "age": float(index["age"][idx]),
                    "height_cm": float(index["height_cm"][idx]),
                    "weight_kg": float(index["weight_kg"][idx]),
                    "bmi": float(index["bmi"][idx]),
                    "ponderal_index": float(index["ponderal_index"][idx]),
                    "primary_discipline": str(index["primary_discipline"][idx]),
                    "sport_family": str(index["sport_family"][idx]),
                    "is_medallist": bool(index["is_medallist"][idx]),
                    "n_medals": int(index["n_medals"][idx]),
                    "distance": dist_val,
                }
            )

    return results
