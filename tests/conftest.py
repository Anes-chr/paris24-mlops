"""Shared fixtures and paths for the Paris 2024 MLOps test suite."""

from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


@pytest.fixture(scope="session")
def processed_dir() -> Path:
    return PROCESSED_DIR


@pytest.fixture(scope="session")
def models_dir() -> Path:
    return MODELS_DIR


@pytest.fixture(scope="session")
def reports_dir() -> Path:
    return REPORTS_DIR


@pytest.fixture(scope="session")
def athletes_df() -> pd.DataFrame:
    path = PROCESSED_DIR / "athletes.parquet"
    assert path.exists(), f"Missing processed file: {path}"
    return pd.read_parquet(path)


@pytest.fixture(scope="session")
def medals_total_df() -> pd.DataFrame:
    path = PROCESSED_DIR / "medals_total.parquet"
    assert path.exists(), f"Missing processed file: {path}"
    return pd.read_parquet(path)


@pytest.fixture(scope="session")
def noc_features_df() -> pd.DataFrame:
    path = PROCESSED_DIR / "noc_features.parquet"
    assert path.exists(), f"Missing processed file: {path}"
    return pd.read_parquet(path)


@pytest.fixture(scope="session")
def athlete_archetypes_df() -> pd.DataFrame:
    path = PROCESSED_DIR / "athlete_archetypes.parquet"
    assert path.exists(), f"Missing processed file: {path}"
    return pd.read_parquet(path)
