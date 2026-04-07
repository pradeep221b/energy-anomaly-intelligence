from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


PROJECT_ROOT = Path(os.getenv("ENERGY_AI_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
SQL_DIR = PROJECT_ROOT / "sql"
APP_DIR = PROJECT_ROOT / "app"
DB_PATH = DATA_DIR / "energy.duckdb"

DEFAULT_REGION = os.getenv("DEFAULT_EIA_REGION", "PJM").upper()
NOMINAL_VOLTAGE = 230.0
DEFAULT_RATE_PER_KWH = 0.12
DEFAULT_FORECAST_HOURS = 24 * 30
DEFAULT_TIMEZONE = "America/New_York"

REGION_PROXY_LOCATIONS = {
    "PJM": {"name": "Philadelphia, PA", "lat": 39.9526, "lon": -75.1652, "timezone": "America/New_York"},
    "ERCOT": {"name": "Dallas, TX", "lat": 32.7767, "lon": -96.7970, "timezone": "America/Chicago"},
    "MISO": {"name": "Indianapolis, IN", "lat": 39.7684, "lon": -86.1581, "timezone": "America/Indiana/Indianapolis"},
}


@dataclass(frozen=True)
class Settings:
    eia_api_key: str | None = os.getenv("EIA_API_KEY")
    default_region: str = DEFAULT_REGION
    db_path: Path = DB_PATH
    nominal_voltage: float = NOMINAL_VOLTAGE


def ensure_project_dirs() -> None:
    for path in (DATA_DIR, RAW_DIR, PROCESSED_DIR, MODELS_DIR, SQL_DIR, APP_DIR):
        path.mkdir(parents=True, exist_ok=True)


def region_proxy(region: str) -> dict[str, float | str]:
    return REGION_PROXY_LOCATIONS.get(region.upper(), REGION_PROXY_LOCATIONS[DEFAULT_REGION])
