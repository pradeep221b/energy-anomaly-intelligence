from __future__ import annotations

import argparse
import json
import logging
import re
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from meteostat import Point, hourly

from src.config import DEFAULT_REGION, RAW_DIR, Settings, ensure_project_dirs, region_proxy


LOGGER = logging.getLogger(__name__)
EIA_BASE_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
EIA_BULK_URL = "https://www.eia.gov/opendata/bulk/EBA.zip"
EIA_BULK_PATH = RAW_DIR / "EBA.zip"
EIA_SERIES_TYPES = {
    "D": "demand_mwh",
    "DF": "forecast_mwh",
    "NG": "net_generation_mwh",
}
HOUSEHOLD_COLUMNS = [
    "Date",
    "Time",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate local data and fetch external energy inputs.")
    parser.add_argument("--uci-path", type=Path, required=True, help="Path to household_power.txt")
    parser.add_argument("--region", type=str, default=DEFAULT_REGION, help="EIA region, e.g. PJM")
    parser.add_argument(
        "--hours-back",
        type=int,
        default=24 * 365 * 2,
        help="How much historical EIA demand to fetch.",
    )
    return parser.parse_args()


def load_uci_household_text(path: Path, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=";",
        nrows=nrows,
        low_memory=False,
        na_values=["?"],
        encoding="utf-8",
    )


def validate_uci_file(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"UCI household file not found: {path}")

    preview = load_uci_household_text(path, nrows=5000)
    missing = [column for column in HOUSEHOLD_COLUMNS if column not in preview.columns]
    if missing:
        raise ValueError(f"UCI file is missing expected columns: {missing}")

    preview["ts"] = pd.to_datetime(
        preview["Date"].astype(str) + " " + preview["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    return {
        "rows_previewed": len(preview),
        "first_ts": preview["ts"].min(),
        "last_ts": preview["ts"].max(),
    }


def _format_eia_timestamp(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H")


def _download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return destination


def fetch_eia_series(
    api_key: str,
    region: str,
    series_type: str,
    start: datetime,
    end: datetime,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    offset = 0
    page_size = 5000

    while True:
        params = {
            "api_key": api_key,
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": region.upper(),
            "facets[type][]": series_type,
            "start": _format_eia_timestamp(start),
            "end": _format_eia_timestamp(end),
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": page_size,
        }
        response = requests.get(EIA_BASE_URL, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        response_data = payload.get("response", {})
        page_rows = response_data.get("data", [])
        rows.extend(page_rows)

        total_rows = int(response_data.get("total", len(page_rows)))
        offset += len(page_rows)
        if not page_rows or offset >= total_rows:
            break

    LOGGER.info("Fetched %s %s rows for region %s", len(rows), series_type, region)
    return rows


def _bulk_period_to_iso_local(period: str) -> str:
    match = re.match(r"(\d{4})(\d{2})(\d{2})T(\d{2})", period)
    if match:
        year, month, day, hour = match.groups()
        return f"{year}-{month}-{day}T{hour}:00:00"
    parsed = pd.to_datetime(period, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Unable to parse bulk EIA period: {period}")
    return parsed.isoformat()


def _bulk_series_rows(record: dict[str, object], region: str, hours_back: int) -> list[dict[str, object]]:
    data_points = record.get("data", [])
    normalized = []
    for item in reversed(data_points):
        period, value = item
        normalized.append(
            {
                "period": _bulk_period_to_iso_local(str(period)),
                "value": value,
                "respondent": region.upper(),
            }
        )
    return normalized[-hours_back:]


def fetch_eia_bulk_payload(region: str, hours_back: int, bulk_zip_path: Path = EIA_BULK_PATH) -> dict[str, object]:
    if not bulk_zip_path.exists():
        LOGGER.info("Downloading official EIA bulk operating data to %s", bulk_zip_path)
        _download_file(EIA_BULK_URL, bulk_zip_path)

    target_tokens = {
        f"EBA.{region.upper()}-ALL.{series_type}.HL": series_type
        for series_type in EIA_SERIES_TYPES
    }
    payload_series: dict[str, list[dict[str, object]]] = {series_type: [] for series_type in EIA_SERIES_TYPES}

    with zipfile.ZipFile(bulk_zip_path) as archive, archive.open("EBA.txt") as handle:
        for raw_line in handle:
            line = raw_line.decode("utf-8", errors="replace")
            for token, series_type in target_tokens.items():
                if token in line:
                    record = json.loads(line)
                    payload_series[series_type] = _bulk_series_rows(record, region, hours_back)
            if all(payload_series.values()):
                break

    missing = [series_type for series_type, rows in payload_series.items() if not rows]
    if missing:
        raise RuntimeError(f"Unable to locate bulk EIA series for {region}: {missing}")

    demand_rows = payload_series["D"]
    return {
        "region": region.upper(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "start": demand_rows[0]["period"],
        "end": demand_rows[-1]["period"],
        "source": "bulk",
        "series": payload_series,
    }


def fetch_eia_payload(api_key: str, region: str, hours_back: int) -> dict[str, object]:
    end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0).replace(tzinfo=None)
    start = end - timedelta(hours=hours_back)

    payload = {
        "region": region.upper(),
        "fetched_at": datetime.now(UTC).isoformat(),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "series": {},
    }
    for series_type in EIA_SERIES_TYPES:
        payload["series"][series_type] = fetch_eia_series(api_key, region, series_type, start, end)
    return payload


def _weather_frame_from_temperature(ts_values: pd.Series, temperature_c: pd.Series) -> pd.DataFrame:
    temperature_f = temperature_c.astype(float) * 9 / 5 + 32
    weather = pd.DataFrame({"ts": pd.to_datetime(ts_values), "temperature_f": temperature_f})
    weather["hdd"] = (65 - weather["temperature_f"]).clip(lower=0)
    weather["cdd"] = (weather["temperature_f"] - 65).clip(lower=0)
    return weather[["ts", "temperature_f", "hdd", "cdd"]].sort_values("ts").reset_index(drop=True)


def _fetch_weather_open_meteo(region: str, start: datetime, end: datetime) -> pd.DataFrame:
    proxy = region_proxy(region)
    response = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": proxy["lat"],
            "longitude": proxy["lon"],
            "start_date": start.date().isoformat(),
            "end_date": end.date().isoformat(),
            "hourly": "temperature_2m",
            "timezone": proxy.get("timezone", "auto"),
        },
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    hourly_payload = payload.get("hourly", {})
    if not hourly_payload.get("time") or not hourly_payload.get("temperature_2m"):
        return pd.DataFrame(columns=["ts", "temperature_f", "hdd", "cdd"])
    return _weather_frame_from_temperature(
        pd.Series(hourly_payload["time"]),
        pd.Series(hourly_payload["temperature_2m"]),
    )


def fetch_weather_history(region: str, start: datetime, end: datetime) -> pd.DataFrame:
    proxy = region_proxy(region)
    point = Point(proxy["lat"], proxy["lon"])
    try:
        weather = hourly(point, start, end)
        if not weather.empty:
            weather = weather.reset_index().rename(columns={"time": "ts"})
            weather["ts"] = pd.to_datetime(weather["ts"]).dt.tz_localize(None)
            return _weather_frame_from_temperature(weather["ts"], weather["temp"])
    except Exception as exc:
        LOGGER.warning("Meteostat fetch failed for %s: %s", region, exc)

    LOGGER.warning("Falling back to Open-Meteo historical weather for %s", region)
    return _fetch_weather_open_meteo(region, start, end)


def cache_weather(region: str, start: datetime, end: datetime) -> Path:
    weather = fetch_weather_history(region, start, end)
    output_path = RAW_DIR / f"weather_{region.lower()}.parquet"
    weather.to_parquet(output_path, index=False)
    LOGGER.info("Cached weather history to %s", output_path)
    return output_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    ensure_project_dirs()

    metadata = validate_uci_file(args.uci_path)
    LOGGER.info("Validated UCI household file: %s", metadata)

    settings = Settings()
    if settings.eia_api_key:
        payload = fetch_eia_payload(settings.eia_api_key, args.region, args.hours_back)
    else:
        LOGGER.warning("EIA_API_KEY is not set. Falling back to official EIA bulk data.")
        payload = fetch_eia_bulk_payload(args.region, args.hours_back)

    raw_json_path = RAW_DIR / "eia_demand_raw.json"
    raw_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Cached EIA demand payload to %s", raw_json_path)

    start = datetime.fromisoformat(payload["start"])
    end = datetime.fromisoformat(payload["end"])
    cache_weather(args.region, start, end)


if __name__ == "__main__":
    main()
