from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.config import DEFAULT_REGION, PROCESSED_DIR, RAW_DIR, ensure_project_dirs
from src.feature_engineering import build_hourly_meter_rollup
from src.ingest import EIA_SERIES_TYPES, load_uci_household_text
from src.storage import refresh_schema, write_dataframe_table


LOGGER = logging.getLogger(__name__)
HOUSEHOLD_NUMERIC_COLUMNS = {
    "Global_active_power": "global_active_power",
    "Global_reactive_power": "global_reactive_power",
    "Voltage": "voltage",
    "Global_intensity": "global_intensity",
    "Sub_metering_1": "sub_metering_1",
    "Sub_metering_2": "sub_metering_2",
    "Sub_metering_3": "sub_metering_3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean raw energy datasets and populate analytics artifacts.")
    parser.add_argument("--uci-path", type=Path, default=RAW_DIR / "household_power.txt")
    parser.add_argument("--region", type=str, default=DEFAULT_REGION)
    return parser.parse_args()


def clean_household_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    frame = raw_df.copy()
    frame["ts"] = pd.to_datetime(
        frame["Date"].astype(str) + " " + frame["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    frame = frame.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts")
    for raw_name, clean_name in HOUSEHOLD_NUMERIC_COLUMNS.items():
        frame[clean_name] = pd.to_numeric(frame[raw_name], errors="coerce")

    clean = frame[["ts", *HOUSEHOLD_NUMERIC_COLUMNS.values()]].set_index("ts").asfreq("1min")
    clean.index.name = "ts"
    return clean.reset_index()


def parse_eia_payload(raw_json_path: Path, region: str) -> pd.DataFrame:
    if not raw_json_path.exists():
        return pd.DataFrame(
            columns=["ts", "region", "demand_mwh", "forecast_mwh", "net_generation_mwh"]
        )

    payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
    merged: pd.DataFrame | None = None

    for series_type, column_name in EIA_SERIES_TYPES.items():
        rows = payload.get("series", {}).get(series_type, [])
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        if frame.empty:
            continue
        frame["ts"] = pd.to_datetime(frame["period"], errors="coerce")
        frame[column_name] = pd.to_numeric(frame["value"], errors="coerce")
        if "respondent" in frame.columns:
            frame["region"] = frame["respondent"].fillna(region)
        else:
            frame["region"] = region
        subset = frame[["ts", "region", column_name]].dropna(subset=["ts"]).drop_duplicates("ts")
        merged = subset if merged is None else merged.merge(subset, on=["ts", "region"], how="outer")

    if merged is None:
        return pd.DataFrame(
            columns=["ts", "region", "demand_mwh", "forecast_mwh", "net_generation_mwh"]
        )

    return merged.sort_values("ts").reset_index(drop=True)


def merge_eia_with_weather(region: str, eia_df: pd.DataFrame, weather_path: Path) -> pd.DataFrame:
    frame = eia_df.copy()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "ts",
                "region",
                "demand_mwh",
                "forecast_mwh",
                "net_generation_mwh",
                "temperature_f",
                "hdd",
                "cdd",
            ]
        )

    frame["ts"] = pd.to_datetime(frame["ts"])
    frame = frame.sort_values("ts").drop_duplicates("ts")
    hourly_index = pd.date_range(frame["ts"].min(), frame["ts"].max(), freq="h")
    frame = frame.set_index("ts").reindex(hourly_index)
    frame.index.name = "ts"
    frame["region"] = frame["region"].fillna(region.upper())
    numeric_columns = ["demand_mwh", "forecast_mwh", "net_generation_mwh"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").interpolate(limit_area="inside")

    if weather_path.exists():
        weather = pd.read_parquet(weather_path)
        weather["ts"] = pd.to_datetime(weather["ts"])
        frame = frame.reset_index().merge(weather, on="ts", how="left")
    else:
        frame = frame.reset_index()
        frame["temperature_f"] = pd.NA
        frame["hdd"] = pd.NA
        frame["cdd"] = pd.NA

    return frame.sort_values("ts").reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    ensure_project_dirs()

    household_raw = load_uci_household_text(args.uci_path)
    household_clean = clean_household_data(household_raw)
    household_clean.to_parquet(PROCESSED_DIR / "household_clean.parquet", index=False)
    LOGGER.info("Wrote household_clean.parquet with %s rows", len(household_clean))

    refresh_schema()
    write_dataframe_table(household_clean, "meter_readings_raw")
    hourly_rollup = build_hourly_meter_rollup(household_clean)
    hourly_rollup.to_parquet(PROCESSED_DIR / "meter_hourly.parquet", index=False)

    raw_eia_path = RAW_DIR / "eia_demand_raw.json"
    weather_path = RAW_DIR / f"weather_{args.region.lower()}.parquet"
    eia_clean = merge_eia_with_weather(args.region, parse_eia_payload(raw_eia_path, args.region), weather_path)
    eia_clean.to_parquet(PROCESSED_DIR / "eia_demand_clean.parquet", index=False)
    LOGGER.info("Wrote eia_demand_clean.parquet with %s rows", len(eia_clean))
    write_dataframe_table(eia_clean, "eia_demand")


if __name__ == "__main__":
    main()
