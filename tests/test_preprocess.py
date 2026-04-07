from __future__ import annotations

import pandas as pd

from src.feature_engineering import build_hourly_meter_rollup
from src.preprocess import clean_household_data


def test_clean_household_data_parses_and_resamples() -> None:
    raw = pd.DataFrame(
        {
            "Date": ["16/12/2006", "16/12/2006"],
            "Time": ["17:24:00", "17:26:00"],
            "Global_active_power": ["4.216", "?"],
            "Global_reactive_power": ["0.418", "0.436"],
            "Voltage": ["234.840", "233.630"],
            "Global_intensity": ["18.400", "18.400"],
            "Sub_metering_1": ["0.000", "1.000"],
            "Sub_metering_2": ["1.000", "1.000"],
            "Sub_metering_3": ["17.000", "16.000"],
        }
    )

    clean = clean_household_data(raw)

    assert len(clean) == 3
    assert clean["ts"].iloc[0] == pd.Timestamp("2006-12-16 17:24:00")
    assert clean["ts"].iloc[1] == pd.Timestamp("2006-12-16 17:25:00")
    assert clean.loc[clean["ts"] == pd.Timestamp("2006-12-16 17:26:00"), "global_active_power"].isna().item()


def test_build_hourly_meter_rollup_tracks_missing_minutes() -> None:
    minute_df = pd.DataFrame(
        {
            "ts": [pd.Timestamp("2024-01-01 00:00:00"), pd.Timestamp("2024-01-01 00:02:00")],
            "global_active_power": [1.2, 1.8],
            "global_reactive_power": [0.1, 0.1],
            "voltage": [230.0, 231.0],
            "global_intensity": [5.0, 5.1],
            "sub_metering_1": [10.0, 5.0],
            "sub_metering_2": [2.0, 3.0],
            "sub_metering_3": [6.0, 8.0],
        }
    ).set_index("ts").asfreq("1min").reset_index()

    hourly = build_hourly_meter_rollup(minute_df)

    assert len(hourly) == 1
    assert hourly.loc[0, "reading_count"] == 2
    assert hourly.loc[0, "missing_minutes"] == 58
