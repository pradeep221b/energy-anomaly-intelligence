from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from src.config import NOMINAL_VOLTAGE


TIME_FEATURES = [
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "month",
    "is_holiday",
    "season",
]
LAG_FEATURES = [
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_24h_mean",
    "rolling_168h_mean",
    "rolling_24h_std",
]
EXOGENOUS_FEATURES = [
    "temperature_f",
    "hdd",
    "cdd",
]
FORECAST_FEATURES = TIME_FEATURES + LAG_FEATURES + EXOGENOUS_FEATURES


def build_hourly_meter_rollup(minute_df: pd.DataFrame) -> pd.DataFrame:
    frame = minute_df.copy()
    frame["ts"] = pd.to_datetime(frame["ts"])
    frame = frame.sort_values("ts")
    frame["hour"] = frame["ts"].dt.floor("h")

    rollup = (
        frame.groupby("hour", dropna=False)
        .agg(
            day_of_week=("ts", lambda values: values.iloc[0].dayofweek if len(values) else np.nan),
            hour_of_day=("ts", lambda values: values.iloc[0].hour if len(values) else np.nan),
            month=("ts", lambda values: values.iloc[0].month if len(values) else np.nan),
            avg_active_power_kw=("global_active_power", "mean"),
            peak_active_power_kw=("global_active_power", "max"),
            std_active_power=("global_active_power", "std"),
            avg_voltage=("voltage", "mean"),
            kitchen_kwh=("sub_metering_1", lambda series: series.sum(min_count=1) / 1000),
            laundry_kwh=("sub_metering_2", lambda series: series.sum(min_count=1) / 1000),
            hvac_kwh=("sub_metering_3", lambda series: series.sum(min_count=1) / 1000),
            reading_count=("global_active_power", lambda series: series.notna().sum()),
        )
        .reset_index()
    )
    rollup["missing_minutes"] = 60 - rollup["reading_count"]
    total_estimated_kwh = rollup["avg_active_power_kw"].fillna(0)
    metered_kwh = rollup[["kitchen_kwh", "laundry_kwh", "hvac_kwh"]].fillna(0).sum(axis=1)
    rollup["other_kwh"] = (total_estimated_kwh - metered_kwh).clip(lower=0)
    rollup["std_active_power"] = rollup["std_active_power"].fillna(0)
    return rollup


def _build_single_anomaly_feature_frame(hourly_df: pd.DataFrame) -> pd.DataFrame:
    frame = hourly_df.copy().sort_values("hour").reset_index(drop=True)
    frame["hour"] = pd.to_datetime(frame["hour"])
    frame["day_of_week"] = frame["hour"].dt.dayofweek
    frame["hour_of_day"] = frame["hour"].dt.hour
    frame["month"] = frame["hour"].dt.month

    frame["power_vs_hourly_median"] = (
        frame["avg_active_power_kw"] - frame.groupby("hour_of_day")["avg_active_power_kw"].transform("median")
    )
    frame["power_vs_weekly_median"] = (
        frame["avg_active_power_kw"]
        - frame.groupby(["day_of_week", "hour_of_day"])["avg_active_power_kw"].transform("median")
    )

    six_hour_mean = frame["avg_active_power_kw"].shift(1).rolling(window=6, min_periods=3).mean()
    six_hour_std = frame["avg_active_power_kw"].shift(1).rolling(window=6, min_periods=3).std()
    week_mean = frame["avg_active_power_kw"].shift(1).rolling(window=168, min_periods=24).mean()
    week_std = frame["avg_active_power_kw"].shift(1).rolling(window=168, min_periods=24).std()

    frame["rolling_6h_zscore"] = (
        (frame["avg_active_power_kw"] - six_hour_mean) / six_hour_std.replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    frame["rolling_168h_zscore"] = (
        (frame["avg_active_power_kw"] - week_mean) / week_std.replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    frame["voltage_deviation"] = frame["avg_voltage"] - NOMINAL_VOLTAGE
    frame["hvac_kwh_99pct"] = frame["hvac_kwh"].quantile(0.99)
    frame["rolling_6h_zscore"] = frame["rolling_6h_zscore"].fillna(0)
    frame["rolling_168h_zscore"] = frame["rolling_168h_zscore"].fillna(0)
    frame["power_vs_hourly_median"] = frame["power_vs_hourly_median"].fillna(0)
    frame["power_vs_weekly_median"] = frame["power_vs_weekly_median"].fillna(0)
    frame["voltage_deviation"] = frame["voltage_deviation"].fillna(0)
    return frame


def build_anomaly_features(hourly_df: pd.DataFrame) -> pd.DataFrame:
    if "household_id" not in hourly_df.columns:
        return _build_single_anomaly_feature_frame(hourly_df)

    feature_frames = []
    for household_id, household_frame in hourly_df.groupby("household_id", sort=False):
        built = _build_single_anomaly_feature_frame(household_frame)
        built["household_id"] = household_id
        feature_frames.append(built)

    return (
        pd.concat(feature_frames, ignore_index=True)
        .sort_values(["household_id", "hour"])
        .reset_index(drop=True)
    )


def _season_from_month(month: int) -> int:
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    return 3


def add_calendar_features(df: pd.DataFrame, ts_col: str = "ts") -> pd.DataFrame:
    frame = df.copy()
    frame[ts_col] = pd.to_datetime(frame[ts_col])
    frame["hour_of_day"] = frame[ts_col].dt.hour
    frame["day_of_week"] = frame[ts_col].dt.dayofweek
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype(int)
    frame["month"] = frame[ts_col].dt.month
    years = sorted(frame[ts_col].dt.year.dropna().unique().tolist())
    us_holidays = holidays.US(years=years)
    frame["is_holiday"] = frame[ts_col].dt.date.astype("object").isin(us_holidays).astype(int)
    frame["season"] = frame["month"].map(_season_from_month)
    return frame


def add_forecast_lag_features(df: pd.DataFrame, target_col: str = "demand_mwh") -> pd.DataFrame:
    frame = df.copy().sort_values("ts").reset_index(drop=True)
    frame["lag_1h"] = frame[target_col].shift(1)
    frame["lag_24h"] = frame[target_col].shift(24)
    frame["lag_168h"] = frame[target_col].shift(168)
    frame["rolling_24h_mean"] = frame[target_col].shift(1).rolling(window=24, min_periods=6).mean()
    frame["rolling_168h_mean"] = frame[target_col].shift(1).rolling(window=168, min_periods=24).mean()
    frame["rolling_24h_std"] = frame[target_col].shift(1).rolling(window=24, min_periods=6).std()
    return frame


def build_forecast_feature_frame(df: pd.DataFrame, target_col: str = "demand_mwh") -> pd.DataFrame:
    frame = add_calendar_features(df)
    frame = add_forecast_lag_features(frame, target_col=target_col)
    return frame


def project_future_weather(
    history_df: pd.DataFrame,
    horizon_hours: int,
    temperature_offset_f: float = 0.0,
) -> pd.DataFrame:
    history = history_df.copy().sort_values("ts").reset_index(drop=True)
    history["ts"] = pd.to_datetime(history["ts"])
    future_index = pd.date_range(history["ts"].max() + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")

    weather_lookup = history.set_index("ts")[["temperature_f", "hdd", "cdd"]]
    future_rows = []
    for ts in future_index:
        reference_ts = None
        for lag_hours in (168, 24, 1):
            candidate = ts - pd.Timedelta(hours=lag_hours)
            if candidate in weather_lookup.index:
                reference_ts = candidate
                break
        if reference_ts is None:
            reference_values = {"temperature_f": 65.0}
        else:
            reference_values = weather_lookup.loc[reference_ts].to_dict()

        temperature_f = float(reference_values["temperature_f"]) + temperature_offset_f
        future_rows.append(
            {
                "ts": ts,
                "temperature_f": temperature_f,
                "hdd": max(65 - temperature_f, 0),
                "cdd": max(temperature_f - 65, 0),
            }
        )

    return pd.DataFrame(future_rows)
