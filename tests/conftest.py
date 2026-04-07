from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_eia_frame() -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=24 * 21, freq="h")
    base = 1000 + (ts.hour * 10) + (ts.dayofweek * 5)
    temperature_f = 55 + 15 * ((ts.hour >= 12) & (ts.hour <= 18)).astype(int)
    frame = pd.DataFrame(
        {
            "ts": ts,
            "region": "PJM",
            "demand_mwh": base.astype(float),
            "forecast_mwh": (base * 0.99).astype(float),
            "net_generation_mwh": (base * 1.03).astype(float),
            "temperature_f": temperature_f.astype(float),
            "hdd": np.clip(65 - temperature_f, a_min=0, a_max=None).astype(float),
            "cdd": np.clip(temperature_f - 65, a_min=0, a_max=None).astype(float),
        }
    )
    return frame


@pytest.fixture
def synthetic_hourly_frame() -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=240, freq="h")
    return pd.DataFrame(
        {
            "hour": ts,
            "day_of_week": ts.dayofweek,
            "hour_of_day": ts.hour,
            "month": ts.month,
            "avg_active_power_kw": 1.5 + (ts.hour / 24),
            "peak_active_power_kw": 2.0 + (ts.hour / 20),
            "std_active_power": 0.15,
            "avg_voltage": 229 + ((ts.hour % 5) * 0.5),
            "kitchen_kwh": 0.2,
            "laundry_kwh": 0.1,
            "hvac_kwh": 0.4 + ((ts.hour >= 12) & (ts.hour <= 18)).astype(float) * 0.2,
            "reading_count": 60,
            "missing_minutes": 0,
            "other_kwh": 0.6,
        }
    )


@pytest.fixture
def app_artifact_workspace(tmp_path: Path, synthetic_hourly_frame: pd.DataFrame, synthetic_eia_frame: pd.DataFrame) -> Path:
    os.environ["ENERGY_AI_ROOT"] = str(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)

    synthetic_hourly_frame.to_parquet(tmp_path / "data" / "processed" / "meter_hourly.parquet", index=False)

    anomalies = synthetic_hourly_frame.head(6).copy()
    anomalies["anomaly_score"] = [0.1, 0.2, 0.9, 0.7, 0.4, 0.3]
    anomalies["is_anomaly"] = [False, False, True, True, False, True]
    anomalies["anomaly_type"] = ["normal", "normal", "demand_surge", "voltage_irregularity", "normal", "data_gap"]
    anomalies["zscore"] = [0.1, 0.5, 3.2, 4.1, 0.4, 2.8]
    anomalies["percentile_rank"] = [0.2, 0.4, 0.95, 0.99, 0.5, 0.85]
    anomalies["business_severity"] = ["low", "low", "high", "critical", "low", "low"]
    anomalies["recommended_action"] = ["No action required."] * len(anomalies)
    anomalies.to_parquet(tmp_path / "data" / "processed" / "anomaly_labels.parquet", index=False)

    synthetic_eia_frame.to_parquet(tmp_path / "data" / "processed" / "eia_demand_clean.parquet", index=False)

    historical = synthetic_eia_frame.tail(24 * 14).copy()
    historical["actual_demand_mwh"] = historical["demand_mwh"]
    historical["forecast_demand_mwh"] = historical["demand_mwh"] * 0.99
    historical["lower_80"] = historical["forecast_demand_mwh"] - 20
    historical["upper_80"] = historical["forecast_demand_mwh"] + 20
    historical["lower_95"] = historical["forecast_demand_mwh"] - 40
    historical["upper_95"] = historical["forecast_demand_mwh"] + 40
    historical["is_future"] = False

    future_ts = pd.date_range(synthetic_eia_frame["ts"].max() + pd.Timedelta(hours=1), periods=24 * 30, freq="h")
    future = pd.DataFrame(
        {
            "ts": future_ts,
            "region": "PJM",
            "actual_demand_mwh": pd.NA,
            "forecast_demand_mwh": 1200.0,
            "lower_80": 1180.0,
            "upper_80": 1220.0,
            "lower_95": 1160.0,
            "upper_95": 1240.0,
            "is_future": True,
        }
    )
    forecast = pd.concat([historical[future.columns], future], ignore_index=True)
    forecast["run_timestamp"] = pd.Timestamp("2024-02-01")
    forecast.to_parquet(tmp_path / "data" / "processed" / "forecast_results.parquet", index=False)

    feature_importance = pd.DataFrame(
        {
            "feature": ["lag_168h", "lag_24h", "temperature_f"],
            "importance": [0.4, 0.25, 0.1],
        }
    )
    feature_importance.to_parquet(tmp_path / "data" / "processed" / "forecast_feature_importance.parquet", index=False)
    return tmp_path
