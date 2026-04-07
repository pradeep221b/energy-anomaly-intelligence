from __future__ import annotations

import numpy as np
import pandas as pd

import src.anomaly_detector as anomaly_detector


class IdentityScaler:
    def transform(self, values):
        return values


class FakeIsolationForest:
    def decision_function(self, values):
        return np.array([0.2, -0.8, -0.6])

    def predict(self, values):
        return np.array([1, -1, -1])


def test_assign_severity_and_classification_rules() -> None:
    row = pd.Series(
        {
            "missing_minutes": 0,
            "voltage_deviation": 12.0,
            "rolling_6h_zscore": 4.2,
            "hvac_kwh": 1.5,
            "hvac_kwh_99pct": 1.0,
        }
    )
    assert anomaly_detector.classify_anomaly_type(row) == "voltage_irregularity"
    assert anomaly_detector.assign_severity("demand_surge", 4.3) == "high"


def test_score_anomalies_requires_if_flag_and_zscore(monkeypatch) -> None:
    feature_frame = pd.DataFrame(
        {
            "hour": pd.date_range("2024-01-01", periods=3, freq="h"),
            "avg_active_power_kw": [1.0, 2.0, 3.0],
            "peak_active_power_kw": [1.2, 2.3, 3.4],
            "std_active_power": [0.1, 0.1, 0.1],
            "avg_voltage": [230.0, 231.0, 240.5],
            "hvac_kwh": [0.4, 0.5, 1.2],
            "missing_minutes": [0, 0, 35],
            "power_vs_hourly_median": [0.0, 0.1, 0.2],
            "power_vs_weekly_median": [0.0, 0.1, 0.2],
            "rolling_6h_zscore": [0.5, 3.8, 1.0],
            "rolling_168h_zscore": [1.0, 3.0, 3.5],
            "voltage_deviation": [0.0, 1.0, 10.5],
            "hvac_kwh_99pct": [1.0, 1.0, 1.0],
        }
    )
    monkeypatch.setattr(anomaly_detector, "build_anomaly_features", lambda hourly_df: feature_frame.copy())

    scored = anomaly_detector.score_anomalies(
        hourly_df=feature_frame,
        artifacts={
            "scaler": IdentityScaler(),
            "model": FakeIsolationForest(),
            "feature_columns": anomaly_detector.ANOMALY_FEATURES,
        },
    )

    assert bool(scored.loc[0, "is_anomaly"]) is False
    assert bool(scored.loc[1, "is_anomaly"]) is True
    assert bool(scored.loc[2, "is_anomaly"]) is True
    assert scored.loc[1, "anomaly_type"] == "demand_surge"
    assert scored.loc[2, "anomaly_type"] == "data_gap"
    expected_columns = {
        "hour",
        "anomaly_score",
        "is_anomaly",
        "anomaly_type",
        "zscore",
        "percentile_rank",
        "business_severity",
        "recommended_action",
    }
    assert expected_columns.issubset(scored.columns)
