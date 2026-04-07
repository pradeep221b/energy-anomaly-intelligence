from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

import src.demand_forecaster as demand_forecaster


def test_training_frame_builds_causal_lag_features(synthetic_eia_frame: pd.DataFrame) -> None:
    training = demand_forecaster.training_frame_from_clean_data(synthetic_eia_frame)

    first_row = training.iloc[0]
    source_idx = synthetic_eia_frame.index[synthetic_eia_frame["ts"] == first_row["ts"]][0]
    assert first_row["lag_1h"] == synthetic_eia_frame.loc[source_idx - 1, "demand_mwh"]
    assert first_row["lag_24h"] == synthetic_eia_frame.loc[source_idx - 24, "demand_mwh"]
    assert first_row["lag_168h"] == synthetic_eia_frame.loc[source_idx - 168, "demand_mwh"]


def test_time_series_backtest_returns_metrics(monkeypatch, synthetic_eia_frame: pd.DataFrame) -> None:
    monkeypatch.setattr(demand_forecaster, "build_model", lambda: DummyRegressor(strategy="mean"))
    training = demand_forecaster.training_frame_from_clean_data(synthetic_eia_frame)
    scored, metrics = demand_forecaster.time_series_backtest(training)

    assert not scored.empty
    assert {"mape", "rmse", "mae", "mape_24h"} <= metrics.keys()


def test_walk_forward_backtest_returns_windows(monkeypatch, synthetic_eia_frame: pd.DataFrame) -> None:
    monkeypatch.setattr(demand_forecaster, "build_model", lambda: DummyRegressor(strategy="mean"))
    training = demand_forecaster.training_frame_from_clean_data(synthetic_eia_frame)
    backtest = demand_forecaster.walk_forward_backtest(
        training,
        train_hours=24 * 7,
        test_hours=24,
        step_hours=24 * 3,
    )

    assert not backtest.empty
    assert {"timestamp", "actual", "predicted", "window_end", "window_mape"} <= set(backtest.columns)


class ConstantModel:
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.repeat(1200.0, len(frame))


def test_recursive_forecast_shape_and_columns(synthetic_eia_frame: pd.DataFrame) -> None:
    bands = pd.DataFrame(
        {
            "hour_of_day": list(range(24)),
            "lower_80": [-20.0] * 24,
            "upper_80": [20.0] * 24,
            "lower_95": [-40.0] * 24,
            "upper_95": [40.0] * 24,
        }
    )

    forecast = demand_forecaster.recursive_forecast(
        model=ConstantModel(),
        history_df=synthetic_eia_frame.tail(24 * 10),
        region="PJM",
        horizon_hours=48,
        bands=bands,
    )

    assert len(forecast) == 48
    assert forecast["is_future"].all()
    assert {"ts", "forecast_demand_mwh", "lower_80", "upper_95"} <= set(forecast.columns)
