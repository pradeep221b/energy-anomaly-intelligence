from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from src.config import DEFAULT_FORECAST_HOURS, DEFAULT_REGION, MODELS_DIR, PROCESSED_DIR
from src.feature_engineering import FORECAST_FEATURES, build_forecast_feature_frame, project_future_weather
from src.storage import read_sql, write_dataframe_table


LOGGER = logging.getLogger(__name__)
MODEL_PATH = MODELS_DIR / "xgb_demand_forecast_v1.pkl"
MODEL_SHAP_PATH = MODELS_DIR / "shap_importance.parquet"
MODEL_INTERVALS_PATH = MODELS_DIR / "prediction_intervals.parquet"
FEATURE_IMPORTANCE_PATH = PROCESSED_DIR / "forecast_feature_importance.parquet"
SHAP_IMPORTANCE_PATH = PROCESSED_DIR / "forecast_shap_importance.parquet"
BACKTEST_PATH = PROCESSED_DIR / "forecast_backtest.parquet"
XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.75,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "objective": "reg:squarederror",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and run the hourly demand forecaster.")
    parser.add_argument("--train", action="store_true", help="Train the model before forecasting.")
    parser.add_argument("--region", type=str, default=DEFAULT_REGION)
    parser.add_argument("--horizon-hours", type=int, default=DEFAULT_FORECAST_HOURS)
    return parser.parse_args()


def build_model() -> XGBRegressor:
    return XGBRegressor(**XGB_PARAMS)


def calculate_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    denominator = actual.replace(0, np.nan)
    mape = (actual.sub(predicted).abs() / denominator).dropna().mean() * 100
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))
    return {"mape": float(mape), "rmse": rmse, "mae": mae}


def ensure_numeric_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.copy()
    for column in FORECAST_FEATURES + ["demand_mwh"]:
        if column in numeric.columns:
            numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    return numeric


def training_frame_from_clean_data(eia_df: pd.DataFrame) -> pd.DataFrame:
    frame = eia_df.copy().sort_values("ts").reset_index(drop=True)
    frame["ts"] = pd.to_datetime(frame["ts"])
    features = ensure_numeric_feature_frame(build_forecast_feature_frame(frame))
    return features.dropna(subset=FORECAST_FEATURES + ["demand_mwh"]).reset_index(drop=True)


def time_series_backtest(training_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    splitter = TimeSeriesSplit(n_splits=5, gap=24)
    fold_predictions: list[pd.DataFrame] = []

    for fold_index, (train_idx, test_idx) in enumerate(splitter.split(training_df), start=1):
        train_frame = training_df.iloc[train_idx]
        test_frame = training_df.iloc[test_idx]

        model = build_model()
        model.fit(train_frame[FORECAST_FEATURES], train_frame["demand_mwh"])
        preds = model.predict(test_frame[FORECAST_FEATURES])

        scored_fold = test_frame[["ts", "region", "demand_mwh", "hour_of_day"]].copy()
        scored_fold["forecast_demand_mwh"] = preds
        scored_fold["fold"] = fold_index
        fold_predictions.append(scored_fold)

    scored = pd.concat(fold_predictions, ignore_index=True)
    metrics = calculate_metrics(scored["demand_mwh"], scored["forecast_demand_mwh"])
    metrics["mape_24h"] = metrics["mape"]
    return scored, metrics


def build_prediction_intervals(validation_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build conformal-style hourly residual bands from validation folds.

    We keep the intervals grouped by hour-of-day so the band width can
    reflect the system's typical uncertainty pattern across the day.
    """
    residuals = validation_df.copy()
    residuals["residual"] = residuals["demand_mwh"] - residuals["forecast_demand_mwh"]
    grouped = residuals.groupby("hour_of_day")["residual"]
    intervals = pd.DataFrame(
        {
            "hour_of_day": range(24),
            "lower_80": [
                grouped.get_group(hour).quantile(0.10) if hour in grouped.groups else 0
                for hour in range(24)
            ],
            "upper_80": [
                grouped.get_group(hour).quantile(0.90) if hour in grouped.groups else 0
                for hour in range(24)
            ],
            "lower_95": [
                grouped.get_group(hour).quantile(0.025) if hour in grouped.groups else 0
                for hour in range(24)
            ],
            "upper_95": [
                grouped.get_group(hour).quantile(0.975) if hour in grouped.groups else 0
                for hour in range(24)
            ],
            "residual_std": [
                grouped.get_group(hour).std() if hour in grouped.groups else 0
                for hour in range(24)
            ],
        }
    )
    return intervals


def compute_forecast_shap(
    model: XGBRegressor,
    X_val: pd.DataFrame,
    feature_names: list[str],
    sample_size: int = 500,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Compute native Tree SHAP contributions from the trained XGBoost booster.
    """
    sample = ensure_numeric_feature_frame(X_val[feature_names]).tail(min(sample_size, len(X_val))).copy()
    if sample.empty:
        return np.empty((0, len(feature_names))), pd.DataFrame(columns=["feature", "mean_abs_shap", "share_pct"])

    booster = model.get_booster()
    dmatrix = xgb.DMatrix(sample, feature_names=feature_names)
    shap_values = booster.predict(dmatrix, pred_contribs=True)
    if shap_values.shape[1] == len(feature_names) + 1:
        shap_values = shap_values[:, :-1]

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    total = importance_df["mean_abs_shap"].sum()
    importance_df["share_pct"] = np.where(total > 0, 100 * importance_df["mean_abs_shap"] / total, 0.0)
    return shap_values, importance_df.reset_index(drop=True)


def walk_forward_backtest(
    training_df: pd.DataFrame,
    train_hours: int = 24 * 365,
    test_hours: int = 24 * 7,
    step_hours: int = 24 * 30,
) -> pd.DataFrame:
    """
    Simulate monthly retraining with rolling 7-day forecast windows.
    """
    if len(training_df) <= train_hours + test_hours:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "actual",
                "predicted",
                "window_end",
                "error_pct",
                "window_mape",
            ]
        )

    results: list[pd.DataFrame] = []
    for train_end in range(train_hours, len(training_df) - test_hours + 1, step_hours):
        train = training_df.iloc[:train_end]
        test = training_df.iloc[train_end : train_end + test_hours]

        model = build_model()
        model.fit(train[FORECAST_FEATURES], train["demand_mwh"])
        preds = model.predict(test[FORECAST_FEATURES])

        window = pd.DataFrame(
            {
                "timestamp": test["ts"].values,
                "actual": test["demand_mwh"].values,
                "predicted": preds,
                "window_end": train["ts"].iloc[-1],
            }
        )
        window["error_pct"] = 100 * (window["actual"] - window["predicted"]).abs() / window["actual"].replace(0, np.nan)
        window["window_mape"] = float(window["error_pct"].mean(skipna=True))
        results.append(window)

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def recursive_forecast(
    model: XGBRegressor,
    history_df: pd.DataFrame,
    region: str,
    horizon_hours: int,
    bands: pd.DataFrame,
    temperature_offset_f: float = 0.0,
) -> pd.DataFrame:
    history = history_df[["ts", "region", "demand_mwh", "temperature_f", "hdd", "cdd"]].copy()
    history["ts"] = pd.to_datetime(history["ts"])
    history = history.sort_values("ts").reset_index(drop=True)
    future_weather = project_future_weather(history, horizon_hours, temperature_offset_f=temperature_offset_f)
    future_rows: list[dict[str, object]] = []
    working_history = history.copy()

    for _, weather_row in future_weather.iterrows():
        candidate = pd.concat(
            [
                working_history,
                pd.DataFrame(
                    [
                        {
                            "ts": weather_row["ts"],
                            "region": region,
                            "demand_mwh": np.nan,
                            "temperature_f": weather_row["temperature_f"],
                            "hdd": weather_row["hdd"],
                            "cdd": weather_row["cdd"],
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        candidate_features = build_forecast_feature_frame(candidate)
        row_features = ensure_numeric_feature_frame(candidate_features.iloc[[-1]][FORECAST_FEATURES])
        prediction = float(model.predict(row_features)[0])

        hour_of_day = int(pd.Timestamp(weather_row["ts"]).hour)
        interval_row = bands.loc[bands["hour_of_day"] == hour_of_day]
        if interval_row.empty:
            interval = {"lower_80": -50.0, "upper_80": 50.0, "lower_95": -100.0, "upper_95": 100.0}
        else:
            interval = interval_row.iloc[0].to_dict()

        future_rows.append(
            {
                "ts": pd.Timestamp(weather_row["ts"]),
                "region": region,
                "actual_demand_mwh": np.nan,
                "forecast_demand_mwh": prediction,
                "lower_80": prediction + float(interval["lower_80"]),
                "upper_80": prediction + float(interval["upper_80"]),
                "lower_95": prediction + float(interval["lower_95"]),
                "upper_95": prediction + float(interval["upper_95"]),
                "is_future": True,
            }
        )

        working_history = pd.concat(
            [
                working_history,
                pd.DataFrame(
                    [
                        {
                            "ts": weather_row["ts"],
                            "region": region,
                            "demand_mwh": prediction,
                            "temperature_f": weather_row["temperature_f"],
                            "hdd": weather_row["hdd"],
                            "cdd": weather_row["cdd"],
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    return pd.DataFrame(future_rows)


def train_and_forecast(eia_df: pd.DataFrame, region: str, horizon_hours: int) -> tuple[dict[str, object], pd.DataFrame]:
    feature_df = training_frame_from_clean_data(eia_df)
    split_idx = int(len(feature_df) * 0.8)
    train_df = feature_df.iloc[:split_idx].copy()
    validation_df = feature_df.iloc[split_idx:].copy()
    print(f"train_df shape: {train_df.shape}")
    print(f"validation_df shape: {validation_df.shape}")
    print(f"validation_df columns: {list(validation_df.columns)}")
    missing = [feature for feature in FORECAST_FEATURES if feature not in validation_df.columns]
    print(f"Missing FORECAST_FEATURES in validation_df: {missing}")
    assert not missing, f"ABORT: validation_df is missing features: {missing}"

    backtest_validation_df, metrics = time_series_backtest(feature_df)
    interval_bands = build_prediction_intervals(backtest_validation_df)
    walk_forward_df = walk_forward_backtest(feature_df)

    model = build_model()
    model.fit(train_df[FORECAST_FEATURES], train_df["demand_mwh"])
    feature_importance = pd.DataFrame(
        {
            "feature": FORECAST_FEATURES,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    shap_input = validation_df[FORECAST_FEATURES].tail(500).copy()
    _, shap_importance = compute_forecast_shap(model, shap_input, FORECAST_FEATURES)
    if not walk_forward_df.empty:
        metrics["walk_forward_mape"] = float(walk_forward_df["error_pct"].mean(skipna=True))
        metrics["worst_window_mape"] = float(walk_forward_df["window_mape"].max())
    if not shap_importance.empty:
        metrics["top_shap_feature"] = str(shap_importance.iloc[0]["feature"])
        metrics["top_shap_share_pct"] = float(shap_importance.iloc[0]["share_pct"])

    history_predictions = backtest_validation_df.rename(columns={"demand_mwh": "actual_demand_mwh"})
    history_predictions = history_predictions.merge(interval_bands, on="hour_of_day", how="left")
    history_predictions["lower_80"] = history_predictions["forecast_demand_mwh"] + history_predictions["lower_80"]
    history_predictions["upper_80"] = history_predictions["forecast_demand_mwh"] + history_predictions["upper_80"]
    history_predictions["lower_95"] = history_predictions["forecast_demand_mwh"] + history_predictions["lower_95"]
    history_predictions["upper_95"] = history_predictions["forecast_demand_mwh"] + history_predictions["upper_95"]
    history_predictions["is_future"] = False
    history_predictions = history_predictions[
        [
            "ts",
            "region",
            "actual_demand_mwh",
            "forecast_demand_mwh",
            "lower_80",
            "upper_80",
            "lower_95",
            "upper_95",
            "is_future",
        ]
    ]

    history_tail = eia_df.sort_values("ts").tail(24 * 60).reset_index(drop=True)
    future_predictions = recursive_forecast(model, history_tail, region, horizon_hours, interval_bands)
    run_timestamp = pd.Timestamp.now(tz="UTC").tz_localize(None)
    forecast_results = pd.concat([history_predictions, future_predictions], ignore_index=True)
    forecast_results["run_timestamp"] = run_timestamp

    artifacts = {
        "model": model,
        "feature_columns": FORECAST_FEATURES,
        "metrics": metrics,
        "bands": interval_bands,
        "validation_frame": backtest_validation_df,
        "region": region,
        "history_tail": history_tail,
        "shap_input_frame": shap_input,
        "feature_importance": feature_importance,
        "shap_importance": shap_importance,
        "walk_forward_backtest": walk_forward_df,
    }
    return artifacts, forecast_results


def save_model(artifacts: dict[str, object], path: Path = MODEL_PATH) -> None:
    joblib.dump(artifacts, path)


def load_model(path: Path = MODEL_PATH) -> dict[str, object]:
    return joblib.load(path)


def rerun_temperature_scenario(
    path: Path = MODEL_PATH,
    temperature_offset_f: float = 0.0,
    horizon_hours: int = 24 * 7,
) -> pd.DataFrame:
    artifacts = load_model(path)
    model: XGBRegressor = artifacts["model"]
    history_tail: pd.DataFrame = artifacts["history_tail"]
    bands: pd.DataFrame = artifacts["bands"]
    return recursive_forecast(
        model=model,
        history_df=history_tail,
        region=artifacts["region"],
        horizon_hours=horizon_hours,
        bands=bands,
        temperature_offset_f=temperature_offset_f,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    eia_df = read_sql(
        f"""
        SELECT *
        FROM eia_demand
        WHERE region = '{args.region.upper()}'
        ORDER BY ts
        """
    )
    if eia_df.empty:
        raise RuntimeError("eia_demand is empty. Run `python -m src.preprocess` first.")

    if args.train or not MODEL_PATH.exists():
        artifacts, forecast_results = train_and_forecast(eia_df, args.region.upper(), args.horizon_hours)
        save_model(artifacts)
        _, importance_df = compute_forecast_shap(
            model=artifacts["model"],
            X_val=artifacts["shap_input_frame"],
            feature_names=artifacts["feature_columns"],
            sample_size=500,
        )
        importance_df.to_parquet(MODEL_SHAP_PATH, index=False)
        print(
            f"SHAP saved: top driver = {importance_df.iloc[0]['feature']} "
            f"at {importance_df.iloc[0]['share_pct']:.1f}%"
        )
        artifacts["shap_importance"] = importance_df
        LOGGER.info("Saved forecast model to %s", MODEL_PATH)
    else:
        artifacts = load_model()
        forecast_results = rerun_temperature_scenario(
            path=MODEL_PATH,
            horizon_hours=args.horizon_hours,
        )
        forecast_results["run_timestamp"] = pd.Timestamp.now(tz="UTC").tz_localize(None)

    forecast_results.to_parquet(PROCESSED_DIR / "forecast_results.parquet", index=False)
    if "validation_frame" in artifacts:
        intervals_df = build_prediction_intervals(artifacts["validation_frame"])
    else:
        intervals_df = artifacts.get("bands", pd.DataFrame())
    intervals_df.to_parquet(MODEL_INTERVALS_PATH, index=False)
    print(f"Intervals saved: {len(intervals_df)} hour-of-day buckets")
    artifacts["feature_importance"].to_parquet(FEATURE_IMPORTANCE_PATH, index=False)
    artifacts.get("shap_importance", pd.DataFrame()).to_parquet(SHAP_IMPORTANCE_PATH, index=False)
    artifacts.get("walk_forward_backtest", pd.DataFrame()).to_parquet(BACKTEST_PATH, index=False)
    write_dataframe_table(forecast_results, "forecast_results")
    LOGGER.info("Persisted %s forecast rows", len(forecast_results))


if __name__ == "__main__":
    main()
