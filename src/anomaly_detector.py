from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR
from src.feature_engineering import build_anomaly_features
from src.insights_engine import recommended_action_for_type
from src.storage import read_sql, write_dataframe_table


LOGGER = logging.getLogger(__name__)
MODEL_PATH = MODELS_DIR / "isolation_forest_v1.pkl"
ANOMALY_FEATURES = [
    "avg_active_power_kw",
    "peak_active_power_kw",
    "std_active_power",
    "avg_voltage",
    "hvac_kwh",
    "missing_minutes",
    "power_vs_hourly_median",
    "power_vs_weekly_median",
    "rolling_6h_zscore",
    "voltage_deviation",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and score the anomaly detector.")
    parser.add_argument("--train", action="store_true", help="Train the model before scoring.")
    parser.add_argument("--contamination", type=float, default=0.03)
    parser.add_argument("--input-path", type=Path, default=PROCESSED_DIR / "meter_hourly.parquet")
    parser.add_argument("--output-path", type=Path, default=PROCESSED_DIR / "anomaly_labels.parquet")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--table-name", type=str, default="anomaly_scores")
    return parser.parse_args()


def build_anomaly_detector(contamination: float = 0.03) -> IsolationForest:
    return IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )


def classify_anomaly_type(row: pd.Series) -> str:
    if row["missing_minutes"] > 30:
        return "data_gap"
    if abs(row["voltage_deviation"]) > 10:
        return "voltage_irregularity"
    if row["rolling_6h_zscore"] > 3.5:
        return "demand_surge"
    if row["rolling_6h_zscore"] < -3.5:
        return "demand_dropout"
    if row["hvac_kwh"] > row["hvac_kwh_99pct"]:
        return "hvac_overconsumption"
    return "multivariate_anomaly"


def assign_severity(anomaly_type: str, zscore: float) -> str:
    severity_map = {
        "voltage_irregularity": "critical",
        "demand_surge": "high" if abs(zscore) > 4 else "medium",
        "demand_dropout": "high",
        "hvac_overconsumption": "medium",
        "data_gap": "low",
        "multivariate_anomaly": "medium",
    }
    return severity_map.get(anomaly_type, "low")


def train_artifacts(hourly_df: pd.DataFrame, contamination: float = 0.03) -> dict[str, object]:
    feature_frame = build_anomaly_features(hourly_df)
    model_frame = (
        feature_frame[ANOMALY_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(model_frame)
    model = build_anomaly_detector(contamination=contamination)
    model.fit(scaled)
    return {
        "model": model,
        "scaler": scaler,
        "feature_columns": ANOMALY_FEATURES,
        "contamination": contamination,
    }


def score_anomalies(hourly_df: pd.DataFrame, artifacts: dict[str, object]) -> pd.DataFrame:
    feature_frame = build_anomaly_features(hourly_df)
    model_frame = (
        feature_frame[artifacts["feature_columns"]]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    scaler: StandardScaler = artifacts["scaler"]
    model: IsolationForest = artifacts["model"]
    scaled = scaler.transform(model_frame)
    raw_scores = -model.decision_function(scaled)
    if_flags = model.predict(scaled) == -1
    confirmed = if_flags & feature_frame["rolling_168h_zscore"].abs().gt(2.5)

    scored = feature_frame.copy()
    scored["anomaly_score"] = raw_scores
    scored["if_candidate"] = if_flags
    scored["is_anomaly"] = confirmed
    scored["anomaly_type"] = scored.apply(
        lambda row: classify_anomaly_type(row) if row["is_anomaly"] else "normal",
        axis=1,
    )
    scored["zscore"] = scored["rolling_168h_zscore"]
    if "household_id" in scored.columns:
        scored["percentile_rank"] = scored.groupby("household_id")["anomaly_score"].rank(method="average", pct=True)
    else:
        scored["percentile_rank"] = scored["anomaly_score"].rank(method="average", pct=True)
    scored["business_severity"] = scored.apply(
        lambda row: assign_severity(row["anomaly_type"], row["zscore"]) if row["is_anomaly"] else "low",
        axis=1,
    )
    scored["recommended_action"] = scored["anomaly_type"].map(recommended_action_for_type)
    return scored


def save_model(artifacts: dict[str, object], path: Path = MODEL_PATH) -> None:
    joblib.dump(artifacts, path)


def load_model(path: Path = MODEL_PATH) -> dict[str, object]:
    return joblib.load(path)


def persist_anomaly_outputs(scored_df: pd.DataFrame, output_path: Path, table_name: str) -> None:
    scored_df.to_parquet(output_path, index=False)
    output_columns = [
        "hour",
        "anomaly_score",
        "is_anomaly",
        "anomaly_type",
        "zscore",
        "percentile_rank",
        "business_severity",
        "recommended_action",
    ]
    if "household_id" in scored_df.columns:
        output_columns = ["household_id", *output_columns]
    write_dataframe_table(scored_df[output_columns], table_name)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    if args.input_path.exists():
        hourly = pd.read_parquet(args.input_path)
    else:
        hourly = read_sql("SELECT * FROM meter_hourly ORDER BY hour")
    if hourly.empty:
        raise RuntimeError("meter_hourly is empty. Run `python -m src.preprocess` first.")

    if args.train or not args.model_path.exists():
        artifacts = train_artifacts(hourly, contamination=args.contamination)
        save_model(artifacts, path=args.model_path)
        LOGGER.info("Saved anomaly model to %s", args.model_path)
    else:
        artifacts = load_model(path=args.model_path)

    scored = score_anomalies(hourly, artifacts)
    persist_anomaly_outputs(scored, output_path=args.output_path, table_name=args.table_name)
    LOGGER.info("Persisted anomaly outputs with %s confirmed anomalies", int(scored["is_anomaly"].sum()))


if __name__ == "__main__":
    main()
