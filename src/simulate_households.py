from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR


LOGGER = logging.getLogger(__name__)
PORTFOLIO_PATH = PROCESSED_DIR / "meter_hourly_portfolio.parquet"
PROFILE_SUMMARY_PATH = PROCESSED_DIR / "household_profile_summary.parquet"
HOUSEHOLD_PROFILES = {
    "house_A": {
        "base_load": 1.05,
        "hvac_scale": 1.15,
        "kitchen_scale": 1.00,
        "laundry_scale": 1.10,
        "noise": 0.12,
        "anomaly_rate": 0.025,
        "voltage_offset": 0.5,
    },
    "house_B": {
        "base_load": 0.78,
        "hvac_scale": 0.85,
        "kitchen_scale": 0.72,
        "laundry_scale": 0.70,
        "noise": 0.08,
        "anomaly_rate": 0.012,
        "voltage_offset": 1.0,
    },
    "house_C": {
        "base_load": 1.65,
        "hvac_scale": 1.95,
        "kitchen_scale": 1.30,
        "laundry_scale": 1.20,
        "noise": 0.18,
        "anomaly_rate": 0.045,
        "voltage_offset": -2.0,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a simulated multi-household hourly portfolio.")
    parser.add_argument("--input-path", default=PROCESSED_DIR / "meter_hourly.parquet")
    parser.add_argument("--output-path", default=PORTFOLIO_PATH)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def generate_household_data(profile_name: str, base_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    profile = HOUSEHOLD_PROFILES[profile_name]
    frame = base_df.copy().sort_values("hour").reset_index(drop=True)
    frame["household_id"] = profile_name

    load_noise = rng.normal(0, profile["noise"], len(frame))
    frame["avg_active_power_kw"] = np.clip(frame["avg_active_power_kw"] * profile["base_load"] + load_noise, 0, None)
    frame["peak_active_power_kw"] = np.maximum(
        frame["avg_active_power_kw"],
        frame["peak_active_power_kw"] * (profile["base_load"] + 0.08) + np.abs(load_noise),
    )
    frame["std_active_power"] = np.clip(frame["std_active_power"] * (1 + profile["noise"]), 0, None)
    frame["avg_voltage"] = frame["avg_voltage"] + profile["voltage_offset"] + rng.normal(0, 0.6, len(frame))
    frame["kitchen_kwh"] = np.clip(frame["kitchen_kwh"] * profile["kitchen_scale"], 0, None)
    frame["laundry_kwh"] = np.clip(frame["laundry_kwh"] * profile["laundry_scale"], 0, None)
    frame["hvac_kwh"] = np.clip(frame["hvac_kwh"] * profile["hvac_scale"], 0, None)
    frame["other_kwh"] = np.clip(frame["other_kwh"] * profile["base_load"], 0, None)

    n_anomalies = max(1, int(len(frame) * profile["anomaly_rate"]))
    anomaly_idx = rng.choice(frame.index.to_numpy(), size=n_anomalies, replace=False)
    anomaly_types = rng.choice(["surge", "voltage", "gap"], size=n_anomalies, p=[0.55, 0.25, 0.20])

    for idx, anomaly_type in zip(anomaly_idx, anomaly_types):
        if anomaly_type == "surge":
            factor = rng.uniform(2.1, 3.6)
            frame.loc[idx, "avg_active_power_kw"] *= factor
            frame.loc[idx, "peak_active_power_kw"] *= factor
            frame.loc[idx, "hvac_kwh"] *= rng.uniform(1.3, 2.2)
            frame.loc[idx, "std_active_power"] *= rng.uniform(1.5, 2.5)
        elif anomaly_type == "voltage":
            frame.loc[idx, "avg_voltage"] -= rng.uniform(11.5, 18.0)
        else:
            frame.loc[idx, "missing_minutes"] = rng.integers(32, 56)
            frame.loc[idx, "reading_count"] = 60 - frame.loc[idx, "missing_minutes"]

    return frame


def build_portfolio(base_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    portfolio = [generate_household_data(name, base_df, rng) for name in HOUSEHOLD_PROFILES]
    return pd.concat(portfolio, ignore_index=True)


def build_profile_summary(portfolio_df: pd.DataFrame) -> pd.DataFrame:
    return (
        portfolio_df.groupby("household_id")
        .agg(
            avg_active_power_kw=("avg_active_power_kw", "mean"),
            hvac_kwh=("hvac_kwh", "mean"),
            avg_voltage=("avg_voltage", "mean"),
            missing_minutes=("missing_minutes", "mean"),
        )
        .reset_index()
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    base_df = pd.read_parquet(args.input_path)
    portfolio = build_portfolio(base_df, seed=args.seed)
    portfolio.to_parquet(args.output_path, index=False)
    build_profile_summary(portfolio).to_parquet(PROFILE_SUMMARY_PATH, index=False)
    LOGGER.info("Wrote simulated portfolio to %s with %s rows", args.output_path, len(portfolio))


if __name__ == "__main__":
    main()
