from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = (
    Path(os.environ["PROJECT_ROOT"])
    if "PROJECT_ROOT" in os.environ
    else Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px

from app.utils import build_anomaly_timeline, build_forecast_chart, build_heatmap, build_stacked_area


ASSETS_DIR = ROOT / "assets"


def ensure_assets_dir() -> None:
    ASSETS_DIR.mkdir(exist_ok=True)


def export_figure(fig, path: Path, width: int = 1400, height: int = 800, scale: int = 2) -> None:
    fig.write_image(str(path), width=width, height=height, scale=scale)


def build_portfolio_summary_chart(portfolio_hourly: pd.DataFrame, portfolio_anomalies: pd.DataFrame):
    confirmed = portfolio_anomalies[portfolio_anomalies["is_anomaly"]].copy()
    summary = (
        confirmed.groupby("household_id")
        .agg(confirmed_anomalies=("is_anomaly", "sum"), avg_zscore=("zscore", "mean"))
        .reset_index()
    )
    summary = summary.merge(
        portfolio_hourly.groupby("household_id")["avg_active_power_kw"].mean().reset_index(),
        on="household_id",
        how="left",
    )

    fig = px.bar(
        summary.sort_values("confirmed_anomalies", ascending=False),
        x="household_id",
        y="confirmed_anomalies",
        color="avg_active_power_kw",
        text="confirmed_anomalies",
        color_continuous_scale="Tealgrn",
        labels={
            "household_id": "Household",
            "confirmed_anomalies": "Confirmed anomalies",
            "avg_active_power_kw": "Avg load (kW)",
        },
        title="Simulated Portfolio Comparison",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20), height=420, coloraxis_showscale=False)
    return fig


def main() -> None:
    ensure_assets_dir()

    hourly = pd.read_parquet(ROOT / "data/processed/meter_hourly.parquet")
    anomalies = pd.read_parquet(ROOT / "data/processed/anomaly_labels.parquet")
    forecast = pd.read_parquet(ROOT / "data/processed/forecast_results.parquet")
    portfolio_hourly = pd.read_parquet(ROOT / "data/processed/meter_hourly_portfolio.parquet")
    portfolio_anomalies = pd.read_parquet(ROOT / "data/processed/anomaly_labels_portfolio.parquet")

    hourly["hour"] = pd.to_datetime(hourly["hour"])
    anomalies["hour"] = pd.to_datetime(anomalies["hour"])
    forecast["ts"] = pd.to_datetime(forecast["ts"])
    portfolio_hourly["hour"] = pd.to_datetime(portfolio_hourly["hour"])
    portfolio_anomalies["hour"] = pd.to_datetime(portfolio_anomalies["hour"])

    confirmed = anomalies[anomalies["is_anomaly"]].copy()
    overview_hourly = hourly.tail(24 * 30)
    overview_anomalies = confirmed[confirmed["hour"] >= overview_hourly["hour"].min()]

    forecast_hist = forecast[~forecast["is_future"]].sort_values("ts").tail(24 * 14)
    forecast_future = forecast[forecast["is_future"]].sort_values("ts").head(24 * 7)
    forecast_frame = pd.concat([forecast_hist, forecast_future], ignore_index=True)

    household_hourly = portfolio_hourly[portfolio_hourly["household_id"] == "house_C"].tail(24 * 14)
    household_anoms = portfolio_anomalies[
        (portfolio_anomalies["household_id"] == "house_C") & (portfolio_anomalies["is_anomaly"])
    ].copy()
    household_anoms = household_anoms[household_anoms["hour"] >= household_hourly["hour"].min()]

    export_figure(build_heatmap(overview_hourly), ASSETS_DIR / "grid_overview.png", width=1500, height=900)
    export_figure(
        build_anomaly_timeline(household_hourly, household_anoms),
        ASSETS_DIR / "anomaly_explorer.png",
        width=1500,
        height=850,
    )
    export_figure(build_forecast_chart(forecast_frame), ASSETS_DIR / "demand_forecast.png", width=1500, height=900)
    export_figure(build_stacked_area(hourly.tail(24 * 14)), ASSETS_DIR / "meter_deep_dive.png", width=1500, height=850)
    export_figure(
        build_portfolio_summary_chart(portfolio_hourly, portfolio_anomalies),
        ASSETS_DIR / "portfolio_comparison.png",
        width=1200,
        height=850,
    )

    print("Generated README assets:")
    for path in sorted(ASSETS_DIR.glob("*.png")):
        print(f"- {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
