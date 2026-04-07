from __future__ import annotations

import pandas as pd

from src.config import DEFAULT_RATE_PER_KWH


ANOMALY_ACTIONS = {
    "data_gap": "Inspect telemetry connectivity and backfill meter reads if available.",
    "voltage_irregularity": "Escalate to power quality review and inspect sensitive equipment exposure.",
    "demand_surge": "Check HVAC schedules and coincident appliance use before the next peak window.",
    "demand_dropout": "Validate outages, sensor resets, or breaker events around the flagged hour.",
    "hvac_overconsumption": "Review thermostat schedules, filter condition, and compressor cycling.",
    "multivariate_anomaly": "Review the full meter context because multiple inputs moved unusually together.",
    "normal": "No action required.",
}


def recommended_action_for_type(anomaly_type: str) -> str:
    return ANOMALY_ACTIONS.get(anomaly_type, "Review the event context and confirm asset health.")


def peak_anomaly_hour(anomaly_df: pd.DataFrame) -> int:
    if anomaly_df.empty:
        return 0
    timestamps = pd.to_datetime(anomaly_df["hour"])
    return int(timestamps.dt.hour.mode().iloc[0])


def estimate_cost(anomaly_df: pd.DataFrame, rate_per_kwh: float = DEFAULT_RATE_PER_KWH) -> float:
    if anomaly_df.empty:
        return 0.0
    surges = anomaly_df[anomaly_df["anomaly_type"] == "demand_surge"]
    if surges.empty or "avg_active_power_kw" not in surges.columns:
        return 0.0
    excess_energy = surges["avg_active_power_kw"].clip(lower=0).sum()
    return float(excess_energy * rate_per_kwh * 30)


def generate_anomaly_summary(anomaly_df: pd.DataFrame) -> str:
    confirmed = anomaly_df[anomaly_df["is_anomaly"]].copy()
    if confirmed.empty:
        return "No confirmed anomalies detected in the selected period."

    critical = confirmed[confirmed["business_severity"] == "critical"]
    top_counts = confirmed["anomaly_type"].value_counts()
    top_type = top_counts.index[0]
    busiest_hour = peak_anomaly_hour(confirmed)

    return (
        f"**{len(confirmed)} anomalies detected** in the selected period.\n"
        f"- {len(critical)} critical events require immediate attention.\n"
        f"- Most common pattern: **{top_type.replace('_', ' ').title()}** ({top_counts.iloc[0]} occurrences).\n"
        f"- Highest-risk window: **{busiest_hour:02d}:00-{(busiest_hour + 1) % 24:02d}:00**.\n"
        f"- Estimated monthly cost exposure from demand surges: **${estimate_cost(confirmed):,.0f}**."
    )


def generate_forecast_insight(forecast_df: pd.DataFrame, metrics: dict[str, float]) -> str:
    future = forecast_df[forecast_df["is_future"]].copy()
    if future.empty:
        return "Forecast output is not available yet."

    next_peak_idx = future["forecast_demand_mwh"].idxmax()
    next_peak = future.loc[next_peak_idx, "ts"]
    peak_value = future.loc[next_peak_idx, "forecast_demand_mwh"]

    return (
        "Demand forecast for the upcoming horizon:\n"
        f"- **Peak expected:** {pd.Timestamp(next_peak).strftime('%A %b %d at %I%p')} - {peak_value:,.0f} MWh\n"
        f"- Validation MAPE: **{metrics.get('mape', 0.0):.2f}%**\n"
        "- **Action:** Pre-position capacity and staffing two hours before the projected peak."
    )


def generate_meter_insights(hourly_df: pd.DataFrame) -> list[str]:
    if hourly_df.empty:
        return ["Meter insights will appear after preprocessing completes."]

    total_load = hourly_df[["kitchen_kwh", "laundry_kwh", "hvac_kwh", "other_kwh"]].sum()
    dominant_load = total_load.idxmax().replace("_kwh", "").replace("_", " ").title()
    dominant_share = (total_load.max() / total_load.sum()) * 100 if total_load.sum() else 0

    laundry_window = (
        hourly_df.groupby("hour_of_day")["laundry_kwh"].mean().sort_values(ascending=False).head(1)
    )
    laundry_hour = int(laundry_window.index[0]) if not laundry_window.empty else 0

    voltage_dips = hourly_df[(hourly_df["avg_voltage"] < 220) & hourly_df["day_of_week"].isin([0, 1, 2, 3, 4])]
    if not voltage_dips.empty:
        dip_hour = int(voltage_dips["hour_of_day"].mode().iloc[0])
        voltage_note = f"Voltage dips below 220V during weekday windows around {dip_hour}:00."
    else:
        voltage_note = "No sustained weekday voltage dips below 220V were observed."

    return [
        f"{dominant_load} accounts for {dominant_share:.0f}% of tracked sub-meter energy and is the primary cost driver.",
        f"Laundry load peaks around {laundry_hour}:00 based on the average hourly profile.",
        voltage_note,
    ]
