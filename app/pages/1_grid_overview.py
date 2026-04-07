from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.utils import (
    apply_filters,
    build_anomaly_timeline,
    build_heatmap,
    configure_page,
    empty_state,
    load_data_bundle,
    metric_card,
    render_sidebar_filters,
)


def main() -> None:
    configure_page("Grid Overview")
    bundle = load_data_bundle()
    if bundle["hourly"].empty:
        empty_state()
        return

    filters = render_sidebar_filters(bundle, key_prefix="overview")
    filtered = apply_filters(bundle, filters)
    hourly = filtered["hourly"]
    anomalies = filtered["anomalies"]
    eia = filtered["eia"]
    forecast = bundle["forecast"]

    confirmed = anomalies[anomalies["is_anomaly"]] if not anomalies.empty and "is_anomaly" in anomalies.columns else anomalies
    completeness = 100 * (1 - (hourly["missing_minutes"].sum() / max(len(hourly) * 60, 1)))
    recent_eia = eia.tail(24 * 7) if not eia.empty else pd.DataFrame()
    if not recent_eia.empty:
        peak_row = recent_eia.loc[recent_eia["demand_mwh"].idxmax()]
        peak_label = pd.Timestamp(peak_row["ts"]).strftime("%b %d %I%p")
    else:
        peak_row = hourly.loc[hourly["avg_active_power_kw"].idxmax()]
        peak_label = pd.Timestamp(peak_row["hour"]).strftime("%b %d %I%p")

    current_delta = None
    if not forecast.empty:
        historical = forecast[~forecast["is_future"]].sort_values("ts")
        if not historical.empty:
            latest = historical.iloc[-1]
            current_delta = f"{latest['actual_demand_mwh'] - latest['forecast_demand_mwh']:+.0f} MWh"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Anomalies", f"{int(confirmed['is_anomaly'].sum() if 'is_anomaly' in confirmed.columns else len(confirmed)):,}")
    with col2:
        metric_card("Completeness", f"{completeness:.1f}%")
    with col3:
        metric_card("Peak Demand Hour", peak_label)
    with col4:
        metric_card("Current vs Forecast", current_delta or "N/A")

    st.subheader("30-Day Consumption Heatmap")
    heatmap_source = hourly.tail(24 * 30)
    st.plotly_chart(build_heatmap(heatmap_source), width="stretch")

    st.subheader("Load Timeline with Anomaly Overlay")
    st.plotly_chart(build_anomaly_timeline(hourly, confirmed), width="stretch")


if __name__ == "__main__":
    main()
