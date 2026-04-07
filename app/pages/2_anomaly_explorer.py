from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.utils import (
    build_anomaly_timeline,
    configure_page,
    empty_state,
    filter_frame,
    load_data_bundle,
    render_sidebar_filters,
)


def main() -> None:
    configure_page("Anomaly Explorer")
    bundle = load_data_bundle()
    if bundle["hourly"].empty:
        empty_state()
        return

    filters = render_sidebar_filters(bundle, key_prefix="anomaly")
    portfolio_hourly = bundle["portfolio_hourly"]
    portfolio_anomalies = bundle["portfolio_anomalies"]

    if not portfolio_hourly.empty and not portfolio_anomalies.empty:
        households = sorted(portfolio_hourly["household_id"].dropna().unique().tolist())
        selected_household = st.sidebar.selectbox("Household", households, index=0)
        hourly = portfolio_hourly[portfolio_hourly["household_id"] == selected_household].copy()
        anomalies = portfolio_anomalies[portfolio_anomalies["household_id"] == selected_household].copy()
        hourly = filter_frame(hourly, filters["start"], filters["end"], "hour")
        anomalies = filter_frame(anomalies, filters["start"], filters["end"], "hour")
        if filters["severity"]:
            anomalies = anomalies[anomalies["business_severity"].isin(filters["severity"])]
        active_profiles = bundle["portfolio_profiles"]
    else:
        hourly = filter_frame(bundle["hourly"], filters["start"], filters["end"], "hour")
        anomalies = filter_frame(bundle["anomalies"], filters["start"], filters["end"], "hour")
        if filters["severity"]:
            anomalies = anomalies[anomalies["business_severity"].isin(filters["severity"])]
        selected_household = None
        active_profiles = pd.DataFrame()

    if anomalies.empty or "is_anomaly" not in anomalies.columns:
        st.info("Run the anomaly detector to populate this page.")
        return

    confirmed = anomalies[anomalies["is_anomaly"]].copy()
    if confirmed.empty:
        st.info("No confirmed anomalies match the current filters.")
        return

    if selected_household:
        comparison = portfolio_anomalies[portfolio_anomalies["is_anomaly"]].copy()
        comparison_summary = (
            comparison.groupby("household_id")
            .agg(
                confirmed_anomalies=("is_anomaly", "sum"),
                avg_zscore=("zscore", "mean"),
            )
            .reset_index()
        )
        if not active_profiles.empty:
            comparison_summary = comparison_summary.merge(active_profiles, on="household_id", how="left")
        st.subheader("Portfolio Comparison")
        st.dataframe(comparison_summary.sort_values("confirmed_anomalies", ascending=False), width="stretch", hide_index=True)

    st.subheader("Event Timeline")
    st.plotly_chart(build_anomaly_timeline(hourly, confirmed), width="stretch")

    st.subheader("Sortable Anomaly Table")
    table = confirmed[
        ["hour", "anomaly_type", "business_severity", "zscore", "recommended_action"]
    ].sort_values("hour", ascending=False)
    st.dataframe(table, width="stretch", hide_index=True)

    selected_hour = st.selectbox(
        "Inspect anomaly context",
        options=confirmed["hour"].sort_values(ascending=False).dt.strftime("%Y-%m-%d %H:%M").tolist(),
    )
    selected_ts = pd.to_datetime(selected_hour)
    window = hourly[hourly["hour"].between(selected_ts - pd.Timedelta(hours=12), selected_ts + pd.Timedelta(hours=12))]
    selected_event = confirmed.loc[confirmed["hour"] == selected_ts].iloc[0]

    st.subheader("24-Hour Context Window")
    context_chart = build_anomaly_timeline(window, confirmed[confirmed["hour"] == selected_ts])
    st.plotly_chart(context_chart, width="stretch")

    left, right = st.columns([1, 1])
    with left:
        distribution = confirmed["anomaly_type"].value_counts().reset_index()
        distribution.columns = ["anomaly_type", "count"]
        pie = px.pie(distribution, names="anomaly_type", values="count", hole=0.45)
        pie.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.subheader("Anomaly Type Mix")
        st.plotly_chart(pie, width="stretch")
    with right:
        voltage_events = int((confirmed["anomaly_type"] == "voltage_irregularity").sum())
        stress_hours = float(voltage_events)
        st.subheader("Business Impact")
        anomaly_rate = 100 * len(confirmed) / max(len(hourly), 1)
        st.info(
            f"{selected_household or 'Selected meter'} is running at an anomaly rate of {anomaly_rate:.2f}%.\n\n"
            f"{voltage_events} voltage irregularity events detected, representing "
            f"approximately {stress_hours:.0f} hours of potential equipment stress.\n\n"
            f"Selected event: **{selected_event['anomaly_type']}** with severity "
            f"**{selected_event['business_severity']}** and z-score **{selected_event['zscore']:.2f}**."
        )


if __name__ == "__main__":
    main()
