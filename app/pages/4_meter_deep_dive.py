from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.utils import apply_filters, build_stacked_area, configure_page, empty_state, load_data_bundle, render_sidebar_filters
from src.insights_engine import generate_meter_insights


def main() -> None:
    configure_page("Meter Deep Dive")
    bundle = load_data_bundle()
    if bundle["hourly"].empty:
        empty_state()
        return

    filters = render_sidebar_filters(bundle, key_prefix="meter")
    filtered = apply_filters(bundle, filters)
    hourly = filtered["hourly"]

    st.subheader("Sub-Metering Breakdown")
    st.plotly_chart(build_stacked_area(hourly), width="stretch")

    st.subheader("Operational Insights")
    insights = generate_meter_insights(hourly)
    columns = st.columns(3)
    for column, insight in zip(columns, insights):
        with column:
            st.info(insight)

    left, right = st.columns([1, 1])
    with left:
        corr_source = hourly[
            ["avg_active_power_kw", "kitchen_kwh", "laundry_kwh", "hvac_kwh", "other_kwh", "avg_voltage"]
        ].corr(numeric_only=True)
        corr_fig = px.imshow(corr_source, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        corr_fig.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=360)
        st.subheader("Correlation Heatmap")
        st.plotly_chart(corr_fig, width="stretch")
    with right:
        pattern = hourly.copy()
        pattern["day_type"] = pattern["day_of_week"].isin([5, 6]).map({True: "Weekend", False: "Weekday"})
        pattern = (
            pattern.groupby(["day_type", "hour_of_day"])["avg_active_power_kw"]
            .mean()
            .reset_index()
        )
        pattern_fig = px.line(pattern, x="hour_of_day", y="avg_active_power_kw", color="day_type")
        pattern_fig.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=360)
        st.subheader("Weekday vs Weekend Pattern")
        st.plotly_chart(pattern_fig, width="stretch")


if __name__ == "__main__":
    main()
