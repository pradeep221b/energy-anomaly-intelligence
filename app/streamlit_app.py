from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.utils import apply_filters, configure_page, empty_state, load_data_bundle, metric_card, render_sidebar_filters
from src.insights_engine import generate_anomaly_summary, generate_forecast_insight


def main() -> None:
    configure_page("Energy Anomaly & Demand Intelligence")
    bundle = load_data_bundle()
    filters = render_sidebar_filters(bundle, key_prefix="home")

    st.markdown(
        """
        <div class="hero-card">
            <h1 style="margin:0;">Energy Anomaly & Demand Intelligence</h1>
            <p style="margin:0.5rem 0 0 0;">
                Production-style analytics stack for smart-meter anomaly detection, grid demand forecasting,
                and business-readable operational insight generation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bundle["hourly"].empty and bundle["forecast"].empty:
        empty_state()
        return

    filtered = apply_filters(bundle, filters)
    anomaly_summary = generate_anomaly_summary(filtered["anomalies"]) if not filtered["anomalies"].empty else "No anomaly artifacts loaded yet."
    forecast_summary = (
        generate_forecast_insight(filtered["forecast"], bundle["forecast_metrics"])
        if not filtered["forecast"].empty
        else "No forecast artifacts loaded yet."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card("Hourly meter rows", f"{len(bundle['hourly']):,}")
    with col2:
        metric_card("Confirmed anomalies", f"{int(filtered['anomalies'].get('is_anomaly', []).sum() if not filtered['anomalies'].empty else 0):,}")
    with col3:
        metric_card("Forecast rows", f"{len(bundle['forecast']):,}")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Anomaly Narrative")
        st.markdown(anomaly_summary)
    with right:
        st.subheader("Forecast Narrative")
        st.markdown(forecast_summary)

    st.caption("Use the pages in the left navigation for the full Grid Overview, Anomaly Explorer, Demand Forecast, and Meter Deep Dive experiences.")


if __name__ == "__main__":
    main()
