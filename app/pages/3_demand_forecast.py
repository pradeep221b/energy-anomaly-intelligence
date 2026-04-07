from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.utils import build_forecast_chart, configure_page, empty_state, load_data_bundle
from src.demand_forecaster import MODEL_PATH, rerun_temperature_scenario


@st.cache_data(show_spinner=False)
def scenario_forecast(temperature_offset_f: float) -> pd.DataFrame:
    if not MODEL_PATH.exists():
        return pd.DataFrame()
    return rerun_temperature_scenario(path=MODEL_PATH, temperature_offset_f=temperature_offset_f, horizon_hours=24 * 7)


def main() -> None:
    configure_page("Demand Forecast")
    bundle = load_data_bundle()
    shap_path = Path("models/shap_importance.parquet")
    intervals_path = Path("models/prediction_intervals.parquet")
    if shap_path.exists():
        bundle["shap_importance"] = pd.read_parquet(shap_path)
    else:
        bundle["shap_importance"] = pd.DataFrame(columns=["feature", "mean_abs_shap", "share_pct"])
    if intervals_path.exists():
        intervals_df = pd.read_parquet(intervals_path)
    else:
        intervals_df = pd.DataFrame()
    if bundle["forecast"].empty:
        empty_state()
        return

    st.sidebar.header("Scenario")
    temp_offset = st.sidebar.slider("Temperature offset (F)", min_value=-15, max_value=15, value=0, step=1)

    historical = bundle["forecast"][~bundle["forecast"]["is_future"]].sort_values("ts").tail(24 * 14)
    scenario = scenario_forecast(float(temp_offset))
    if scenario.empty:
        scenario = bundle["forecast"][bundle["forecast"]["is_future"]].sort_values("ts").head(24 * 7)

    future = scenario.head(24 * 7).copy()
    if not future.empty and not intervals_df.empty:
        future["hour_of_day"] = future["ts"].dt.hour
        future = future.drop(columns=[column for column in ["lower_95", "upper_95", "lower_80", "upper_80"] if column in future.columns])
        future = future.merge(
            intervals_df[["hour_of_day", "lower_95", "upper_95", "lower_80", "upper_80"]],
            on="hour_of_day",
            how="left",
        )
        future["lower_95"] = future["forecast_demand_mwh"] + future["lower_95"].fillna(0)
        future["upper_95"] = future["forecast_demand_mwh"] + future["upper_95"].fillna(0)
        future["lower_80"] = future["forecast_demand_mwh"] + future["lower_80"].fillna(0)
        future["upper_80"] = future["forecast_demand_mwh"] + future["upper_80"].fillna(0)
    chart_frame = pd.concat([historical, future], ignore_index=True)
    st.subheader("Actual vs Forecast")
    st.plotly_chart(build_forecast_chart(chart_frame), width="stretch")
    st.caption("Shaded bands show conformal-style residual intervals derived from backtest error distributions by hour-of-day.")

    left, right = st.columns([1.1, 0.9])
    with left:
        historical_errors = historical.copy()
        if not historical_errors.empty:
            historical_errors["hour_of_day"] = historical_errors["ts"].dt.hour
            historical_errors["abs_pct_error"] = (
                (historical_errors["actual_demand_mwh"] - historical_errors["forecast_demand_mwh"]).abs()
                / historical_errors["actual_demand_mwh"].replace(0, pd.NA)
            ) * 100
            error_chart = (
                historical_errors.groupby("hour_of_day")["abs_pct_error"].mean().reset_index(name="mape")
            )
            figure = px.bar(error_chart, x="hour_of_day", y="mape", color="mape", color_continuous_scale="Sunset")
            figure.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=320, coloraxis_showscale=False)
            st.subheader("MAPE by Hour of Day")
            st.plotly_chart(figure, width="stretch")
    with right:
        importance = bundle["shap_importance"].head(8)
        if not importance.empty:
            fig = px.bar(
                importance.sort_values("mean_abs_shap"),
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                color="share_pct",
                color_continuous_scale="Tealgrn",
            )
            fig.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=320, coloraxis_showscale=False)
            st.subheader("Tree SHAP Demand Drivers")
            st.plotly_chart(fig, width="stretch")
            top_driver = importance.iloc[0]
            st.caption(
                f"Top driver: `{top_driver['feature']}` contributes "
                f"{top_driver['share_pct']:.1f}% of average absolute model impact."
            )

    backtest = bundle["forecast_backtest"]
    if not backtest.empty:
        st.subheader("Walk-Forward Backtest")
        backtest_summary = (
            backtest.groupby("window_end")["error_pct"]
            .mean()
            .reset_index(name="window_mape")
            .sort_values("window_end")
        )
        backtest_chart = px.line(
            backtest_summary,
            x="window_end",
            y="window_mape",
            markers=True,
        )
        backtest_chart.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=320)
        st.plotly_chart(backtest_chart, width="stretch")
        worst_window = backtest_summary.sort_values("window_mape", ascending=False).iloc[0]
        st.caption(
            f"Worst walk-forward window ended on {pd.Timestamp(worst_window['window_end']).strftime('%Y-%m-%d')} "
            f"with {worst_window['window_mape']:.2f}% MAPE."
        )

    export_frame = bundle["forecast"][bundle["forecast"]["is_future"]].sort_values("ts").head(24 * 30)
    csv_bytes = export_frame.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download 30-Day Forecast CSV",
        data=csv_bytes,
        file_name="forecast_30_day.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
