from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import DB_PATH, MODELS_DIR, PROCESSED_DIR


SEVERITY_ORDER = ["critical", "high", "medium", "low"]
SEVERITY_COLORS = {
    "critical": "#9b2226",
    "high": "#ca6702",
    "medium": "#ee9b00",
    "low": "#94d2bd",
    "normal": "#6c757d",
}


def configure_page(title: str) -> None:
    st.set_page_config(page_title=title, layout="wide", initial_sidebar_state="expanded")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
        .hero-card {
            background: linear-gradient(120deg, #0b1f33, #123b5d);
            color: white;
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _safe_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=columns or [])


def _safe_joblib(path: Path) -> dict[str, object]:
    if path.exists():
        return joblib.load(path)
    return {}


@st.cache_data(show_spinner=False)
def load_data_bundle() -> dict[str, object]:
    hourly = _safe_parquet(PROCESSED_DIR / "meter_hourly.parquet")
    anomalies = _safe_parquet(PROCESSED_DIR / "anomaly_labels.parquet")
    portfolio_hourly = _safe_parquet(PROCESSED_DIR / "meter_hourly_portfolio.parquet")
    portfolio_anomalies = _safe_parquet(PROCESSED_DIR / "anomaly_labels_portfolio.parquet")
    portfolio_profiles = _safe_parquet(PROCESSED_DIR / "household_profile_summary.parquet")
    eia = _safe_parquet(PROCESSED_DIR / "eia_demand_clean.parquet")
    forecast = _safe_parquet(PROCESSED_DIR / "forecast_results.parquet")
    feature_importance = _safe_parquet(PROCESSED_DIR / "forecast_feature_importance.parquet")
    shap_importance = _safe_parquet(PROCESSED_DIR / "forecast_shap_importance.parquet")
    forecast_backtest = _safe_parquet(PROCESSED_DIR / "forecast_backtest.parquet")
    forecast_model = _safe_joblib(MODELS_DIR / "xgb_demand_forecast_v1.pkl")

    for frame, column in (
        (hourly, "hour"),
        (anomalies, "hour"),
        (portfolio_hourly, "hour"),
        (portfolio_anomalies, "hour"),
        (eia, "ts"),
        (forecast, "ts"),
        (forecast_backtest, "timestamp"),
        (forecast_backtest, "window_end"),
    ):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column])

    return {
        "hourly": hourly,
        "anomalies": anomalies,
        "portfolio_hourly": portfolio_hourly,
        "portfolio_anomalies": portfolio_anomalies,
        "portfolio_profiles": portfolio_profiles,
        "eia": eia,
        "forecast": forecast,
        "feature_importance": feature_importance,
        "shap_importance": shap_importance,
        "forecast_backtest": forecast_backtest,
        "forecast_metrics": forecast_model.get("metrics", {}),
        "db_exists": DB_PATH.exists(),
    }


def render_sidebar_filters(bundle: dict[str, object], key_prefix: str = "global") -> dict[str, object]:
    hourly = bundle["hourly"]
    anomalies = bundle["anomalies"]

    if hourly.empty:
        return {"start": None, "end": None, "severity": SEVERITY_ORDER}

    min_date = hourly["hour"].min().date()
    max_date = hourly["hour"].max().date()
    default_start = max(min_date, max_date - pd.Timedelta(days=30))

    st.sidebar.header("Filters")
    start, end = st.sidebar.date_input(
        "Date range",
        value=(default_start, max_date),
        min_value=min_date,
        max_value=max_date,
        key=f"{key_prefix}_date_range",
    )
    severities = (
        [item for item in SEVERITY_ORDER if item in anomalies.get("business_severity", pd.Series(dtype=str)).unique()]
        if not anomalies.empty
        else SEVERITY_ORDER
    )
    selected_severities = st.sidebar.multiselect(
        "Severity",
        options=severities or SEVERITY_ORDER,
        default=severities or SEVERITY_ORDER,
        key=f"{key_prefix}_severity",
    )
    return {"start": pd.Timestamp(start), "end": pd.Timestamp(end), "severity": selected_severities}


def filter_frame(df: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None, ts_col: str) -> pd.DataFrame:
    if df.empty or start is None or end is None:
        return df
    mask = df[ts_col].between(start, end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    return df.loc[mask].copy()


def apply_filters(bundle: dict[str, object], filters: dict[str, object]) -> dict[str, pd.DataFrame]:
    hourly = filter_frame(bundle["hourly"], filters["start"], filters["end"], "hour")
    anomalies = filter_frame(bundle["anomalies"], filters["start"], filters["end"], "hour")
    eia = filter_frame(bundle["eia"], filters["start"], filters["end"], "ts")
    forecast = filter_frame(bundle["forecast"], filters["start"], filters["end"], "ts")
    if not anomalies.empty and filters["severity"]:
        anomalies = anomalies[anomalies["business_severity"].isin(filters["severity"])]
    return {"hourly": hourly, "anomalies": anomalies, "eia": eia, "forecast": forecast}


def metric_card(label: str, value: str, delta: str | None = None) -> None:
    st.metric(label=label, value=value, delta=delta)


def build_heatmap(hourly_df: pd.DataFrame) -> go.Figure:
    frame = hourly_df.copy()
    frame["date"] = frame["hour"].dt.date
    pivot = frame.pivot_table(
        index="hour_of_day",
        columns="date",
        values="avg_active_power_kw",
        aggfunc="mean",
    )
    figure = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels={"x": "Date", "y": "Hour of Day", "color": "kW"},
    )
    figure.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=420)
    return figure


def build_anomaly_timeline(hourly_df: pd.DataFrame, anomalies_df: pd.DataFrame, value_col: str = "avg_active_power_kw") -> go.Figure:
    figure = go.Figure()
    if not hourly_df.empty:
        figure.add_trace(
            go.Scatter(
                x=hourly_df["hour"],
                y=hourly_df[value_col],
                mode="lines",
                name="Load",
                line=dict(color="#0a9396", width=2),
            )
        )

    confirmed = anomalies_df[anomalies_df.get("is_anomaly", False)] if not anomalies_df.empty else anomalies_df
    if not confirmed.empty:
        if value_col in confirmed.columns:
            merged = confirmed.copy()
        else:
            merged = confirmed.merge(hourly_df[["hour", value_col]], on="hour", how="left")
        figure.add_trace(
            go.Scatter(
                x=merged["hour"],
                y=merged[value_col],
                mode="markers",
                name="Anomaly",
                marker=dict(
                    color=merged["business_severity"].map(SEVERITY_COLORS).fillna("#ca6702"),
                    size=9,
                    line=dict(color="white", width=0.5),
                ),
                customdata=merged[["anomaly_type", "business_severity", "zscore"]],
                hovertemplate="%{x}<br>%{customdata[0]}<br>%{customdata[1]}<br>z=%{customdata[2]:.2f}<extra></extra>",
            )
        )

    figure.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=360, legend=dict(orientation="h"))
    return figure


def build_forecast_chart(forecast_df: pd.DataFrame) -> go.Figure:
    frame = forecast_df.sort_values("ts").copy()
    figure = go.Figure()

    historical = frame[~frame["is_future"]]
    future = frame[frame["is_future"]]

    if not historical.empty:
        figure.add_trace(
            go.Scatter(
                x=historical["ts"],
                y=historical["actual_demand_mwh"],
                mode="lines",
                name="Actual",
                line=dict(color="#005f73", width=2),
            )
        )
        figure.add_trace(
            go.Scatter(
                x=historical["ts"],
                y=historical["forecast_demand_mwh"],
                mode="lines",
                name="Historical Forecast",
                line=dict(color="#0a9396", width=2, dash="dot"),
            )
        )

    if not future.empty:
        figure.add_trace(
            go.Scatter(
                x=future["ts"],
                y=future["upper_95"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=future["ts"],
                y=future["lower_95"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(10, 147, 150, 0.12)",
                line=dict(width=0),
                name="95% Interval",
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=future["ts"],
                y=future["forecast_demand_mwh"],
                mode="lines",
                name="Future Forecast",
                line=dict(color="#ee9b00", width=3, dash="dot"),
            )
        )

    figure.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=420, legend=dict(orientation="h"))
    return figure


def build_stacked_area(hourly_df: pd.DataFrame) -> go.Figure:
    melted = hourly_df.melt(
        id_vars=["hour"],
        value_vars=["kitchen_kwh", "laundry_kwh", "hvac_kwh", "other_kwh"],
        var_name="segment",
        value_name="kwh",
    )
    figure = px.area(
        melted,
        x="hour",
        y="kwh",
        color="segment",
        color_discrete_map={
            "kitchen_kwh": "#0a9396",
            "laundry_kwh": "#94d2bd",
            "hvac_kwh": "#ee9b00",
            "other_kwh": "#ae2012",
        },
    )
    figure.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=380)
    return figure


def empty_state() -> None:
    st.info(
        "No processed artifacts are available yet. Run the CLI pipeline first: "
        "`python -m src.ingest`, `python -m src.preprocess`, "
        "`python -m src.anomaly_detector --train`, and `python -m src.demand_forecaster --train`."
    )
