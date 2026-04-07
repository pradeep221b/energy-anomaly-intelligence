CREATE TABLE IF NOT EXISTS meter_readings_raw (
    ts TIMESTAMP,
    global_active_power DOUBLE,
    global_reactive_power DOUBLE,
    voltage DOUBLE,
    global_intensity DOUBLE,
    sub_metering_1 DOUBLE,
    sub_metering_2 DOUBLE,
    sub_metering_3 DOUBLE
);

CREATE OR REPLACE VIEW meter_hourly AS
SELECT
    DATE_TRUNC('hour', ts) AS hour,
    DAYOFWEEK(ts) AS day_of_week,
    HOUR(ts) AS hour_of_day,
    MONTH(ts) AS month,
    AVG(global_active_power) AS avg_active_power_kw,
    MAX(global_active_power) AS peak_active_power_kw,
    STDDEV(global_active_power) AS std_active_power,
    AVG(voltage) AS avg_voltage,
    SUM(sub_metering_1) / 1000 AS kitchen_kwh,
    SUM(sub_metering_2) / 1000 AS laundry_kwh,
    SUM(sub_metering_3) / 1000 AS hvac_kwh,
    COUNT(*) AS reading_count,
    60 - COUNT(*) AS missing_minutes
FROM meter_readings_raw
GROUP BY 1, 2, 3, 4;

CREATE TABLE IF NOT EXISTS eia_demand (
    ts TIMESTAMP,
    region VARCHAR,
    demand_mwh DOUBLE,
    forecast_mwh DOUBLE,
    net_generation_mwh DOUBLE,
    temperature_f DOUBLE,
    hdd DOUBLE,
    cdd DOUBLE
);

CREATE TABLE IF NOT EXISTS anomaly_scores (
    hour TIMESTAMP,
    anomaly_score DOUBLE,
    is_anomaly BOOLEAN,
    anomaly_type VARCHAR,
    zscore DOUBLE,
    percentile_rank DOUBLE,
    business_severity VARCHAR,
    recommended_action VARCHAR
);

CREATE TABLE IF NOT EXISTS forecast_results (
    ts TIMESTAMP,
    region VARCHAR,
    actual_demand_mwh DOUBLE,
    forecast_demand_mwh DOUBLE,
    lower_80 DOUBLE,
    upper_80 DOUBLE,
    lower_95 DOUBLE,
    upper_95 DOUBLE,
    is_future BOOLEAN,
    run_timestamp TIMESTAMP
);
