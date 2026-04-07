CREATE OR REPLACE VIEW meter_daily AS
SELECT
    DATE(hour) AS day,
    AVG(avg_active_power_kw) AS avg_active_power_kw,
    MAX(peak_active_power_kw) AS peak_active_power_kw,
    SUM(kitchen_kwh) AS kitchen_kwh,
    SUM(laundry_kwh) AS laundry_kwh,
    SUM(hvac_kwh) AS hvac_kwh,
    SUM(missing_minutes) AS missing_minutes
FROM meter_hourly
GROUP BY 1;

CREATE OR REPLACE VIEW anomaly_severity_counts AS
SELECT
    business_severity,
    COUNT(*) AS anomaly_count
FROM anomaly_scores
WHERE is_anomaly
GROUP BY 1;

CREATE OR REPLACE VIEW dashboard_kpis AS
SELECT
    COUNT(*) FILTER (WHERE is_anomaly) AS total_anomalies,
    AVG(CASE WHEN is_anomaly THEN zscore END) AS avg_confirmed_zscore,
    AVG(1 - missing_minutes / 60.0) AS avg_hourly_completeness
FROM meter_hourly
LEFT JOIN anomaly_scores ON meter_hourly.hour = anomaly_scores.hour;

CREATE OR REPLACE VIEW forecast_error_hourly AS
SELECT
    EXTRACT('hour' FROM ts) AS hour_of_day,
    AVG(ABS(actual_demand_mwh - forecast_demand_mwh)) AS mae,
    AVG(
        CASE
            WHEN actual_demand_mwh IS NULL OR actual_demand_mwh = 0 THEN NULL
            ELSE ABS(actual_demand_mwh - forecast_demand_mwh) / actual_demand_mwh
        END
    ) * 100 AS mape
FROM forecast_results
WHERE is_future = FALSE
GROUP BY 1;
