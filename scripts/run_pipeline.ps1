param(
    [string]$UciPath = "data/raw/household_power.txt",
    [string]$Region = "PJM",
    [int]$HorizonHours = 720,
    [switch]$GenerateReadmeAssets
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Expected .venv\\Scripts\\python.exe. Create the virtual environment and install requirements first."
}

Write-Host "Running ingest..."
.\.venv\Scripts\python -m src.ingest --uci-path $UciPath --region $Region

Write-Host "Running preprocess..."
.\.venv\Scripts\python -m src.preprocess

Write-Host "Training anomaly detector..."
.\.venv\Scripts\python -m src.anomaly_detector --train

Write-Host "Training demand forecaster..."
.\.venv\Scripts\python -m src.demand_forecaster --train --horizon-hours $HorizonHours

Write-Host "Generating simulated portfolio..."
.\.venv\Scripts\python -m src.simulate_households

Write-Host "Scoring portfolio anomalies..."
.\.venv\Scripts\python -m src.anomaly_detector --train `
    --input-path data/processed/meter_hourly_portfolio.parquet `
    --output-path data/processed/anomaly_labels_portfolio.parquet `
    --model-path models/isolation_forest_portfolio_v1.pkl `
    --table-name anomaly_scores_portfolio

if ($GenerateReadmeAssets) {
    Write-Host "Generating README visual assets..."
    .\scripts\generate_readme_assets.ps1
}

Write-Host "Pipeline complete."
