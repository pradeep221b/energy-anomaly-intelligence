$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Expected .venv\\Scripts\\python.exe. Create the virtual environment and install requirements first."
}

$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $projectRoot
try {
    $env:PROJECT_ROOT = [string]$projectRoot
    Get-Content -LiteralPath "scripts/generate_readme_assets.py" -Raw | .\.venv\Scripts\python -
}
finally {
    Remove-Item Env:PROJECT_ROOT -ErrorAction SilentlyContinue
    Pop-Location
}
