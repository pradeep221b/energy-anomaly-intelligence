from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_pages_render_from_cached_artifacts(app_artifact_workspace: Path) -> None:
    app_paths = [
        Path("app/streamlit_app.py"),
        Path("app/pages/1_grid_overview.py"),
        Path("app/pages/2_anomaly_explorer.py"),
        Path("app/pages/3_demand_forecast.py"),
        Path("app/pages/4_meter_deep_dive.py"),
    ]

    for app_path in app_paths:
        test_app = AppTest.from_file(str(app_path))
        test_app.run(timeout=20)
        assert not test_app.exception
