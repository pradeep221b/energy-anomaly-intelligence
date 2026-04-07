from __future__ import annotations

import pandas as pd

from src.simulate_households import HOUSEHOLD_PROFILES, build_portfolio


def test_build_portfolio_adds_household_ids_and_scales(synthetic_hourly_frame: pd.DataFrame) -> None:
    portfolio = build_portfolio(synthetic_hourly_frame, seed=7)

    assert set(portfolio["household_id"].unique()) == set(HOUSEHOLD_PROFILES)
    assert len(portfolio) == len(synthetic_hourly_frame) * len(HOUSEHOLD_PROFILES)
    house_c = portfolio[portfolio["household_id"] == "house_C"]
    house_b = portfolio[portfolio["household_id"] == "house_B"]
    assert house_c["avg_active_power_kw"].mean() > house_b["avg_active_power_kw"].mean()
