import numpy as np
import pandas as pd
import pytest

from eval.transport import regime, stratify, transport

SITES = {"central": (116., 40.), "east": (116.3, 40.), "west": (115.7, 40.)}


def panel():
    times = pd.date_range("2021-03-01", periods=3, freq="h")
    index = pd.MultiIndex.from_product([list(SITES), times], names=["station", "time"])
    data = pd.DataFrame({"PM2.5": [3, 4, 5, 30, 36, 999, 60, 52, 1],
                         "wind_x": 1., "wind_y": 0.}, index=index)
    data["PM10"] = 2 * data["PM2.5"]
    return data


def test_direction_and_past():
    data = panel()
    inflow = transport(data, 6, SITES).loc["central"]
    assert np.isnan(inflow.inflow_pm25.iloc[0])
    assert inflow.inflow_pm25.iloc[2] == 36
    assert inflow.inflow_change.iloc[2] == 6
    assert inflow.inflow_coarse.iloc[2] == 36
    data["wind_x"] = -1.
    assert transport(data, 6, SITES).loc["central"].inflow_pm25.iloc[2] == 52


def test_no_future_access():
    data = panel()
    changed = data.copy()
    changed.loc[changed.index.get_level_values("time").hour >= 1, ["PM10", "PM2.5"]] = 5000
    pd.testing.assert_frame_equal(transport(data, 6, SITES).groupby(level=0).head(2),
                                  transport(changed, 6, SITES).groupby(level=0).head(2))


def test_calm_missing_and_grid():
    data = panel()
    for wind in (0., np.nan):
        data["wind_x"] = wind
        out = transport(data, 6, SITES)
        assert out.inflow_weight.eq(0).all() and out.inflow_pm25.isna().all()
    with pytest.raises(ValueError):
        transport(data[data.index.get_level_values("time").hour != 1], 6, SITES)


def test_regime_and_day_denominators():
    assert regime(250, 500) == "dust_proxy"
    assert regime(251, 500) == "ordinary_proxy"
    assert regime(250, np.nan) == regime(250, 0) == "unknown"
    data = panel()
    records = [dict(station=s, onset="2021-03-01 00:00:00", pm=250, reason=r)
               for s, r in zip(SITES, ["hit", "below_cut", "no_history"])]
    data.loc[:, "PM10"] = 600
    groups = stratify(records, data)
    assert groups["all"] == groups["dust_proxy"]
    assert groups["all"]["days"] == groups["all"]["hit_days"] == 1
    assert groups["all"]["covered"] == 2
    assert groups["all"]["events"] == 3
