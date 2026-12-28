import numpy as np
import pandas as pd
import pytest

from eval.horizons import compare, surge, target
from eval.upstream_features import external


def panel():
    hours = pd.date_range("2023-01-01", periods=5, freq="h", name="time")
    index = pd.MultiIndex.from_product([["target"], hours], names=["station", "time"])
    data = pd.DataFrame({"PM2.5": [20, 21, 22, 23, 24], "wind_x": [1, 1, -1, 0, np.nan],
                         "wind_y": 0}, index=index)
    cities = pd.DataFrame({"east_PM25": [8, 9, 12, 99, 13],
                           "west_PM25": [80, 70, 90, 10, 200],
                           "east_PM10": [35, 44, 55, 60, 65],
                           "west_PM10": [120, 135, 88, 52, 72]}, index=hours)
    return data, cities


def signals(data, city):
    return external(data, city, {"target": (0., 0.)}, {"west": (-1., 0.), "east": (1., 0.)})


def test_city_features_follow_incoming_wind_and_use_prior_hour():
    data, city = panel()
    out = signals(data, city)
    np.testing.assert_allclose(out.external_pm25, [np.nan, 8, 70, np.nan, np.nan])
    assert out.external_change25.iloc[2] == -10
    assert out.external_gap.iloc[2] == 49
    city.iloc[2:] = 9999
    pd.testing.assert_frame_equal(out.iloc[:3], signals(data, city).iloc[:3])


def test_missing_selected_city_is_not_filled_from_downwind():
    data, city = panel()
    city.loc[city.index[0], "east_PM25"] = np.nan
    assert np.isnan(signals(data, city).external_pm25.iloc[1])


def test_reject_misaligned_cities():
    data, city = panel()
    with pytest.raises(ValueError, match="aligned"):
        signals(data, city.iloc[1:])


def test_surge_requires_threshold_rise_and_known_label():
    x = pd.DataFrame({"lag_0": [140, 141, 240, 0, 150]})
    truth = surge(x, pd.Series([240, 240, 400, 239, np.nan]))
    np.testing.assert_allclose(truth, [1, 0, 0, 0, np.nan])


def test_matched_levels_use_target_timestamp_and_check_labels():
    data, _ = panel()
    frames = {}
    for h in (1, 3):
        y = target(data, data, h)
        frames[h] = pd.DataFrame(dict(y=y, persistence=data["PM2.5"], forecast=y)).dropna()
    assert compare(frames, 1)["persistence"]["n"] == 2
    assert compare(frames, 3)["persistence"]["mae"] == 3
    frames[3].iloc[0, 0] = 321
    with pytest.raises(AssertionError, match="alignment"):
        compare(frames, 1)
