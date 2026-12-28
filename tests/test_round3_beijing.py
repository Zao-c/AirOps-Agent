import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")


def test_join_keeps_missing_weather_and_ignores_future():
    from eval.run_round3_beijing import GASES_AND_PM, WEATHER, design, rows

    times = pd.date_range("2015-01-01", periods=40, freq="h")
    index = pd.MultiIndex.from_product([["s"], times], names=["station", "time"])
    panel = pd.DataFrame(1.0, index=index, columns=["PM2.5"] + WEATHER + GASES_AND_PM)
    panel["wd"] = "NE"
    panel.loc[("s", times[23]), "TEMP"] = np.nan
    first, target = design(panel)
    pd.testing.assert_series_equal(target, rows(panel).target)
    assert np.isnan(first.iloc[0].TEMP)
    panel.loc[("s", times[29]), ["TEMP", "CO", "PM2.5"]] = 999
    updated, changed = design(panel)
    pd.testing.assert_series_equal(first.iloc[0], updated.iloc[0])
    assert changed.iloc[0] == 999 and target.iloc[0] == 1


def test_validation_guards_before_peak_ranking():
    from eval.run_round3_beijing import choose

    scores = {
        "hist_gb": dict(mae=5, high_mae=10, f1=0.5),
        "worse_f1": dict(mae=4, high_mae=7, f1=0.4),
        "worse_mae": dict(mae=6, high_mae=8, f1=0.6),
    }
    assert choose(scores) == "hist_gb"
    scores["both"] = dict(mae=5, high_mae=9, f1=0.6)
    assert choose(scores) == "both"
