import numpy as np
import pandas as pd
import pytest

from eval.event_alerts import evaluate_events


def station(values, decisions, name="a"):
    keys = pd.MultiIndex.from_product(
        [[name], pd.date_range("2017-01-01", periods=len(values), freq="h")],
        names=["station", "time"],
    )
    return pd.Series(values, index=keys), pd.Series(
        list(decisions.values()), index=keys[list(decisions)], dtype="boolean")


def test_first_alarm_relative_to_onset_not_forecast_horizon():
    pm, a = station([90] * 4 + [241] * 6, {1: True, 2: True, 3: True})
    scores = evaluate_events(pm, a)
    for key in ("crossing", "surge"):
        out = scores[key]
        assert out["lead_histogram"] == {3: 1}
        assert out["duplicates"] == 2
        assert out["events"] == out["hits"] == 1
        assert out["lead_hours_median"] == 3


def test_no_charge_or_credit_across_missing_hour():
    pm, a = station([100, 100, np.nan, 100, 100, 100, 240], {0: True})
    scores = evaluate_events(pm, a)
    out = scores["crossing"]
    assert out["events"] == out["missed"] == out["uncovered"] == 1
    assert not out["hits"] and not out["false_alerts"]
    assert scores["audit"]["excluded_alarms"] == 1
    assert evaluate_events(pm.dropna(), a) == scores


def test_first_hour_high_after_gap_is_censored():
    pm, a = station([300, 260, np.nan, 260, 250, 100, 270], {0: True})
    d = evaluate_events(pm, a)
    assert d["crossing"]["events"] == 1
    assert d["audit"]["uncertain_starts"] == 2


def test_rebound_does_not_match_earlier_alert():
    pm, a = station([100, 300, 300, 100, 100, 100, 280], {0: True})
    out = evaluate_events(pm, a)["crossing"]
    assert out["events"] == 2
    assert out["false_alerts"] == 1
    assert out["hits"] == 0


def test_joint_alarms_by_station_exclude_unchanged_and_split_false_runs():
    pm, a = station([120] * 9 + [240], {0: True, 1: True, 2: False, 3: True})
    pm2, b = station([220] * 9 + [240], {0: True, 1: False, 2: True, 3: True}, "b")
    scores = evaluate_events(pd.concat([pm, pm2]), pd.concat([a, b]))
    assert scores["crossing"]["hits"] == 2
    assert scores["crossing"]["false_runs"] == 3
    assert scores["surge"]["events"] == scores["surge"]["hits"] == 1
    assert scores["surge"]["false_alerts"] == 5


def test_covered_miss_differs_from_unavailable_forecast():
    pm, a = station([140] * 6 + [240], {0: False})
    scored = evaluate_events(pm, a)["surge"]
    assert scored["missed"] == scored["covered"] == 1
    assert scored["uncovered"] == 0
    unscored = evaluate_events(pm, a.iloc[:0])["surge"]
    assert unscored["uncovered"] == 1
    assert unscored["lead_hours_median"] is None


def test_reject_duplicate_and_fractional_timestamps():
    pm, a = station([140] * 6 + [240], {0: True})
    with pytest.raises(ValueError):
        evaluate_events(pm, pd.concat([a, a]))
    pm.loc[("a", pd.Timestamp("2017-01-01 05:30"))] = 100
    with pytest.raises(ValueError):
        evaluate_events(pm, a)
