import numpy as np
import pandas as pd
import pytest

from eval.gap_policy import route
from eval.run_gap_policy import windows, score
from eval.run_round5_beijing import events, thresholds, rank_audit


def test_retrospective_comparison_never_splits_tied_scores():
    labels = np.array([True, True, False, False])
    r = rank_audit(labels, np.array([.9, .8, .8, .8]), 1)
    assert (r["tp"], r["fp"]) == (1, 0)


def test_crossing_and_surge_boundaries():
    e = events(np.array([240, 240, 340, 239]), np.array([140, 141, 240, 0]), 240)
    assert e["crossing"].tolist() == [True, True, False, False]
    assert e["surge"].tolist() == [True, False, False, False]


def test_equal_probability_ties_respect_budget():
    labels = np.array([True, True, False, False])
    r = thresholds(labels, {"classifier": np.array([.9, .8, .8, .8])},
                   np.array([True, False, True, False]))
    assert r["budget"] == 1
    assert r["validation"]["classifier"]["fp"] == 0
    assert r["validation"]["classifier"]["tp"] == 1


def test_missing_is_not_a_negative_prediction():
    h = pd.DataFrame(np.full((5, 24), 245.))
    h.iloc[1, 0] = np.nan
    h.iloc[2, -1] = np.nan
    h.iloc[3, -2:] = np.nan
    h.iloc[4, -1] = -1
    def model(x):
        assert x.shape == (1, 24)
        return np.array([210.])
    d = route(h, model, 216, 240)
    assert d.source.tolist() == ["model", "current", "missing", "missing", "missing"]
    assert d.alert.isna().sum() == 3
    d = route(h, model, 216, 240, allow_previous=True)
    assert d.source.tolist() == ["model", "current", "previous", "missing", "previous"]
    assert score(pd.Series([300, 240, 235, 241, 270]), d.alert) == dict(
        n=4, high=3, tp=2, fp=1, fn=1, uncovered_high=1)


def test_station_isolation_and_no_post_issue_reading():
    idx = pd.MultiIndex.from_product([["a", "b"], pd.date_range("2021", periods=31, freq="h")],
                                      names=["station", "time"])
    pm = pd.Series(np.arange(62), index=idx)
    w = windows(pm)
    assert w.iloc[31].isna().all()
    assert w.iloc[29].tolist() == list(range(24))
    pm.iloc[24:] = 999
    assert windows(pm).iloc[29].equals(w.iloc[29])
    with pytest.raises(ValueError):
        windows(pm.drop(pm.index[5]))
