import numpy as np
import pandas as pd
import pytest

from eval.seasonal_budget import allowance, apply_plan, lock, online


def fixture(days=10, stations=2):
    idx = pd.MultiIndex.from_product([list(range(stations)), pd.date_range(
        "2018-01-01", periods=days * 24, freq="h")], names=["station", "time"])
    return pd.DataFrame({"truth": 0., "prob": .1}, index=idx)


def test_minimum_distinct_days_and_no_immature_labels():
    data = fixture()
    data.iloc[:30, 0] = 1
    p = lock(data, pd.Timestamp("2019-01-01"), .2)
    assert p[1]["positives"] == 30 and not p[1]["eligible"]
    assert p[1]["cuts"]["minimum"] == .2
    data.iloc[:120, 0] = 1
    assert lock(data, pd.Timestamp("2019-01-01"), .2)[1]["eligible"]
    early = lock(data, pd.Timestamp("2018-01-01 12:00"), .2)
    assert early[1]["n"] == 12 and early[1]["positives"] == 6
    assert early[2]["cuts"]["capped"] == .2


def test_first_token_and_ordering():
    d = fixture()
    assert allowance(179) == 0 and allowance(180) == 1
    d.iloc[240:, 1] = .8
    flags = online(d, .05)
    assert flags.sum() == 2
    assert flags[flags].index[0] == (1, pd.Timestamp("2018-01-05 00:00"))
    assert flags.equals(online(d.sample(frac=1, random_state=5), .05).reindex(d.index))


def test_feedback_is_strictly_delayed_and_missing_never_refunds():
    d = fixture(stations=1)
    d.iloc[186, 0] = 1
    flags = online(d, .05)
    assert np.flatnonzero(flags).tolist() == [186, 193]
    d.iloc[186, 0] = np.nan
    assert np.flatnonzero(online(d, .05)).tolist() == [186]


def test_quarter_reset_and_fp_bound():
    data = fixture()
    later = data.copy()
    later.index = later.index.set_levels(later.index.levels[1] + pd.Timedelta(days=90), level=1)
    joined = pd.concat([data, later])
    with pytest.raises(ValueError):
        online(joined, .01)
    flags, summary = apply_plan(joined, lock(data, pd.Timestamp("2019-01-01"), .01))
    assert flags.online.sum() == 4 and len(summary) == 2
    assert all(v["fp"]["online"] <= v["budget"] for v in summary.values())
