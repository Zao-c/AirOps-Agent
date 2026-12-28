import numpy as np
import pandas as pd
import pytest

from eval.bj2018 import observations, SITES
from eval.history_fallback import dispatch, explain, fallback, with_cuts
from eval.event_alerts import evaluate_events
from eval.run_round8 import inputs
from eval.run_round3_beijing import WEATHER, GASES_AND_PM


def keys(n=240):
    return pd.MultiIndex.from_product([["A"], pd.date_range("2021-01-01", periods=n, freq="h")],
                                      names=["station", "time"])


def test_exact_alias_and_reject_mixed_columns():
    def record(names):
        return list(observations(("date,hour,type," + names + "\n20210101,0,PM2.5,2,3\n")
                                 .encode(), "20210101"))[0]
    assert record("怀柔新城,怀柔镇")[2+list(SITES).index("怀柔")] == "3"
    with pytest.raises(ValueError):
        record("怀柔,怀柔镇")
    with pytest.raises(ValueError):
        record("怀柔新城,昌平南邵")


def test_three_hour_availability_does_not_consult_target():
    index = keys(12)
    panel = pd.DataFrame(1., index=index, columns=["PM2.5", *WEATHER, *GASES_AND_PM])
    panel.loc[index[[1, 10]], "PM2.5"] = np.nan
    design, truth = inputs(panel, {"A": {"A": 1}}, ["lag_2", "lag_1", "lag_0"], 3)
    assert design.index[0] == index[4] and pd.isna(truth.iloc[0])
    assert index[11] not in design.index


def test_no_fallback_for_low_score_or_missing_future_label():
    idx = keys(3)
    short = pd.DataFrame(dict(prob=.9, truth=1., hours=3), index=idx)
    long = pd.DataFrame(dict(prob=.01, truth=np.nan, hours=24), index=idx[1:])
    result = fallback(long, short)
    assert result.hours.tolist() == [3, 24, 24]
    assert result.truth.isna().sum() == 2


def test_shared_budget_orders_by_margin():
    idx = keys()
    frame = pd.DataFrame(dict(prob=.01, truth=0.), index=idx)
    frame.iloc[-1, 0] = .95
    other = frame.iloc[[-1]].rename(index={"A": "B"}, level="station")
    other["prob"] = .8
    def attach(data, cut, hours):
        return with_cuts(data, {1: {"cuts": {"capped": cut}}}, hours)
    combined = fallback(attach(frame, .9, 24), attach(other, .5, 3))
    decisions, audit = dispatch(combined)
    assert audit["2021Q1"] == dict(fp=1, cap=1, suppressed=1)
    assert decisions.issued.loc["B"].all()


def test_attribute_multiple_opportunities_to_single_event():
    idx = keys(8)
    pm = pd.Series([50.] * 6 + [255., 260.], index=idx)
    windows = {}
    evaluate_events(pm, pd.Series(False, index=idx), surge_windows=windows)
    frame = pd.DataFrame(dict(prob=[.1, .9], cut=.5, issued=False, hours=3), index=idx[:2])
    for expected, block in [("budget", frame), ("below_cut", frame.iloc[:1]),
                            ("no_history", frame.iloc[:0]), ("hit", frame.assign(issued=True))]:
        counts, records = explain(block, windows, pm)
        assert counts == {expected: 1} and records[0]["opportunities"] == 2
