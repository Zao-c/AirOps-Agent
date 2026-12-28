import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from eval.quarterly_surge import calibrate, forecasts, no_positive_control, split


def test_calibration_and_fit_only_use_mature_labels():
    t = pd.date_range("2017-06-01", "2018-01-02", freq="h")
    boundary = pd.Timestamp("2018-01-01")
    train, cal, dates = split(t, boundary, 6)
    assert t[train].max() + pd.Timedelta(hours=6) < t[cal].min()
    assert t[cal].max() + pd.Timedelta(hours=6) == boundary - pd.Timedelta(hours=1)
    assert dates["start"] == "2017-10-03 00:00:00"
    assert not (cal & train).any()


def test_missing_months_do_not_count_as_calibration_hours():
    t = pd.date_range("2016-01-01", "2017-02-28 17:00", freq="h")
    _, _, dates = split(t, pd.Timestamp("2018-01-01"), 6)
    assert dates["end_exclusive"] == "2017-03-01 00:00:00"
    assert dates["start"] == "2016-12-01 00:00:00"
    with pytest.raises(ValueError):
        split(t, pd.Timestamp("2015-01-01"), 6)


def test_calibration_without_positives_respects_ties():
    result = calibrate(np.zeros(4, dtype=bool), np.array([.1, .2, .8, .8]), .25)
    assert result["no_positives"] and result["budget"] == 1
    assert result["fp"] == 0 and result["cut"] > .8


def test_unavailable_labels_cannot_change_forecasts():
    t = pd.date_range("2017-01-01", "2018-03-31", freq="h")
    idx = pd.MultiIndex.from_product([["a"], t], names=["station", "time"])
    x = pd.DataFrame({"x": np.arange(len(t)) % 11}, index=idx)
    labels = (x.x > 8).to_numpy()
    model = DecisionTreeClassifier(max_depth=2, random_state=42).fit(x.to_numpy(), labels)
    periods = pd.period_range("2018Q1", "2018Q1", freq="Q")
    a, _ = forecasts(x, labels, periods, model, .5, .01, 6)
    labels[t >= pd.Timestamp("2017-12-31 18:00")] = ~labels[t >= pd.Timestamp("2017-12-31 18:00")]
    b, _ = forecasts(x, labels, periods, model, .5, .01, 6)
    pd.testing.assert_frame_equal(a, b)


def test_no_positives_uses_original_cutoff_only_in_affected_fold():
    idx = pd.MultiIndex.from_product([["a"], pd.to_datetime(["2018-09-30", "2018-10-01"])],
                                    names=["station", "time"])
    flags = pd.DataFrame({"expanded_calibrated": [True, True], "expanded": [False, False]}, index=idx)
    quarters = {q: {"policy": {"expanded": {"no_positives": q == "2018Q4"}}}
                for q in ("2018Q3", "2018Q4")}
    assert no_positive_control(flags, quarters, "expanded").tolist() == [True, False]
