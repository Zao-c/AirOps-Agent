"""Public numerical counterexamples for forecast evaluation and time splits."""
import numpy as np
import pandas as pd
import pytest

from backend.models.features import FEATURES
from backend.models.training import training_rows
from eval.run_eval import Case, score_forecast, forecast_totals
from eval.run_rolling_backtest import score, summarize, interval_metrics, calibration_outcomes


def test_december_false_alarm_denominator_is_actual_negative_windows():
    case = Case("normal", "郑州", "2024-12-16T08:00:00", 48, 2024)
    times = pd.date_range("2024-12-16T09:00:00", periods=48, freq="h")
    labels = np.r_[np.full(24, 50.), np.full(24, 100.)]
    labels[:4] = np.nan
    actual = pd.Series(labels, index=pd.MultiIndex.from_product([["郑州"], times], names=["city", "timestamp"]))
    result = score_forecast(case, actual, times, np.full(48, 100.))
    assert result[1:] == (1, 1, 2)
    assert len(result[0]) == 44
    assert forecast_totals([{"baseline": result}], "baseline")[1:] == ("1/1（100.0%）", 44, 2, "1/2")
    actual.iloc[4] = np.nan
    assert score_forecast(case, actual, times, np.full(48, 100.))[1:] == (0, 0, 1)


def test_rolling_interval_and_paired_calibration_outcomes():
    times = pd.date_range("2024-12-16T09:00:00", periods=24, freq="h")
    actual = np.full(24, 80.)
    actual[0] = np.nan
    def prediction(value):
        return score({"timestamps": times, "values": [value] * 24,
                      "lower": [value - 10] * 24, "upper": [value + 10] * 24}, times, actual)
    raw, better, worse = prediction(60), prediction(75), prediction(50)
    rows = [{"raw": raw, "agent": final, "reflection": {"calibration_applied": True}}
            for final in (better, worse, raw)]
    assert interval_metrics(rows, "agent") == (69, 1 / 3, 20)
    assert calibration_outcomes(rows, "agent") == {
        "applied": 3, "scored": 3, "improved": 1, "worsened": 1, "tied": 1}
    assert summarize(rows, "agent")[-1] == 0  # actual concentration exceeds threshold


def test_training_rows_exclude_labels_at_or_after_split():
    class Store:
        cities = ("A", "B")
        pm25 = np.arange(80, dtype=float).reshape(40, 2)
        def features(self, issues, cities, leads, observations):
            assert np.all(issues + leads < 30)
            values = np.zeros((len(issues), len(FEATURES)), dtype=np.float32)
            values[:, 0] = issues
            values[:, 1] = cities
            return values
    store = Store()
    x, y, leads = training_rows(store, 23, 30, np.array([1, 3, 6]), 1, store.pm25)
    issue, city = x[:, 0].astype(int), x[:, 1].astype(int)
    assert set(issue + leads) == set(range(24, 30))
    assert len(y) == 22
    np.testing.assert_array_equal(y, store.pm25[issue + leads, city])


@pytest.mark.parametrize("bad", [float("inf"), -1.0])
def test_december_invalid_prediction_cannot_enter_metrics(bad):
    case = Case("normal", "郑州", "2024-12-16T08:00:00", 24, 2024)
    times = pd.date_range("2024-12-16T09:00:00", periods=24, freq="h")
    actual = pd.Series(50., index=pd.MultiIndex.from_product([["郑州"], times], names=["city", "timestamp"]))
    values = np.full(24, 50.)
    values[0] = bad
    with pytest.raises(ValueError, match="预测时轴"):
        score_forecast(case, actual, times, values)
