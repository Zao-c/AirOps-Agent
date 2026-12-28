import pandas as pd
import pytest

from eval.fetch_overlap import START, URL, daily
from eval.source_drift import alignment, paired, replace, drift


def test_exact_365_day_holdout():
    files = list(daily(START))
    assert len(files) == 730
    assert files[0] == "beijing_all_20160301.csv"
    assert files[-1] == "beijing_extra_20170228.csv"
    assert "end_date=2017-02-28" in URL


def test_intersection_preserves_reference_and_rejects_misalignment():
    a = pd.DataFrame({"lag_0": [100, 100, 240, 5], "TEMP": [2., 4., 1., 0.]})
    b = pd.DataFrame({"lag_0": [239, 240, 40], "TEMP": [1., 2., 4.]})
    idx = paired(a, b, 240)
    assert list(idx) == [0]
    mixed = replace(a.loc[idx], b.loc[idx], ["TEMP"])
    assert mixed.loc[0].tolist() == [100., 1.]
    assert a.TEMP.iloc[0] == 2
    with pytest.raises(ValueError):
        replace(a, b, ["TEMP"])


def test_lag_audit_does_not_shift_across_stations():
    idx = pd.MultiIndex.from_product([["A","B"], range(3)], names=["station", "time"])
    a = pd.Series([1.,2.,3.,100.,101.,102.], index=idx)
    result = alignment(a, a)
    assert result["0"]["exact"] == 1
    assert result["1"]["n"] == 4 and result["1"]["mae"] == 1
    d = drift(a.to_frame("pm"), (a+1).to_frame("pm"))
    assert d["pm"]["mean_shift_sd"] == pytest.approx(1/a.std())
