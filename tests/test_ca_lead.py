import numpy as np
import pandas as pd

from eval.ca_lead import align, baseline, trend, validate, LEADS


def sample():
    idx = pd.MultiIndex.from_product([["A", "B"], pd.date_range("2020-02-28", periods=48, freq="h")],
                                      names=["station", "time"])
    return pd.DataFrame({"PM2.5": np.arange(96, dtype=float)}, index=idx)


def test_coverage_handles_gaps_and_never_crosses_sites():
    p = sample()
    d = align(p)
    assert pd.isna(d.loc["B"].x6.iloc[5])
    assert baseline(d)[6]["matched_full"]["n"] == 38
    p.iloc[20] = np.nan
    a = align(p)
    assert not a.loc["A"].full6.iloc[-1]
    assert a.loc["B"].full6.iloc[-1]
    assert baseline(a)[6]["matched_full"]["n"] == 19


def test_future_changes_do_not_modify_predictions():
    p = sample()
    for h in LEADS:
        altered = p.copy()
        altered.iloc[41-h:41] = 500
        assert trend(align(p), h).iloc[40] == trend(align(altered), h).iloc[40]


def test_freeze_threshold_even_if_validation_budget_fails_later():
    d = align(sample())
    for h in LEADS:
        d[f"x{h}"] = 239.
        d[f"previous{h}"] = 200.
    frozen = validate(d)
    assert frozen[1]["fp"] == 0
    assert frozen[1]["cut"] > 258.5
    d["previous1"] = 0.
    assert validate(d, {h: frozen[h]["cut"] for h in LEADS})[1]["fp"] == len(d)
