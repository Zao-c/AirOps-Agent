import pandas as pd
import pytest

from eval.us_transfer import clean, rows, score


def observations():
    ts = pd.date_range("2018-01-01", periods=31, freq="h")
    return pd.DataFrame({"County Code": 1, "Site Num": 2, "POC": 1,
                         "Time GMT": ts.strftime("%H:%M"), "Date GMT": ts.strftime("%Y-%m-%d"),
                         "Units of Measure": "Micrograms/cubic meter (LC)",
                         "Sample Measurement": range(31)})


def test_hourly_windows_and_monitor_isolation():
    data = observations()
    other = data.assign(POC=2, **{"Sample Measurement": 100})
    panel, _ = clean(pd.concat([data, other], ignore_index=True))
    assert rows(panel).target.tolist() == [29, 30]
    for bad in (data.drop(8), pd.concat([data, data.iloc[[8]]], ignore_index=True)):
        panel, _ = clean(pd.concat([bad, other], ignore_index=True))
        assert rows(panel).empty
    data.loc[8, "Sample Measurement"] = -1
    assert rows(clean(data)[0]).empty
    data.loc[8, "Units of Measure"] = "ppm"
    with pytest.raises(ValueError):
        clean(data)


def test_alert_thresholds_use_matching_weights():
    df = pd.DataFrame({"target": [250, 240, 200], "blend": [217, 217, 228],
                       "transformer": [217, 217, 217], "weight": [1, 0, .5]})
    r = score(df, 240, {"transformer": 216, "blend": 240})["blend"]
    assert (r["fp"], r["fn"], r["fp_adaptive"], r["fn_adaptive"]) == (0, 2, 1, 1)


def test_irregular_timestamps_are_never_rounded_into_earlier_slots():
    data = observations()
    data.loc[7, "Time GMT"] = "07:30"
    with pytest.raises(ValueError):
        clean(data)
    panel, audit = clean(data, exclude_off_hour=True)
    assert rows(panel).empty
    assert audit["excluded_by_minute"] == {"30": 1}
