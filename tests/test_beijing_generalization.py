import pandas as pd
import pytest
from eval.beijing_panel import features, paired, periods, TEST, VALID
from eval.run_beijing import choose, scores


def test_no_cross_station_history_or_future_features():
    times = pd.date_range("2016-02-25", periods=72, freq="h")
    idx = pd.MultiIndex.from_product([["a", "b"], times], names=["station", "time"])
    panel = pd.DataFrame({"PM2.5": range(len(idx))}, index=idx)
    x = features(panel, 6, False)
    assert pd.isna(x.loc[("b", times[0]), "lag_2"])
    panel.loc[("a", times[40]), "PM2.5"] = 9999
    assert (
        features(panel, 6, False).loc[("a", times[34])].equals(x.loc[("a", times[34])])
    )
    joined = paired(panel, 6)
    assert joined.loc[("a", times[34]), "target"] == 9999
    assert ("a", times[-1]) not in joined.index


@pytest.mark.parametrize("h", [1, 6, 24])
def test_labels_do_not_cross_issue_boundaries(h):
    idx = pd.MultiIndex.from_product(
        [["a"], pd.date_range("2015-02-20", "2016-03-05", freq="h")],
        names=["station", "time"],
    )
    masks = periods(idx, h)
    for first, second, boundary in [
        ("train", "validation", VALID),
        ("validation", "test", TEST),
    ]:
        assert (
            idx[masks[first]][-1][1] + pd.Timedelta(hours=h)
            < idx[masks[second]][0][1]
            < boundary
        )


def test_common_sample_guard():
    y = pd.Series([1.0, 2.0])
    pred = pd.DataFrame({"base": [1.0, 2.0], "alt": [1.0, 3.0]})
    assert choose(y, pred) == "base"
    with pytest.raises(ValueError):
        scores(y, pred.iloc[::-1])
