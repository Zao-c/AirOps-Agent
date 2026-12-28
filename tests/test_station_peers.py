import numpy as np
import pandas as pd
import pytest

from eval.station_peers import peer_features, peer_graph


def test_peers_not_self_and_never_fit_future():
    times = pd.date_range("2018-01-01", periods=50, freq="h")
    pm = pd.DataFrame(np.random.default_rng(123).normal(size=(50, 5)),
                      columns=list("abcde"), index=times)
    pm["b"] = pm["a"] * 2
    graph = peer_graph(pm, times[30], k=1, min_pairs=10)
    assert list(graph["a"]) == ["b"]
    x = peer_features(pm, graph)
    assert x.loc[("a", times[34]), "peer_mean"] == pytest.approx(pm.b.iloc[33])
    assert x.loc[("a", times[34]), "peer_delta3"] == pytest.approx(pm.b.iloc[33] - pm.b.iloc[30])
    pm.loc[times[34]:, "b"] = np.nan
    assert graph == peer_graph(pm, times[30], k=1, min_pairs=10)
    new = peer_features(pm, graph)
    pd.testing.assert_series_equal(x.loc[("a", times[34])], new.loc[("a", times[34])])
    assert new.loc[("a", times[35]), "peer_count"] == 0
    assert np.isnan(new.loc[("a", times[35]), "peer_mean"])
    with pytest.raises(ValueError):
        peer_graph(pm.drop(times[10]), times[30], k=1, min_pairs=10)


def test_target_hour_and_groups():
    pytest.importorskip("torch")
    from eval.run_round4_beijing import rows, slices
    times = pd.date_range("2018-01-01", periods=40, freq="h")
    index = pd.MultiIndex.from_product([["s"], times], names=["station", "time"])
    panel = pd.DataFrame({"PM2.5": range(40)}, index=index)
    for h in [1, 3, 6]:
        result = rows(panel, h)
        assert result.iloc[0].target == 23 + h
        assert result.iloc[0].lag_0 == 23
    with pytest.raises(ValueError):
        rows(panel, 0)
    groups = slices(np.array([240, 239, 250, 270]), np.array([240, 0, 150, 230]),
                    np.array([219, 300, 220, 190]), 240, 220)
    assert groups == {"both_high": {"n": 1, "hit": 0},
                      "crossing": {"n": 2, "hit": 1},
                      "surge": {"n": 1, "hit": 1}}
