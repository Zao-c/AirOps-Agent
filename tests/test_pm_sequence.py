"""Invariants for the optional PyTorch forecast experiment."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")


def test_no_station_splice_missing_hour_or_future_value():
    from eval.run_pm_sequence import rows

    times = pd.date_range("2015-03-01", periods=80, freq="h")
    panel = pd.DataFrame(
        {"PM2.5": np.arange(160, dtype=float)},
        index=pd.MultiIndex.from_product(
            [["a", "b"], times], names=["station", "time"]
        ),
    )
    panel.loc[("a", times[10]), "PM2.5"] = np.nan
    samples = rows(panel)
    assert ("a", times[33]) not in samples.index
    assert ("b", times[22]) not in samples.index
    assert samples.loc[("b", times[23])].tolist() == list(range(80, 104)) + [109]
    assert ("a", times[-6]) not in samples.index


@pytest.mark.parametrize("family", ["transformer", "lstm"])
def test_frozen_inference_consistency(tmp_path, family):
    from eval.sequence_pm import SequenceForecast, predict, load_model

    model = SequenceForecast(family)
    path = tmp_path / "state.pt"
    torch.save({"family": family, "weights": model.state_dict()}, path)
    x = np.arange(48).reshape(2, 24)
    frozen = load_model(path)
    y = predict(frozen, x)
    assert (y >= 0).all()
    np.testing.assert_allclose(y, predict(model, x))
    np.testing.assert_allclose(y[:1], predict(frozen, x[:1]), atol=1e-4)
    for wrong in [x[:, :-1], np.full_like(x, np.nan, dtype=float)]:
        with pytest.raises(ValueError):
            predict(frozen, wrong)


def test_cutoff_changes_decision_only_and_respects_budget():
    from eval.run_pm_sequence import calibrate, metrics

    y = np.array([0, 10, 12, 4])
    p = np.array([2, 9, 11, 8])
    raw = metrics(y, p, 10, 10)
    tuned = calibrate(y, p, 10, 0)
    assert tuned["fp"] == 0 and tuned["fn"] == 0
    assert raw["fn"] == 1 and raw["mae"] == tuned["mae"]
    assert raw["high_n"] == tuned["high_n"] == 2
