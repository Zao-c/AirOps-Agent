import numpy as np
import pandas as pd
import pytest

from eval.alert_transfer import cutoff, counts
from eval.rolling_blend import blend_site


def test_budget_counts_tied_negatives():
    y = np.array([1, 1, 0, 0, 0], dtype=bool)
    p = np.array([0.9, 0.85, 0.85, 0.85, 0.1])
    cut = cutoff(y, p, 1)
    assert counts(y, p >= cut)["fp"] == 0
    assert counts(y, p >= cut)["tp"] == 1


def test_rolling_weights_never_use_not_yet_observed_targets():
    t = pd.date_range("2026-01-01", periods=300, freq="h")
    df = pd.DataFrame(
        {"base": np.zeros(len(t)), "deep": np.ones(len(t)), "target": np.ones(len(t))},
        index=t,
    )
    _, w = blend_site(df)
    assert not w[:174].any()
    assert w[174] == 1
    # At issue 174 the forecast made at 168 has only just matured.
    df.loc[t[168] :, "target"] = 0
    _, w2 = blend_site(df)
    assert np.array_equal(w2[:175], w[:175])
    gap = df.drop(t[15:45])
    _, delayed = blend_site(gap)
    assert not delayed[:174].any()
    assert delayed[174] == 1
    with pytest.raises(ValueError):
        blend_site(df.iloc[::-1])
