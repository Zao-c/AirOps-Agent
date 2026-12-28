import numpy as np
import pandas as pd
import pytest

from eval.rare_surges import map_scores, platt, policy, quality, weights
from eval.run_round12 import matched_errors


def test_rare_positives_are_upweighted_with_cap():
    assert weights(np.array([True, False, False, False, False])).tolist() == [2, 1, 1, 1, 1]
    assert weights(np.arange(1001) == 0).max() == 30
    with pytest.raises(ValueError):
        weights(np.zeros(5, dtype=bool))


def test_platt_preserves_ranking_and_handles_saturated_raw_probability():
    x = np.array([-2., 0., 1., 4.])
    mapping = platt(x, np.array([0, 0, 1, 1]))
    p = map_scores(x, mapping)
    assert np.all(np.diff(p) > 0)
    assert np.all(np.isfinite(map_scores(np.array([-1e8, 1e8]), mapping)))


def test_inverse_mapping_does_not_silently_invert():
    x = np.array([-3., -2., 1., 4.])
    params = platt(x, np.array([1, 0, 0, 0]))
    assert params["mode"] == "constant"
    np.testing.assert_allclose(map_scores(x, params), .25)
    with pytest.raises(ValueError):
        platt(x, np.zeros(4))


def test_policy_and_metrics_exclude_unknown_outcomes():
    frame = pd.DataFrame(dict(truth=[1., 0., np.nan], prob=[.7, .3, .9]))
    plan = policy(frame)
    assert len(plan) == 4 and plan[1]["cuts"]["capped"] == .7
    result = quality(frame)
    assert result["n"] == 2 and result["brier"] == pytest.approx(.09)
    assert result["average_precision"] == 1


def test_matched_periods_require_matching_truth():
    a = pd.DataFrame(dict(actual=[1., 3., 249.], model=[3., 3., 251.]))
    b = a.iloc[1:].copy()
    comparison = matched_errors({3:a, 6:b})
    assert comparison[3]["model"]["mae"] == 1.
    assert comparison[6]["model"]["high_mae"] == 2.
    b.loc[1, "actual"] = 20.
    with pytest.raises(AssertionError):
        matched_errors({3:a, 6:b})
