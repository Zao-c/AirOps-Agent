"""Time-ordered expanding fits and threshold-only controls for rare-event forecasts."""
import numpy as np
import pandas as pd
from sklearn.base import clone

from .alert_transfer import counts, cutoff


def split(issue, boundary, horizon, days=90):
    """Reserve a calibration block ending at the latest mature label before the boundary."""
    if horizon <= 0 or days <= 0:
        raise ValueError("Need a positive forecast horizon and calibration length")
    target = issue + pd.Timedelta(hours=horizon)
    mature = target < boundary
    if not mature.any():
        raise ValueError("No past observations")
    end = target[mature].max() + pd.Timedelta(hours=1)
    start = end - pd.Timedelta(days=days)
    fit = target < start
    calibration = (issue >= start) & mature
    if not fit.any() or not calibration.any():
        raise ValueError("Insufficient history for separate training and calibration")
    return fit, calibration, dict(start=str(start), end_exclusive=str(end),
                                  last_training_label=str(target[fit].max()))


def calibrate(labels, scores, max_rate):
    negatives = np.sort(scores[~labels])[::-1]
    if not len(negatives) or not 0 <= max_rate < 1:
        raise ValueError("Need negative observations and a valid false positive rate cap")
    budget = int(max_rate * len(negatives))
    if labels.any():
        cut = cutoff(labels, scores, budget)
    else:
        # Smallest cut that excludes the first over-budget negative and all ties.
        cut = float(np.nextafter(negatives[budget], np.inf))
    result = counts(labels, scores >= cut)
    if result["fp"] > budget:
        raise ValueError("Calibration exceeded budget")
    return dict(cut=cut, budget=budget, no_positives=not bool(labels.any()), **result)


def forecasts(x, labels, periods, model, cut, max_rate, horizon):
    issue = x.index.get_level_values("time")
    data = x.to_numpy(np.float32)
    parts, audit = [], {}
    for quarter in periods:
        boundary = quarter.start_time
        train, cal, dates = split(issue, boundary, horizon)
        test = (issue >= boundary) & (issue < (quarter + 1).start_time)
        if not test.any():
            continue
        rolling = clone(model).fit(data[train], labels[train])
        fold = dict(**dates, train=int(train.sum()), train_positive=int(labels[train].sum()),
                    test_n=int(test.sum()), policy={})
        decisions = {}
        for name, estimator in (("frozen", model), ("expanded", rolling)):
            policy = calibrate(labels[cal], estimator.predict_proba(data[cal])[:, 1], max_rate)
            score = estimator.predict_proba(data[test])[:, 1]
            fold["policy"][name] = policy
            decisions[name] = score >= cut
            decisions[name + "_calibrated"] = score >= policy["cut"]
        fold["hourly"] = {k: counts(labels[test], v) for k, v in decisions.items()}
        parts.append(pd.DataFrame(decisions, index=x.index[test]))
        audit[str(quarter)] = fold
        print(quarter, fold["test_n"], fold["train"], flush=True)
    return pd.concat(parts, verify_integrity=True).sort_index(), audit


def no_positive_control(flags, quarters, name):
    """Exploratory replay: keep the original cutoff when calibration contains no events."""
    issue = flags.index.get_level_values("time")
    fallback = {key for key, value in quarters.items() if value["policy"][name]["no_positives"]}
    use_original = issue.to_period("Q").astype(str).isin(fallback)
    return flags[name + "_calibrated"].mask(use_original, flags[name])
