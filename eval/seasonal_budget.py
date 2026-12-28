"""Frozen seasonal cutoffs and an hourly, delayed-feedback alarm budget."""
import numpy as np
import pandas as pd

from .alert_transfer import cutoff

MIN_POSITIVES = 30
MIN_DAYS = 5


def allowance(negatives):
    return negatives * 455 // 81749


def lock(history, boundary, frozen_cut, lead=6):
    issue = history.index.get_level_values("time")
    available = issue + pd.Timedelta(hours=lead) < boundary
    previous = history.loc[available & history.truth.notna()]
    plan = {}
    for q in range(1, 5):
        block = previous.loc[previous.index.get_level_values("time").quarter == q]
        y = block.truth.to_numpy(bool)
        scores = block.prob.to_numpy()
        positives = int(y.sum())
        days = block.index.get_level_values("time")[y].normalize().nunique()
        negatives = len(y) - positives
        eligible = positives >= MIN_POSITIVES and days >= MIN_DAYS and negatives > 0
        raw = cutoff(y, scores, negatives) if positives and negatives else frozen_cut
        budget = allowance(negatives)
        plan[q] = dict(n=len(y), positives=positives, days=int(days), eligible=bool(eligible),
                       calibration_budget=budget, cuts=dict(
                           frozen=frozen_cut, seasonal=raw, minimum=raw if eligible else frozen_cut,
                           capped=cutoff(y, scores, budget) if eligible else frozen_cut))
    return plan


def online(block, cut, lead=6):
    """Reserve each alarm now. Release true positives only after observation."""
    if not block.index.is_unique or lead <= 0:
        raise ValueError("Unique station-hours and positive lead required")
    time = block.index.get_level_values("time")
    if time.to_period("Q").nunique() != 1:
        raise ValueError("Budget must reset each quarter")
    # Process all available issue windows, including those whose labels will be missing.
    hours = time.to_numpy(dtype="datetime64[h]").astype(np.int64)
    slots = hours - hours.min()
    n = int(slots.max()) + lead + 2
    matured = np.zeros(n, dtype=int)
    refunds = np.zeros(n, dtype=int)
    accepted = np.zeros(len(block), dtype=bool)
    scores = block.prob.to_numpy()
    truth = block.truth.to_numpy(dtype=float)
    order = np.lexsort((block.index.get_level_values("station").to_numpy(), -scores, slots))
    spent = negatives = 0
    cursor = 0
    for hour in range(int(slots.max()) + 1):
        negatives += matured[hour]
        spent -= refunds[hour]
        # Results stamped at the current hour are not yet consumed.
        due = hour + lead + 1
        while cursor < len(order) and slots[order[cursor]] == hour:
            i = order[cursor]
            cursor += 1
            if scores[i] >= cut and spent < allowance(negatives):
                accepted[i] = True
                spent += 1
                refunds[due] += int(truth[i] == 1)
            matured[due] += int(truth[i] == 0)
    return pd.Series(accepted, index=block.index)


def apply_plan(frame, plan):
    parts, summary = [], {}
    for period, block in frame.groupby(frame.index.get_level_values("time").to_period("Q")):
        cuts = plan[period.quarter]["cuts"]
        alerts = pd.DataFrame({k: block.prob.ge(v) for k, v in cuts.items()})
        alerts["online"] = online(block, cuts["capped"])
        negative = block.truth.eq(0)
        budget = allowance(int(negative.sum()))
        fp = {name: int((negative & values).sum()) for name, values in alerts.items()}
        if fp["online"] > budget:
            raise AssertionError("Exceeded online false positive budget")
        summary[str(period)] = dict(negative=int(negative.sum()), budget=budget, fp=fp,
                                    suppressed=int((alerts.capped & ~alerts.online).sum()),
                                    lost_tp=int((alerts.capped & ~alerts.online & block.truth.eq(1)).sum()))
        parts.append(alerts)
    return pd.concat(parts).reindex(frame.index), summary
