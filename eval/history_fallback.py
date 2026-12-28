"""Combine detectors with different evidence requirements and one shared budget."""
from collections import Counter

import pandas as pd

from .seasonal_budget import allowance, online


def with_cuts(frame, plan, hours):
    quarter = frame.index.get_level_values("time").quarter
    cuts = {q: v["cuts"]["capped"] for q, v in plan.items()}
    return frame.assign(cut=quarter.map(cuts), hours=hours)


def fallback(primary, secondary):
    """Never substitute for a low score, only for an absent primary issue."""
    extra = secondary.loc[~secondary.index.isin(primary.index)]
    return pd.concat([primary, extra], verify_integrity=True).sort_index()


def dispatch(frame, lead=6):
    parts, audit = [], {}
    for period, block in frame.groupby(frame.index.get_level_values("time").to_period("Q")):
        # Same-hour contenders compete on signed margin over their own cut.
        margin = block.prob - block.cut
        issued = online(block.assign(prob=margin), 0., lead)
        negative = block.truth.eq(0)
        fp = int((negative & issued).sum())
        cap = allowance(int(negative.sum()))
        if fp > cap:
            raise AssertionError("Budget exceeded")
        audit[str(period)] = dict(fp=fp, cap=cap, suppressed=int((margin.ge(0) & ~issued).sum()))
        parts.append(issued)
    return frame.assign(issued=pd.concat(parts).reindex(frame.index)), audit


def explain(decisions, windows, pm):
    """Attribute a miss to its last reachable stage across all valid issue times."""
    records = []
    for (site, onset), times in windows.items():
        keys = pd.MultiIndex.from_product([[site], times], names=["station", "time"])
        candidates = decisions.reindex(keys).dropna(subset=["hours"])
        item = dict(station=site, onset=str(onset), pm=float(pm.loc[site, onset]),
                    opportunities=len(times), available=len(candidates), reason="no_history")
        if not candidates.empty:
            issued = candidates.loc[candidates.issued.eq(True)]
            if not issued.empty:
                row = issued.iloc[0]
                item["reason"] = "hit"
            else:
                row = candidates.loc[(candidates.prob - candidates.cut).idxmax()]
                item["reason"] = "budget" if row.prob >= row.cut else "below_cut"
            item.update(issue=str(row.name[1]), hours=int(row.hours),
                        score=float(row.prob), cutoff=float(row.cut))
        records.append(item)
    return dict(Counter(r["reason"] for r in records)), records
