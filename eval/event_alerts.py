"""Evaluate fixed-horizon alarms against observed, station-specific PM episodes."""
from collections import Counter

import numpy as np
import pandas as pd


def _metrics():
    return dict(events=0, covered=0, hits=0, duplicates=0, false_alerts=0,
                false_runs=0, lead_histogram=Counter(), missed_example=None)


def _tally(out, station, times, values, starts, eligible, predicted, alarm, valid, onset, lead):
    # Every row below is keyed by target hour, not issue hour.
    covered = np.unique(onset[eligible & predicted])
    match = eligible & alarm
    hits, first = np.unique(onset[match], return_index=True)
    earliest = np.flatnonzero(match)[first]
    leads = hits - earliest + lead
    out["events"] += len(starts)
    out["covered"] += len(covered)
    out["hits"] += len(hits)
    out["lead_histogram"].update(map(int, leads))
    out["duplicates"] += int(match.sum()) - len(hits)
    false = valid & alarm & ~eligible
    out["false_alerts"] += int(false.sum())
    out["false_runs"] += int((false & ~np.r_[False, false[:-1]]).sum())
    missed = np.setdiff1d(covered, hits)
    if len(missed):
        pos = missed[values[missed].argmax()]
        if not out["missed_example"] or values[pos] > out["missed_example"]["at_onset"]:
            out["missed_example"] = dict(station=str(station), onset=str(times[pos]),
                                         at_onset=float(values[pos]))


def evaluate_events(pm, alerts, *, level=240., lead=6, rise=100., start=None, surge_windows=None):
    """pm: station/time Series, including gaps. alerts: boolean Series at issue time.

    The first high hour after an observed low starts an event. An alert must
    point to a target inside that same event, with an uninterrupted low prefix
    from issue to onset. Do not bridge gaps or infer an onset after missing data.
    """
    if not isinstance(lead, int) or lead <= 0 or rise < 0:
        raise ValueError("Check horizon and rise")
    for series in (pm, alerts):
        if list(series.index.names) != ["station", "time"] or not series.index.is_unique:
            raise ValueError("Require unique station/time keys")
        if series.index.get_level_values("time").hasnans:
            raise ValueError("Invalid timestamp")
    if not alerts.dropna().isin([False, True]).all():
        raise ValueError("Expected boolean decisions")
    if not alerts.index.isin(pm.index).all():
        raise ValueError("Issue outside PM panel")
    stats = {k: _metrics() for k in ("crossing", "surge")}
    audit = Counter()
    frame = pd.DataFrame({"pm": pm, "decision": alerts.reindex(pm.index)}).sort_index()
    for station, group in frame.groupby(level=0):
        group = group.droplevel(0)
        times = pd.date_range(group.index.min(), group.index.max(), freq="h")
        if not group.index.isin(times).all():
            raise ValueError("Expected hourly observations")
        group = group.reindex(times)
        values = group.pm.to_numpy(dtype=float, na_value=np.nan, copy=True)
        values[~np.isfinite(values) | (values < 0)] = np.nan
        n = len(times)
        high = values >= level
        low = values < level
        inside = times >= pd.Timestamp(start) if start is not None else np.ones(n, bool)
        begins = high & np.r_[False, low[:-1]]
        starts = np.flatnonzero(begins & inside)
        audit["uncertain_starts"] += int((high & inside & np.r_[True, np.isnan(values[:-1])]).sum())
        audit["issued"] += int(group.decision.eq(True).sum())
        # Position of the most recent observed low determines the first high hour.
        idx = np.arange(n)
        onset = np.maximum.accumulate(np.where(low, idx, -1)) + 1
        issues = group.decision.shift(lead)
        alarm = issues.eq(True).fillna(False).to_numpy(dtype=bool)
        predicted = issues.notna().to_numpy()
        current = group.pm.shift(lead).to_numpy(dtype=float, na_value=np.nan)
        complete = pd.Series(values).rolling(lead+1, min_periods=1).count().eq(lead+1).to_numpy()
        valid = complete & (current < level) & inside
        # No earlier high run in the same issue-to-target interval.
        last_high = np.maximum.accumulate(np.where(high, idx, -1))
        previous_high = last_high[np.maximum(0, onset-1)]
        fresh = high & valid & (previous_high < idx-lead)
        fresh &= inside[np.minimum(onset, n-1)]
        surge = fresh & (values-current >= rise)
        if surge_windows is not None:
            # Expose all admissible issue times, including gaps in model coverage.
            for i in np.flatnonzero(surge):
                surge_windows.setdefault((station, times[onset[i]]), []).append(times[i-lead])
        audit["scored_alarms"] += int((alarm & valid).sum())
        audit["scored_windows"] += int((predicted & valid).sum())
        for name, eligible, ids in (("crossing", fresh, starts),
                                    ("surge", surge, np.unique(onset[surge]))):
            _tally(stats[name], station, times, values, ids, eligible, predicted, alarm,
                   valid, onset, lead)

    audit["excluded_alarms"] = audit["issued"] - audit["scored_alarms"]
    for out in stats.values():
        hist = out["lead_histogram"]
        hours = list(hist.elements())
        out.update(missed=out["events"]-out["hits"], uncovered=out["events"]-out["covered"],
                   recall=out["hits"]/out["events"] if out["events"] else None,
                   lead_hours_median=float(np.median(hours)) if hours else None)
    return {**stats, "audit": dict(audit)}
