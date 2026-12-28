"""Matched target hours, with explicit coverage cost for complete histories."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .us_transfer import read_ca

LEADS = (1, 3, 6)
LEVEL = 240


def align(panel):
    # Input is a gap-preserving per-station hourly grid from clean().
    pm = panel["PM2.5"]
    grouped = pm.groupby(level="station")
    df = pm.to_frame("y")
    full = grouped.transform(lambda s: s.rolling(24).count().eq(24))
    for h in LEADS:
        df[f"x{h}"] = grouped.shift(h)
        df[f"previous{h}"] = grouped.shift(h + 1)
        df[f"full{h}"] = full.groupby(level="station").shift(h, fill_value=False)
    return df.dropna(subset=["y"])


def evaluate(df, forecast, cut=LEVEL):
    high = df.y >= LEVEL
    alert = forecast >= cut
    onset = high & df.x1.lt(LEVEL)
    return dict(n=len(df), high=int(high.sum()), tp=int((alert & high).sum()),
                fp=int((alert & ~high).sum()), fn=int((~alert & high).sum()),
                onset=int(onset.sum()), onset_hit=int((alert & onset).sum()),
                previous_missing=int((df.x1.isna() & high).sum()),
                mae=float((df.y - forecast).abs().mean()) if len(df) else None)


def baseline(df):
    common = df.dropna(subset=[f"x{h}" for h in LEADS])
    complete = common[common[[f"full{h}" for h in LEADS]].all(axis=1)]
    result = {"observed": len(df), "high": int((df.y >= LEVEL).sum())}
    for h in LEADS:
        col = f"x{h}"
        available = df.dropna(subset=[col])
        extra = available[~available[f"full{h}"]]
        result[h] = {name: evaluate(sub, sub[col]) for name, sub in
                     [("matched", common), ("matched_full", complete),
                      ("single", available), ("fallback_only", extra)]}
    return result


def trend(df, h):
    current = df[f"x{h}"]
    rise = (current - df[f"previous{h}"]).clip(lower=0).fillna(0)
    return current + 0.5 * rise


def validate(df, cuts=None):
    shared = df.dropna(subset=[f"x{h}" for h in LEADS])
    results = {}
    for h in LEADS:
        prediction = trend(shared, h)
        if cuts is None:
            budget = evaluate(shared, shared[f"x{h}"])["fp"]
            negatives = prediction[shared.y < LEVEL].nlargest(budget + 1)
            cut = LEVEL if len(negatives) <= budget else max(
                LEVEL, float(np.nextafter(negatives.iloc[-1], np.inf)))
        else:
            cut = cuts[h]
        results[h] = dict(cut=cut, **evaluate(shared, prediction, cut))
        missed = shared[(shared.y >= LEVEL) & (prediction < cut)]
        if not missed.empty:
            key = missed.y.idxmax()
            results[h]["peak_miss"] = dict(site=key[0], target_utc=str(key[1]),
                                           actual=float(missed.y[key]), forecast=float(prediction[key]))
    return results


def run(year, cuts=None):
    archive = Path(f".tmp/hourly_88101_{year}.zip")
    panel, audit = read_ca(archive, year)
    df = align(panel)
    out = {"year": year, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
           "audit": audit, "baseline": baseline(df), "trend": validate(df, cuts)}
    Path(f"reports/round4-ca-{year}.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(year, out["trend"], flush=True)
    return {h: out["trend"][h]["cut"] for h in LEADS}


if __name__ == "__main__":
    run(2020, run(2018))
