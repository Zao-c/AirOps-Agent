"""Hourly PM2.5 surge screening. No target or future observation in the features."""

from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

LEADS = (3, 6)
LEVEL = 240
RISE = 100
OUT = Path(__file__).resolve().parents[2] / "artifacts/thesis/surge"


def features(pm):
    # Wide city panel. All row-wise regional reductions use only the current hour.
    region = pm.mean(axis=1)
    frames = {}
    for city in pm:
        y = pm[city]
        x = pd.DataFrame(
            {
                "pm": y,
                "delta1": y - y.shift(1),
                "delta3": y - y.shift(3),
                "delta6": y - y.shift(6),
                "delta24": y - y.shift(24),
                "mean6": y.rolling(6, min_periods=3).mean(),
                "max24": y.rolling(24, min_periods=6).max(),
                "region": region,
                "regional_max": pm.max(axis=1),
                "regional_delta": region - region.shift(3),
                "hour": y.index.hour,
                "month": y.index.month,
            }
        )
        frames[city] = x
    return pd.concat(frames, names=["station", "time"]).astype("float32")


def eligibility(x):
    return x.pm.lt(LEVEL) & x.delta1.notna() & x.delta3.notna()


def labels(pm, lead):
    # Require an uninterrupted sequence up to the endpoint and a single fresh episode.
    pieces = {}
    for city, y in pm.items():
        z = pd.concat([y.shift(-i) for i in range(lead + 1)], axis=1)
        high = z.ge(LEVEL)
        fresh = ~(high.astype(int).diff(axis=1) < 0).any(axis=1)
        event = fresh & high.iloc[:, -1] & (z.iloc[:, -1] - y >= RISE)
        pieces[city] = event.astype(float).where(z.notna().all(axis=1) & y.lt(LEVEL))
    return pd.concat(pieces, names=["station", "time"])


@lru_cache(maxsize=2)
def load(lead):
    meta = json.loads((OUT / f"{lead}.json").read_text(encoding="utf8"))
    booster = lgb.Booster(model_file=str(OUT / f"{lead}.txt"))
    if (meta["lead"], meta["rise"], meta["level"]) != (
        lead,
        RISE,
        LEVEL,
    ) or not 0 < meta["cut"] <= 1:
        raise ValueError("Invalid surge metadata")
    return booster, meta["cut"]


def screen(x, lead):
    booster, cut = load(lead)
    scores = pd.Series(index=x.index, dtype=float)
    ok = eligibility(x)
    if ok.any():
        scores.loc[ok] = booster.predict(
            x.loc[ok], num_threads=2, validate_features=True
        )
        if not np.isfinite(scores[ok]).all():
            raise ValueError("Nonfinite risk score")
    return scores, cut
