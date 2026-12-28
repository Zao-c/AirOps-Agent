"""Replay the same observed targets across complete, partial and absent input histories."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from .gap_policy import route
from .sequence_pm import HORIZON, WINDOW


def windows(pm):
    if not pm.index.is_unique or not pm.index.is_monotonic_increasing:
        raise ValueError("Require unique, ordered stations and timestamps")
    dt = pm.index.get_level_values("time").to_series(index=pm.index)
    if not dt.groupby(level="station").diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Reindex hourly before shifting")
    groups = pm.groupby(level="station")
    return pd.DataFrame({lag: groups.shift(HORIZON + lag) for lag in reversed(range(WINDOW))})


def score(y, alerts):
    high = y.ge(240)
    covered = alerts.notna()
    return dict(n=int(covered.sum()), high=int((high & covered).sum()),
                tp=int((alerts & high).sum()), fp=int((alerts & ~high).sum()),
                fn=int((~alerts & high).sum()), uncovered_high=int((~covered & high).sum()))


def replay(panel, model, cut):
    from .sequence_pm import predict

    pm = panel["PM2.5"]
    y = pm.dropna()
    history = windows(pm).loc[y.index]
    result = route(history, lambda x: predict(model, x), cut, 240, allow_previous=True)
    current = history[0]
    alerts = result.alert
    scores = {
        "complete_only": score(y, alerts.where(result.source.eq("model"))),
        "current_fallback": score(y, alerts.where(result.source.isin(["model", "current"]))),
        "allow_one_hour_old": score(y, alerts),
        "persistence_only": score(y, current.ge(240).astype("boolean").where(current.notna())),
    }
    slices = {}
    for source, block in result.groupby("source"):
        actual = y.loc[block.index]
        slices[source] = dict(targets=len(block), **score(actual, block.alert))
    false = result[result.source.eq("current") & alerts & y.lt(240)]
    example = None
    if len(false):
        site, time = idx = false.prediction.idxmax()
        example = dict(station=site, target_utc=str(time),
                       issued_value=float(current.loc[idx]), actual=float(y.loc[idx]))
    return dict(observed=len(y), high=int(y.ge(240).sum()), policies=scores,
                by_source=slices, false_alarm=example)


def run(year):
    from .sequence_pm import load_model
    from .us_transfer import read_ca

    path = Path(f".tmp/hourly_88101_{year}.zip")
    panel, audit = read_ca(path, year, exclude_off_hour=True)
    saved = json.loads(Path("reports/round2-sequences.json").read_text(encoding="utf8"))
    cut = saved["models"]["lstm"]["validation_calibrated"]["cut"]
    weights = Path(".tmp/pm_lstm.pt")
    out = replay(panel, load_model(weights), cut)
    out.update(year=year, audit=audit, model_cut=cut,
               archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               model_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    Path(f"reports/round5-ca-{year}.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(year, out["policies"], flush=True)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    for year in (2020, 2021):
        run(year)
