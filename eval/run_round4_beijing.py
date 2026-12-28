"""Direct 1/3/6h Beijing PM2.5 backtests with a locked validation policy."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .beijing_models import estimators
from .beijing_panel import VALID, features, periods, read_panel
from .run_pm_sequence import calibrate, metrics, rows
from .run_round3_beijing import WEATHER, GASES_AND_PM, worst_miss
from .station_peers import peer_features, peer_graph


def slices(y, current, pred, level, cut):
    high = y >= level
    crossing = high & (current < level)
    groups = {
        "both_high": high & ~crossing,
        "crossing": crossing,
        "surge": crossing & (y - current >= 100),
    }
    return {key: dict(n=int(idx.sum()), hit=int((pred[idx] >= cut).sum()))
            for key, idx in groups.items()}


def prepare(panel, extra, peers, h):
    data = rows(panel, h)
    x = data.drop(columns="target").join(extra, validate="1:1")
    masks = periods(x.index, h)
    tr, val, test = (masks[k] for k in ("train", "validation", "test"))
    y = data.target.to_numpy()
    level = float(np.quantile(y[tr], .95))
    current = x.lag_0.to_numpy(np.float32)
    baseline = metrics(y[val], current[val], level, level)
    validation = {"persistence": baseline}
    fits = {}
    w = np.where(y[tr] >= level, 2., 1.)
    extended = x.join(peers, validate="1:1")
    for name, frame in (("local", x), ("peers", extended)):
        model = estimators()["hist_gb"].fit(frame.loc[tr].to_numpy(np.float32),
                                            y[tr], sample_weight=w)
        pred = model.predict(frame.loc[val].to_numpy(np.float32)).clip(0)
        validation[name] = calibrate(y[val], pred, level, baseline["fp"])
        fits[name] = (model, frame.loc[test].to_numpy(np.float32))
    a, b = validation["local"], validation["peers"]
    choice = "peers" if b["f1"] >= a["f1"] and b["high_mae"] < a["high_mae"] else "local"
    info = dict(train_n=int(tr.sum()), train_p95=level, validation=validation, choice=choice)
    print(h, "validation", choice, level, flush=True)
    return info, fits, data.target[test], extended.loc[test, "peer_count"]


def run():
    start = perf_counter()
    panel = read_panel()
    pm = panel["PM2.5"].unstack("station")
    horizons = (1, 3, 6)
    graph = peer_graph(pm, VALID - pd.Timedelta(hours=max(horizons)))
    peers = peer_features(pm, graph)
    extra = features(panel, 1)[WEATHER + GASES_AND_PM]
    jobs = {h: prepare(panel, extra, peers, h) for h in horizons}
    report = dict(source="Chen S. (2017) UCI 501 DOI 10.24432/C5RK5G CC BY 4.0",
                  graph=graph, peer_fields=list(peers), results={})
    # Match evaluation windows by target time, not by issue time.
    keys = {h: target.index.set_levels(target.index.levels[1] + pd.Timedelta(hours=h), level=1)
            for h, (_, _, target, _) in jobs.items()}
    common = keys[1].intersection(keys[3]).intersection(keys[6])
    for h, (info, fits, target, counts) in jobs.items():
        keep = keys[h].isin(common)
        y = target.to_numpy()
        level = info["train_p95"]
        current = panel.loc[target.index, "PM2.5"].to_numpy(np.float32)
        info["peer_availability"] = {int(k): int(v) for k, v in counts.value_counts().items()}
        info["test"] = {}
        for name, val in info["validation"].items():
            cut = val["cut"]
            pred = current if name == "persistence" else fits[name][0].predict(fits[name][1]).clip(0)
            result = metrics(y, pred, level, cut)
            print(h, name, result, flush=True)
            result["groups"] = slices(y, current, pred, level, cut)
            result["worst"] = worst_miss(target, pred, current, level, cut)
            result["matched"] = metrics(y[keep], pred[keep], level, cut)
            result["matched"]["groups"] = slices(y[keep], current[keep], pred[keep], level, cut)
            info["test"][name] = result
        report["results"][h] = info
    report["elapsed_s"] = perf_counter() - start
    Path("reports/round4-beijing.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
