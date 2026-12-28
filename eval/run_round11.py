"""Reproduce the original six-hour detector, add 1/3h and a separate level task."""
import json
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits

from .beijing_panel import VALID, features, periods, read_panel
from .bj2018 import read_year
from .fetch_overlap import CACHE, START
from .horizons import (LEADS, design, train, target, distribution, probabilities,
                       calibrate, levels, alarms, compare)
from .station_peers import peer_graph

YEARS = (2019, 2021, 2022, 2023)


def archive(year):
    panel, source = read_year(Path(f".tmp/bj{year}"), f"{year}-01-01")
    if panel["PM2.5"].notna().groupby(level="station").sum().min() < 4380:
        raise ValueError("Check station schema")
    return panel, source


def assess(panel, x, models, plans):
    table, results = {}, {}
    for h in LEADS:
        y = target(panel, x, h)
        table[h] = levels(models[h], x, y)
        alerts = alarms(panel["PM2.5"], probabilities(models[h][1], x, y), plans[h], h)
        results[h] = dict(distribution=distribution(x, y, h), alerts=alerts)
    for h, values in results.items():
        values["matched"] = compare(table, h)
        print(h, values["matched"], values["alerts"]["reasons"], values["alerts"]["hourly"]["fp"],
              flush=True)
    return results


def main():
    raw = read_panel()
    panel = raw.join(features(raw, 6)[["wind_x", "wind_y"]])
    graph = peer_graph(panel["PM2.5"].unstack("station"), VALID - pd.Timedelta(hours=6))
    x = design(panel, graph)
    source = [read_year(CACHE, START), read_year()]
    prior = [(df, design(df, graph)) for df, _ in source]
    out = dict(calibration=[audit for _, audit in source], distribution={}, plans={})
    models = {}
    for h in LEADS:
        y = target(panel, x, h)
        masks = periods(x.index, h)
        out["distribution"][h] = {name: distribution(x[m], y[m], h) for name, m in masks.items()}
        tr, val = masks["train"], masks["validation"]
        models[h] = train(x[tr], y[tr])
        cls = models[h][1]
        valid = probabilities(cls, x[val], y[val])
        history = pd.concat([probabilities(cls, m, target(p, m, h)) for p, m in prior])
        out["plans"][h] = calibrate(valid, history, h, "2019-01-01")
        print("Locked", h, out["distribution"][h]["train"], flush=True)
    for year in YEARS:
        data, audit = archive(year)
        result = assess(data, design(data, graph), models, out["plans"])
        out[year] = dict(source=audit, results=result)
        if year != 2019:
            path = Path(f"reports/round10-{max(2022,year)}.json")
            old = json.loads(path.read_text(encoding="utf8"))[str(year)]
            if (audit["sha256"] != old["source"]["sha256"] or
                any(json.loads(json.dumps(result[6]["alerts"][k])) != old["baseline"][k]
                    for k in ("hourly", "surge"))):
                raise AssertionError("6h baseline changed")
    Path("reports/round11-horizons.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n",
                                                    encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
