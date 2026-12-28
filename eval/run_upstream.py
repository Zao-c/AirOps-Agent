"""Matched re-training for the city ablation. Evaluate without filtering missing upwind data."""
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .horizons import LEADS, calibrate, design, distribution, probabilities, target, train
from .run_round11 import archive, assess
from .station_peers import peer_graph
from .upstream_features import load


def matrices(year, graph):
    panel, audit = archive(year)
    extra, audit["city"] = load(panel, year)
    x = design(panel, graph)
    return panel, {"local": x, "upstream": x.join(extra, validate="1:1")}, audit


def run():
    first, _ = archive(2018)
    graph = peer_graph(first["PM2.5"].unstack("station"), pd.Timestamp("2019-01-01"))
    panel, inputs, train_source = matrices(2018, graph)
    validation, valid_inputs, val_source = matrices(2019, graph)
    out = dict(train=train_source, validation=val_source, plans={}, distribution={})
    models = {}
    for name, x in inputs.items():
        models[name] = {}
        out["plans"][name] = {}
        for h in LEADS:
            y = target(panel, x, h)
            val = valid_inputs[name]
            actual = target(validation, val, h)
            out["distribution"][h] = dict(train=distribution(x, y, h),
                                           validation=distribution(val, actual, h))
            pair = models[name][h] = train(x, y)
            scores = probabilities(pair[1], val, actual)
            out["plans"][name][h] = calibrate(scores, scores, h, "2020-01-01")
            print("Locked", name, h, flush=True)
    for year in (2021, 2022, 2023):
        test, frames, source = matrices(year, graph)
        out[year] = dict(source=source)
        for name, frame in frames.items():
            out[year][name] = assess(test, frame, models[name], out["plans"][name])
        for h in LEADS:
            a, b = out[year]["local"][h], out[year]["upstream"][h]
            if a["matched"]["persistence"] != b["matched"]["persistence"] or a["distribution"] != b["distribution"]:
                raise ValueError("Comparison population changed")
    Path("reports/round11-upstream.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n",
                                                    encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
