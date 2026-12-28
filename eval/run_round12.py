"""Chronological city ablation. Do not open test data until policies are fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .beijing_models import estimators
from .horizons import alarms, distribution, errors, probabilities, surge, target, train
from .rare_surges import map_scores, platt, policy, quality, weights
from .run_round11 import archive
from .run_upstream import matrices
from .station_peers import peer_graph

TRAIN = (2018, 2019, 2021)
CAL, CUT, TEST = 2022, 2023, 2025
HORIZONS = (3, 6)


def dataset(year, graph, meta):
    panel, designs, audit = matrices(year, graph)
    x = designs["upstream"]
    ys = {h: target(panel, x, h) for h in HORIZONS}
    meta[year] = dict(source=audit, distribution={h: distribution(x, y, h) for h, y in ys.items()})
    return x, ys, panel["PM2.5"]


def scores(classifiers, params, x, y):
    frames = {name: probabilities(model, x, y) for name, model in classifiers.items()}
    margin = classifiers["weighted"].decision_function(x[x.lag_0.lt(240)].to_numpy(np.float32))
    frames["calibrated"] = frames["weighted"].assign(prob=map_scores(margin, params))
    return frames


def lock_models(past, h):
    x = pd.concat([past[yr][0] for yr in TRAIN], verify_integrity=True)
    y = pd.concat([past[yr][1][h] for yr in TRAIN], verify_integrity=True)
    initial, baseline = train(past[2018][0], past[2018][1][h])
    boosted, expanded = train(x, y)
    ridge = estimators()["ridge"].fit(x[y.notna()].to_numpy(np.float32), y.dropna())
    mask = y.notna() & x.lag_0.lt(240)
    labels = surge(x, y)[mask].to_numpy(bool)
    balance = weights(labels)
    weighted = clone(expanded).fit(x[mask].to_numpy(np.float32), labels, sample_weight=balance)
    classifiers = dict(original=baseline, expanded=expanded, weighted=weighted)
    xc, yc = past[CAL][0], past[CAL][1][h]
    keep = yc.notna() & xc.lag_0.lt(240)
    margin = weighted.decision_function(xc[keep].to_numpy(np.float32))
    params = platt(margin, surge(xc, yc)[keep].to_numpy(bool))
    validation = scores(classifiers, params, past[CUT][0], past[CUT][1][h])
    plans = {k: policy(v) for k, v in validation.items()}
    spec = dict(distribution=distribution(x, y, h), positive_weight=float(balance.max()),
                calibration=params, plans=plans, validation={k: quality(f) for k, f in validation.items()})
    print("Locked", h, spec["distribution"], params, flush=True)
    return (dict(initial=initial, ridge=ridge, boosted=boosted), classifiers), spec


def matched_errors(tables):
    keys = tables[HORIZONS[0]].index
    for table in tables.values():
        keys = keys.intersection(table.index)
    truth = tables[HORIZONS[0]].loc[keys, "actual"]
    out = {}
    for h, table in tables.items():
        matched = table.loc[keys]
        if not matched.actual.equals(truth):
            raise AssertionError("Mismatched horizons")
        out[h] = {k: errors(truth, matched[k]) for k in matched if k != "actual"}
    return out


def run(year=TEST):
    assert max(TRAIN) < CAL < CUT < year
    first, _ = archive(2018)
    graph = peer_graph(first["PM2.5"].unstack("station"), pd.Timestamp("2019-01-01"))
    output = dict(data={}, frozen={}, alerts={})
    past = {yr: dataset(yr, graph, output["data"]) for yr in (*TRAIN, CAL, CUT)}
    models = {}
    for h in HORIZONS:
        models[h], output["frozen"][h] = lock_models(past, h)
    del past
    x, ys, pm = dataset(year, graph, output["data"])
    tables = {}
    for h, (regressors, classifiers) in models.items():
        y = ys[h]
        frame = pd.DataFrame(dict(actual=y, persistence=x.lag_0))
        for name, estimator in regressors.items():
            frame[name] = estimator.predict(x.to_numpy(np.float32)).clip(0)
        frame.index = frame.index.set_levels(frame.index.levels[1] + pd.Timedelta(hours=h), level=1)
        tables[h] = frame.dropna()
        spec = output["frozen"][h]
        arms = output["alerts"][h] = {}
        for k, f in scores(classifiers, spec["calibration"], x, y).items():
            result = alarms(pm, f, spec["plans"][k], h)
            arms[k] = dict(quality=quality(f), **result)
            print(h, k, result["reasons"], result["hourly"]["fp"], flush=True)
    output["regression"] = matched_errors(tables)
    suffix = "" if year == TEST else f"-{year}"
    Path(f"reports/round12-extreme{suffix}.json").write_text(json.dumps(output, indent=2, allow_nan=False)
                                                  + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, choices=(2024, TEST), default=TEST)
    with threadpool_limits(2):
        run(parser.parse_args().year)
