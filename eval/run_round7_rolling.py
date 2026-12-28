"""Replay four locked strategies on the same 2018 Beijing issuance hours."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .alert_transfer import counts
from .beijing_panel import VALID
from .bj2018 import read_year
from .event_alerts import evaluate_events
from .quarterly_surge import forecasts, no_positive_control
from .run_bj2018 import design
from .run_round5_beijing import LEAD, events
from .run_round6_beijing import fit_beijing
from .station_peers import peer_graph


def score(pm, truth, alarms):
    audit = evaluate_events(pm, alarms)
    surge = audit["surge"]
    lead3 = sum(n for h, n in surge["lead_histogram"].items() if h >= 3)
    return dict(hourly=counts(truth, alarms.to_numpy()), surge=surge,
                at_least_3h=lead3, audit=audit["audit"])


def run():
    start = perf_counter()
    old, ox, _, _, classifiers, frozen = fit_beijing()
    policy = frozen["policies"]["surge"]
    val = policy["validation"]["classifier"]
    rate = policy["budget"] / (val["n"] - val["high_n"])
    model, cut = classifiers["surge"], policy["cuts"]["classifier"]
    graph = peer_graph(old["PM2.5"].unstack("station"), VALID - pd.Timedelta(hours=LEAD))
    panel, audit = read_year()
    baseline = json.loads(Path("reports/round6-bj2018.json").read_text(encoding="utf8"))
    if audit["sha256"] != baseline["audit"]["sha256"]:
        raise ValueError("Source changed since frozen experiment")
    nx, ny = design(panel, graph, ox.columns)
    level = frozen["level"]
    nx = nx.loc[nx.lag_0 < level]
    pm = panel["PM2.5"]
    truth = events(ny.loc[nx.index].to_numpy(), nx.lag_0.to_numpy(), level)["surge"]
    original = pd.Series(model.predict_proba(nx.to_numpy(np.float32))[:, 1] >= cut, index=nx.index)
    before = score(pm, truth, original)
    archive = baseline["archive"]
    if (before["hourly"] != archive["hourly"]["surge_classifier"]["surge"]
            or json.loads(json.dumps(before["surge"])) != archive["event_scores"]["surge_classifier"]["surge"]):
        raise ValueError("Frozen hourly or event metrics changed")
    print("Verified frozen", before["hourly"], before["surge"]["hits"], flush=True)
    ox = ox.loc[ox.lag_0 < level]
    oy = old["PM2.5"].groupby(level="station").shift(-LEAD).loc[ox.index]
    previous = events(oy.to_numpy(), ox.lag_0.to_numpy(), level)["surge"]
    x = pd.concat([ox, nx], verify_integrity=True)
    flags, quarters = forecasts(x, np.r_[previous, truth], pd.period_range("2018Q1", "2018Q4", freq="Q"),
                               model, cut, rate, LEAD)
    if not flags.index.equals(nx.index) or not flags.frozen.equals(original):
        raise ValueError("Fold alignment changed")
    results = {name: score(pm, truth, flags[name]) for name in flags}
    exploratory = {name: score(pm, truth, no_positive_control(flags, quarters, name))
                   for name in ("frozen", "expanded")}
    out = dict(source_sha256=audit["sha256"], level=level, horizon=LEAD, frozen_cut=cut,
               calibration_fp_rate_cap=rate, quarters=quarters, results=results,
               posthoc_skip_empty_calibration=exploratory, elapsed_seconds=perf_counter()-start)
    Path("reports/round7-rolling.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for name, result in results.items():
        print(name, result["hourly"], result["surge"])


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
