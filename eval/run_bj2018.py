"""Frozen new-year comparison. Do not derive thresholds or peer links from 2018."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .alert_transfer import counts
from .beijing_panel import VALID, features
from .bj2018 import read_year
from .event_alerts import evaluate_events
from .run_pm_sequence import rows
from .run_round3_beijing import WEATHER, GASES_AND_PM
from .run_round5_beijing import LEAD, events
from .run_round6_beijing import fit_beijing, issue_alerts
from .station_peers import peer_features, peer_graph


def design(panel, graph, columns):
    extra = panel[GASES_AND_PM + WEATHER]
    peers = peer_features(panel["PM2.5"].unstack("station"), graph)
    data = rows(panel, LEAD)
    x = data.drop(columns="target").join(extra).join(peers)
    if set(columns) != set(x.columns) or not x.columns.is_unique:
        raise ValueError("Feature mismatch")
    return x.loc[:, columns], data.target


def assess(panel, x, y, fits, classifiers, frozen):
    flags = issue_alerts(x, fits, classifiers, frozen)
    labels = events(y.to_numpy(), x.lag_0.to_numpy(), frozen["level"])
    hourly, episodes = {}, {}
    for method in ("peers", "surge_peer_margin", "surge_classifier", "crossing_classifier"):
        alerts = flags[method]
        hourly[method] = {k: counts(v, alerts.to_numpy()) for k, v in labels.items()}
        episodes[method] = evaluate_events(panel["PM2.5"], alerts)
    return dict(hourly=hourly, event_scores=episodes)


def diagnostic(x, y, classifier):
    """Post-hoc drift summary, never used in fitting or threshold selection."""
    surge = x.lag_0.lt(240) & y.ge(240) & (y - x.lag_0).ge(100)
    sample = x.loc[surge]
    scores = classifier.predict_proba(sample.to_numpy(np.float32))[:, 1]
    return dict(n=len(sample), median=sample[WEATHER + GASES_AND_PM].median().to_dict(),
                pm10_missing=int(sample.PM10.isna().sum()),
                score_percentiles_50_90_99=np.quantile(scores, [.5, .9, .99]).tolist())


def run():
    train, original, masks, fits, classifiers, frozen = fit_beijing()
    graph = peer_graph(train["PM2.5"].unstack("station"), VALID - pd.Timedelta(hours=LEAD))
    train[WEATHER] = features(train, LEAD)[WEATHER]
    replay, old_y = design(train, graph, original.columns)
    pd.testing.assert_frame_equal(replay, original, check_dtype=False)
    old = diagnostic(replay.loc[masks["test"]], old_y.loc[masks["test"]], classifiers["surge"])
    audit_shape = list(replay.shape)
    del replay, old_y, train
    panel, audit = read_year()
    x, y = design(panel, graph, original.columns)
    below = x.lag_0.lt(frozen["level"])
    out = dict(audit=audit, complete=len(x), below=int(below.sum()), frozen=frozen["policies"])
    out["diagnostic"] = dict(replayed_shape=audit_shape, old=old,
                             external=diagnostic(x, y, classifiers["surge"]))
    for name in ("archive", "no_weather"):
        design_x = x.loc[below].copy()
        if name == "no_weather":
            design_x[WEATHER] = float("nan")
        out[name] = assess(panel, design_x, y.loc[below], fits, classifiers, frozen)
        for method, stat in out[name]["event_scores"].items():
            s = stat["surge"]
            print(name, method, s["events"], s["hits"], s["false_runs"], flush=True)
    Path("reports/round6-bj2018.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
