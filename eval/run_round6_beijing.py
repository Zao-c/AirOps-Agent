"""Rebuild the locked Beijing experiment; never calibrate on evaluation events."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .alert_transfer import counts
from .beijing_panel import TEST
from .run_round5_beijing import LEAD, events, fit_components, score_split


def fit_beijing():
    panel, x, masks, fits, classifiers, cuts, level, _ = fit_components()
    frozen = json.loads(Path("reports/round5-beijing.json").read_text(encoding="utf8"))
    if level != frozen["level"] or cuts != frozen["baseline_cuts"] or LEAD != frozen["lead"]:
        raise ValueError("Baseline changed, inspect the input panel before comparing")
    return panel, x, masks, fits, classifiers, frozen


def issue_alerts(x, fits, classifiers, frozen):
    """Take only issue-time feature columns. Callers select below-threshold rows."""
    if x.lag_0.ge(frozen["level"]).any():
        raise ValueError("Expected only stations currently below the event threshold")
    forecast, scores = score_split(x.to_numpy(np.float32), x.columns.get_loc("lag_0"),
                                   fits, classifiers, frozen["level"])
    flags = {k: p >= frozen["baseline_cuts"][k] for k, p in forecast.items()}
    for task, policy in frozen["policies"].items():
        for method, cut in policy["cuts"].items():
            flags[task + "_" + method] = scores[task][method] >= cut
    return pd.DataFrame(flags, index=x.index)


def run():
    from .event_alerts import evaluate_events

    start = perf_counter()
    panel, x, masks, fits, classifiers, frozen = fit_beijing()
    test = x.loc[masks["test"] & x.lag_0.lt(frozen["level"])]
    alerts = issue_alerts(test, fits, classifiers, frozen)
    pm = panel["PM2.5"]
    y = pm.groupby(level=0).shift(-LEAD).loc[test.index].to_numpy()
    labels = events(y, test.lag_0.to_numpy(), frozen["level"])
    hourly = {}
    for task, target in labels.items():
        hourly[task] = {}
        for method in ("local", "peers", "peer_margin", "classifier"):
            key = method if method in alerts else task + "_" + method
            result = counts(target, alerts[key].to_numpy())
            if result != frozen["test"][task][method]:
                raise ValueError(f"Round 5 mismatch: {task}/{method}")
            hourly[task][method] = result
    observed = pm.loc[pm.index.get_level_values("time") >= TEST - pd.Timedelta(hours=LEAD)]
    results = {name: evaluate_events(observed, alerts[name], start=TEST) for name in alerts}
    out = dict(source=frozen["source"], level=frozen["level"], lead=LEAD, hourly=hourly,
               event_scores=results, elapsed_s=perf_counter()-start)
    Path("reports/round6-beijing.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for name, r in results.items():
        print(name, r["crossing"]["hits"], r["surge"]["hits"])


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
