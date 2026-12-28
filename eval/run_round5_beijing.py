"""Separate +6h crossing and surge tasks. Train below threshold only."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .alert_transfer import counts, cutoff
from .beijing_panel import VALID, features, periods, read_panel
from .run_pm_sequence import rows
from .run_round3_beijing import WEATHER, GASES_AND_PM
from .run_round4_beijing import prepare
from .station_peers import peer_features, peer_graph

LEAD = 6


def events(y, current, level):
    crossing = (current < level) & (y >= level)
    return {"crossing": crossing, "surge": crossing & (y - current >= 100)}


def thresholds(validation_labels, scores, baseline):
    budget = counts(validation_labels, baseline)["fp"]
    cuts = {key: cutoff(validation_labels, value, budget) for key, value in scores.items()}
    report = {key: counts(validation_labels, scores[key] >= cut)
              for key, cut in cuts.items()}
    return dict(budget=budget, cuts=cuts, validation=report)


def rank_audit(labels, scores, budget):
    """Retrospective comparison only. Never return a deployment threshold."""
    negative = np.sort(scores[~labels])[::-1]
    # Preserve ties, so some budgets may not be exhausted.
    selected = scores > negative[budget] if budget < len(negative) else np.ones(len(scores), bool)
    return counts(labels, selected)


def score_split(x, current_column, regressors, classifiers, level):
    forecast = {name: model.predict(x[:, :model.n_features_in_]).clip(0)
                for name, (model, _) in regressors.items()}
    current = x[:, current_column]
    margins = {
        "crossing": forecast["peers"] - level,
        "surge": forecast["peers"] - np.maximum(level, current + 100),
    }
    scores = {k: {"peer_margin": margins[k], "classifier": model.predict_proba(x)[:, 1]}
              for k, model in classifiers.items()}
    return forecast, scores


def fit_components():
    """Shared feature order and training recipe for the hourly and episode audits."""
    panel = read_panel()
    pm = panel["PM2.5"].unstack("station")
    graph = peer_graph(pm, VALID - pd.Timedelta(hours=LEAD))
    peers = peer_features(pm, graph)
    extra = features(panel, LEAD)[WEATHER + GASES_AND_PM]
    info, fits, _, _ = prepare(panel, extra, peers, LEAD)
    level = info["train_p95"]
    cuts = {k: info["validation"][k]["cut"] for k in fits}
    data = rows(panel, LEAD)
    x = data.drop(columns="target").join(extra, validate="1:1").join(peers, validate="1:1")
    current = x.lag_0.to_numpy(np.float32)
    below = current < level
    masks = periods(x.index, LEAD)
    train = masks["train"] & below
    y = data.target.to_numpy()
    labels = events(y, current, level)
    classifiers = {}
    for name, event in labels.items():
        model = HistGradientBoostingClassifier(
            max_iter=65, learning_rate=.10, max_leaf_nodes=23,
            min_samples_leaf=45, early_stopping=False, random_state=42)
        classifiers[name] = model.fit(x.loc[train].to_numpy(np.float32), event[train])

    return panel, x, masks, fits, classifiers, cuts, level, data


def run(output="reports/round5-beijing.json"):
    start = perf_counter()
    panel, x, masks, fits, classifiers, cuts, level, data = fit_components()
    current = x.lag_0.to_numpy(np.float32)
    below = current < level
    train, val, test = (masks[k] & below for k in ("train", "validation", "test"))
    y = data.target.to_numpy()
    labels = events(y, current, level)

    def predict(mask):
        return score_split(x.loc[mask].to_numpy(np.float32), x.columns.get_loc("lag_0"),
                           fits, classifiers, level)

    forecast, scores = predict(val)
    policy = {name: thresholds(event[val], scores[name], forecast["peers"] >= cuts["peers"])
              for name, event in labels.items()}
    print("validation", policy, flush=True)
    # Both tasks frozen before test inference.
    forecast, scores = predict(test)
    original = {k: p >= cuts[k] for k, p in forecast.items()}
    result = {}
    for name, event in labels.items():
        alarms = dict(original)
        for method, cut in policy[name]["cuts"].items():
            alarms[method] = scores[name][method] >= cut
        result[name] = {k: counts(event[test], alert) for k, alert in alarms.items()}
        result[name]["posthoc_same_fp_cap"] = {
            method: rank_audit(event[test], score, result[name]["peers"]["fp"])
            for method, score in scores[name].items()
        }
        missing = event[test] & ~alarms["classifier"]
        if missing.any():
            worst = np.where(missing, y[test], -np.inf).argmax()
            station, issue = data.index[test][worst]
            result[name]["worst_miss"] = dict(
                station=station, issue=str(issue), current=float(current[test][worst]),
                actual=float(y[test][worst]), score=float(scores[name]["classifier"][worst]))
        if name == "crossing":
            # Retain original peer alarms when the station is already high.
            high_issue = masks["test"] & ~below
            high_pred = fits["peers"][0].predict(x.loc[high_issue].to_numpy(np.float32))
            mixed = np.r_[alarms["classifier"], high_pred >= cuts["peers"]]
            overall = counts(np.r_[y[test], y[high_issue]] >= level, mixed)
            result[name]["surge_hits"] = int((labels["surge"][test] & alarms["classifier"]).sum())
    out = dict(source="UCI 501, Chen S. (2017), DOI 10.24432/C5RK5G, CC BY 4.0",
               level=level, lead=LEAD, baseline_cuts=cuts, policies=policy,
               training=dict(n=int(train.sum()), **{k: int(v[train].sum()) for k, v in labels.items()}),
               test=result, crossing_with_peer_continuation=overall, elapsed_s=perf_counter()-start)
    Path(output).write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(result, overall)


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
