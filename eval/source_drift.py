"""Source substitution on paired station hours. No training on the overlap year."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from .alert_transfer import counts
from .beijing_panel import VALID, TEST, features
from .bj2018 import read_year
from .fetch_overlap import CACHE, START
from .event_alerts import evaluate_events
from .run_bj2018 import design
from .run_round3_beijing import WEATHER, GASES_AND_PM
from .run_round5_beijing import LEAD, events
from .run_round6_beijing import fit_beijing
from .station_peers import peer_graph


def paired(old, new, level):
    idx = old.index.intersection(new.index)
    return idx[(old.loc[idx, "lag_0"] < level) & (new.loc[idx, "lag_0"] < level)]


def replace(base, source, fields):
    if not base.index.equals(source.index) or not base.columns.equals(source.columns):
        raise ValueError("Matched inputs required")
    result = base.copy()
    result[fields] = source[fields]
    return result


def drift(a, b):
    out = {}
    for name in a:
        x, y = a[name], b[name]
        scale = x.std()
        out[name] = dict(median=[float(x.median()), float(y.median())],
                         mean_shift_sd=float((y.mean() - x.mean()) / scale) if scale else None,
                         missing_rate=[float(x.isna().mean()), float(y.isna().mean())])
    return out


def alignment(reference, candidate):
    out = {}
    for lag in range(-2, 3):
        shifted = candidate.groupby(level="station").shift(lag)
        delta = reference.sub(shifted).dropna().abs()
        out[str(lag)] = dict(n=len(delta), mae=float(delta.mean()), exact=float(delta.eq(0).mean()))
    return out


def evaluate(x, truth, pm, model, cut):
    score = model.predict_proba(x.to_numpy(np.float32))[:, 1]
    alarms = pd.Series(score >= cut, index=x.index)
    r = evaluate_events(pm, alarms)
    return dict(hourly=counts(truth, alarms.to_numpy()), surge=r["surge"], audit=r["audit"],
                prevalence=float(truth.mean()), average_precision=float(average_precision_score(truth, score)),
                roc_auc=float(roc_auc_score(truth, score)) if 0 < truth.sum() < len(truth) else None,
                score_p90_positive=float(np.quantile(score[truth], .9)) if truth.any() else None)


def run():
    original, train_x, _, _, classifiers, frozen = fit_beijing()
    model = classifiers["surge"]
    cut = frozen["policies"]["surge"]["cuts"]["classifier"]
    graph = peer_graph(original["PM2.5"].unstack("station"), VALID-pd.Timedelta(hours=LEAD))
    original[WEATHER] = features(original, LEAD)[WEATHER]
    original = original.loc[original.index.get_level_values("time") >= TEST]
    other, audit = read_year(CACHE, START)
    if not original.index.equals(other.index):
        raise ValueError("Station/time grid mismatch")
    level = frozen["level"]
    a, ay = design(original, graph, train_x.columns)
    b, by = design(other, graph, train_x.columns)
    idx = paired(a, b, level)
    left, right = a.loc[idx], b.loc[idx]
    labels = events(ay.loc[idx].to_numpy(), left.lag_0.to_numpy(), level)["surge"]
    new_labels = events(by.loc[idx].to_numpy(), right.lag_0.to_numpy(), level)["surge"]
    out = dict(audit=audit, cut=cut, paired_n=len(idx), uci_n=len(a), alternate_n=len(b),
               changed_labels=int(np.sum(labels != new_labels)),
               alignment=alignment(original["PM2.5"], other["PM2.5"]),
               source_drift=drift(left, right), paired={})
    unpaired = a[a.lag_0 < level]
    truth = events(ay.loc[unpaired.index].to_numpy(), unpaired.lag_0.to_numpy(), level)["surge"]
    out["uci_before_intersection"] = evaluate(unpaired, truth, original["PM2.5"], model, cut)
    groups = dict(uci=[], met=WEATHER, wind=["WSPM","wind_x","wind_y"],
                  pressure=["PRES"], thermal=["TEMP","DEWP","RAIN"],
                  gases=GASES_AND_PM, pollutants=[c for c in left if c not in WEATHER],
                  all_sources=list(left))
    for key, fields in groups.items():
        inputs = replace(left, right, fields)
        out["paired"][key] = evaluate(inputs, labels, original["PM2.5"], model, cut)
    external, _ = read_year()
    c, cy = design(external, graph, train_x.columns)
    out["same_source"] = {}
    for name, panel, x, y in (("old", other, b, by), ("2018", external, c, cy)):
        low = x[x.lag_0 < level]
        truth = events(y.loc[low.index].to_numpy(), low.lag_0.to_numpy(), level)["surge"]
        out["same_source"][name] = evaluate(low, truth, panel["PM2.5"], model, cut)
    out["year_drift"] = drift(b[b.lag_0 < level], c[c.lag_0 < level])
    Path("reports/round7-drift.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for key, result in {**out["paired"], **out["same_source"]}.items():
        print(key, result["hourly"]["tp"], result["surge"]["hits"], result["surge"]["false_runs"])


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
