"""Train once, freeze cutoffs before opening the 2019 files."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .beijing_panel import VALID
from .bj2018 import read_year
from .fetch_overlap import CACHE, START
from .run_pm_sequence import WINDOW
from .run_round3_beijing import WEATHER, GASES_AND_PM
from .run_round5_beijing import LEAD
from .run_round6_beijing import fit_beijing
from .run_round7_rolling import score
from .seasonal_budget import lock, apply_plan, online
from .station_peers import peer_graph, peer_features


def inputs(panel, graph, columns, window=WINDOW):
    grouped = panel["PM2.5"].groupby(level="station")
    # Availability depends only on the required observations at issue.
    x = pd.DataFrame({f"lag_{i}": grouped.shift(i) for i in range(window)}).dropna()
    x = x.loc[x.lag_0 < 240]
    peers = peer_features(panel["PM2.5"].unstack("station"), graph)
    x = x.join(panel[WEATHER + GASES_AND_PM]).join(peers).loc[:, columns]
    target = grouped.shift(-LEAD).loc[x.index]
    truth = ((target >= 240) & (target - x.lag_0 >= 100)).astype(float).where(target.notna())
    return x, truth


def stream(panel, graph, columns, model, window=WINDOW):
    x, truth = inputs(panel, graph, columns, window)
    probability = model.predict_proba(x.to_numpy(np.float32))[:, 1]
    return pd.DataFrame({"prob": probability, "truth": truth}, index=x.index)


def evaluate(panel, frame, plan):
    flags, quarters = apply_plan(frame, plan)
    known = frame.truth.notna()
    results = {}
    for name, values in flags.items():
        result = score(panel["PM2.5"], frame.truth[known].to_numpy(bool), values[known])
        result["unknown_target_alarms"] = int(values[~known].sum())
        results[name] = result
    # Post-hoc: isolate the effect of omitting the calibration budget while
    # keeping the online guard. This never changes the five locked arms.
    exploratory = {}
    parts = []
    for quarter, block in frame.groupby(frame.index.get_level_values("time").to_period("Q")):
        candidate = online(block, plan[quarter.quarter]["cuts"]["minimum"])
        fp = int((candidate & block.truth.eq(0)).sum())
        if fp > quarters[str(quarter)]["budget"]:
            raise AssertionError("Exploratory policy exceeded the quarterly budget")
        exploratory[str(quarter)] = fp
        parts.append(candidate)
    alternate = pd.concat(parts).reindex(frame.index)
    extra = score(panel["PM2.5"], frame.truth[known].to_numpy(bool), alternate[known])
    extra.update(quarter_fp=exploratory, unknown_target_alarms=int(alternate[~known].sum()))
    return dict(plan=plan, quarters=quarters, results=results, issued_slots=len(frame),
                posthoc_minimum_with_online_only=extra,
                missing_target=int((~known).sum()))


def run():
    train, x, _, _, classifiers, frozen = fit_beijing()
    graph = peer_graph(train["PM2.5"].unstack("station"), VALID-pd.Timedelta(hours=LEAD))
    model = classifiers["surge"]
    cut = frozen["policies"]["surge"]["cuts"]["classifier"]
    prior, prior_audit = read_year(CACHE, START)
    hist = stream(prior, graph, x.columns, model)
    base, base_audit = read_year()
    reference = json.loads(Path("reports/round7-rolling.json").read_text(encoding="utf8"))
    b = stream(base, graph, x.columns, model)
    check = evaluate(base, b, lock(hist, pd.Timestamp("2018-01-01"), cut))
    actual = json.loads(json.dumps(check["results"]["frozen"]))
    expected = reference["results"]["frozen"]
    if (reference["source_sha256"] != base_audit["sha256"] or
            any(actual[k] != expected[k] for k in ("hourly", "surge"))):
        raise ValueError("Frozen 2018 results changed")
    print("Reproduced 2018", actual["hourly"], flush=True)
    plan = lock(pd.concat([hist, b], verify_integrity=True), pd.Timestamp("2019-01-01"), cut)
    print("Locked before 2019 read", plan, flush=True)
    panel, audit = read_year(Path(".tmp/bj2019"), "2019-01-01")
    frame = stream(panel, graph, x.columns, model)
    new = evaluate(panel, frame, plan)
    output = dict(source=[prior_audit, base_audit, audit], replay2018=check, holdout2019=new)
    Path("reports/round8-seasonal.json").write_text(json.dumps(output, indent=2, allow_nan=False)
                                                    + "\n", encoding="utf8")
    for key, r in new["results"].items():
        print(key, r["hourly"], r["surge"]["hits"], r["surge"]["false_runs"])


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
