"""Matched +6h Beijing ablation. Freeze features, weights and cut on validation."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .beijing_models import estimators
from .beijing_panel import features, periods, read_panel
from .run_pm_sequence import HORIZON, WINDOW, calibrate, metrics, rows

WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wind_x", "wind_y"]
GASES_AND_PM = ["PM10", "NO2", "O3", "CO", "SO2"]


def choose(scores):
    """Minimize peak error subject to two validation constraints."""
    base = scores["hist_gb"]
    eligible = [
        name
        for name, score in scores.items()
        if score["mae"] <= base["mae"] and score["f1"] >= base["f1"]
    ]
    return min(eligible, key=lambda key: scores[key]["high_mae"])


def design(panel):
    data = rows(panel)
    extra = features(panel, HORIZON)[WEATHER + GASES_AND_PM]
    return data.drop(columns="target").join(extra, validate="1:1"), data.target


def worst_miss(targets, forecast, current, tail, cut):
    missed = (targets.to_numpy() >= tail) & (forecast < cut)
    if not missed.any():
        return None
    i = np.where(missed, targets.to_numpy() - forecast, -np.inf).argmax()
    station, issue = targets.index[i]
    return dict(
        station=station,
        issue=str(issue),
        current=float(current[i]),
        actual=float(targets.iloc[i]),
        predicted=float(forecast[i]),
    )


def run():
    start = perf_counter()
    frame, target = design(read_panel())
    masks = periods(frame.index, HORIZON)
    train, val = masks["train"], masks["validation"]
    y = target.to_numpy()
    tail = float(np.quantile(y[train], 0.95))
    current = frame.lag_0.to_numpy(np.float32)
    reference = metrics(y[val], current[val], tail, tail)
    history = [col for col in frame if col.startswith("lag_")]
    full = history + WEATHER + GASES_AND_PM
    configs = {
        "hist_gb": (history, 1),
        "weather": (history + WEATHER, 1),
        "full": (full, 1),
        "full_1.5": (full, 1.5),
        "full_2": (full, 2),
    }
    models = {}
    scores = {}
    results = {"persistence": {"validation_calibrated": reference}}
    for name, (cols, weight) in configs.items():
        t = perf_counter()
        x = frame.loc[train, cols].to_numpy(np.float32)
        weights = None if weight == 1 else np.where(y[train] >= tail, weight, 1.0)
        model = estimators()["hist_gb"].fit(x, y[train], sample_weight=weights)
        models[name] = model
        pred = model.predict(frame.loc[val, cols].to_numpy(np.float32)).clip(0)
        scores[name] = calibrate(y[val], pred, tail, reference["fp"])
        results[name] = dict(
            features=cols,
            weight=weight,
            validation=metrics(y[val], pred, tail, tail),
            validation_calibrated=scores[name],
            fit_validate_s=perf_counter() - t,
        )
        print(name, scores[name], flush=True)

    selected = choose(scores)
    print("Validation choice", selected, flush=True)
    test = masks["test"]
    for name, record in results.items():
        pred = current[test]
        if name in models:
            x_test = frame.loc[test, record["features"]].to_numpy(np.float32)
            pred = models[name].predict(x_test).clip(0)
        cut = record["validation_calibrated"]["cut"]
        record["test"] = metrics(y[test], pred, tail, tail)
        record["test_calibrated"] = metrics(y[test], pred, tail, cut)
        record["worst_miss"] = worst_miss(target[test], pred, current[test], tail, cut)
        print(name, record["test_calibrated"], flush=True)
    report = dict(
        source="Chen S. (2017) UCI 501 DOI 10.24432/C5RK5G CC BY 4.0",
        train_n=int(train.sum()),
        train_p95=tail,
        window=WINDOW,
        horizon=HORIZON,
        validation_choice=selected,
        models=results,
        elapsed_s=perf_counter() - start,
    )
    Path("reports/round3-beijing.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
