"""Run from repository root with python -m eval.run_beijing."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from .beijing_models import estimators
from .beijing_panel import ARCHIVE, HORIZONS, features, paired, periods, read_panel


def scores(actual, pred):
    if not actual.index.equals(pred.index) or not np.isfinite(pred.values).all():
        raise ValueError("All forecasts must cover the exact paired sample")
    return pred.sub(actual, axis=0).abs().mean().to_dict()


def choose(actual, pred):
    """Select fixed lead-specific estimator by validation MAE, ties favor simplicity."""
    return min(scores(actual, pred).items(), key=lambda item: item[1])[0]


def benchmark(panel, h):
    paired_rows = paired(panel, h)
    split = periods(paired_rows.index, h)
    train = paired_rows.loc[split["train"]]
    validation = paired_rows.loc[split["validation"]]
    val = validation.drop(columns="target").copy()
    timings = {}
    fitted = {}
    for enriched in (False, True):
        design = features(panel, h, enriched).loc[paired_rows.index]
        for family, model in estimators().items():
            key = ("weather_" if enriched else "history_") + family
            start = perf_counter()
            model.fit(design.loc[train.index], train.target)
            val[key] = model.predict(design.loc[validation.index]).clip(0)
            timings[key] = {"fit_and_validate_s": perf_counter() - start}
            fitted[key] = (model, design)
    winner = choose(validation.target, val)
    print(
        f"{h} h validation winner: {winner}", scores(validation.target, val), flush=True
    )

    # No model refits or tuning after this point.
    test = paired_rows.loc[split["test"]]
    pred = test.drop(columns="target").copy()
    for key, (model, design) in fitted.items():
        batch = design.loc[test.index]
        start = perf_counter()
        pred[key] = model.predict(batch).clip(0)
        timings[key]["test_predict_s"] = perf_counter() - start
    actual = test.target
    result = scores(actual, pred)
    print(f"{h} h test MAE: {result[winner]:.3f}", flush=True)
    station_scores = {}
    for station, group in pred.groupby(level="station"):
        station_scores[station] = {
            "n": len(group),
            "mae": scores(actual.loc[group.index], group),
        }
    errors = pred[winner].sub(actual).abs()
    station, t = errors.idxmax()
    return {
        "train_n": len(train),
        "validation_n": len(val),
        "test_n": len(test),
        "validation_mae": scores(validation.target, val),
        "selected": winner,
        "test_mae": result,
        "station_test": station_scores,
        "timings": timings,
        "largest_absolute_error": {
            "station": station,
            "issue": str(t),
            "target": float(actual.loc[(station, t)]),
            "forecast": float(pred.at[(station, t), winner]),
            "persistence": float(pred.at[(station, t), "persistence"]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/beijing_results.json")
    )
    args = parser.parse_args()
    start = perf_counter()
    panel = read_panel(args.archive)
    report = {
        "source": "Chen S. (2017), UCI Beijing Multi-Site Air Quality, DOI 10.24432/C5RK5G, CC BY 4.0",
        "archive_sha256": sha256(args.archive.read_bytes()).hexdigest(),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "observed_rows": len(panel),
        "missing_pm25": int(panel["PM2.5"].isna().sum()),
    }
    with threadpool_limits(limits=2):
        report["hours"] = {h: benchmark(panel, h) for h in HORIZONS}
    report["elapsed_s"] = perf_counter() - start
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
