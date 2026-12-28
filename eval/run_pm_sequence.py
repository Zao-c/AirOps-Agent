"""Time holdout with matched samples across all models. Fit only on the first two years."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .beijing_models import estimators
from .beijing_panel import periods, read_panel
from .sequence_pm import HORIZON, WINDOW


def rows(panel, horizon=HORIZON):
    # read_panel has checked a complete, sorted hourly time grid per station.
    pm = panel["PM2.5"].groupby(level="station")
    frame = pd.DataFrame(
        {f"lag_{lag}": pm.shift(lag) for lag in reversed(range(WINDOW))}
    )
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive")
    frame["target"] = pm.shift(-horizon)
    return frame.dropna()


def metrics(y, p, tail, cut):
    high = y >= tail
    alert = p >= cut
    errors = np.abs(y - p)
    tp = int((high & alert).sum())
    fp = int((~high & alert).sum())
    fn = int((high & ~alert).sum())
    return dict(
        n=len(y),
        mae=float(errors.mean()),
        high_n=int(high.sum()),
        high_mae=float(errors[high].mean()) if high.any() else None,
        tp=tp,
        fp=fp,
        fn=fn,
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        cut=float(cut),
    )


def calibrate(y, p, tail, max_fp):
    """Maximize validation F1 at or below the persistence false-positive count."""
    options = [metrics(y, p, tail, tail * k / 100) for k in range(60, 151, 5)]
    options.append(metrics(y, p, tail, float(p.max()) + 1))
    allowed = [m for m in options if m["fp"] <= max_fp]
    return max(allowed, key=lambda m: (m["f1"], -m["fp"]))


def run(reuse=False):
    import torch

    from .sequence_pm import fit, load_model, predict

    start = perf_counter()
    panel = read_panel()
    data = rows(panel)
    cuts = periods(data.index, HORIZON)

    def xy(split):
        df = data.loc[cuts[split]]
        return df.iloc[:, :-1].to_numpy(dtype=np.float32), df.target.to_numpy()

    train, y_train = xy("train")
    val, y_val = xy("validation")
    tail = float(np.quantile(y_train, 0.95))
    print("train n", len(train), "P95", tail, "validation n", len(val), flush=True)
    results = {
        "train_n": len(train),
        "train_p95": tail,
        "torch": str(torch.__version__),
        "models": {},
        "window": WINDOW,
        "horizon": HORIZON,
        "source": "Chen S. (2017) UCI 501 DOI 10.24432/C5RK5G CC BY 4.0",
        "seed": 2026,
        "reused_weights": reuse,
    }
    tree = estimators()["hist_gb"]

    def baseline(x):
        return x[:, -1]

    def tree_pred(x):
        return tree.predict(x).clip(0)

    funcs = {"persistence": baseline, "hist_gb": tree_pred}
    for name in ("persistence", "hist_gb", "lstm", "transformer"):
        t = perf_counter()
        if name == "hist_gb":
            tree.fit(train, y_train)
        if name in ("lstm", "transformer"):
            path = Path(f".tmp/pm_{name}.pt")
            if not reuse:
                model = fit(name, train, y_train)
                torch.save({"family": name, "weights": model.state_dict()}, path)
            frozen = load_model(path)
            funcs[name] = lambda x, m=frozen: predict(m, x)
        p = funcs[name](val)
        m = metrics(y_val, p, tail, tail)
        print(name, "validation", m, flush=True)
        results["models"][name] = {
            "fit_validate_s": perf_counter() - t,
            "validation": m,
        }
        limit = results["models"]["persistence"]["validation"]["fp"]
        tuned = m if name == "persistence" else calibrate(y_val, p, tail, limit)
        results["models"][name]["validation_calibrated"] = tuned
    x_test, y_test = xy("test")
    for name, fn in funcs.items():
        t = perf_counter()
        pred = fn(x_test)
        config = results["models"][name]
        config["infer_s"] = perf_counter() - t
        config["test"] = metrics(y_test, pred, tail, tail)
        config["test_calibrated"] = metrics(
            y_test, pred, tail, config["validation_calibrated"]["cut"]
        )
        worst = int(np.argmax(np.abs(y_test - pred)))
        station, issue = data.index[cuts["test"]][worst]
        config["worst"] = {
            "station": station,
            "issue": str(issue),
            "actual": float(y_test[worst]),
            "predicted": float(pred[worst]),
        }
        print(name, "test", config["test_calibrated"], flush=True)
    results["elapsed_s"] = perf_counter() - start
    Path("reports/round2-sequences.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Use existing .tmp neural checkpoints for review.",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run(args.reuse)
