"""Direct high-event classifier. Fit and set its operating point on Beijing alone."""

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from .transfer_cities import read_external
from .beijing_panel import read_panel, periods
from .run_pm_sequence import HORIZON, rows


def cutoff(y, prob, fp_budget):
    """Maximize F1 within a validation-only FP budget, break ties conservatively."""
    precision, recall, thresholds = precision_recall_curve(y, prob)
    precision = precision[:-1]
    recall = recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    negatives = np.sort(prob[~y])
    fp = len(negatives) - np.searchsorted(negatives, thresholds, side="left")
    ok = fp <= fp_budget
    if not ok.any():
        return float(np.nextafter(prob.max(), np.inf))
    return float(thresholds[ok & (f1 == f1[ok].max())][-1])


def counts(y, alarms):
    tp = int(np.sum(y & alarms))
    fp = int(np.sum(~y & alarms))
    fn = int(np.sum(y & ~alarms))
    return dict(
        n=len(y),
        high_n=int(y.sum()),
        tp=tp,
        fp=fp,
        fn=fn,
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
    )


def run():
    data = rows(read_panel())
    split = periods(data.index, HORIZON)
    train = data[split["train"]]
    tail = float(train.target.quantile(0.95))

    def unpack(df):
        return df.iloc[:, :-1].to_numpy(np.float32), df.target.to_numpy() >= tail

    x, y = unpack(train)
    model = HistGradientBoostingClassifier(
        max_iter=75,
        max_leaf_nodes=15,
        min_samples_leaf=60,
        learning_rate=0.07,
        early_stopping=False,
        random_state=2026,
    )
    model.fit(x, y)
    xv, yv = unpack(data[split["validation"]])
    budget = counts(yv, xv[:, -1] >= tail)["fp"]
    p = model.predict_proba(xv)[:, 1]
    print(
        "validation reference",
        counts(yv, xv[:, -1] >= tail),
        "classifier",
        counts(yv, p >= 0.5),
        flush=True,
    )
    cut = cutoff(yv, p, budget)

    def score(df):
        x, y = unpack(df)
        prob = model.predict_proba(x)[:, 1]
        return {
            "persist": counts(y, x[:, -1] >= tail),
            "default": counts(y, prob >= 0.5),
            "tuned": counts(y, prob >= cut),
        }

    report = {
        "event_threshold": tail,
        "validation_fp_budget": budget,
        "cut": cut,
        "validation": score(data[split["validation"]]),
        "beijing": score(data[split["test"]]),
    }
    ext = read_external()
    report["external"] = score(ext)
    report["cities"] = {
        city: score(df)
        for city, df in ext.groupby(ext.index.get_level_values(0).str.split("/").str[0])
    }
    print(report["beijing"], report["external"])
    Path("reports/round2-alerts.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
