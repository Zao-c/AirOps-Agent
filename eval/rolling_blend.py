"""Exploratory follow-up, not a second independent holdout. No parameter fitting on future labels."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .sequence_pm import HORIZON


def blend_site(site):
    if not site.index.is_monotonic_increasing or not site.index.is_unique:
        raise ValueError("A single chronological station is required")
    weights = np.linspace(0, 1, 5)
    pred = (
        site.base.to_numpy()[:, None] * (1 - weights)
        + site.deep.to_numpy()[:, None] * weights
    )
    # Loss for a forecast issued at t is observable only after t + 6h.
    losses = pd.DataFrame(
        np.abs(pred - site.target.to_numpy()[:, None]),
        index=site.index + pd.Timedelta(hours=HORIZON),
    )
    # Forecast issuance and observation availability are different clocks.
    # Preserve gaps on both clocks instead of shifting by row count.
    timeline = losses.index.union(site.index).sort_values()
    past = (
        losses.reindex(timeline)
        .rolling("30D", closed="left", min_periods=168)
        .mean()
        .loc[site.index]
    )
    choice = past.fillna(np.inf).to_numpy().argmin(axis=1)
    return pred[np.arange(len(site)), choice], weights[choice]


def run():
    import torch

    from .run_pm_sequence import metrics
    from .sequence_pm import load_model, predict
    from .transfer_cities import read_external

    torch.set_num_threads(2)
    frame = read_external()
    saved = json.loads(Path("reports/round2-sequences.json").read_text(encoding="utf8"))
    level = saved["train_p95"]
    cut = saved["models"]["transformer"]["validation_calibrated"]["cut"]
    x = frame.iloc[:, :-1].to_numpy(dtype=np.float32)
    frame["deep"] = predict(load_model(".tmp/pm_transformer.pt"), x)
    frame["base"] = x[:, -1]
    pieces = []
    for name, site in frame.groupby(level=0):
        local = site.droplevel(0).copy()
        local["blend"], local["weight"] = blend_site(local)
        local["city"] = name.split("/")[0]
        pieces.append(local)
    hourly = pd.concat(pieces)

    def score(df):
        # Blend the pre-existing Beijing operating points with the same weight.
        limits = (1 - df.weight.to_numpy()) * level + df.weight.to_numpy() * cut
        y, p = df.target.to_numpy(), df.blend.to_numpy()
        result = metrics(y, p, level, level)
        alert = p >= limits
        result.update(
            fp_adaptive=int(np.sum(alert & (y < level))),
            fn_adaptive=int(np.sum(~alert & (y >= level))),
            mean_transformer_weight=float(df.weight.mean()),
        )
        return result

    out = {
        "all": score(hourly),
        "cities": {city: score(group) for city, group in hourly.groupby("city")},
    }
    Path("reports/round2-rolling.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(out["all"])


if __name__ == "__main__":
    run()
