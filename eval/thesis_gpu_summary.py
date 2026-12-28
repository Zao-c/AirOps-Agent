"""Audit label coverage and publish the paired GPU study; no training or selection."""

import json
from pathlib import Path
import pandas as pd
import torch

from eval.thesis_ablation import CONTRASTS, build
from eval.run_thesis import measures
from eval.thesis_data import ROOT, Panel, GEO

BASE = ROOT / "artifacts/thesis"
SEEDS = (42, 43, 44)
SPLITS = ("valid", "test", "external")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def table(ablation_only=False):
    rows = []

    def append(group, horizon, seed, model, metric):
        for split in SPLITS:
            for scope, score in metric[split].items():
                rows.append(
                    dict(
                        study=group,
                        horizon=horizon,
                        seed=seed,
                        model=model,
                        split=split,
                        scope=scope,
                        **score,
                    )
                )

    for seed in SEEDS:
        for name in CONTRASTS:
            report = read(BASE / f"gpu/ablation/{seed}-{name}.json")
            assert report["seed"] == seed and report["variant"] == name
            append("ablation", 24, seed, name, report)
        if ablation_only:
            continue
        for h in (24, 168):
            report = read(BASE / f"gpu/pm2_5_72_{h}/{seed}.json")
            tree = read(BASE / f"lightgbm/{h}-{seed}.json")
            assert report["seed"] == tree["seed"] == seed
            assert report["config"]["device"] == "cuda"
            assert report["train_origins"] == tree["windows"]["train"]["origins"]
            for split in SPLITS:
                dates = tree["windows"][split]
                assert report["dates"][split] == [
                    dates["first"],
                    dates["last"],
                    dates["origins"],
                ]
                assert dates["n"] == tree[split]["all"]["n"]
            for name, metrics in {**report["models"], "LightGBM": tree}.items():
                append("comparison", h, seed, name, metrics)
    df = pd.DataFrame(rows)
    if not df.groupby(["horizon", "split", "scope"]).n.nunique().eq(1).all():
        raise ValueError("Nonidentical sample counts")
    if not df[["mae", "rmse", "mape", "r2"]].notna().all().all():
        raise ValueError("Missing metrics")
    return df


def consistency(y, mae=5.06, rmse=6.90):
    """Necessary metric identities, assuming same pooled sample and unweighted errors."""
    v = y[y.isfinite()].double()
    zero = float((v == 0).double().mean())
    rms = float(v.square().mean().sqrt())
    sd = float(v.std(correction=0))
    # Cauchy applied to zero rows and then |e|/y and |e|*y on positive rows.
    positive_mass = max(0, mae - rmse * zero**0.5)
    bound = 100 * positive_mass**2 / ((1 - zero) * rmse * rms)
    return dict(
        n=len(v),
        zeros=int((v == 0).sum()),
        std=sd,
        rms=rms,
        implied_r2=1 - rmse**2 / sd**2,
        required_std=rmse / (1 - 0.97) ** 0.5,
        mape_lower=bound,
    )


def audit():
    p = Panel("pm2_5")
    ids = p.origins("2022-08-01", "2023", 72, 24, 24)
    y = p.labels(ids, 24)[list(GEO).index("郑州") :: len(GEO)]
    return consistency(y)


@torch.no_grad()
def hourly_check():
    """Reissue frozen day-ahead models every hour; score the same valid city-hours."""
    p = Panel("pm2_5")
    ids = p.origins("2022-08-01", "2023", 72, 24, 24)
    zz = list(GEO).index("郑州")
    hours = (ids[:, None] + torch.arange(24)).flatten()
    y = p.truth[hours, zz]
    rows = []
    for seed in SEEDS:
        net = build("full")
        net.load_state_dict(
            torch.load(
                BASE / f"gpu/ablation/{seed}-full.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        net.eval()
        for mode, starts in [("fixed", ids), ("hourly", hours)]:
            predictions = []
            for group in starts.split(64):
                inputs = p.inputs(group, 72, 24)
                # City coupling has already been computed in Panel.spatial.
                pred = net(*(v[zz :: len(GEO)] for v in inputs))
                predictions.append(pred[:, 0] if mode == "hourly" else pred.flatten())
            est = (torch.cat(predictions) * p.stats[1] + p.stats[0]).clamp_min(0)
            rows.append(dict(seed=seed, mode=mode, **measures(y, est)))
    return pd.DataFrame(rows)


def summarize(df):
    grouped = df.groupby(["study", "horizon", "split", "scope", "model"], sort=False)
    result = grouped.agg(
        n=("n", "first"),
        runs=("seed", "size"),
        mae=("mae", "mean"),
        mae_sd=("mae", "std"),
        rmse=("rmse", "mean"),
        mape=("mape", "mean"),
        r2=("r2", "mean"),
    )
    assert result.runs.eq(len(SEEDS)).all()
    return result.reset_index()


if __name__ == "__main__":
    torch.set_num_threads(3)
    data = table()
    results = summarize(data)
    print(audit())
    check = hourly_check()
    check.to_csv(ROOT / "reports/thesis-gpu-hourly.csv", index=False)
    print(check)
    for suffix, frame in [("runs", data), ("results", results)]:
        frame.to_csv(
            ROOT / f"reports/thesis-gpu-{suffix}.csv", index=False, float_format="%.7f"
        )
    print(
        results.query("scope=='all' and split=='external'")
        .round(4)
        .to_string(index=False)
    )
