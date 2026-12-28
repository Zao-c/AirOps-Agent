"""Pre-specified paired CUDA contrasts. The weather oracle never enters the blend."""

import argparse
import json
from time import perf_counter

import torch
from torch import nn

from backend.models.st_nha import STNHA, Trend, Periodic, Covariate
from eval.run_thesis import fit, metrics, measures, predict
from eval.thesis_data import GEO, Panel, ROOT

DROP = {"no_trend": Trend, "no_period": Periodic, "no_cov": Covariate}
CONTRASTS = ("full", "no_transport", *DROP, "minmax", "weather_oracle")
OUT = ROOT / "artifacts/thesis/gpu/ablation"
LOOK, H = 72, 24


def build(variant):
    # Initialize the full network first so every retained weight starts identically.
    model = STNHA(LOOK, H)
    if variant in DROP:
        model.layers = nn.ModuleList(
            b for b in model.layers if not isinstance(b, DROP[variant])
        )
    return model


def prepare(panel, ids, variant):
    result = []
    for group in ids.split(32):
        x, spatial, cov = panel.inputs(group, LOOK, H)
        if variant == "no_transport":
            spatial = x
        if variant == "weather_oracle":
            # Counterfactual only: use realized meteorology (or causal fill where missing).
            future = panel.weather[group[:, None] + torch.arange(H)]
            cov[:, LOOK:, :5] = future.transpose(1, 2).flatten(0, 1)[:, :, :5]
        result.append(((x, spatial, cov), panel.labels(group, H)))
    return result


def diagnostic(y, p):
    data = metrics(y, p)
    zz = list(GEO).index("郑州")
    yt, pt = y[zz :: len(GEO)], p[zz :: len(GEO)]
    for h in (1, 3, 6, 12, 24):
        data[f"ZZ_{h}"] = measures(yt[:, h - 1], pt[:, h - 1])
    ok = yt.isfinite().all(1)
    data["ZZ_daily_mean"] = measures(yt[ok].mean(1), pt[ok].mean(1))
    return data


def run(seeds, variants):
    torch.set_num_threads(4)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    main = Panel("pm2_5")
    later = Panel("pm2_5", main.stats)
    scaled = Panel("pm2_5", minmax=True, fill_mean=main.stats[0])
    scaled_later = Panel("pm2_5", scaled.stats, fill_mean=main.stats[0])
    ids = main.origins("2019", "2022-04-01", LOOK, H, 24)
    ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(42))]
    origins = {
        "train": ids,
        "valid": main.origins("2022-04-01", "2022-08-01", LOOK, H, 24),
        "test": main.origins("2022-08-01", "2023", LOOK, H, 24),
        "external": later.origins("2024", "2025", LOOK, H, 24),
    }
    for seed in seeds:
        for variant in variants:
            start = perf_counter()
            a, b = (scaled, scaled_later) if variant == "minmax" else (main, later)
            data = {
                s: prepare(b if s == "external" else a, t, variant)
                for s, t in origins.items()
            }
            torch.manual_seed(seed)
            model = build(variant).cuda()
            epoch = fit(model, data["train"], data["valid"], a.stats, 8)
            row = dict(
                seed=seed,
                variant=variant,
                epoch=epoch,
                stats=a.stats,
                device=torch.cuda.get_device_name(),
            )
            for split in ("valid", "test", "external"):
                truth = torch.cat([y for _, y in data[split]])
                pred = predict(model, data[split], a.stats)
                row[split] = diagnostic(truth, pred)
            row["seconds"] = perf_counter() - start
            print(
                seed,
                variant,
                epoch,
                [round(row[s]["all"]["mae"], 4) for s in ("valid", "test", "external")],
                round(row["seconds"], 2),
                flush=True,
            )
            stem = OUT / f"{seed}-{variant}"
            stem.with_suffix(".json").write_text(
                json.dumps(row, allow_nan=False, indent=2), encoding="utf8"
            )
            torch.save(
                {k: v.cpu() for k, v in model.state_dict().items()},
                stem.with_suffix(".pt"),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--variants", nargs="+", choices=CONTRASTS, default=CONTRASTS)
    run(**vars(parser.parse_args()))
