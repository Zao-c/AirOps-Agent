"""Run from AirOps root with python -m eval.run_thesis."""

import argparse
from copy import deepcopy
import json
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize

from backend.models.st_nha import MODELS
from eval.thesis_data import GEO, LIMIT, ROOT, Panel


def batches(panel, ids, look, horizon):
    for group in ids.split(32):
        yield panel.inputs(group, look, horizon), panel.labels(group, horizon)


@torch.no_grad()
def predict(model, data, stats, microbatch=None):
    model.eval()
    device = next(model.parameters()).device
    return (
        torch.cat(
            [
                model(*(v[part].to(device) for v in x))
                for x, y in data
                for part in chunks(len(y), microbatch)
            ]
        )
        .cpu()
        .mul(stats[1])
        .add(stats[0])
        .clamp_min(0)
    )


def chunks(n, size):
    step = size or n
    return (slice(i, i + step) for i in range(0, n, step))


def fit(model, train, val, stats, epochs, microbatch=None):
    device = next(model.parameters()).device
    opt = torch.optim.Adam(
        model.parameters(),
        lr=0.003,
        **({"fused": True} if device.type == "cuda" else {}),
    )
    best = float("inf")
    target = torch.cat([y for _, y in val])
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(train)):
            x, y = train[i]
            opt.zero_grad()
            if device.type == "cuda":
                mask = y.isfinite().to(device)
                target_z = ((y.to(device) - stats[0]) / stats[1]).nan_to_num()
                # Accumulate the same global masked MSE, including the short final chunk.
                count = mask.sum()
                for part in chunks(len(y), microbatch):
                    residual = model(*(v[part].to(device) for v in x)) - target_z[part]
                    loss = residual.square().masked_fill(~mask[part], 0).sum() / count
                    loss.backward()
            else:
                mask = y.isfinite()
                loss = ((model(*x)[mask] - (y[mask] - stats[0]) / stats[1]) ** 2).mean()
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        score = (predict(model, val, stats, microbatch) - target).abs().nanmean().item()
        if score < best:
            best, weights, chosen = score, deepcopy(model.state_dict()), epoch + 1
    model.load_state_dict(weights)
    return chosen


def measures(y, p):
    m = torch.isfinite(y)
    y, p = y[m].double(), p[m].double()
    if not len(y):
        return {"n": 0}
    err = (p - y).abs()
    positive = y > 0
    return dict(
        n=len(y),
        mae=err.mean().item(),
        rmse=err.square().mean().sqrt().item(),
        mape=(100 * err[positive] / y[positive]).mean().item()
        if positive.any()
        else None,
        r2=(1 - err.square().sum() / ((y - y.mean()) ** 2).sum()).item()
        if y.var(correction=0) > 0
        else None,
    )


def metrics(y, p):
    zz = list(GEO).index("郑州")
    result = {
        "all": measures(y, p),
        "Zhengzhou": measures(y[zz :: len(GEO)], p[zz :: len(GEO)]),
    }
    for h in [1, 3, 6, 12, 24, 48, 72, 168]:
        if h <= y.size(1):
            result[str(h)] = measures(y[:, h - 1], p[:, h - 1])
    return result


def calibrate(val, y):
    # One convex combination per lead band. All weights frozen before either test.
    design = torch.stack(val, -1).double().numpy()
    coef = np.zeros((y.size(1), len(val)))
    for lo, hi in [(0, 3), (3, 6), (6, 12), (12, 24), (24, y.size(1))]:
        if lo >= y.size(1):
            break
        obs = y[:, lo:hi].numpy()
        mask = np.isfinite(obs)
        a = design[:, lo:hi][mask]
        b = obs[mask]
        result = minimize(
            lambda w: np.abs((a * w).sum(1) - b).mean(),
            np.ones(len(val)) / len(val),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(val),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        )
        if not result.success:
            raise RuntimeError(result.message)
        coef[lo:hi] = result.x
    return torch.tensor(coef, dtype=torch.float32)


def run(args):
    torch.set_num_threads(4)
    look, h = args.look, args.horizon
    family = "thesis" if args.device == "cpu" else "thesis/gpu"
    out = ROOT / "artifacts" / family / f"{args.target}_{look}_{h}"
    out.mkdir(exist_ok=True, parents=True)
    if args.device == "cuda":
        print(
            torch.__version__,
            torch.cuda.get_device_name(),
            torch.cuda.mem_get_info(),
            flush=True,
        )
    main = Panel(args.target)
    later = Panel(args.target, main.stats)
    train_ids = main.origins("2019", "2022-04-01", look, h, 24)
    train = list(
        batches(
            main,
            train_ids[
                torch.randperm(
                    len(train_ids), generator=torch.Generator().manual_seed(42)
                )
            ],
            look,
            h,
        )
    )
    data, dates = {}, {}
    for key, p, start, end in [
        ("valid", main, "2022-04-01", "2022-08-01"),
        ("test", main, "2022-08-01", "2023"),
        ("external", later, "2024", "2025"),
    ]:
        ids = p.origins(start, end, look, h, 24)
        data[key] = list(batches(p, ids, look, h))
        dates[key] = p.time[ids.numpy()]
    truth = {k: torch.cat([y for _, y in v]) for k, v in data.items()}
    metadata = dict(
        config=vars(args),
        stats=main.stats,
        train_origins=len(train_ids),
        dates={k: [str(d[0]), str(d[-1]), len(d)] for k, d in dates.items()},
    )
    print(metadata, flush=True)
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        report = dict(metadata, seed=seed, models={})
        preds = {
            k: {
                "Persistence": torch.cat([x[0][:, -1:] for x, _ in v]).expand(-1, h)
                * main.stats[1]
                + main.stats[0]
            }
            for k, v in data.items()
        }

        def record(name, **info):
            row = {k: metrics(y, preds[k][name]) for k, y in truth.items()}
            report["models"][name] = dict(row, **info)
            print(
                seed,
                name,
                [round(v["all"]["mae"], 4) for v in row.values()],
                info,
                flush=True,
            )

        record("Persistence")
        for name, cls in MODELS.items():
            torch.manual_seed(seed)
            model = cls(look, h).to(args.device)
            start = perf_counter()
            path = out / f"{seed}-{name}.pt"
            microbatch = (
                args.fft_batch if name == "TimesNet" and args.device == "cuda" else None
            )
            if args.resume and path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=True)
                for key in ("look", "horizon", "target", "device", "epochs"):
                    if saved["config"][key] != vars(args)[key]:
                        raise ValueError(f"Incompatible checkpoint {path}")
                if saved["stats"] != main.stats or saved["name"] != name:
                    raise ValueError(f"Invalid normalization or model {path}")
                model.load_state_dict(saved["weights"])
                chosen = saved.get("epoch")
            else:
                print("training", seed, name, "microbatch", microbatch, flush=True)
                chosen = fit(
                    model, train, data["valid"], main.stats, args.epochs, microbatch
                )
                torch.save(
                    dict(
                        metadata,
                        name=name,
                        epoch=chosen,
                        weights={k: v.cpu() for k, v in model.state_dict().items()},
                    ),
                    path,
                )
            for k, v in data.items():
                preds[k][name] = predict(model, v, main.stats, microbatch)
            if args.device == "cuda":
                torch.cuda.empty_cache()
            record(
                name,
                epoch=chosen,
                seconds=round(perf_counter() - start, 2),
                parameters=sum(p.numel() for p in model.parameters()),
            )
        weights = calibrate(list(preds["valid"].values()), truth["valid"])
        report["blend"] = dict(order=list(preds["valid"]), weights=weights.tolist())
        for k, v in preds.items():
            v["Blend"] = (torch.stack(list(v.values()), -1) * weights).sum(-1)
        record("Blend")
        err = (truth["external"] - preds["external"]["Blend"]).abs().nan_to_num()
        i, j = np.unravel_index(err.argmax().item(), err.shape)
        report["largest_external_error"] = dict(
            city=list(GEO)[i % len(GEO)],
            start=str(dates["external"][i // len(GEO)]),
            lead=int(j + 1),
            actual=float(truth["external"][i, j]),
            predictions={k: float(v[i, j]) for k, v in preds["external"].items()},
        )
        (out / f"{seed}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=LIMIT, default="pm2_5")
    parser.add_argument("--look", type=int, default=72)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fft-batch", type=int, default=None)
    run(parser.parse_args())
