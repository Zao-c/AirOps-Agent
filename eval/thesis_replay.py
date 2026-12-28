"""Replay a frozen research run on a local date. No training, no API side effects."""

import argparse
import json
import pandas as pd
import torch

from backend.models.st_nha import MODELS
from eval.thesis_data import GEO, ROOT, Panel


@torch.inference_mode()
def forecast(folder, seed, panel, ids):
    report = json.loads((folder / f"{seed}.json").read_text(encoding="utf8"))
    cfg = report["config"]
    look, h = cfg["look"], cfg["horizon"]
    if list(panel.stats) != report["stats"]:
        raise ValueError("Normalization does not match checkpoint")
    inputs = panel.inputs(ids, look, h)
    mean, std = panel.stats
    result = {"Persistence": (inputs[0][:, -1:] * std + mean).expand(-1, h)}
    for name, cls in MODELS.items():
        state = torch.load(
            folder / f"{seed}-{name}.pt", map_location="cpu", weights_only=True
        )
        if (
            state["name"] != name
            or any(
                state["config"].get(k) != cfg.get(k)
                for k in ("target", "look", "horizon", "epochs", "device")
            )
            or list(state["stats"]) != report["stats"]
        ):
            raise ValueError(f"Incompatible checkpoint for {name}")
        model = cls(look, h)
        model.load_state_dict(state["weights"])
        result[name] = (model.eval()(*inputs) * std + mean).clamp_min(0)
    blend = report["blend"]
    values = torch.stack([result[k] for k in blend["order"]], -1)
    result["Blend"] = (values * torch.tensor(blend["weights"])).sum(-1)
    return result


def replay(start, city, horizon, seed, gpu_study=False):
    family = "artifacts/thesis/gpu" if gpu_study else "artifacts/thesis"
    folder = ROOT / family / f"pm2_5_72_{horizon}"
    report = json.loads((folder / f"{seed}.json").read_text(encoding="utf8"))
    t = pd.Timestamp(start)
    if (
        t != t.normalize()
        or t.year not in (2022, 2024)
        or t < pd.Timestamp("2022-08-01")
    ):
        raise ValueError("Choose a local midnight in Aug-Dec 2022 or 2024")
    panel = Panel("pm2_5", tuple(report["stats"]) if t.year == 2024 else None)
    ids = panel.origins(
        t, t + pd.Timedelta(hours=horizon), 72, horizon, 24, require_truth=False
    )
    if len(ids) != 1 or panel.time[int(ids[0])] != t:
        raise ValueError("Insufficient history or time outside replay range")
    results = forecast(folder, seed, panel, ids)
    idx = list(GEO).index(city)
    frame = pd.DataFrame({k: v[idx].numpy() for k, v in results.items()})
    frame.insert(0, "hour", pd.date_range(t, periods=horizon, freq="h"))
    frame["actual"] = panel.labels(ids, horizon)[idx].numpy()
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-02-24")
    parser.add_argument("--city", default="濮阳", choices=list(GEO))
    parser.add_argument("--horizon", type=int, choices=[24, 168], default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-study", action="store_true")
    torch.set_num_threads(4)
    print(
        replay(**vars(parser.parse_args())).to_string(
            index=False, float_format="{:.2f}".format
        )
    )
