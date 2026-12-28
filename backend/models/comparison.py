"""Point-in-time inference from locally trained Henan research checkpoints."""

from functools import lru_cache
import json
import logging
from threading import Lock
import lightgbm
import numpy as np
import pandas as pd
from backend.models.henan import ROOT, GEO, read, from_observations
from backend.models.surge import LEADS, LEVEL, RISE, features, screen

BASE = ROOT / "artifacts/thesis"
SEED = 42
NAMES = ("LightGBM", "ST-NHA", "Blend")
LOG = logging.getLogger(__name__)
LOCK = Lock()


@lru_cache(maxsize=1)
def panel():
    source = read("空气质量", 2024, ["time", "cityname", "pm2_5"]).pm2_5
    dates = pd.date_range("2024", "2025", freq="h", inclusive="left")
    df = source.unstack().reindex(index=dates, columns=list(GEO)).astype("float32")
    return df.where((df >= 0) & (df <= 500))


@lru_cache(maxsize=1)
def store():
    frame = panel()
    return from_observations(frame.index, frame.to_numpy())


def tree(city, start, h):
    data = store()
    i = data.time_index(start) - 1
    x = data.features(
        np.full(h, i), np.full(h, data.city_ids[city]), np.arange(1, h + 1), data.pm25
    )
    model = lightgbm.Booster(model_file=str(BASE / f"lightgbm/{h}-{SEED}.lgb.txt"))
    return model.predict(x, num_threads=2).clip(min=0)


@lru_cache(maxsize=2)
def network_panel(stats):
    from eval.thesis_data import Panel

    p = Panel("pm2_5", stats)
    if not np.array_equal(p.truth.numpy(), panel().to_numpy(), equal_nan=True):
        raise ValueError("Misaligned panel")
    return p


def neural(city, start, h, blend):
    import torch
    from backend.models.st_nha import STNHA
    from eval.thesis_replay import forecast

    folder = BASE / f"gpu/pm2_5_72_{h}"
    report = json.loads((folder / f"{SEED}.json").read_text(encoding="utf8"))
    if (
        report["config"]["horizon"] != h
        or report["config"]["look"] != 72
        or report["config"]["target"] != "pm2_5"
    ):
        raise ValueError("Incompatible comparison model")
    p = network_panel(tuple(report["stats"]))
    ids = torch.tensor([p.time.get_loc(start)])
    idx = list(GEO).index(city)
    if blend:
        values = forecast(folder, SEED, p, ids)
        return {k: values[k][idx].numpy() for k in ("ST-NHA", "Blend")}
    state = torch.load(
        folder / f"{SEED}-ST-NHA.pt", map_location="cpu", weights_only=True
    )
    if list(state["stats"]) != report["stats"] or state["name"] != "ST-NHA":
        raise ValueError("Incompatible weights")
    model = STNHA(72, h)
    model.load_state_dict(state["weights"])
    with torch.inference_mode():
        pred = model.eval()(*p.inputs(ids, 72, h))[idx] * p.stats[1] + p.stats[0]
    return {"ST-NHA": pred.clamp_min(0).numpy()}


def window(city, start, h):
    t = pd.Timestamp(start)
    if (
        city not in GEO
        or h not in (24, 168)
        or t != t.normalize()
        or not pd.Timestamp("2024-01-04")
        <= t
        <= pd.Timestamp("2025") - pd.Timedelta(hours=h)
    ):
        raise ValueError("请选择河南 17 城及完整的 2024 年预测窗口。")
    return t


def compare(city, start, horizon, models):
    t = window(city, start, horizon)
    if not models or not set(models) <= set(NAMES):
        raise ValueError("请至少选择一种受支持的模型。")
    with LOCK:
        pm = panel()
        i = pm.index.get_loc(t)
        past = pm.iloc[i - 72 : i].notna()
        if past.to_numpy().mean() < 0.9 or past.iloc[-1].mean() < 0.8:
            raise ValueError("起报前历史观测不足，请更换日期。")
        preds, unavailable, meta = {}, {}, {}
        for name in sorted(models, key=lambda m: m != "Blend"):
            if name in preds:
                continue
            try:
                values = (
                    {"LightGBM": tree(city, t, horizon)}
                    if name == "LightGBM"
                    else neural(city, t, horizon, name == "Blend")
                )
                for key, v in values.items():
                    if key in models and v.shape == (horizon,) and np.isfinite(v).all():
                        preds[key] = v.astype(float)
                if name not in preds:
                    raise ValueError("Invalid predictions")
            except Exception:
                LOG.exception("Could not load or run %s", name)
                unavailable[name] = "模型或依赖不可用，请检查本地权重和运行环境。"
        actual = pm[city].iloc[i : i + horizon]
        for name, p in preds.items():
            err = (actual - p).dropna()
            meta[name] = dict(
                version=f"henan-{horizon}h-seed{SEED}",
                n=len(err),
                mae=float(err.abs().mean()) if len(err) else None,
                rmse=float(np.sqrt((err**2).mean())) if len(err) else None,
            )
        rows = []
        for j, (time, y) in enumerate(actual.items()):
            obs = None if pd.isna(y) else float(y)
            vals = {k: float(p[j]) for k, p in preds.items()}
            rows.append(
                dict(
                    time=time.isoformat(),
                    lead=j + 1,
                    actual=obs,
                    predictions=vals,
                    errors={
                        k: None if obs is None else v - obs for k, v in vals.items()
                    },
                )
            )
        return dict(
            city=city,
            start=t.date().isoformat(),
            issued_at=t.isoformat(),
            as_of=(t - pd.Timedelta(hours=1)).isoformat(),
            horizon=horizon,
            unit="µg/m³",
            status="unavailable" if not preds else "partial" if unavailable else "ok",
            models=meta,
            unavailable=unavailable,
            rows=rows,
        )


@lru_cache(maxsize=1)
def hourly_features():
    return features(panel())


def alerts(city, start, horizon):
    t = window(city, start, horizon)
    with LOCK:
        dates = pd.date_range(t, periods=horizon, freq="h")
        x = hourly_features().loc[city].loc[dates]
        output = []
        for lead in LEADS:
            scores, cut = screen(x, lead)
            for at, value in scores.items():
                current = x.loc[at, "pm"]
                state = (
                    "already_high"
                    if current >= LEVEL
                    else "insufficient"
                    if pd.isna(value)
                    else "alert"
                    if value >= cut
                    else "clear"
                )
                output.append(
                    dict(
                        as_of=at.isoformat(),
                        target=(at + pd.Timedelta(hours=lead)).isoformat(),
                        lead=lead,
                        state=state,
                        score=None if pd.isna(value) else float(value),
                        threshold=cut,
                        current=None if pd.isna(current) else float(current),
                    )
                )
        return dict(city=city, level=LEVEL, rise=RISE, rows=output)
