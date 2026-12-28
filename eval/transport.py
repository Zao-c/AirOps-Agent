"""Lagged, wind-directed transport proxies in the Beijing station network."""

import numpy as np
import pandas as pd

# Foreback et al. (2022), supplementary Table S1, CC BY 4.0. Longitude, latitude.
# https://acp.copernicus.org/articles/22/11089/2022/acp-22-11089-2022-supplement.pdf#page=2
SITES = {
    "Dongsi": (116.417, 39.929), "Tiantan": (116.407, 39.886),
    "Guanyuan": (116.339, 39.929), "Wanshouxigong": (116.352, 39.878),
    "Aotizhongxin": (116.397, 39.982), "Nongzhanguan": (116.461, 39.937),
    "Wanliu": (116.287, 39.987), "Gucheng": (116.184, 39.914),
    "Shunyi": (116.655, 40.127), "Changping": (116.230, 40.217),
    "Huairou": (116.628, 40.328), "Dingling": (116.220, 40.292),
}


def transport(panel, horizon, sites=SITES):
    """Incoming wind points toward source. Travel time is a heuristic, not a forecast."""
    fine = panel["PM2.5"].unstack("station").sort_index()
    if not fine.index.equals(pd.date_range(fine.index.min(), fine.index.max(), freq="h")):
        raise ValueError("Expected complete hourly grid")
    coarse = panel.PM10.unstack("station").reindex_like(fine)
    signals = {"pm25": fine.shift(1), "pm10": coarse.shift(1),
               "change": fine.shift(1).diff(), "coarse": (coarse-fine).shift(1).clip(lower=0)}
    positions = np.array([sites[s] for s in fine.columns])
    parts = {}
    for i, site in enumerate(fine.columns):
        wind = panel.loc[site, ["wind_x", "wind_y"]].reindex(fine.index).to_numpy()
        # Local east/north displacement, km. Suppress the station itself.
        xy = (positions - positions[i]) * [111.32*np.cos(np.deg2rad(positions[i, 1])), 111.32]
        distance = np.linalg.norm(xy, axis=1)
        speed = np.linalg.norm(wind, axis=1)[:, None]
        dot = wind[:, :1]*xy[:, 0] + wind[:, 1:]*xy[:, 1]
        scale = distance * speed
        cosine = np.divide(dot, scale, out=np.zeros_like(dot), where=scale > 0)
        # Upwind cone ±60 degrees, 1h observation lag. Downweight travel mismatch.
        travel = distance / (3.6 * np.maximum(speed, .5))
        weight = np.where((speed >= .5) & (cosine >= .5),
                          cosine**2 * np.exp(-abs(travel - (horizon+1))/3), 0.)
        fields = {"inflow_weight": weight.sum(axis=1)}
        for name, data in signals.items():
            values = data.to_numpy(dtype=float)
            mass = (weight * np.isfinite(values)).sum(axis=1)
            weighted = (weight * np.nan_to_num(values)).sum(axis=1)
            fields["inflow_"+name] = np.divide(
                weighted, mass, out=np.full(len(mass), np.nan), where=mass > 0)
        fields["inflow_gap"] = fields["inflow_pm25"] - fine[site].shift(1).to_numpy()
        parts[site] = pd.DataFrame(fields, index=fine.index)
    return pd.concat(parts, names=["station", "time"]).astype("float32")


def regime(pm25, pm10):
    """Post-event diagnostic only. Never used for forecasting or calibration."""
    if not np.isfinite([pm25, pm10]).all() or pm10 < pm25 or pm10 <= 0:
        return "unknown"
    return "dust_proxy" if pm10 >= 500 and pm25 / pm10 <= .5 else "ordinary_proxy"


def stratify(records, panel):
    for row in records:
        coarse = panel.loc[(row["station"], pd.Timestamp(row["onset"])), "PM10"]
        row["pm10"] = float(coarse) if np.isfinite(coarse) else None
        row["regime"] = regime(row["pm"], coarse)
    groups = {}
    for name in ("all", "dust_proxy", "ordinary_proxy", "unknown"):
        rows = [r for r in records if name == "all" or r["regime"] == name]
        hits = [r for r in rows if r["reason"] == "hit"]
        days = sorted({r["onset"][:10] for r in rows})
        groups[name] = dict(events=len(rows), hits=len(hits),
                            covered=sum(r["reason"] != "no_history" for r in rows),
                            days=len(days), hit_days=len({r["onset"][:10] for r in hits}),
                            by_date={d: dict(events=sum(r["onset"].startswith(d) for r in rows),
                                             hits=sum(r["onset"].startswith(d) for r in hits))
                                     for d in days})
    return groups
