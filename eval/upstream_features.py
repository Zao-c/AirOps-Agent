"""External city plume proxies from lagged observations, with explicit wind selection."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .transport import SITES

# Approximate GCJ-02 centres. Direction only. https://gmap.net/province/{hebei,shanxi,neimenggu,tianjin}
CENTRES = {
    "Zhangjiakou": (114.8841, 40.8119), "Chengde": (117.9392, 40.9762),
    "Datong": (113.2953, 40.0903), "Hohhot": (111.6708, 40.8183),
    "Baoding": (115.4823, 38.8677), "Tianjin": (117.1902, 39.1256),
}


def external(panel, city, sites=SITES, centres=CENTRES):
    times = panel.index.get_level_values("time").unique().sort_values()
    if not city.index.equals(times) or not times.equals(pd.date_range(times.min(), times.max(), freq="h")):
        raise ValueError("Require a complete, aligned local-time grid")
    def lag(pollutant):
        return city[[name + "_" + pollutant for name in centres]].shift(1)

    fine, coarse = lag("PM25"), lag("PM10")
    signals = {"pm25": fine, "pm10": coarse, "change25": fine.diff(), "change10": coarse.diff()}
    locations = np.array(list(centres.values()))
    frames = {}
    for site, group in panel.groupby(level="station"):
        lon, lat = sites[site]
        xy = (locations - [lon, lat]) * [np.cos(np.deg2rad(lat)), 1.]
        wind = group.droplevel("station").reindex(times)[["wind_x", "wind_y"]].to_numpy()
        speed = np.linalg.norm(wind, axis=1)[:, None]
        denom = np.linalg.norm(xy, axis=1) * speed
        cosine = np.divide(wind @ xy.T, denom, out=np.zeros_like(denom), where=denom > 0)
        weights = np.where((speed >= .5) & (cosine >= .5), cosine**2, 0.)
        cols = {}
        for name, data in signals.items():
            values = data.to_numpy(dtype=float)
            total = (weights * np.isfinite(values)).sum(axis=1)
            cols["external_" + name] = np.divide(
                (weights * np.nan_to_num(values)).sum(axis=1), total,
                out=np.full(len(times), np.nan), where=total > 0)
        cols["external_gap"] = cols["external_pm25"] - group["PM2.5"].droplevel("station").reindex(times).shift(1)
        frames[site] = pd.DataFrame(cols, index=times)
    return pd.concat(frames, names=["station", "time"]).astype("float32")


def load(panel, year):
    path = Path(f".tmp/upstream/{year}.csv")
    city = pd.read_csv(path, index_col="time", parse_dates=["time"])
    matrix = external(panel, city)
    return matrix, dict(sha256=sha256(path.read_bytes()).hexdigest(), valid=city.count().to_dict(),
                        panel_rows=len(matrix), available=matrix.count().to_dict())
