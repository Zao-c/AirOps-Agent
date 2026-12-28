"""Build a complete local-time grid without inventing observations."""
import csv
import hashlib
import json
from io import StringIO

import numpy as np
import pandas as pd

from .fetch_bj2018 import CACHE, daily, year_days

SITES = dict(zip("奥体中心 昌平 定陵 东四 官园 古城 怀柔 农展馆 顺义 天坛 万柳 万寿西宫".split(),
                 "Aotizhongxin Changping Dingling Dongsi Guanyuan Gucheng Huairou Nongzhanguan Shunyi Tiantan Wanliu Wanshouxigong".split()))
COLUMNS = ["PM2.5", "PM10", "SO2", "NO2", "O3", "CO"]
SITE_ALIASES = {
    "奥体中心": "朝阳奥体中心", "昌平": "昌平镇", "定陵": "定陵(对照点)",
    "东四": "东城东四", "官园": "西城官园", "古城": "石景山古城",
    "怀柔": "怀柔镇", "农展馆": "朝阳农展馆", "顺义": "顺义新城",
    "天坛": "东城天坛", "万柳": "海淀万柳", "万寿西宫": "西城万寿西宫",
}
MET = dict(temperature_2m="TEMP", dew_point_2m="DEWP", surface_pressure="PRES",
           precipitation="RAIN", wind_speed_10m="WSPM", wind_direction_10m="direction")


def observations(raw, day):
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=None))
    # January 2021 schema change. Match exact names only, never city substrings.
    header = reader.fieldnames or []
    fields = []
    for site in SITES:
        matches = [s for s in header if s in (site, SITE_ALIASES[site])]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous site {site} on {day}")
        fields.append(matches[0] if matches else None)
    if not any(fields):
        raise ValueError(f"Unrecognized site schema on {day}")
    for r in reader:
        if r["type"] not in COLUMNS:
            continue
        if r["date"] != day or not 0 <= int(r["hour"]) < 24:
            raise ValueError(f"Bad date or hour in {day}")
        yield (day + f'{int(r["hour"]):02d}', r["type"], *(r.get(s) if s else None for s in fields))


def weather(raw, grid):
    data = json.loads(raw)
    if data["utc_offset_seconds"] != 28800 or data["hourly_units"]["wind_speed_10m"] != "m/s":
        raise ValueError("Weather time or wind units changed")
    df = pd.DataFrame(data["hourly"]).set_index("time").rename(columns=MET)
    df.index = pd.to_datetime(df.index)
    if not df.index.equals(grid):
        raise ValueError("Weather timeline does not match Beijing hours")
    angle = np.deg2rad(df.pop("direction"))
    df["wind_x"] = np.sin(angle) * df.WSPM
    df["wind_y"] = np.cos(angle) * df.WSPM
    return df


def read_year(cache=CACHE, start="2018-01-01"):
    grid = pd.date_range(start, periods=year_days(pd.Timestamp(start).date())*24, freq="h", name="time")
    records, missing = [], []
    digest = hashlib.sha256()
    for name in daily(grid[0].date()):
        path = cache / name
        if not path.is_file():
            missing.append(name)
            continue
        raw = path.read_bytes()
        digest.update(raw)
        records.extend(observations(raw, path.stem[-8:]))
    frame = pd.DataFrame(records, columns=["time", "pollutant", *SITES])
    frame.time = pd.to_datetime(frame.time, format="%Y%m%d%H")
    dup = frame.duplicated(["time", "pollutant"], keep=False)
    values = frame[~dup].set_index(["time", "pollutant"]).apply(pd.to_numeric, errors="coerce")
    values = values.where(np.isfinite(values) & values.ge(0))
    values = values.rename(columns=SITES)
    panel = pd.concat({s: values[s].unstack().reindex(grid) for s in SITES.values()},
                      names=["station", "time"]).sort_index()
    # Quotsoft CO is mg/m3; UCI uses micrograms/m3.
    panel["CO"] *= 1000
    archive = (cache / "weather.json").read_bytes()
    digest.update(archive)
    panel = panel.join(weather(archive, grid), on="time")
    return panel, dict(missing_files=missing, duplicate_rows_excluded=int(dup.sum()),
                       valid=panel.count().to_dict(), sha256=digest.hexdigest())
