"""Common data alignment for the 17-city model comparison."""

from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from backend.models.features import FeatureStore

WEATHER = {
    "temp": "temperature_2m",
    "humi": "relative_humidity_2m",
    "windlevel": "wind_level",
    "windangle": "wind_direction_10m",
    "winddirection": "wind_direction_text",
    "rain": "precipitation",
}
BEAUFORT_SPEED = dict(
    enumerate((0.1, 0.9, 2.45, 4.4, 6.7, 9.35, 12.3, 15.5, 18.95, 22.6, 26.45, 30.55, 32.7))
)

GEO = {
    "安阳": (36.1, 114.3, 78),
    "平顶山": (33.7, 113.3, 123),
    "鹤壁": (35.7, 114.2, 91),
    "濮阳": (35.8, 115, 54),
    "焦作": (35.2, 113.2, 129),
    "三门峡": (34.8, 111.2, 372),
    "开封": (34.8, 114.3, 71),
    "商丘": (34.4, 115.6, 52),
    "洛阳": (34.6, 112.4, 141),
    "新乡": (35.3, 113.9, 72),
    "漯河": (33.5, 114, 63),
    "信阳": (32.1, 114.1, 88),
    "南阳": (33, 112.5, 128),
    "许昌": (34, 113.8, 73),
    "周口": (33.6, 114.6, 50),
    "郑州": (34.7, 113.6, 110),
    "驻马店": (32.9, 114, 80),
}
LIMIT = dict(pm2_5=500, pm10=500, so2=100, no2=200, co=10, o3=400)
ROOT = Path(__file__).resolve().parents[2]


def read(kind, year, columns):
    folder = ROOT / "data"
    if year == 2024:
        path = folder / f"2024年河南{kind}数据.xlsx"
        cache = ROOT / ".tmp/thesis" / (path.stem + ".csv")
        if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
            df = pd.read_csv(cache, usecols=columns)
        else:
            df = pd.read_excel(path, usecols=columns)
    else:
        base = folder / "数据/数据库"
        paths = sorted(base.glob(f"河南{kind}数据*.csv"))
        if len(paths) != 3:
            raise ValueError(f"Expected three {kind} CSV shards, got {paths}")
        df = pd.concat(
            [pd.read_csv(p, usecols=columns) for p in paths]
            + [
                pd.read_excel(
                    base / f"河南{kind}数据2022年10月13日后.xlsx", usecols=columns
                )
            ]
        )
    df["time"] = pd.to_datetime(df.time)
    df = df[df.cityname.isin(GEO)]
    return df.groupby(["time", "cityname"]).mean()


def from_observations(times, truth):
    """Build the production FeatureStore with the same city-hour grid and targets."""
    index = pd.MultiIndex.from_product([times, list(GEO)], names=["time", "cityname"])
    limits = {
        "temp": (-60, 60),
        "humi": (0, 100),
        "rain": (0, np.inf),
        "windangle": (0, 360),
        "pressure": (650, 1100),
        "windlevel": (0, 12),
    }
    frame = read("气象", times[0].year, ["time", "cityname", *limits]).reindex(index)
    for name, bounds in limits.items():
        frame[name] = frame[name].where(frame[name].between(*bounds))
    frame["windangle"] %= 360
    frame["wind_speed_10m"] = frame.windlevel.map(BEAUFORT_SPEED)
    frame["pm25"] = truth.ravel()
    frame = frame.reset_index().rename(
        columns={"time": "timestamp", "cityname": "city", **WEATHER}
    )
    frame[["latitude", "longitude", "altitude"]] = np.tile(
        np.asarray(list(GEO.values())), (len(times), 1)
    )
    # In-memory parquet retains the original store's sorting and distance calculations.
    buf = BytesIO()
    frame.to_parquet(buf, index=False)
    buf.seek(0)
    store = FeatureStore(buf)
    np.testing.assert_array_equal(store.times.to_numpy(), times.to_numpy())
    return store
