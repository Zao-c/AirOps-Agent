"""Offline station-level PM2.5 transfer benchmark on the UCI Beijing panel.

Chen S. (2017), DOI 10.24432/C5RK5G, CC BY 4.0. All timestamps are local.
Models are re-fit for Beijing, not frozen Henan forecasts.
"""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from backend.models.features import LAGS

HORIZONS = (1, 6, 24)
VALID = pd.Timestamp("2015-03-01")
TEST = pd.Timestamp("2016-03-01")
ARCHIVE = Path(".tmp/beijing.zip")


def read_panel(path=ARCHIVE):
    with ZipFile(path) as outer:
        inner = outer.read("PRSA2017_Data_20130301-20170228.zip")
    with ZipFile(BytesIO(inner)) as archive:
        frame = pd.concat(
            pd.read_csv(archive.open(name))
            for name in sorted(archive.namelist())
            if name.endswith(".csv") and "PRSA_Data_" in name
        )
    frame["time"] = pd.to_datetime(frame[["year", "month", "day", "hour"]])
    panel = frame.set_index(["station", "time"]).sort_index()
    stations = panel.index.levels[0]
    expected = pd.MultiIndex.from_product(
        [stations, pd.date_range("2013-03-01", "2017-02-28 23:00", freq="h")]
    )
    if len(stations) != 12 or not panel.index.equals(expected):
        raise ValueError("Expected twelve complete hourly station grids")
    return panel


def paired(panel, horizon):
    """Indexed by issue time; lag(24-h) is the same target hour yesterday."""
    if not 1 <= horizon <= 24:
        raise ValueError("Previous-day forecast requires a 1–24 h horizon")
    pm = panel["PM2.5"].groupby(level="station")
    return pd.DataFrame(
        {
            "target": pm.shift(-horizon),
            "persistence": panel["PM2.5"],
            "yesterday": pm.shift(24 - horizon),
        }
    ).dropna()


def periods(index, horizon):
    """All training labels strictly precede the first evaluation issue."""
    issue = index.get_level_values("time")
    target = issue + pd.Timedelta(hours=horizon)
    return {
        "train": target < VALID - pd.Timedelta(hours=horizon),
        "validation": (target >= VALID) & (target < TEST - pd.Timedelta(hours=horizon)),
        "test": target >= TEST,
    }


def features(panel, h, enriched=True):
    """Build issue-time measurements and deterministic target clock terms."""
    lagged = panel["PM2.5"].groupby(level="station")
    data = {f"lag_{lag}": lagged.shift(lag) for lag in LAGS}
    clock = panel.index.get_level_values("time") + pd.Timedelta(hours=h)
    for name, angle in (("hour", clock.hour / 24), ("year", clock.dayofyear / 365.25)):
        data[name + "_sin"] = np.sin(2 * np.pi * angle)
        data[name + "_cos"] = np.cos(2 * np.pi * angle)
    if enriched:
        for col in (
            "TEMP",
            "PRES",
            "DEWP",
            "RAIN",
            "WSPM",
            "PM10",
            "NO2",
            "O3",
            "CO",
            "SO2",
        ):
            data[col] = panel[col]
        # Map compass points to wind components. Missing directions stay missing.
        bearings = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()
        wind = panel["wd"].map(dict(zip(bearings, np.arange(16) * np.pi / 8)))
        data["wind_x"] = np.sin(wind) * panel["WSPM"]
        data["wind_y"] = np.cos(wind) * panel["WSPM"]
    return pd.DataFrame(data, index=panel.index, dtype=np.float32)
