"""Prepare city-hour panels without imputing outages or using rolling daily averages."""
import argparse
import csv
import hashlib
import io
import json
import math

import pandas as pd

from .fetch_upstream import CITIES, ROOT, days

POLLUTANTS = {"PM2.5": "PM25", "PM10": "PM10"}


def hourly(raw, day):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(reader)
    if header[:3] != ["date", "hour", "type"] or any(header.count(c) != 1 for c in CITIES):
        raise ValueError(f"Unexpected city schema on {day}")
    cols = [(header.index(c), key) for c, key in CITIES.items()]
    for row in reader:
        if not row or row[2] not in POLLUTANTS:
            continue
        if row[0] != day or not 0 <= int(row[1]) < 24 or len(row) != len(header):
            raise ValueError(f"Invalid row on {day}: {row[:3]}")
        stamp = day + f"{int(row[1]):02d}"
        for i, city in cols:
            value = float(row[i]) if row[i].strip() else math.nan
            yield stamp, f"{city}_{POLLUTANTS[row[2]]}", value if math.isfinite(value) and value >= 0 else math.nan


def prepare(year):
    records, missing = [], []
    digest = hashlib.sha256()
    for day in days(year):
        path = ROOT / "raw" / f"china_cities_{day}.csv"
        if not path.exists():
            missing.append(day)
            continue
        raw = path.read_bytes()
        digest.update(raw)
        records.extend(hourly(raw, day))
    df = pd.DataFrame(records, columns=["time", "key", "value"])
    duplicates = df.duplicated(["time", "key"], keep=False)
    wide = df[~duplicates].pivot(index="time", columns="key", values="value")
    wide.index = pd.to_datetime(wide.index, format="%Y%m%d%H")
    index = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", name="time")
    keys = [f"{c}_{p}" for c in CITIES.values() for p in POLLUTANTS.values()]
    panel = wide.reindex(index=index, columns=keys)
    if panel.count().min() < len(index) / 2:
        raise ValueError(f"Insufficient coverage for {year}: {panel.count().to_dict()}")
    panel.to_csv(ROOT / f"{year}.csv", encoding="utf8")
    audit = dict(source="https://quotsoft.net/air/", missing=missing, hours=len(index),
                 excluded_duplicate_cells=int(duplicates.sum()), valid=panel.count().to_dict(),
                 raw_sha256=digest.hexdigest())
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("years", nargs="+", type=int)
    for year in cli.parse_args().years:
        result = prepare(year)
        print(year, result, flush=True)
        (ROOT / f"{year}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
