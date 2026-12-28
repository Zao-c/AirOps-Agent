"""Collect one year of Beijing measurements, including leap days."""
import argparse
import datetime as dt
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from .fetch_bj2018 import WEATHER, daily, fetch, year_days

START = dt.date(2016, 3, 1)
CACHE = Path(".tmp/bj-overlap")
URL = WEATHER.replace("2018-01-01", str(START)).replace("2018-12-31", "2017-02-28")

def collect(start, cache):
    cache.mkdir(parents=True, exist_ok=True)
    weather = cache / "weather.json"
    length = year_days(start)
    end = start + dt.timedelta(days=length-1)
    url = WEATHER.replace("2018-01-01", str(start)).replace("2018-12-31", str(end))
    if not weather.exists():
        with urllib.request.urlopen(url, timeout=90) as response:
            raw = response.read()
        if len(json.loads(raw)["hourly"]["time"]) != 24*length:
            raise ValueError("Incomplete weather record")
        weather.write_bytes(raw)
    with ThreadPoolExecutor(4) as pool:
        download = partial(fetch, cache=cache)
        print("cached daily files", sum(pool.map(download, daily(start))), "of", 2*length)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", choices=["overlap", "2019", "2021", "2022", "2023", "2024", "2025"], default="overlap")
    period = parser.parse_args().period
    if period != "overlap":
        collect(dt.date(int(period), 1, 1), Path(".tmp/bj" + period))
    else:
        collect(START, CACHE)
