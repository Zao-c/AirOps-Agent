"""Cache and validate Quotsoft city-average hourly measurements outside Beijing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import calendar
import datetime as dt
from functools import partial

from .fetch_bj2018 import fetch

ROOT = Path(".tmp/upstream")
CITIES = {"张家口": "Zhangjiakou", "承德": "Chengde", "大同": "Datong",
          "呼和浩特": "Hohhot", "保定": "Baoding", "天津": "Tianjin"}


def days(year):
    for i in range(365 + int(calendar.isleap(year))):
        yield (dt.date(year, 1, 1) + dt.timedelta(days=i)).strftime("%Y%m%d")


def collect(year):
    cache = ROOT / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        names = [f"china_cities_{day}.csv" for day in days(year)]
        print(year, sum(pool.map(partial(fetch, cache=cache), names)), len(names), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("years", type=int, nargs="+")
    for year in parser.parse_args().years:
        collect(year)
