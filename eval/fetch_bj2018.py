"""Cache public daily Beijing measurements plus one archived weather grid point."""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

CACHE = Path(".tmp/bj2018")
WEATHER = ("https://archive-api.open-meteo.com/v1/archive?latitude=39.9&longitude=116.4"
           "&start_date=2018-01-01&end_date=2018-12-31&hourly=temperature_2m,dew_point_2m,"
           "surface_pressure,precipitation,wind_speed_10m,wind_direction_10m"
           "&wind_speed_unit=ms&timezone=Asia%2FShanghai")
state = local()


def year_days(start):
    return (start.replace(year=start.year+1) - start).days


def daily(start=dt.date(2018, 1, 1)):
    for i in range(year_days(start)):
        day = start + dt.timedelta(days=i)
        for kind in ("all", "extra"):
            yield f"beijing_{kind}_{day:%Y%m%d}.csv"


def fetch(name, cache=CACHE, weather_url=WEATHER):
    import requests

    if not hasattr(state, "session"):
        state.session = requests.Session()
    path = cache / name
    if path.is_file():
        return True
    weather = name == "weather.json"
    url = weather_url if weather else "https://quotsoft.net/air/data/" + name
    try:
        r = state.session.get(url, timeout=90 if weather else 18)
        r.raise_for_status()
        if weather:
            assert len(r.json()["hourly"]["time"]) == 8760
        elif not r.content.decode("utf-8-sig").startswith("date,hour,type,"):
            raise ValueError("unexpected header")
        path.write_bytes(r.content)
        return True
    except (requests.RequestException, ValueError, AssertionError) as exc:
        print(name, type(exc).__name__, str(exc)[:80], flush=True)
        return False


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        print("cached", sum(pool.map(fetch, ["weather.json", *daily()])), "of 731")
