"""Cache optional hourly Open-Meteo reanalysis for local weather gap filling."""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

if __package__:
    from .prepare_data import ROOT, read_coordinates, write_json
else:
    from prepare_data import ROOT, read_coordinates, write_json


ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FIELDS = {
    "temperature_2m": "temperature_2m",
    "relative_humidity_2m": "relative_humidity_2m",
    "pressure": "surface_pressure",
    "precipitation": "precipitation",
    "wind_speed_10m": "wind_speed_10m",
    "wind_direction_10m": "wind_direction_10m",
}


def fetch_city(city, start, end, cache_dir):
    query = urlencode({
        "latitude": city.latitude,
        "longitude": city.longitude,
        "elevation": city.altitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "Asia/Shanghai",
        "wind_speed_unit": "ms",
        "models": "era5",
        "hourly": ",".join(FIELDS.values()),
    })
    cache_key = hashlib.sha256(query.encode("ascii")).hexdigest()[:20]
    cache = cache_dir / f"openmeteo-{cache_key}.json"
    if cache.is_file():
        payload = json.loads(cache.read_text(encoding="utf-8"))
    else:
        with urlopen(f"{ARCHIVE_URL}?{query}", timeout=45) as response:
            payload = json.load(response)
    hourly = payload.get("hourly")
    if not hourly or payload.get("utc_offset_seconds") != 8 * 3600:
        raise ValueError(f"Archive returned no hourly data or an unexpected timezone for {city.city}")
    frame = pd.DataFrame({column: hourly[remote] for column, remote in FIELDS.items()})
    frame.insert(0, "city", city.city)
    frame.insert(0, "timestamp", pd.to_datetime(hourly["time"]))
    if frame.timestamp.duplicated().any():
        raise ValueError(f"Archive returned duplicate hours for {city.city}")
    if not cache.is_file():
        write_json(cache, payload)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--city", action="append", help="City name without 市 suffix. Repeat for multiple cities.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("--end must be on or after --start")
    coordinates = read_coordinates(args.data_dir / "数据" / "河南城市经纬度海拔数据.xlsx")
    if args.city:
        unknown = set(args.city) - set(coordinates.city)
        if unknown:
            parser.error(f"Unknown cities: {', '.join(sorted(unknown))}")
        coordinates = coordinates.loc[coordinates.city.isin(args.city)]
    cache_dir = args.data_dir / "raw" / "openmeteo"
    frames = [fetch_city(city, args.start, args.end, cache_dir) for city in coordinates.itertuples(index=False)]
    result = pd.concat(frames, ignore_index=True)
    output = args.data_dir / "processed" / "openmeteo_weather.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    print(f"{len(result):,} city-hours cached at {output}")


if __name__ == "__main__":
    main()
