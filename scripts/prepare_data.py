"""Build the 2024 Henan observation panel and detect short PM2.5 surges."""

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2024-01-01 00:00")
END = pd.Timestamp("2024-12-31 23:00")
KEYS = ["timestamp", "city"]
AIR = {"pm2_5": "pm25"}
WEATHER = {
    "temp": "temperature_2m",
    "humi": "relative_humidity_2m",
    "windlevel": "wind_level",
    "windangle": "wind_direction_10m",
    "winddirection": "wind_direction_text",
    "rain": "precipitation",
}
POLLUTANTS = ["pm25", "pm10", "so2", "no2", "co", "o3"]
# Midpoints of Beaufort wind-speed bands in m/s. Speeds are estimates.
BEAUFORT_SPEED = dict(enumerate((0.1, 0.9, 2.45, 4.4, 6.7, 9.35, 12.3, 15.5, 18.95, 22.6, 26.45, 30.55, 32.7)))
DUST_BULLETINS = [
    ("2024-02-17", "2024-02-20", "https://www.cma.gov.cn/zfxxgk/gknr/qxbg/202503/W020250302606211127018.pdf#page=48"),
    ("2024-03-27", "2024-03-28", "https://www.forestry.gov.cn/c/www/zxdt/554050.jhtml"),
]


def city_names(values):
    return values.astype("string").str.strip().str.removeprefix("河南省").str.removesuffix("市")


def read_coordinates(path):
    coordinates = pd.read_excel(path, sheet_name="Sheet1").rename(columns={"cityname": "city"})
    coordinates["city"] = city_names(coordinates["city"])
    for column in ("latitude", "longitude", "altitude"):
        coordinates[column] = pd.to_numeric(coordinates[column], errors="coerce")
    if len(coordinates) != 18 or coordinates.isna().any().any() or coordinates.city.nunique() != 18:
        raise ValueError("城市坐标表必须包含 18 个唯一且有完整经纬度、海拔的城市")
    return coordinates


def read_observations(path, cities, fields, weather=False):
    data = pd.read_excel(path, sheet_name="Sheet1").rename(columns={"time": "timestamp", "cityname": "city", **fields})
    data["city"] = city_names(data["city"])
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce").dt.floor("h")
    city_ok = data.city.isin(cities)
    in_year = data.timestamp.between(START, END)
    audit = {
        "source": path.name,
        "source_rows": len(data),
        "outside_2024_rows": int((data.timestamp.notna() & ~in_year).sum()),
        "invalid_timestamp_rows": int(data.timestamp.isna().sum()),
        "unknown_city_rows": int((~city_ok).sum()),
    }
    data = data.loc[city_ok & in_year].copy()
    for column in data.columns.difference([*KEYS, "wind_direction_text"]):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if weather:
        for column, lower, upper in (
            ("relative_humidity_2m", 0, 100), ("wind_level", 0, 12),
            ("wind_direction_10m", 0, 360), ("precipitation", 0, float("inf")),
            ("pressure", 650, 1100), ("temperature_2m", -60, 60),
        ):
            data[column] = data[column].where(data[column].between(lower, upper))
        data["wind_direction_10m"] %= 360
    else:
        for column in ["aqi", *POLLUTANTS]:
            data[column] = data[column].where(data[column] >= 0)
        # All seven measurements simultaneously zero are treated as absent observations.
        all_zero = data[["aqi", *POLLUTANTS]].eq(0).all(axis=1)
        audit["all_zero_air_rows"] = int(all_zero.sum())
        data.loc[all_zero, ["aqi", *POLLUTANTS]] = float("nan")
    audit["duplicate_rows"] = int(data.duplicated(KEYS).sum())
    if audit["duplicate_rows"]:
        # Repeated snapshots at the same city-hour never multiply rows during the merge.
        data = data.drop_duplicates(KEYS, keep="last")
    audit["usable_rows"] = len(data)
    if weather:
        data["wind_speed_10m"] = data.wind_level.map(BEAUFORT_SPEED)
    return data, audit


def label_surge(when, ratio, wind):
    if pd.Timestamp("2024-02-09 18:00") <= when <= pd.Timestamp("2024-02-10 06:00"):
        return "春节烟花爆竹候选", "飙升与农历除夕至初一夜间重合；缺少烟花示踪组分或排放记录，成因待核实。", None
    if ratio is not None and ratio >= 1.8 and (wind is None or wind >= 2.45):
        for start, end, url in DUST_BULLETINS:
            if pd.Timestamp(start) <= when.normalize() <= pd.Timestamp(end):
                return "沙尘过境候选", "粗颗粒物占比较高，同期官方通报在河南部分地区记录或预报了扬沙、浮尘。", url
        return "沙尘过境候选", "粗颗粒物占比较高；缺少该时段城市沙尘通报及成分证据。", None
    if wind is not None and wind <= 2.45:
        return "静稳积累或区域传输候选", "低风速条件下出现污染抬升；逆温和区域输送仍需垂直观测或其他溯源证据。", None
    return "成因未定", "城市小时数据发现快速抬升，单凭同期气象与污染物浓度无法确认排放源。", None


def detect_events(panel):
    """Build a retrospective annual candidate catalogue from the complete 2024 panel."""
    pm25 = panel.pivot(index="timestamp", columns="city", values="pm25")
    # Keep possible extreme readings in the panel for diagnosis, exclude them from the event catalogue.
    observed = pm25.where(pm25.le(800))
    rise = observed - observed.shift(3)
    supporting = rise.where(rise.ge(40) & observed.ge(75))
    eligible = rise.ge(55).any(axis=1) & (supporting.count(axis=1).ge(2) | rise.ge(100).any(axis=1))
    scores = (supporting.max(axis=1) + 12 * supporting.count(axis=1)).loc[eligible].sort_values(ascending=False, kind="stable")
    source = panel.set_index(KEYS)
    candidates = []
    for when in scores.index:
        if any(abs(when - event["when"]) <= pd.Timedelta(hours=48) for event in candidates):
            continue
        rises = supporting.loc[when].dropna().sort_values(ascending=False, kind="stable")
        cities = list(rises.index)
        details = source.loc[[(when, city) for city in cities]]
        ratio = (details.pm10 / details.pm25).median()
        wind = details.wind_speed_10m.median()
        ratio = round(float(ratio), 2) if pd.notna(ratio) else None
        wind = round(float(wind), 2) if pd.notna(wind) else None
        kind, note, source_url = label_surge(when, ratio, wind)
        candidates.append({
            "when": when,
            "id": f"hn-{when:%Y%m%d-%H}",
            "start": (when - pd.Timedelta(hours=3)).isoformat(),
            "end": when.isoformat(),
            "peak_time": when.isoformat(),
            "cities": cities,
            "type": kind,
            "note": note,
            "source_url": source_url,
            "evidence": {
                "pm25_peak_ug_m3": round(float(details.pm25.max()), 2),
                "pm25_rise_3h_ug_m3": {str(city): round(float(value), 2) for city, value in rises.items()},
                "median_pm10_pm25_ratio": ratio,
                "median_wind_speed_ms": wind,
            },
        })
    # Retain representative candidate mechanisms, plus winter and quarterly coverage.
    selected = {}
    for kind in ("沙尘过境候选", "春节烟花爆竹候选", "静稳积累或区域传输候选"):
        event = next((item for item in candidates if item["type"] == kind and item["source_url"]), None)
        if event is None:
            event = next((item for item in candidates if item["type"] == kind), None)
        if event:
            selected[event["id"]] = event
    for quarter in range(1, 5):
        for event in [item for item in candidates if item["when"].quarter == quarter][:2]:
            selected[event["id"]] = event
    for event in [item for item in candidates if item["when"].month == 12][:2]:
        selected[event["id"]] = event
    for event in candidates:
        if len(selected) >= 12:
            break
        selected[event["id"]] = event
    ordered = sorted(selected.values(), key=lambda event: event["when"])
    return [{key: val for key, val in event.items() if key != "when"} for event in ordered]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(data_dir, weather_cache=None):
    coordinates_path = data_dir / "数据" / "河南城市经纬度海拔数据.xlsx"
    coordinates = read_coordinates(coordinates_path)
    cities = sorted(coordinates.city.tolist())
    air, air_audit = read_observations(data_dir / "2024年河南空气质量数据.xlsx", cities, AIR)
    weather, weather_audit = read_observations(data_dir / "2024年河南气象数据.xlsx", cities, WEATHER, weather=True)
    hours = pd.date_range(START, END, freq="h")
    panel = pd.MultiIndex.from_product([hours, cities], names=KEYS).to_frame(index=False)
    for frame in (air, weather):
        panel = panel.merge(frame, on=KEYS, how="left", validate="one_to_one")
    panel = panel.merge(coordinates, on="city", how="left", validate="many_to_one")
    fill_counts = {}
    if weather_cache is not None:
        extra = pd.read_parquet(weather_cache).set_index(KEYS)
        indexed = panel.set_index(KEYS)
        for column in [*WEATHER.values(), "pressure", "wind_speed_10m"]:
            if column in extra:
                missing = indexed[column].isna().sum()
                indexed[column] = indexed[column].fillna(extra[column].reindex(indexed.index))
                fill_counts[column] = int(missing - indexed[column].isna().sum())
        panel = indexed.reset_index()
    events = detect_events(panel)
    metadata = {
        "timezone": "Asia/Shanghai",
        "timestamp_encoding": "local wall clock without timezone offset",
        "start": START.isoformat(),
        "end": END.isoformat(),
        "rows": len(panel),
        "cities": cities,
        "hours": len(hours),
        "source_audit": [air_audit, weather_audit, {"source": coordinates_path.name, "source_rows": len(coordinates)}],
        "missing_by_column": {key: int(value) for key, value in panel.isna().sum().items()},
        "missing_pm25_by_city": {str(key): int(value) for key, value in panel.pm25.isna().groupby(panel.city).sum().items()},
        "weather_cache_filled_values": fill_counts,
        "weather_city_coverage": sorted(weather.city.unique().tolist()),
        "wind_speed_derivation": "Beaufort band midpoint in m/s; optional archive fill where unavailable",
        "event_detection": {
            "window_hours": 3,
            "minimum_peak_separation_hours": 48,
            "minimum_city_pm25_ug_m3": 75,
            "supporting_city_rise_ug_m3": 40,
            "minimum_primary_rise_ug_m3": 55,
            "minimum_isolated_rise_ug_m3": 100,
            "catalogue_scope": "Retrospective full-year 2024 scan; quarterly and December selection uses the complete annual candidate set, not a rolling as-of catalogue.",
            "sampling": "Retain event-type examples, two events per quarter, and up to two December winter events; then retain strongest remaining surges until the catalogue contains 12 events.",
        },
        "events": len(events),
    }
    output = data_dir / "processed" / "henan_aq.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(output, index=False)
    write_json(output.with_suffix(".metadata.json"), metadata)
    write_json(data_dir / "events" / "henan_events.json", events)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--weather-cache", type=Path, help="Optional local weather supplement parquet")
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_dir, args.weather_cache), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
