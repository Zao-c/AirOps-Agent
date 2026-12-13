from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/processed/henan_aq.parquet"
ARTIFACTS = ROOT / "artifacts"
WEATHER = (
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "wind_direction_10m", "pressure", "precipitation",
)
LAGS = (0, 2, 5, 23)
FEATURES = (
    "latitude", "longitude", "altitude", "lead_hours", "hour_sin", "hour_cos",
    "year_sin", "year_cos", *WEATHER, "wind_dir_sin", "wind_dir_cos",
    "pm25_lag_1h", "pm25_lag_3h", "pm25_lag_6h", "pm25_lag_24h",
    "pm25_average_6h", "pm25_average_24h", "regional_pm25", "upwind_pm25",
    "upwind_pm25_3h", "upwind_pm25_6h", "regional_coverage", "nearest_pm25",
    "second_nearest_pm25", "third_nearest_pm25",
)


def local_hour(value):
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("Asia/Shanghai").tz_localize(None)
    return timestamp.floor("h")


class FeatureStore:
    """Hourly city grid with timezone-naive China Standard Time timestamps."""

    def __init__(self, path=DATA_PATH):
        self.frame = pd.read_parquet(path).sort_values(["timestamp", "city"]).reset_index(drop=True)
        self.cities = tuple(sorted(self.frame["city"].unique()))
        self.city_ids = {city: idx for idx, city in enumerate(self.cities)}
        self.times = pd.date_range(self.frame.timestamp.min(), self.frame.timestamp.max(), freq="h")
        grid = pd.MultiIndex.from_product([self.times, self.cities], names=["timestamp", "city"])
        indexed = self.frame.set_index(["timestamp", "city"])
        self.coordinates = indexed.groupby(level="city")[["latitude", "longitude", "altitude"]].first().loc[list(self.cities)].to_numpy()
        values = indexed[["pm25", *WEATHER]].reindex(grid).to_numpy(dtype=np.float32)
        values = values.reshape(len(self.times), len(self.cities), -1)
        self.pm25 = values[:, :, 0].copy()
        self.weather = values[:, :, 1:].copy()
        self.first = self.times[0]
        latitude, longitude = np.radians(self.coordinates[:, :2]).T
        lat_a, lat_b = latitude[:, None], latitude[None, :]
        delta_lon = longitude[None, :] - longitude[:, None]
        haversine = np.sin((lat_b - lat_a) / 2) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(delta_lon / 2) ** 2
        self.distance = 6371 * 2 * np.arcsin(np.clip(np.sqrt(haversine), 0, 1))
        y = np.sin(delta_lon) * np.cos(lat_b)
        x = np.cos(lat_a) * np.sin(lat_b) - np.sin(lat_a) * np.cos(lat_b) * np.cos(delta_lon)
        self.bearing = np.degrees(np.arctan2(y, x)) % 360
        self.weights = 1 / np.maximum(self.distance, 25) ** 2
        np.fill_diagonal(self.weights, 0)
        self.nearest = np.argsort(self.distance, axis=1)[:, 1:]

    def time_index(self, value):
        index = int((local_hour(value) - self.first) / pd.Timedelta(hours=1))
        if not 0 <= index < len(self.times):
            raise ValueError(f"观测时间超出资料覆盖区间：{value}")
        return index

    def wind_weights(self, city_ids, as_of):
        angles = self.weather[as_of, city_ids, 3]
        agreement = np.cos(np.radians(self.bearing[city_ids] - angles[:, None]))
        has_wind = self.weather[as_of, city_ids, 2] >= 0.5
        direction = np.where(np.isfinite(agreement) & has_wind[:, None], 0.25 + np.maximum(agreement, 0) ** 2, 1)
        return self.weights[city_ids] * direction

    @staticmethod
    def weighted_average(values, weights):
        available = np.isfinite(values)
        denominator = (available * weights).sum(axis=1)
        numerator = (np.where(available, values, 0) * weights).sum(axis=1)
        return np.divide(numerator, denominator, out=np.full(len(values), np.nan), where=denominator > 0)

    def features(self, as_of, city_ids, leads, pm25):
        as_of, city_ids, leads = map(np.asarray, (as_of, city_ids, leads))
        coordinates = self.coordinates[city_ids]
        target = self.first + pd.to_timedelta(as_of + leads, unit="h")
        hour_phase = target.hour * (2 * np.pi / 24)
        annual_phase = target.dayofyear * (2 * np.pi / 366)
        # Forecast-weather archive is unavailable; carry the latest issue-time observation across lead times.
        weather = self.weather[as_of, city_ids]
        wind = np.radians(weather[:, 3])
        history_at = as_of[:, None] - np.arange(24)
        local = pm25[history_at.clip(min=0), city_ids[:, None]]
        local = np.where(history_at >= 0, local, np.nan)

        def running_average(count):
            values = local[:, :count]
            totals = np.isfinite(values).sum(axis=1)
            return np.divide(np.nansum(values, axis=1), totals, out=np.full(len(values), np.nan), where=totals > 0)

        neighbors = pm25[as_of]
        weights = self.weights[city_ids]
        wind_weights = self.wind_weights(city_ids, as_of)
        spatial = [self.weighted_average(neighbors, weights)]
        for offset in (0, 2, 5):
            previous = np.where(as_of[:, None] >= offset, pm25[(as_of - offset).clip(min=0)], np.nan)
            spatial.append(self.weighted_average(previous, wind_weights))
        nearby = np.take_along_axis(neighbors, self.nearest[city_ids, :3], axis=1)
        coverage = (np.isfinite(neighbors) & (weights > 0)).sum(axis=1) / (len(self.cities) - 1)
        return np.column_stack([
            coordinates, leads, np.sin(hour_phase), np.cos(hour_phase), np.sin(annual_phase), np.cos(annual_phase),
            weather, np.sin(wind), np.cos(wind), local[:, LAGS], running_average(6), running_average(24),
            *spatial, coverage, nearby,
        ]).astype(np.float32)
