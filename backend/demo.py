"""Deterministic synthetic fixtures for a local demo, never historical evidence."""
from pathlib import Path

import numpy as np
import pandas as pd

from backend.models.training import train
from backend.tools import AirQualityTools


CITIES = ("郑州", "洛阳", "安阳", "开封")


def build_demo(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "synthetic.parquet"
    model_dir = directory / "models"
    rng = np.random.default_rng(2024)
    timestamps = pd.date_range("2024-12-01", "2024-12-22 23:00", freq="h")
    t = np.arange(len(timestamps))
    rows = []
    for i, city in enumerate(CITIES):
        # Fictional coordinates and smooth concentrations with seeded noise.
        concentration = np.maximum(5, 65 + 20 * np.sin(t / 25) +
                                   12 * np.cos(t / 3.8 + i / 4) +
                                   3 * i + rng.normal(0, 2, len(t)))
        rows.append(pd.DataFrame({
            "timestamp": timestamps, "city": city, "pm25": concentration,
            "latitude": 34.0 + i * 0.3, "longitude": 113.0 + i * 0.4,
            "altitude": 100 + i * 10,
            "temperature_2m": 5 + 4 * np.sin(t / 3.8),
            "relative_humidity_2m": 60 + 10 * np.cos(t / 24),
            "wind_speed_10m": 2 + 0.5 * np.sin(t / 15),
            "wind_direction_10m": (t * 2 + i * 20) % 360,
            "pressure": 1015 + 3 * np.cos(t / 25),
            "precipitation": np.zeros(len(t)),
        }))
    pd.concat(rows, ignore_index=True).to_parquet(path, index=False)
    train(path, model_dir, jobs=1, validation_start="2024-12-08T00:00:00",
          testing_start="2024-12-12T00:00:00")
    return AirQualityTools(data_path=path, artifacts_dir=model_dir)


def demo_presets():
    from backend.agent.scenarios import presets

    # Exclude the historical-event preset entirely from synthetic mode.
    placeholder = {"peak_time": "2024-12-16T08:00:00", "cities": ["郑州"]}
    return [entry for entry in presets([placeholder]) if entry["id"] != "external-event"]
