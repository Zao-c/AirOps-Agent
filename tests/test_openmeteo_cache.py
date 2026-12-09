"""Exercise the optional archive adapter without a network dependency."""

from datetime import date
from io import StringIO
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pandas as pd

from scripts import fetch_openmeteo_weather as archive


def test_weather_archive_uses_shanghai_timestamps_and_reuses_cache(tmp_path, monkeypatch):
    city = SimpleNamespace(city="郑州", latitude=34.75661, longitude=113.649644, altitude=110)
    day = date(2024, 12, 15)
    calls = []
    # Transport fixture only. It does not contribute to the project dataset or evaluation.
    payload = {
        "utc_offset_seconds": 28800,
        "hourly": {"time": ["2024-12-15T00:00"], **{field: [1] for field in archive.FIELDS.values()}},
    }

    def intercept(url, timeout):
        calls.append(url)
        assert timeout > 0
        return StringIO(json.dumps(payload))

    monkeypatch.setattr(archive, "urlopen", intercept)
    first = archive.fetch_city(city, day, day, tmp_path)
    second = archive.fetch_city(city, day, day, tmp_path)

    assert len(calls) == 1
    assert len(list(tmp_path.glob("openmeteo-*.json"))) == 1
    query = parse_qs(urlparse(calls[0]).query)
    assert query["timezone"] == ["Asia/Shanghai"]
    assert query["wind_speed_unit"] == ["ms"]
    assert first.timestamp.iloc[0] == pd.Timestamp("2024-12-15 00:00")
    assert first.city.iloc[0] == "郑州"
    assert "pressure" in first
    pd.testing.assert_frame_equal(first, second)
