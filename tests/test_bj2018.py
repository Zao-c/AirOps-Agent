import json

import numpy as np
import pandas as pd
import pytest

from eval.bj2018 import observations, weather, read_year, SITES, MET


def met(grid):
    return {"hourly_units": {"wind_speed_10m": "m/s"}, "utc_offset_seconds": 28800,
            "hourly": {"time": grid.strftime("%Y-%m-%dT%H:%M").tolist(),
                       **{k: [90 if k == "wind_direction_10m" else 2] * len(grid) for k in MET}}}


def test_local_weather_and_wind():
    grid = pd.date_range("2018-01-01", periods=3, freq="h")
    data = met(grid)
    frame = weather(json.dumps(data), grid)
    assert np.allclose(frame.wind_x, 2)
    assert np.allclose(frame.wind_y, 0)
    data["utc_offset_seconds"] = 0
    with pytest.raises(ValueError):
        weather(json.dumps(data), grid)


def test_only_hourly_columns_at_matching_date():
    header = "date,hour,type,东四\r\r\n"
    body = header + "20180101,2,PM2.5_24h,300\n20180101,2,PM2.5,45\n"
    rows = list(observations(body.encode(), "20180101"))
    assert len(rows) == 1 and rows[0][2 + list(SITES).index("东四")] == "45"
    with pytest.raises(ValueError):
        list(observations(body.encode(), "20180102"))


def test_missing_files_duplicates_and_co_units(tmp_path):
    grid = pd.date_range("2018-01-01", "2018-12-31 23:00", freq="h")
    (tmp_path / "weather.json").write_text(json.dumps(met(grid)), encoding="utf8")
    (tmp_path / "beijing_all_20180101.csv").write_text(
        "date,hour,type,东四\n20180101,0,PM2.5,10\n20180101,0,PM2.5,20\n"
        "20180101,1,PM2.5,30\n20180101,1,CO,1.5\n", encoding="utf8")
    p, audit = read_year(tmp_path)
    assert len(audit["missing_files"]) == 729 and audit["duplicate_rows_excluded"] == 2
    assert p.loc["Dongsi"].iloc[1].CO == 1500
    assert p["PM2.5"].count() == 1 and p.loc["Dongsi"].iloc[1]["PM2.5"] == 30
