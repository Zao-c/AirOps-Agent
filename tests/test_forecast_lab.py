"""Paired replay contract and leakage tests."""

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.comparison_api import router
from backend.models import comparison as c
from backend.models.surge import features, labels, eligibility

app = FastAPI()
app.include_router(router)
client = TestClient(app)
window = dict(city="濮阳", start="2024-02-24", horizon=24)


def test_no_future_weather_or_labels():
    pm = pd.DataFrame(
        {"A": np.arange(100.0), "B": np.arange(100.0) + 40},
        index=pd.date_range("2024", periods=100, freq="h"),
    )
    before = features(pm)
    pm.iloc[60:] = np.nan
    after = features(pm)
    mask = before.index.get_level_values("time") < pm.index[60]
    pd.testing.assert_frame_equal(before[mask], after[mask])
    assert not eligibility(after)[~mask].any()


def test_surge_episode_and_gap():
    pm = pd.DataFrame(
        {
            "fresh": [120, 150, 200, 240],
            "repeat": [100, 250, 170, 280],
            "gap": [100, np.nan, 170, 260],
            "small": [190, 190, 200, 240],
            "high": [240, 250, 270, 380],
        }
    )
    y = labels(pm, 3)
    assert y["fresh", 0] == 1 and y["repeat", 0] == 0 and y["small", 0] == 0
    assert np.isnan(y["gap", 0]) and np.isnan(y["high", 0])


@pytest.mark.parametrize(
    "change",
    [
        dict(models=[]),
        dict(models=["Blend", "Blend"]),
        dict(city="济源"),
        dict(horizon=48),
        dict(start="2024-12-26", horizon=168),
        dict(start="2024-01-03"),
        dict(path="../model"),
    ],
)
def test_invalid_request(change):
    payload = {**window, "models": ["ST-NHA"], **change}
    assert client.post("/api/forecast/compare", json=payload).status_code == 422


def test_partial_failure_and_missing_label(monkeypatch):
    frame = pd.DataFrame(
        20.0,
        index=pd.date_range("2024", periods=24 * 60, freq="h"),
        columns=list(c.GEO),
    )
    frame.loc["2024-02-24 00:00", "濮阳"] = np.nan
    monkeypatch.setattr(c, "panel", lambda: frame)
    monkeypatch.setattr(c, "tree", lambda *a: np.full(24, 25.0))

    def missing(*a):
        raise FileNotFoundError("private path")

    monkeypatch.setattr(c, "neural", missing)
    d = c.compare(**window, models=c.NAMES)
    assert d["status"] == "partial" and "private path" not in str(d)
    assert d["rows"][0]["errors"]["LightGBM"] is None
    assert d["models"]["LightGBM"]["mae"] == 5 and d["models"]["LightGBM"]["n"] == 23


@pytest.mark.skipif(
    not (c.BASE / "gpu/pm2_5_72_24/42.json").exists(), reason="requires local weights"
)
def test_saved_models():
    pytest.importorskip("torch")
    for h in (24, 168):
        payload = {**window, "models": list(c.NAMES), "horizon": h}
        response = client.post("/api/forecast/compare", json=payload)
        assert response.status_code == 200
        d = response.json()
        assert d["status"] == "ok" and len(d["rows"]) == h
        assert d["as_of"] == "2024-02-23T23:00:00"
        assert d["rows"][22]["actual"] == 492.0
        for name in c.NAMES:
            solo = client.post(
                "/api/forecast/compare", json={**payload, "models": [name]}
            ).json()
            assert list(solo["models"]) == [name]
            np.testing.assert_allclose(
                [r["predictions"][name] for r in solo["rows"]],
                [r["predictions"][name] for r in d["rows"]],
                atol=0.001,
            )
        if h == 24:
            assert d["rows"][22]["predictions"]["Blend"] == pytest.approx(
                32.94, abs=0.02
            )


@pytest.mark.skipif(
    not (c.BASE / "surge/6.txt").exists(), reason="requires surge weights"
)
def test_real_rolling_alert():
    d = client.post(
        "/api/forecast/surge", json=dict(city="安阳", start="2024-02-09", horizon=24)
    ).json()
    assert len(d["rows"]) == 48
    assert {
        r["lead"]
        for r in d["rows"]
        if r["state"] == "alert" and r["as_of"].endswith("20:00:00")
    } == {3, 6}
