"""Run real model training and the API on synthetic data in public CI."""
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


@pytest.fixture(scope="module")
def demo_client(tmp_path_factory):
    with TestClient(create_app(demo_dir=tmp_path_factory.mktemp("demo"))) as client:
        yield client


def test_demo_health_and_scenarios(demo_client):
    health = demo_client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["data_mode"] == "synthetic"
    assert health.json()["offline_mock"] is True
    scenarios = demo_client.get("/api/scenarios").json()
    assert {item["id"] for item in scenarios} == {
        "standard", "high-missing", "sensor-fault", "out-of-scope"
    }


@pytest.mark.parametrize("scenario,route,hours", [
    ("standard", "standard", 48),
    ("high-missing", "robust", 24),
    ("sensor-fault", "sensor_cleaned", 24),
])
def test_demo_prediction_and_trace(demo_client, scenario, route, hours):
    response = demo_client.post(f"/api/scenarios/{scenario}")
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "ok"
    assert result["data_mode"] == "synthetic"
    assert result["route"] == route
    assert len(result["prediction"]["values"]) == hours
    assert result["policies"]["matches"]
    assert result["tokens"] == 0
    assert demo_client.get(f"/api/traces/{result['trace_id']}").json() == result


def test_demo_out_of_scope(demo_client):
    result = demo_client.post("/api/scenarios/out-of-scope").json()
    assert result["status"] == "refused"
    assert result["data_mode"] == "synthetic"
    assert demo_client.post("/api/analyze", json={"query": "x" * 1001}).status_code == 422
