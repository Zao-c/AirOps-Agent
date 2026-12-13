import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend.agent.graph import AirOpsAgent
from backend.main import create_app
from eval.run_eval import make_cases, parse_direct


def test_guard_stops_without_predicting_and_persists(air_tools, tmp_path):
    trace_db = tmp_path / "analysis.sqlite"
    agent = AirOpsAgent(offline_mock=True, trace_db=trace_db, tools=air_tools)
    for query, status in [("预测未来24小时 PM2.5", "clarify"),
                          ("预测北京市未来24小时 PM2.5", "refused"),
                          ("预测郑州2025-01-08未来24小时 PM2.5", "refused"),
                          ("预测郑州2024-12-16未来12小时 PM2.5", "clarify")]:
        result = agent.run(query)
        assert result["status"] == status
        assert [step["node"] for step in result["trace"]] == ["intent"]
        assert not result["trace"][0]["tools"]
        assert agent.get_trace(result["trace_id"]) == result
    conn = sqlite3.connect(trace_db)
    try:
        assert conn.execute("SELECT count(*) FROM analysis_trace").fetchone()[0] == 4
    finally:
        conn.close()


def test_graph_preserves_model_output_and_cites_retrieved_policy(air_tools, tmp_path):
    agent = AirOpsAgent(offline_mock=True, trace_db=tmp_path / "trace.sqlite", tools=air_tools)
    result = agent.run("郑州 2024-12-16 08:00 未来48小时 PM2.5 与应急预案")
    assert result["status"] == "ok"
    assert result["route"] == "standard"
    assert [step["node"] for step in result["trace"]] == [
        "intent", "health_and_route", "reflect", "synthesize",
    ]
    prediction = result["trace"][1]["tools"][1]["result"]["forecast"]
    assert result["prediction"]["values"] == [point["pm25"] for point in prediction]
    assert len(prediction) == 48 and result["tokens"] == 0
    assert "[河南预案-§3.2.1]" in result["briefing"]
    assert agent.get_trace(result["trace_id"]) == result


@pytest.fixture(scope="module")
def api_client(tmp_path_factory, air_tools):
    trace_db = tmp_path_factory.mktemp("api") / "analysis.sqlite"
    with pytest.MonkeyPatch.context() as env:
        env.setenv("AIROPS_TRACE_DB", str(trace_db))
        with TestClient(create_app(offline_mock=True)) as client:
            yield client


@pytest.mark.parametrize("scenario_id,status,route,classification", [
    ("standard", "ok", "standard", None),
    ("high-missing", "ok", "robust", None),
    ("external-event", "ok", "standard", "external_event"),
    ("sensor-fault", "ok", "sensor_cleaned", "sensor_fault"),
    ("out-of-scope", "refused", None, None),
])
def test_api_scenario(scenario_id, status, route, classification, api_client):
    available = api_client.get("/api/scenarios").json()
    assert len(available) == 5 and scenario_id in {item["id"] for item in available}
    response = api_client.post(f"/api/scenarios/{scenario_id}")
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == status
    assert result.get("route") == route
    if classification:
        assert result["reflection"]["classification"] == classification
    assert api_client.get(f"/api/traces/{result['trace_id']}").json() == result


def test_eval_covers_five_categories_with_time_holdout(air_tools):
    from backend.agent.scenarios import load_events

    cases = make_cases(load_events(), air_tools.metadata["testing_start"],
                       air_tools.frame["timestamp"].max())
    assert len(cases) == len(set(cases)) == 20
    assert len({case.category for case in cases}) == 5
    assert all(case.timestamp >= air_tools.metadata["testing_start"] for case in cases)
    assert parse_direct('{"forecast_pm25":[85],"citations":["[河南预案-§3.2.1]"]}') == (
        True, {"[河南预案-§3.2.1]"},
    )
