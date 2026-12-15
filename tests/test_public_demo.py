"""Run real model training and the API on synthetic data in public CI."""
import pytest
from backend.models.replay import ModelMetadataError
from fastapi.testclient import TestClient

from backend.agent.graph import AirOpsAgent
from backend.agent.llm import TextGenerator
from backend.demo import build_demo
from backend.main import create_app, validate_bind_host
from backend.tools.policy import warning_level
from backend.standards import (
    HISTORICAL_AIR_QUALITY_STANDARD,
    HISTORICAL_AQI_STANDARD,
    HISTORICAL_PM25_DAILY_LIMIT,
    HISTORICAL_PM25_IAQI_CONCENTRATIONS,
    HISTORICAL_PM25_IAQI_VALUES,
)


@pytest.fixture(scope="module")
def demo_client(tmp_path_factory):
    with TestClient(create_app(demo_dir=tmp_path_factory.mktemp("demo"))) as client:
        yield client


def test_demo_health_and_scenarios(demo_client):
    health = demo_client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["data_mode"] == "synthetic"
    assert health.json()["standard_profile"] == {
        "data_year": 2024,
        "air_quality": "GB 3095-2012",
        "aqi": "HJ 633-2012",
    }
    assert health.json()["offline_mock"] is True
    assert health.json()["model_available_from"] == "2024-12-12T00:00:00"
    assert set(health.json()["city_ranges"]) == {"郑州", "洛阳", "安阳", "开封"}
    assert health.json()["city_ranges"]["郑州"] == {"min": "2024-12-12T00:00:00", "max": "2024-12-22T23:00:00"}
    response = demo_client.get("/api/models")
    assert response.status_code == 200
    models = {m["key"]: m for m in response.json()["models"]}
    assert set(models) == {"standard", "robust"}
    assert models["standard"]["robust_training"] is False and models["robust"]["robust_training"] is True
    assert all(m["artifact_format"] == "lightgbm-native-v1" and len(m["version"]) == 64 for m in models.values())
    assert models["standard"]["version"] != models["robust"]["version"]
    tools = demo_client.get("/api/tools").json()
    policy = next(item["function"] for item in tools if item["function"]["name"] == "search_emergency_plan")
    properties = policy["parameters"]["properties"]
    assert "全污染物 AQI" in properties["daily_aqi"]["description"]
    assert "仅用于 IAQI 筛查" in properties["daily_pm25"]["description"]
    scenarios = demo_client.get("/api/scenarios").json()
    assert [item["id"] for item in scenarios] == [
        "standard", "high-missing", "sensor-fault", "out-of-scope"
    ]
    assert demo_client.post("/api/scenarios/external-event").status_code == 404


def test_presets_use_actual_catalogue_only():
    from backend.agent.scenarios import presets

    events = [{"peak_time": "2024-10-12T08:00:00", "cities": ["洛阳"]},
              {"peak_time": "2024-12-18T08:00:00", "cities": ["安阳", "郑州"], "peak_city": "郑州"}]
    entries = presets(events)
    assert [item["id"] for item in entries] == [
        "standard", "high-missing", "external-event", "sensor-fault", "out-of-scope"
    ]
    assert entries[2]["city"] == "郑州"
    assert entries[2]["timestamp"] == events[1]["peak_time"]
    assert [item for item in entries if item["id"] != "external-event"] == presets([])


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
    assert result["route"] == result["health"]["route"] == route
    expected_model = "standard" if route == "standard" else "robust"
    models = {m["key"]: m for m in demo_client.get("/api/models").json()["models"]}
    assert result["forecast_model"] == models[expected_model]
    route_step = next(node for node in result["trace"] if node["node"] == "health_and_route")
    assert route_step["detail"]["model"] == models[expected_model]
    assert result["model_available_from"] == "2024-12-12T00:00:00"
    assert len(result["prediction"]["values"]) == hours
    assert result["policies"]["matches"]
    assert result["policies"]["warning_level"] is None
    assert "全污染物 AQI" in result["policies"]["basis"]
    assert result["tokens"] == 0
    assert demo_client.get(f"/api/traces/{result['trace_id']}").json() == result


def test_demo_out_of_scope(demo_client):
    result = demo_client.post("/api/scenarios/out-of-scope").json()
    assert result["status"] == "refused"
    assert result["data_mode"] == "synthetic"
    assert demo_client.post("/api/analyze", json={"query": "x" * 1001}).status_code == 422


def test_intent_guard_clarifies_conflicting_city_inputs(demo_client):
    mixed_scope = demo_client.post(
        "/api/analyze",
        json={"query": "预测郑州和北京市未来24小时 PM2.5"},
    ).json()
    assert mixed_scope["status"] == "clarify"
    assert [node["node"] for node in mixed_scope["trace"]] == ["intent"]

    structured_conflict = demo_client.post(
        "/api/analyze",
        json={"query": "预测洛阳未来24小时 PM2.5", "city": "郑州"},
    ).json()
    assert structured_conflict["status"] == "clarify"
    assert [node["node"] for node in structured_conflict["trace"]] == ["intent"]

    unlisted_city = demo_client.post(
        "/api/analyze",
        json={"query": "预测郑州和苏州市未来24小时 PM2.5"},
    ).json()
    assert unlisted_city["status"] == "clarify"

    beijing_time = demo_client.post(
        "/api/analyze",
        json={"query": "预测郑州 2024-12-16 08:00 北京时间未来24小时 PM2.5"},
    ).json()
    assert beijing_time["status"] == "ok"


def test_remote_bind_requires_explicit_opt_in():
    with pytest.raises(ValueError, match="--allow-remote"):
        validate_bind_host("0.0.0.0")
    validate_bind_host("0.0.0.0", allow_remote=True)
    with pytest.raises(ValueError, match="回环地址"):
        validate_bind_host("0.0.0.0", allow_remote=True, demo=True)
    validate_bind_host("127.0.0.1", demo=True)


@pytest.mark.parametrize("daily_aqi,expected", [
    ([201], "黄色"),
    ([151, 151], "黄色"),
    ([201, 201], "橙色"),
    ([151, 151, 151], "橙色"),
    ([201, 201, 301], "红色"),
    ([150, 150, 150], "未达到"),
])
def test_henan_warning_thresholds(daily_aqi, expected):
    assert warning_level(daily_aqi) == expected


def test_synthetic_external_event_candidate_path(tmp_path):
    tools = build_demo(tmp_path / "event-demo")
    with pytest.raises(ValueError, match="可回放边界"):
        tools.execute("predict_standard_model", {
            "city": "郑州", "as_of": "2024-12-11T23:00:00", "horizon": 24,
        })
    stamp = "2024-12-16T08:00:00"
    prediction = tools.execute("predict_standard_model", {"city": "郑州", "as_of": stamp, "horizon": 24})
    args = {"city": "郑州", "as_of": stamp, "forecast": prediction["forecast"], "model": "standard"}
    result = tools.execute("calibrate_lead_specific", args)
    assert len(result["forecast"]) == 24
    assert result == tools.execute("calibrate_lead_specific", {**args, "observations": [
        {"city": "郑州", "timestamp": "2024-12-16T09:00:00", "pm25": 9999}
    ]})
    event = {
        "id": "synthetic-event-candidate",
        "cities": ["郑州"],
        "peak_time": stamp,
        "end": stamp,
        "type": "synthetic-candidate",
    }
    agent = AirOpsAgent(
        offline_mock=True,
        tools=tools,
        events=[event],
        trace_db=tmp_path / "event-trace.sqlite", event_correction="candidate_only",
    )
    result = agent.run(
        "预测郑州未来24小时 PM2.5",
        city="郑州",
        timestamp=stamp,
        hours=24,
        observations=[{"city": "郑州", "timestamp": stamp, "pm25": 400.0}],
    )
    assert result["status"] == "ok"
    assert result["reflection"]["classification"] == "external_event"
    assert result["reflection"]["event"]["id"] == "synthetic-event-candidate"
    assert result["reflection"]["review"]["reason"] == "retrospective_event_candidate"
    assert result["corrected"] is None
    legacy = AirOpsAgent(offline_mock=True, tools=tools, events=[event],
                         trace_db=tmp_path / "legacy-event.sqlite", event_correction="legacy")
    previous = legacy.run("预测郑州未来24小时 PM2.5", city="郑州", timestamp=stamp, hours=24,
                          observations=[{"city": "郑州", "timestamp": stamp, "pm25": 400.0}])
    assert previous["prediction"] == result["prediction"]
    assert previous["corrected"] is not None
    assert previous["reflection"]["review"]["decision"] == "apply_legacy_event_adjustment"


def test_trace_retention_keeps_newest_rows(tmp_path):
    tools = build_demo(tmp_path / "retention-demo")
    agent = AirOpsAgent(
        offline_mock=True,
        tools=tools,
        events=[],
        trace_db=tmp_path / "retention.sqlite",
        trace_max_rows=1,
    )
    first = agent.run(
        "预测郑州未来24小时 PM2.5",
        city="郑州",
        timestamp="2024-12-16T08:00:00",
        hours=24,
    )
    second = agent.run(
        "预测郑州未来24小时 PM2.5",
        city="郑州",
        timestamp="2024-12-16T08:00:00",
        hours=24,
    )
    assert agent.get_trace(first["trace_id"]) is None
    assert agent.get_trace(second["trace_id"]) is not None


def test_trace_retention_limit_validation(tmp_path):
    with pytest.raises(ValueError, match="non-negative"):
        AirOpsAgent(
            offline_mock=True,
            tools=object(),
            events=[],
            trace_db=tmp_path / "invalid-retention.sqlite",
            trace_max_rows=-1,
        )


def test_remote_model_endpoint_requires_https(monkeypatch):
    config = {
        "OPENAI_BASE_URL": "http://api.example.test/v1",
        "OPENAI_API_KEY": "unit-test-key",
        "OPENAI_MODEL": "test-model",
    }
    monkeypatch.setattr("backend.agent.llm.settings", lambda: config)
    with pytest.raises(ValueError, match="HTTPS"):
        TextGenerator(offline_mock=False)


def test_local_ollama_http_endpoint_is_supported(monkeypatch):
    config = {
        "OPENAI_BASE_URL": "http://localhost:11434/v1",
        "OPENAI_API_KEY": "unit-test-key",
        "OPENAI_MODEL": "test-model",
    }
    monkeypatch.setattr("backend.agent.llm.settings", lambda: config)
    generator = TextGenerator(offline_mock=False)
    assert generator.offline_mock is False
    assert generator.client is not None


def test_remote_model_https_endpoint_is_supported(monkeypatch):
    config = {
        "OPENAI_BASE_URL": "https://api.example.test/v1",
        "OPENAI_API_KEY": "unit-test-key",
        "OPENAI_MODEL": "test-model",
    }
    monkeypatch.setattr("backend.agent.llm.settings", lambda: config)
    generator = TextGenerator(offline_mock=False)
    assert generator.client is not None


def test_historical_standard_profile_is_explicit():
    assert HISTORICAL_AIR_QUALITY_STANDARD == "GB 3095-2012"
    assert HISTORICAL_AQI_STANDARD == "HJ 633-2012"
    assert HISTORICAL_PM25_DAILY_LIMIT == 75
    assert HISTORICAL_PM25_IAQI_CONCENTRATIONS == (0, 35, 75, 115, 150, 250, 350, 500)
    assert HISTORICAL_PM25_IAQI_VALUES == (0, 50, 100, 150, 200, 300, 400, 500)


@pytest.mark.parametrize("payload,status", [
    ({"query": "预测郑州 2024-12-11 23:00 未来24小时 PM2.5"}, "refused"),
    ({"query": "预测郑州 2024-12-12 00:00 未来24小时 PM2.5"}, "ok"),
    ({"query": "预测郑州 2024-12-16 08:00 未来24小时 PM2.5",
      "timestamp": "2024-12-17T08:00:00"}, "clarify"),
    ({"query": "预测郑州 2024-12-16 08:00 未来24小时 PM2.5",
      "timestamp": "2024-12-16T00:00:00Z", "hours": 24}, "ok"),
    ({"query": "预测郑州未来24小时 PM2.5", "hours": 48}, "clarify"),
    ({"query": "预测郑州未来两天 PM2.5", "hours": 24}, "clarify"),
    ({"query": "预测郑州 2024-12-16 08:00 未来0小时 PM2.5"}, "clarify"),
])
def test_replay_boundary_and_request_conflicts(demo_client, payload, status):
    response = demo_client.post("/api/analyze", json=payload)
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == status
    if status != "ok":
        assert [node["node"] for node in result["trace"]] == ["intent"]
        assert result["trace"][0]["tools"] == []
    assert demo_client.get(f"/api/traces/{result['trace_id']}").json() == result


def test_model_replay_metadata():
    from backend.models.replay import ModelMetadataError, replay_available_from

    valid = {"validation_start": "2024-11-01T00:00:00",
             "testing_start": "2024-12-01T00:00:00"}
    assert replay_available_from(valid).isoformat() == "2024-12-01T00:00:00"
    for invalid in ({}, {"validation_start": "NaT", "testing_start": valid["testing_start"]},
                    {**valid, "testing_start": "2024-10-01"},
                    {**valid, "testing_start": "2024-12-01T00:30:00"}):
        with pytest.raises(ModelMetadataError):
            replay_available_from(invalid)


def test_health_probes_and_error_contract(demo_client):
    assert demo_client.get("/health/live").json() == {"status": "ok"}
    assert demo_client.get("/health/ready").json() == {"status": "ready"}
    for path, code in (("/api/traces/unknown", "TRACE_NOT_FOUND"),
                       ("/api/scenarios/unknown", "SCENARIO_NOT_FOUND")):
        response = (demo_client.post(path) if "/scenarios/" in path else demo_client.get(path))
        assert response.status_code == 404
        assert response.json()["code"] == code
        assert isinstance(response.json()["detail"], str)
    invalid = demo_client.post("/api/analyze", json={"query": "x" * 1001})
    assert invalid.status_code == 422
    assert invalid.json()["code"] == "INVALID_REQUEST"
    assert isinstance(invalid.json()["detail"], list)


def test_liveness_does_not_initialize_runtime(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("private-path")
    monkeypatch.setattr("backend.main.AirOpsAgent", missing)
    with TestClient(create_app(offline_mock=True)) as client:
        assert client.get("/health/live").json() == {"status": "ok"}
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["code"] == "ARTIFACTS_UNAVAILABLE"
        assert "private-path" not in ready.text


def test_configuration_validation(tmp_path):
    from backend.config import ConfigurationError, LLMExecutionSettings, TraceSettings

    assert TraceSettings.resolve({}, path=tmp_path / "trace.sqlite").max_rows == 1000
    assert TraceSettings.resolve({"AIROPS_TRACE_MAX_ROWS": "7"}, max_rows=0).max_rows == 0
    assert LLMExecutionSettings.resolve({"AIROPS_LLM_TIMEOUT_SECONDS": "2.5",
                                        "AIROPS_LLM_MAX_RETRIES": "0"}).timeout_seconds == 2.5
    for value in ("NaN", "inf", "0", "-1"):
        with pytest.raises(ConfigurationError):
            LLMExecutionSettings.resolve({"AIROPS_LLM_TIMEOUT_SECONDS": value})
    with pytest.raises(ConfigurationError):
        LLMExecutionSettings.resolve({"AIROPS_LLM_MAX_RETRIES": "-1"})
    with pytest.raises(ConfigurationError):
        TraceSettings.resolve({}, max_rows=1.5)


def test_trace_repository_retention_and_errors(tmp_path):
    from backend.trace_repository import SQLiteTraceRepository, TraceStorageError

    store = SQLiteTraceRepository(tmp_path / "trace.sqlite", 1)
    store.save({"trace_id": "first", "briefing": "first"})
    store.save({"trace_id": "second", "briefing": "second"})
    assert store.get("first") is None
    assert store.get("second") == {"trace_id": "second", "briefing": "second"}
    with pytest.raises(TraceStorageError):
        store.save({"trace_id": "second"})
    assert store.get("second")["briefing"] == "second"


def test_openapi_discriminated_analysis_response(demo_client):
    schema = demo_client.get("/openapi.json").json()
    result_schema = schema["paths"]["/api/analyze"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert result_schema["discriminator"]["propertyName"] == "status"
    assert set(result_schema["discriminator"]["mapping"]) == {"ok", "clarify", "refused"}


def test_agent_evidence_uses_real_tools_and_keeps_forecast_unchanged(tmp_path):
    import json

    tools = build_demo(tmp_path / "evidence-demo")
    plain = AirOpsAgent(offline_mock=True, tools=tools, events=[], trace_db=tmp_path / "plain.sqlite")
    observed_calls = []

    def model(messages, schemas):
        if len(messages) == 2:
            return {"tokens": 12, "tool_calls": [{"id": "policy-1", "type": "function", "function": {
                "name": "search_emergency_plan", "arguments": json.dumps({"query": "沙尘 适用范围"})}}]}
        returned = json.loads(messages[-1]["content"])
        assert messages[-1]["tool_call_id"] == "policy-1"
        assert returned["matches"]
        observed_calls.extend(returned["matches"])
        return {"tokens": 7, "tool_calls": [], "content": "虚构污染数值 987654"}

    agent = AirOpsAgent(offline_mock=True, tools=tools, events=[], trace_db=tmp_path / "agent.sqlite",
                       evidence_model=model)
    args = {"city": "郑州", "timestamp": "2024-12-16T08:00:00", "hours": 24}
    query = "预测郑州未来24小时 PM2.5"
    baseline, result = plain.run(query, **args), agent.run(query, **args)
    assert baseline["prediction"] == result["prediction"]
    assert baseline["corrected"] == result["corrected"]
    assert baseline["route"] == result["route"]
    assert [node["node"] for node in result["trace"]] == [
        "intent", "health_and_route", "reflect", "agent_evidence", "synthesize"]
    evidence_node = result["trace"][3]
    assert evidence_node["tools"][0]["arguments"] == {"query": "沙尘 适用范围"}
    assert [m["clause"] for m in result["agent_evidence"]["matches"]] == [m["clause"] for m in observed_calls]
    assert result["tokens"] == 19
    assert "987654" not in result["briefing"]
    assert all(m["clause"] in result["briefing"] for m in result["policies"].get("supplemental_matches", []))
    assert agent.get_trace(result["trace_id"]) == result


def test_request_and_analysis_logs_use_metadata_not_payload(demo_client, caplog):
    import logging
    from uuid import UUID

    marker = "private-query-marker-3821"
    with caplog.at_level(logging.INFO, logger="airops"):
        response = demo_client.post("/api/analyze", json={
            "query": "预测郑州未来24小时 PM2.5 " + marker,
            "timestamp": "2024-12-16T08:00:00"})
        assert response.status_code == 200
        request_id = response.headers["X-Request-ID"]
        assert str(UUID(request_id)) == request_id
        trace_id = response.json()["trace_id"]
        restored = demo_client.get("/api/traces/" + trace_id)
        assert restored.status_code == 200
        assert restored.headers["X-Request-ID"] != request_id
    messages = [record.getMessage() for record in caplog.records if record.name.startswith("airops.")]
    assert any("http request_id=" + request_id in line and "route=/api/analyze status=200" in line for line in messages)
    assert any("route=/api/traces/{trace_id} status=200" in line for line in messages)
    assert any("analysis trace_id=" + trace_id in line and "status=ok" in line for line in messages)
    assert all(marker not in line for line in messages)


@pytest.mark.parametrize("exception,code", [
    (FileNotFoundError("private-path"), "ARTIFACTS_UNAVAILABLE"),
    (ModelMetadataError("模型元信息无效"), "INVALID_MODEL_METADATA"),
])
def test_runtime_errors_share_api_contract(monkeypatch, exception, code):
    from types import SimpleNamespace

    def fail(*args, **kwargs):
        raise exception

    runtime = SimpleNamespace(tools=SimpleNamespace(check_ready=fail, describe_models=fail), run=fail)
    monkeypatch.setattr("backend.main.AirOpsAgent", lambda **kwargs: runtime)
    with TestClient(create_app(offline_mock=True)) as client:
        for response in (client.get("/health/ready"), client.get("/api/models"),
                         client.post("/api/analyze", json={"query": "预测郑州未来24小时"})):
            assert response.status_code == 503
            assert response.json()["code"] == code
            assert "private-path" not in response.text
