"""Business services can be exercised without models, LangGraph or SQLite."""
from datetime import datetime, timedelta

import pandas as pd
import pytest

from backend.agent.briefing import synthesize
from backend.agent.diagnosis import diagnose
from backend.agent.instrumentation import record_node
from backend.agent.intent import resolve_intent
from backend.agent.routing import route_prediction


STAMP = "2024-12-16T08:00:00"
ORIGIN = datetime.fromisoformat(STAMP)


def fail(*args, **kwargs):
    pytest.fail("unexpected dependency call")


def request(query):
    return {"request": {"query": query, "city": None, "timestamp": None, "hours": None,
                        "fault": None, "fault_seed": 2024, "observations": None}, "trace": []}


def test_intent_guard_is_independent_of_tools():
    ranges = {"郑州": {"min": pd.Timestamp("2024-01-01"), "max": pd.Timestamp("2024-12-31")}}
    params = {"date_ranges": ranges, "available_from": pd.Timestamp("2024-12-01"), "inject": fail}
    for query, status in [("预测郑州2024-11-20未来24小时 PM2.5", "refused"),
                          ("预测郑州未来12小时 PM2.5", "clarify"),
                          ("预测郑州2024-12-16 08:00未来24小时 PM2.5", "ok")]:
        update, detail = resolve_intent(request(query), fail, **params)
        assert update["response"]["status"] == status
        if status == "ok":
            assert update["response"]["timestamp"] == STAMP
            assert detail["hours"] == 24


def test_routing_uses_health_decision_and_preserves_prediction():
    calls = []
    point = {"timestamp": "2024-12-16T09:00:00", "pm25": 50, "lower": 30, "upper": 70}

    def invoke(name, **kwargs):
        calls.append((name, kwargs))
        if name == "inspect_data_health":
            return {"route": "sensor_cleaned", "faulty_timestamps": [STAMP], "reasons": ["test"]}
        return {"forecast": [point], "residuals": [], "long_residuals": []}

    def history(city, as_of, *, hours, observations):
        assert (city, as_of, hours) == ("郑州", STAMP, 72)
        return [{"timestamp": STAMP, "pm25": None}]

    state = {"response": {"city": "郑州", "timestamp": STAMP, "hours": 24}, "observations": []}
    update, detail = route_prediction(state, invoke, history_reader=history)
    assert calls[1][0] == "predict_missing_robust_model"
    assert calls[1][1]["faulty_timestamps"] == [STAMP]
    assert update["response"]["prediction"]["values"] == [50]
    assert detail["route"] == "sensor_cleaned"


@pytest.mark.parametrize("accepted", [True, False])
def test_diagnosis_accepts_only_guarded_calibration_decision(accepted):
    rows = [{"timestamp": (ORIGIN - timedelta(hours=i)).isoformat(),
             "observed": 100, "predicted": 80, "residual": 20} for i in range(24)]
    point = {"timestamp": "2024-12-16T09:00:00", "pm25": 70, "lower": 50, "upper": 90}
    calls = []

    def invoke(name, **kwargs):
        calls.append(name)
        if name == "trace_upstream_transport":
            return {"upstream": []}
        return {"method": "lead_specific_v1", "applied": accepted, "forecast": [point]}

    state = {"response": {"city": "郑州", "timestamp": STAMP, "route": "standard",
                          "health": {"sensor_fault": False}},
             "observations": [], "residuals": rows, "long_residuals": rows, "raw_forecast": [point]}
    update, detail = diagnose(state, invoke, events=[], calibration_mode="guarded")
    response = update["response"]
    assert calls == ["trace_upstream_transport", "calibrate_lead_specific"]
    assert detail["classification"] == "drift"
    assert response["reflection"]["calibration_applied"] is accepted
    assert (response["corrected"] is not None) is accepted


def test_briefing_retrieves_policy_and_uses_forecast_evidence():
    def invoke(name, **kwargs):
        assert name == "search_emergency_plan"
        assert kwargs["daily_pm25"] == [90]
        return {"basis": "test basis", "covered": True, "warning_level": None,
                "matches": [{"title": "test", "excerpt": "excerpt", "clause": "[test-1]"}]}

    state = {"request": {"query": "预测郑州"}, "response": {"city": "郑州", "timestamp": STAMP,
             "hours": 24, "corrected": None, "prediction": {"values": [90] * 24},
             "history": {"timestamps": [], "values": []},
             "health": {"faulty_timestamps": [], "missing_rate": 0},
             "reflection": {"classification": "none", "reason": "test", "recent_residual_count": 1}}}
    update, detail = synthesize(state, invoke, introduction=lambda _: ("intro", 0, "offline"))
    assert "[test-1]" in update["response"]["briefing"]
    assert "90.0" in update["response"]["briefing"]
    assert detail["tokens"] == 0


def test_instrumentation_preserves_trace_contract():
    class Executor:
        def execute(self, name, arguments):
            return {"echo": arguments["value"]}

    def node(state, invoke):
        return {"response": invoke("test", value=42)}, {"tokens": 2, "reason": "test"}

    previous = [{"node": "intent"}]
    output = record_node("reflect", node, Executor())({"trace": previous})
    entry = output["trace"][-1]
    assert previous == [{"node": "intent"}]
    assert entry["node"] == "reflect" and entry["tokens"] == 2
    assert entry["detail"] == {"reason": "test"}
    assert entry["tools"][0]["result"] == {"echo": 42}
    assert entry["duration_ms"] >= 0
