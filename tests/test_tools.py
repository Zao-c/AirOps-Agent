from datetime import datetime

import pytest
from jsonschema import Draft202012Validator, ValidationError

from backend.agent.scenarios import inject_fault
from backend.tools import AirQualityTools, FUNCTION_SCHEMAS, VALIDATORS, calibrate_online_drift


@pytest.mark.parametrize("fault,expected", [(None, "standard"), ("high_missing", "robust"),
                                            ("sensor_fault", "sensor_cleaned")])
def test_health_routes_on_observations(air_tools, fault, expected):
    city, stamp = "郑州", "2024-12-16T08:00:00"
    overrides = inject_fault(air_tools.frame, city, stamp, fault) if fault else []
    result = air_tools.execute("inspect_data_health", {"city": city, "as_of": stamp, "observations": overrides})
    assert result["route"] == expected
    if fault == "sensor_fault":
        assert stamp in result["faulty_timestamps"]
    if fault == "high_missing":
        assert result["missing_rate"] > 0.30


@pytest.mark.parametrize("tool,hours", [("predict_standard_model", 48), ("predict_missing_robust_model", 24)])
def test_predict_uses_only_available_inputs(air_tools, tool, hours):
    stamp = "2024-12-16T08:00:00"
    args = {"city": "郑州", "as_of": stamp, "horizon": hours}
    baseline = air_tools.execute(tool, args)
    future = [{"city": "郑州", "timestamp": "2024-12-16T09:00:00", "pm25": 9999}]
    assert baseline == air_tools.execute(tool, {**args, "observations": future})
    assert len(baseline["forecast"]) == hours
    for row in baseline["forecast"]:
        assert datetime.fromisoformat(row["timestamp"]) > datetime.fromisoformat(stamp)
        assert 0 <= row["lower"] <= row["pm25"] <= row["upper"]
    assert baseline["residuals"]
    for row in baseline["residuals"]:
        assert row["timestamp"] <= stamp
        assert row["observed"] - row["predicted"] == pytest.approx(row["residual"], abs=0.002)


def test_calibration_scores_before_update():
    residuals = [{"timestamp": f"2024-12-01T{i:02}:00:00", "observed": 100,
                  "predicted": 80, "residual": 20} for i in range(12)]
    points = [{"timestamp": "2024-12-01T12:00:00", "pm25": 80, "lower": 60, "upper": 110}]
    result = calibrate_online_drift(residuals, points)
    assert result["scored_hours"] == 6
    assert 0 < result["after_mae"] < result["before_mae"] == 20
    assert result["forecast"][0]["pm25"] > points[0]["pm25"] == 80


def test_tool_registration_and_schema():
    names = [entry["function"]["name"] for entry in FUNCTION_SCHEMAS]
    assert len(names) == len(set(names)) == 7
    assert set(names) == set(VALIDATORS)
    for entry in FUNCTION_SCHEMAS:
        assert entry["type"] == "function"
        Draft202012Validator.check_schema(entry["function"]["parameters"])
        assert callable(getattr(AirQualityTools, entry["function"]["name"]))


def test_policy_and_schema(air_tools):
    with pytest.raises(ValidationError):
        air_tools.execute("predict_standard_model", {"city": "郑州", "as_of": "2024-12-16", "horizon": 72})
    response = air_tools.execute("search_emergency_plan", {
        "query": "郑州 PM2.5 日均二级及河南重污染预案黄色预警措施", "peak": 140, "duration_hours": 48,
    })
    assert response["matches"]
    assert all(entry["clause"] and entry["text"] for entry in response["matches"])
    assert any("河南预案-§" in entry["clause"] for entry in response["matches"])
