"""Interpret residual evidence, event candidates and calibration decisions."""
import math

import pandas as pd

from backend.tools.routes import Route
from .series import chart_series
from .state import NodeResult, State, ToolInvoker


def residual_window(points, as_of, hours):
    values = [point["residual"] for point in points
              if as_of - pd.Timedelta(hours=hours) < pd.Timestamp(point["timestamp"]) <= as_of]
    return pd.Series(values, dtype=float)


def diagnose(state: State, invoke: ToolInvoker, *, events, calibration_mode: str) -> NodeResult:
    response = state["response"]
    as_of = pd.Timestamp(response["timestamp"])
    recent = residual_window(state["residuals"], as_of, 6)
    short = residual_window(state["residuals"], as_of, 24)
    sustained = residual_window(state["long_residuals"], as_of, 24)
    median = float(sustained.median()) if len(sustained) else 0.0
    short_median = float(short.median()) if len(short) else 0.0
    triggered = bool(len(recent) and recent.abs().max() >= 25) or abs(median) >= 15
    consistency = float((sustained * median > 0).mean()) if len(sustained) else 0.0
    short_consistency = float((short * short_median > 0).mean()) if len(short) else 0.0
    # Agreement across lead times filters day-ahead misses absorbed by fresh observations.
    drift = (
        len(sustained) >= 16 and abs(median) >= 15 and consistency >= 0.70
        and len(short) >= 16 and abs(short_median) >= 3 and short_consistency >= 0.75
        and short_median * median > 0
    )
    reflection = {
        "classification": "none", "reason": "近期观测残差未达到持续偏移或事件复核条件。",
        "recent_residual_count": len(recent), "sustained_residual_count": len(sustained),
        "median_residual": median, "sign_consistency": consistency, "drift_residual_lead_hours": 24,
        "one_hour_median_residual": short_median, "one_hour_sign_consistency": short_consistency,
    }
    corrected = None
    if response["health"]["sensor_fault"]:
        reflection.update(classification="sensor_fault", reason="体检识别到目标站孤立异常，已隔离异常时点。")
    elif triggered:
        matched_event = next((
            event for event in events
            if response["city"] in event["cities"]
            and pd.Timestamp(event["peak_time"]) <= as_of
            and pd.Timestamp(event["end"]) >= as_of - pd.Timedelta(hours=6)
        ), None)
        transport_args = {"city": response["city"], "as_of": response["timestamp"]}
        if state["observations"]:
            transport_args["observations"] = state["observations"]
        transport = invoke("trace_upstream_transport", **transport_args)
        reflection["transport"] = transport
        if matched_event:
            trigger = float(recent.median()) if len(recent) else median
            bound = min(30.0, abs(trigger) * 0.5)
            reflection.update(
                classification="external_event",
                reason="近期残差异常与实测突增时段重叠，成因仍需独立证据核实。",
                event={
                    "id": matched_event["id"], "peak_time": matched_event["peak_time"],
                    "type": matched_event["type"],
                },
                correction_range=[round(-bound, 2), round(bound, 2)],
            )
            corrected = []
            for offset, point in enumerate(state["raw_forecast"], start=1):
                change = math.copysign(bound, trigger) * math.exp(-offset / 6)
                adjusted = {k: round(max(0.0, point[k] + change), 2) for k in ("pm25", "lower", "upper")}
                corrected.append({**point, **adjusted})
        elif drift:
            if calibration_mode == "legacy":
                calibration = invoke(
                    "calibrate_online_drift", forecast=state["raw_forecast"], residuals=state["residuals"]
                )
                accepted = (calibration["after_mae"] is not None and calibration["before_mae"] is not None
                            and calibration["after_mae"] < calibration["before_mae"])
            else:
                calibration = invoke("calibrate_lead_specific", **transport_args,
                                     forecast=state["raw_forecast"],
                                     model="standard" if response["route"] == Route.STANDARD else "robust")
                accepted = calibration["applied"]
            corrected = calibration["forecast"] if accepted else None
            reflection.update(
                classification="drift", reason="近期 1 小时与 24 小时提前量残差持续同向偏移，提示可能存在漂移。",
                calibration={key: value for key, value in calibration.items() if key != "forecast"},
                calibration_applied=accepted,
            )
        else:
            reflection["reason"] = "已复核短时残差异常和上游风场，归因证据不足。"
    response = {**response, "reflection": reflection, "corrected": chart_series(corrected) if corrected else None}
    return {"response": response}, {
        "classification": reflection["classification"], "reason": reflection["reason"],
        "median_residual": median, "sign_consistency": consistency,
        "one_hour_median_residual": short_median, "one_hour_sign_consistency": short_consistency,
    }
