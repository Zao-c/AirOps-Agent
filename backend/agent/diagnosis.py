"""Interpret residual evidence, event candidates and calibration decisions."""
import math

import pandas as pd

from backend.models.calibration import MAX_CORRECTION, MIN_SAMPLES, VALIDATION_HOURS
from backend.tools.routes import Route
from .series import chart_series
from .state import NodeResult, State, ToolInvoker


def residual_window(points, as_of, hours):
    values = [point["residual"] for point in points
              if as_of - pd.Timedelta(hours=hours) < pd.Timestamp(point["timestamp"]) <= as_of]
    return pd.Series(values, dtype=float)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def review_calibration(baseline, calibration, as_of, mode):
    """Verify the candidate at the application boundary; keep the original on failure.

    Per-lead evidence is checked against the declared algorithm contract. This
    checks internal consistency, not independent future forecast accuracy.
    """
    if mode == "guarded":
        if calibration.get("applied") is not True:
            return {"decision": "retain_baseline", "reason": calibration.get("reason", "not_validated"),
                    "accepted_leads": []}
    else:
        before, after = calibration.get("before_mae"), calibration.get("after_mae")
        if not (finite_number(before) and finite_number(after) and 0 <= after < before):
            return {"decision": "retain_baseline", "reason": "legacy_validation_gate", "accepted_leads": []}

    def reject(reason):
        return {"decision": "retain_baseline", "reason": reason, "accepted_leads": []}

    candidate = calibration.get("forecast")
    if not isinstance(candidate, list) or len(candidate) != len(baseline):
        return reject("invalid_forecast_length")
    for old, new in zip(baseline, candidate, strict=True):
        if not isinstance(new, dict) or new.get("timestamp") != old["timestamp"]:
            return reject("invalid_forecast_time_axis")
        values = [new.get(key) for key in ("lower", "pm25", "upper")]
        if not all(finite_number(value) for value in values) or not 0 <= values[0] <= values[1] <= values[2]:
            return reject("invalid_forecast_interval")

    if mode == "legacy":
        return {"decision": "apply_legacy_calibration", "reason": "legacy_validation_gate_passed",
                "accepted_leads": list(range(1, len(baseline) + 1))}

    if calibration.get("evidence", {}).get("status") != "regional_or_model_candidate":
        return reject("peer_evidence_gate")
    details = calibration.get("lead_results")
    if not isinstance(details, list) or len(details) != len(baseline):
        return reject("missing_lead_evidence")
    accepted = []
    for lead, (old, new, detail) in enumerate(zip(baseline, candidate, details, strict=True), 1):
        if not isinstance(detail, dict) or detail.get("lead_hours") != lead:
            return reject("invalid_lead_evidence")
        if detail.get("accepted") is False:
            if new != old:
                return reject("unvalidated_lead_changed")
            continue
        if detail.get("accepted") is not True:
            return reject("invalid_lead_evidence")
        fit, validation = detail.get("fit_count"), detail.get("validation_count")
        before, after = detail.get("before_mae"), detail.get("candidate_mae")
        delta = detail.get("correction")
        cutoff = pd.Timestamp(as_of) - pd.Timedelta(hours=VALIDATION_HOURS - 1 + lead)
        if detail.get("fit_cutoff") != cutoff.isoformat():
            return reject("invalid_fit_cutoff")
        if (type(fit) is not int or type(validation) is not int
                or min(fit, validation) < MIN_SAMPLES or validation > VALIDATION_HOURS
                or not all(finite_number(v) for v in (before, after, delta))
                or after < 0 or before < 0 or abs(delta) > MAX_CORRECTION):
            return reject("invalid_validation_evidence")
        # The tool publishes scores/corrections rounded to three decimals.
        if before - after + 0.002 < max(0.5, 0.05 * before):
            return reject("validation_margin_failed")
        for field in ("pm25", "lower", "upper"):
            if abs(new[field] - max(0.0, old[field] + delta)) > 0.002:
                return reject("correction_mismatch")
        accepted.append(lead)
    if not accepted:
        return reject("no_validated_leads")
    return {"decision": "apply_guarded_calibration", "reason": "lead_evidence_verified",
            "accepted_leads": accepted}


def diagnose(state: State, invoke: ToolInvoker, *, events, calibration_mode: str,
             event_correction: str = "candidate_only") -> NodeResult:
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
        "review": {"decision": "retain_baseline", "reason": "residual_gate_not_triggered",
                   "accepted_leads": []},
        "residual_triggered": triggered, "drift_candidate": bool(drift),
    }
    corrected = None
    if response["health"]["sensor_fault"]:
        reflection.update(classification="sensor_fault", reason="体检识别到目标站孤立异常，已隔离异常时点。",
                          review={"decision": "retain_cleaned_forecast", "reason": "health_gate_priority",
                                  "accepted_leads": []})
    elif triggered:
        candidates = sorted((
            event for event in events
            if response["city"] in event["cities"]
            and pd.Timestamp(event["peak_time"]) <= as_of
            and pd.Timestamp(event["end"]) >= as_of - pd.Timedelta(hours=6)
        ), key=lambda event: (pd.Timestamp(event["peak_time"]), event["id"]), reverse=True)
        matched_event = candidates[0] if candidates else None
        transport_args = {"city": response["city"], "as_of": response["timestamp"]}
        if state["observations"]:
            transport_args["observations"] = state["observations"]
        transport = invoke("trace_upstream_transport", **transport_args)
        reflection["transport"] = transport
        gradient = transport.get("weighted_gradient")
        reflection["transport_evidence"] = ("positive_gradient" if gradient > 0 else "nonpositive_gradient") if finite_number(gradient) else "unavailable"
        if matched_event:
            trigger = float(recent.median()) if len(recent) else median
            bound = min(30.0, abs(trigger) * 0.5)
            reflection.update(
                classification="external_event",
                reason="近期残差异常与实测突增时段重叠，成因仍需独立证据核实。",
                event={
                    "id": matched_event["id"], "peak_time": matched_event["peak_time"],
                    "type": matched_event["type"],
                    "catalog_basis": "retrospective_candidate",
                    "candidate_ids": [event["id"] for event in candidates],
                },
                review={"decision": "retain_baseline", "reason": "retrospective_event_candidate",
                        "accepted_leads": []},
            )
            if event_correction == "legacy":
                # Explicit experimental reproduction of the previous event heuristic.
                reflection["correction_range"] = [round(-bound, 2), round(bound, 2)]
                corrected = []
                for offset, point in enumerate(state["raw_forecast"], start=1):
                    change = math.copysign(bound, trigger) * math.exp(-offset / 6)
                    adjusted = {k: round(max(0.0, point[k] + change), 2) for k in ("pm25", "lower", "upper")}
                    corrected.append({**point, **adjusted})
                reflection["review"] = {"decision": "apply_legacy_event_adjustment",
                                        "reason": "explicit_experimental_mode", "accepted_leads": []}
        elif drift:
            if calibration_mode == "legacy":
                calibration = invoke(
                    "calibrate_online_drift", forecast=state["raw_forecast"], residuals=state["residuals"]
                )
            else:
                calibration = invoke("calibrate_lead_specific", **transport_args,
                                     forecast=state["raw_forecast"],
                                     model="standard" if response["route"] == Route.STANDARD else "robust")
            review = review_calibration(state["raw_forecast"], calibration, as_of, calibration_mode)
            accepted = review["decision"] in ("apply_guarded_calibration", "apply_legacy_calibration")
            corrected = calibration["forecast"] if accepted else None
            reflection.update(
                classification="drift", reason="近期 1 小时与 24 小时提前量残差持续同向偏移，提示可能存在漂移。",
                calibration={key: value for key, value in calibration.items() if key != "forecast"},
                calibration_applied=accepted, review=review,
            )
        else:
            reflection["reason"] = "已复核短时残差异常和上游风场，归因证据不足。"
            reflection["review"]["reason"] = "insufficient_diagnostic_evidence"
    response = {**response, "reflection": reflection, "corrected": chart_series(corrected) if corrected else None}
    return {"response": response}, {
        "classification": reflection["classification"], "reason": reflection["reason"],
        "median_residual": median, "sign_consistency": consistency,
        "one_hour_median_residual": short_median, "one_hour_sign_consistency": short_consistency,
        "review": reflection["review"],
    }
