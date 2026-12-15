from datetime import datetime, timedelta

import numpy as np

from backend.models.calibration import calibrate_by_lead, observation_shift_evidence


ORIGIN = datetime(2024, 12, 20, 8)
EVIDENCE = {"status": "regional_or_model_candidate"}


def residuals(bias):
    return [{"timestamp": (ORIGIN - timedelta(hours=i)).isoformat(),
             "observed": 100 + bias, "predicted": 100, "residual": bias}
            for i in range(120)]


def forecast():
    return [{"timestamp": (ORIGIN + timedelta(hours=i)).isoformat(),
             "pm25": 100, "lower": 80, "upper": 120} for i in (1, 2)]


def test_each_lead_has_independent_correction_and_fit_cutoff():
    result = calibrate_by_lead({1: residuals(20), 2: residuals(-20)}, forecast(), ORIGIN, EVIDENCE)
    assert result["applied"]
    assert [p["pm25"] for p in result["forecast"]] == [110, 90]
    assert result["after_mae"] < result["before_mae"]
    for lead in result["lead_results"]:
        assert datetime.fromisoformat(lead["fit_cutoff"]) == ORIGIN - timedelta(hours=23 + lead["lead_hours"])
    assert all(0 <= p["lower"] <= p["pm25"] <= p["upper"] for p in result["forecast"])


def test_validation_gate_and_future_labels():
    rows = residuals(20)
    for row in rows[:24]:
        row.update(observed=80, residual=-20)
    baseline = forecast()
    result = calibrate_by_lead({1: rows, 2: []}, baseline, ORIGIN, EVIDENCE)
    assert not result["applied"]
    assert result["forecast"] == baseline
    rows.append({"timestamp": (ORIGIN + timedelta(hours=1)).isoformat(),
                 "observed": 99999, "predicted": 0, "residual": 99999})
    assert result == calibrate_by_lead({1: rows, 2: []}, baseline, ORIGIN, EVIDENCE)


def test_observation_shift_and_missing_peers_gate():
    target = np.full(72, 50.0)
    peers = np.full((72, 3), 50.0)
    target[-24:] += 60
    evidence = observation_shift_evidence(target, peers)
    assert evidence["status"] == "observation_shift_suspected"
    assert not calibrate_by_lead({1: residuals(20)}, forecast(), ORIGIN, evidence)["applied"]
    peers[-24:] += 60
    assert observation_shift_evidence(target, peers)["status"] == "regional_or_model_candidate"
    peers[:, :2] = np.nan
    assert observation_shift_evidence(target, peers)["status"] == "insufficient_peer_evidence"
