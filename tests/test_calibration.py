from datetime import datetime, timedelta

import numpy as np
import pytest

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


def sample(hour, bias, predicted=100):
    return {"timestamp": (ORIGIN - timedelta(hours=hour)).isoformat(),
            "observed": predicted + bias, "predicted": predicted, "residual": bias}


def test_fit_uses_only_labels_available_at_first_validation_issue():
    # Lead 2: first validation target is origin-23h, first issue origin-25h.
    # One extreme label in the gap would shift the median from 20 to 40.
    rows = [sample(25 + i, 0 if i < 6 else 40) for i in range(12)]
    rows += [sample(i, 20) for i in range(24)]
    rows.append(sample(24, 1000))
    result = calibrate_by_lead({2: rows}, forecast(), ORIGIN, EVIDENCE)
    lead = result["lead_results"][1]
    assert lead["fit_count"] == 12 and lead["validation_count"] == 24
    assert lead["correction"] == 10
    assert result["forecast"][1]["pm25"] == 110


@pytest.mark.parametrize("fit_count,val_count", [(11, 12), (12, 11), (12, 12)])
def test_minimum_independent_sample_counts(fit_count, val_count):
    rows = [sample(24 + i, 20) for i in range(fit_count)]
    rows += [sample(i, 20) for i in range(val_count)]
    # Repeated rows must not be counted as new independent observations.
    rows += rows[:1] * 20
    result = calibrate_by_lead({1: rows}, forecast(), ORIGIN, EVIDENCE)
    accepted = fit_count == val_count == 12
    assert result["applied"] is accepted
    assert result["lead_results"][0]["fit_count"] == fit_count
    assert result["lead_results"][0]["validation_count"] == val_count
    if not accepted:
        assert result["forecast"] == forecast()


@pytest.mark.parametrize("bias,expected", [(100, (130, 110, 150)), (-100, (70, 50, 90))])
def test_correction_cap_and_exact_interval_translation(bias, expected):
    rows = [sample(i, bias) for i in range(120)]
    original = forecast()
    result = calibrate_by_lead({1: rows}, original, ORIGIN, EVIDENCE)
    point = result["forecast"][0]
    assert (point["pm25"], point["lower"], point["upper"]) == expected
    assert result["forecast"][1] == original[1]
    assert original == forecast()


@pytest.mark.parametrize("fit_bias,validation_bias,accepted", [
    (0.8, 1, False),   # improvement 0.4 < absolute 0.5
    (1.5, 20, False),  # improvement 0.75 < relative 1.0
    (2, 20, True),     # both thresholds met at equality
])
def test_absolute_and_relative_improvement_gates(fit_bias, validation_bias, accepted):
    rows = [sample(i, validation_bias if i < 24 else fit_bias) for i in range(120)]
    result = calibrate_by_lead({1: rows}, forecast(), ORIGIN, EVIDENCE)
    assert result["lead_results"][0]["accepted"] is accepted
    assert result["applied"] is accepted


def test_interval_floor_and_observation_shift_threshold():
    baseline = [{"timestamp": forecast()[0]["timestamp"], "pm25": 10, "lower": 3, "upper": 40}]
    result = calibrate_by_lead({1: residuals(-60)}, baseline, ORIGIN, EVIDENCE)
    assert result["forecast"][0] == {**baseline[0], "pm25": 0, "lower": 0, "upper": 10}
    target = np.full(72, 50.0)
    peers = np.full((72, 3), 50.0)
    target[-24:] = 69.9
    assert observation_shift_evidence(target, peers)["status"] == "regional_or_model_candidate"
    target[-24:] = 70
    assert observation_shift_evidence(target, peers)["status"] == "observation_shift_suspected"
