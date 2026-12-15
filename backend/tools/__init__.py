import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator

from backend.models.features import ARTIFACTS, DATA_PATH, ROOT, FeatureStore
from backend.models.training import LEAD_CEILINGS, MODEL_FILES, clipped_prediction
from backend.models.replay import ModelMetadataError, replay_available_from
from backend.models.calibration import HISTORY_HOURS, calibrate_by_lead, observation_shift_evidence

from .policy import PolicyIndex
from .schemas import FUNCTION_SCHEMAS
from .routes import MISSING_RATE_THRESHOLD, Route


VALIDATORS = {entry["function"]["name"]: Draft202012Validator(entry["function"]["parameters"])
              for entry in FUNCTION_SCHEMAS}


def rounded(value):
    return round(float(value), 3) if np.isfinite(value) else None


def calibrate_online_drift(residuals, forecast):
    ordered = sorted(residuals, key=lambda row: row["timestamp"])[-36:]
    bias = 0.0
    before, after = [], []
    for index, row in enumerate(ordered):
        if index >= 6:
            before.append(abs(row["observed"] - row["predicted"]))
            after.append(abs(row["observed"] - max(0.0, row["predicted"] + bias)))
        bias = 0.78 * bias + 0.22 * np.clip(row["residual"], -120.0, 120.0)
    if len(ordered) < 6:
        bias = 0.0
    calibrated = []
    for lead, point in enumerate(forecast, 1):
        correction = bias * (0.5 ** (lead / 24))
        calibrated.append({"timestamp": point["timestamp"], **{
            field: rounded(max(0.0, point[field] + correction)) for field in ("pm25", "lower", "upper")
        }})
    return {"forecast": calibrated, "bias": rounded(bias), "scored_hours": len(before),
            "before_mae": rounded(np.mean(before)) if before else None,
            "after_mae": rounded(np.mean(after)) if after else None}


class AirQualityTools:
    def __init__(self, data_path=DATA_PATH, artifacts_dir=ARTIFACTS, policy_dir=ROOT / "data/policies"):
        self.store = FeatureStore(data_path)
        self.frame = self.store.frame
        self.artifacts_dir = Path(artifacts_dir)
        metadata = self.artifacts_dir / "training_summary.json"
        try:
            self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ModelMetadataError("模型时间元信息缺失或无效，请重新训练模型。") from error
        self.replay_available_from = replay_available_from(self.metadata)
        self.policy = PolicyIndex(policy_dir)

    def execute(self, name, arguments):
        VALIDATORS[name].validate(arguments)
        return getattr(self, name)(**arguments)

    @lru_cache(maxsize=2)
    def _model(self, key):
        with (self.artifacts_dir / MODEL_FILES[key]).open("rb") as stream:
            trained = pickle.load(stream)
        if replay_available_from(trained) != self.replay_available_from:
            raise ModelMetadataError("模型与训练摘要的时间边界不一致，请重新训练模型。")
        return trained

    def check_ready(self):
        """Load both forecast models and verify their metadata before reporting readiness."""
        for key in MODEL_FILES:
            self._model(key)

    def _observation_context(self, city, as_of, observations):
        issue = self.store.time_index(as_of)
        city_id = self.store.city_ids[city]
        pm25 = self.store.pm25
        if observations:
            pm25 = pm25.copy()
            for row in observations:
                at = self.store.time_index(row["timestamp"])
                if at <= issue:
                    pm25[at, self.store.city_ids[row["city"]]] = np.nan if row["pm25"] is None else row["pm25"]
        return issue, city_id, pm25

    def get_history(self, city, as_of, hours=72, observations=None):
        issue, index, pm25 = self._observation_context(city, as_of, observations)
        start = max(0, issue - hours + 1)
        return [{"timestamp": self.store.times[at].isoformat(), "pm25": rounded(pm25[at, index])}
                for at in range(start, issue + 1)]

    def inspect_data_health(self, city, as_of, observations=None):
        issue, index, pm25 = self._observation_context(city, as_of, observations)
        start = max(0, issue - 23)
        peers = self.store.nearest[index, :5]
        series = pm25[start:issue + 1, index]
        nearby = pm25[start:issue + 1, peers]
        target_missing = float(np.mean(~np.isfinite(series)))
        nearby_missing = float(np.mean(~np.isfinite(nearby)))
        missing = max(target_missing, nearby_missing)

        reasons = []
        flagged = set()
        recent_start = max(0, len(series) - 8)
        for at in range(recent_start, len(series)):
            adjacent = nearby[at][np.isfinite(nearby[at])]
            if series[at] > 800 and adjacent.size >= 2 and np.median(adjacent) < min(300, series[at] * 0.35):
                flagged.add(at)
        if flagged:
            reasons.append("高浓度突变超过 800 μg/m³，且近期邻城浓度未出现同幅联动")

        frozen = set()
        for end in range(max(5, recent_start), len(series)):
            begin = end - 5
            window = series[begin:end + 1]
            other = nearby[begin:end + 1]
            latest = np.isfinite(window).all() and np.ptp(window) == 0
            if latest and np.any(np.isfinite(other)) and np.any(np.abs(np.diff(other, axis=0)) >= 5):
                frozen.update(range(begin, end + 1))
        if frozen:
            reasons.append("目标站读数连续至少 6 小时完全相同，期间邻城有变化")
        flagged.update(frozen)
        if missing > MISSING_RATE_THRESHOLD:
            reasons.append("目标站或最近五城的 24 小时缺失率超过 30%")
        if not reasons:
            reasons.append("未检出明显传感器异常，近期观测缺失率未超过 30%")
        return {
            "missing_rate": round(missing, 6), "target_missing_rate": round(target_missing, 6),
            "neighbor_missing_rate": round(nearby_missing, 6),
            "faulty_timestamps": [self.store.times[start + at].isoformat() for at in sorted(flagged)],
            "sensor_fault": bool(flagged), "route": (Route.SENSOR_CLEANED if flagged else
                      Route.ROBUST if missing > MISSING_RATE_THRESHOLD else Route.STANDARD).value,
            "window_hours": len(series), "neighbor_cities": [self.store.cities[peer] for peer in peers],
            "reasons": reasons,
        }

    def _predict(self, model, city, as_of, horizon=48, observations=None, faulty_timestamps=None):
        if self.store.times[self.store.time_index(as_of)] < self.replay_available_from:
            raise ValueError(f"起报时刻须晚于或等于模型可回放边界 {self.replay_available_from}。")
        issue, index, pm25 = self._observation_context(city, as_of, observations)
        if faulty_timestamps:
            if pm25 is self.store.pm25:
                pm25 = pm25.copy()
            for timestamp in faulty_timestamps:
                position = self.store.time_index(timestamp)
                if position <= issue:
                    pm25[position, index] = np.nan

        trained = self._model(model)
        leads = np.arange(1, horizon + 1)
        features = self.store.features(np.full(horizon, issue), np.full(horizon, index), leads, pm25)
        predictions = clipped_prediction(trained["forecaster"], features)
        forecast = []
        for lead, prediction in zip(leads, predictions, strict=True):
            ceiling = next(value for value in LEAD_CEILINGS if value >= lead)
            lower, upper = trained["intervals"][ceiling]
            forecast.append({"timestamp": (self.store.times[issue] + np.timedelta64(int(lead), "h")).isoformat(),
                             "pm25": rounded(prediction), "lower": rounded(max(0, prediction + lower)),
                             "upper": rounded(prediction + upper)})

        residuals = self._historical_residuals(trained["one_step"], issue, index, pm25, lead=1)
        long_residuals = self._historical_residuals(trained["forecaster"], issue, index, pm25, lead=24)
        return {"forecast": forecast, "residuals": residuals, "long_residuals": long_residuals,
                "model": model, "interval_level": 0.90}

    def _historical_residuals(self, estimator, issue, city_id, pm25, lead, *, window_hours=48, strict=False):
        first = max(lead, issue - window_hours + 1)
        if strict:
            first = max(first, self.store.time_index(self.replay_available_from) + lead)
        observed_at = np.arange(first, issue + 1)
        observed_at = observed_at[np.isfinite(pm25[observed_at, city_id])]
        if not observed_at.size:
            return []
        count = len(observed_at)
        features = self.store.features(observed_at - lead, np.full(count, city_id), np.full(count, lead), pm25)
        historical = clipped_prediction(estimator, features)
        return [{"timestamp": self.store.times[at].isoformat(), "observed": rounded(pm25[at, city_id]),
                 "predicted": rounded(predicted), "residual": rounded(pm25[at, city_id] - predicted)}
                for at, predicted in zip(observed_at, historical, strict=True)]

    def predict_standard_model(self, **arguments):
        return self._predict("standard", **arguments)

    def predict_missing_robust_model(self, **arguments):
        return self._predict("robust", **arguments)

    def calibrate_online_drift(self, residuals, forecast):
        return calibrate_online_drift(residuals, forecast)

    def calibrate_lead_specific(self, city, as_of, forecast, model, observations=None):
        issue, index, pm25 = self._observation_context(city, as_of, observations)
        if self.store.times[issue] < self.replay_available_from:
            raise ValueError("起报时刻早于模型可回放边界。")
        if len(forecast) not in (24, 48) or any(
            self.store.times[issue] + np.timedelta64(lead, "h") != pd.Timestamp(point["timestamp"])
            for lead, point in enumerate(forecast, 1)
        ):
            raise ValueError("校准预测时轴须与起报时间及提前量一致。")
        start = max(0, issue - 71)
        peers = self.store.nearest[index, :5]
        evidence = observation_shift_evidence(pm25[start:issue + 1, index], pm25[start:issue + 1, peers])
        residuals = {}
        if evidence["status"] == "regional_or_model_candidate":
            estimator = self._model(model)["forecaster"]
            for lead in range(1, len(forecast) + 1):
                residuals[lead] = self._historical_residuals(
                    estimator, issue, index, pm25, lead, window_hours=HISTORY_HOURS, strict=True)
        return calibrate_by_lead(residuals, forecast, self.store.times[issue], evidence)

    def trace_upstream_transport(self, city, as_of, observations=None):
        issue, index, pm25 = self._observation_context(city, as_of, observations)
        speed, direction = self.store.weather[issue, index, 2:4]
        target = pm25[issue, index]
        result = {"wind_direction": rounded(direction), "wind_speed": rounded(speed), "upstream": [],
                  "weighted_gradient": None, "target_pm25": rounded(target),
                  "basis": "同期浓度梯度与近地风场提供潜在输送线索。"}
        if not np.all(np.isfinite([direction, speed, target])) or speed < 0.5:
            return result
        bearings = self.store.bearing[index]
        distances = self.store.distance[index]
        alignment = np.cos(np.radians(bearings - direction))
        candidates = np.flatnonzero((alignment > np.cos(np.radians(60))) & (distances > 0) & np.isfinite(pm25[issue]))
        if not candidates.size:
            return result
        travel_hours = distances[candidates] / (speed * 3.6)
        weights = alignment[candidates] ** 2 * np.exp(-travel_hours / 24) / np.maximum(distances[candidates], 25) ** 2
        weights /= weights.sum()
        evidence = []
        for peer, weight, travel in zip(candidates, weights, travel_hours, strict=True):
            concentration = pm25[issue, peer]
            gradient = concentration - target
            evidence.append({"city": self.store.cities[peer], "bearing_deg": rounded(bearings[peer]),
                             "distance_km": rounded(distances[peer]), "pm25": rounded(concentration),
                             "gradient": rounded(gradient), "weight": rounded(weight),
                             "estimated_advection_hours": rounded(travel),
                             "weighted_gradient": rounded(weight * gradient)})
        result["weighted_gradient"] = rounded(weights @ (pm25[issue, candidates] - target))
        result["upstream"] = sorted(evidence, key=lambda entry: entry["weighted_gradient"], reverse=True)[:5]
        return result

    def search_emergency_plan(self, **arguments):
        return self.policy.search(**arguments)


Tools = AirQualityTools
