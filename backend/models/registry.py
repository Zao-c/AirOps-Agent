"""Versioned forecast adapters sharing a point-in-time feature contract."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import pickle
from threading import Lock
from typing import Protocol

import numpy as np
from lightgbm import Booster
from lightgbm.basic import LightGBMError

from .features import FEATURES
from .replay import ModelMetadataError, replay_available_from

FEATURE_CONTRACT = "airops-tabular-v1"
LEAD_CEILINGS = (3, 6, 12, 24, 36, 48)
MODEL_FILES = {"standard": "standard_lgbm.pkl", "robust": "robust_missing_model.pkl"}
NATIVE_FILES = {key: {role: f"{key}_{role}.lgb.txt" for role in ("forecaster", "one_step")}
                for key in MODEL_FILES}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))


@dataclass(frozen=True)
class ModelInfo:
    key: str
    family: str
    version: str
    artifact_format: str
    feature_contract: str
    available_from: str
    robust_training: bool
    max_lead_hours: int = 48
    interval_level: float = 0.90


class ForecastModel(Protocol):
    """One scalar per issue/city/lead feature row; no future observations."""

    info: ModelInfo

    def predict(self, features: np.ndarray, *, one_step: bool = False) -> np.ndarray: ...
    # Empirical bounds are fixed for the lifetime of the registered model.
    def interval_for(self, lead: int) -> tuple[float, float]: ...


def predict_checked(model: ForecastModel, features, *, one_step=False):
    if features.ndim != 2 or features.shape[1] != len(FEATURES):
        raise ModelMetadataError("预测输入与特征契约不一致。")
    values = np.asarray(model.predict(features, one_step=one_step), dtype=float)
    if values.shape != (len(features),) or not np.isfinite(values).all() or np.any(values < 0):
        raise ModelMetadataError("预测模型返回无效的浓度序列。")
    return values


class LightGBMForecast:
    def __init__(self, info, forecaster, one_step, intervals):
        self.info = info
        self.forecaster = forecaster
        self.one_step = one_step
        self.intervals = intervals
        for estimator in (forecaster, one_step):
            if tuple(estimator.feature_name()) != FEATURES:
                raise ModelMetadataError("模型特征名称或顺序与当前特征契约不一致。")
        if set(intervals) != set(LEAD_CEILINGS):
            raise ModelMetadataError("模型预测区间分桶缺失。")

    def predict(self, features, *, one_step=False):
        estimator = self.one_step if one_step else self.forecaster
        return np.maximum(estimator.predict(features, num_threads=1), 0)

    def interval_for(self, lead):
        return self.intervals[next(value for value in LEAD_CEILINGS if value >= lead)]


def save_native_bundle(directory, key, forecaster, one_step, intervals):
    """Publish model files; the training summary is published last."""
    files = {}
    for role, estimator in (("forecaster", forecaster), ("one_step", one_step)):
        name = NATIVE_FILES[key][role]
        data = estimator.booster_.model_to_string().encode("utf-8")
        destination = directory / name
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(destination)
        files[role] = {"file": name, "sha256": digest(data)}
    return {"family": "LightGBM", "artifact_format": "lightgbm-native-v1",
            "robust_training": key == "robust", "max_lead_hours": 48, "interval_level": 0.90,
            "artifacts": files, "intervals": {str(k): list(v) for k, v in intervals.items()}}


class ModelRegistry:
    """Health-route slots; trusted alternative adapters are injected explicitly."""

    def __init__(self, directory, metadata, *, adapters=None):
        self.directory = Path(directory)
        self.metadata = metadata
        self.available_from = replay_available_from(metadata)
        self.format_version = metadata.get("format_version", 1)
        if self.format_version not in (1, 2):
            raise ModelMetadataError("不支持的模型清单版本。")
        if self.format_version == 2 and (metadata.get("feature_contract") != FEATURE_CONTRACT
                                         or metadata.get("feature_names") != list(FEATURES)):
            raise ModelMetadataError("训练清单与当前特征契约不一致。")
        self._models = dict(adapters or {})
        if set(self._models) - set(MODEL_FILES):
            raise ModelMetadataError("存在未知的预测模型路由。")
        self._lock = Lock()
        for key, model in self._models.items():
            self._validate(key, model)

    def _validate(self, key, model):
        info = model.info
        if (info.key != key or info.available_from != self.available_from.isoformat()
                or info.feature_contract != FEATURE_CONTRACT or info.max_lead_hours < 48
                or not 0 < info.interval_level < 1 or not info.version or not info.family
                or (key == "robust" and not info.robust_training)):
            raise ModelMetadataError("模型能力与调度路由或回放时间契约不一致。")
        # Native LightGBM has six fixed buckets; other adapters may vary by lead.
        leads = LEAD_CEILINGS if isinstance(model, LightGBMForecast) else range(1, 49)
        for lead in leads:
            bounds = model.interval_for(lead)
            if (len(bounds) != 2 or not np.isfinite(bounds).all()
                    or not bounds[0] <= 0 <= bounds[1]):
                raise ModelMetadataError("预测区间与模型契约不一致。")

    def get(self, key):
        if key not in MODEL_FILES:
            raise ModelMetadataError("未知的预测模型路由。")
        with self._lock:
            if key not in self._models:
                model = self._load(key)
                self._validate(key, model)
                self._models[key] = model
            return self._models[key]

    def describe(self):
        return [asdict(self.get(key).info) for key in MODEL_FILES]

    def _load(self, key):
        if self.format_version == 1:
            return self._load_legacy(key)
        try:
            entry = self.metadata["models"][key]
            if (entry["artifact_format"] != "lightgbm-native-v1" or entry["family"] != "LightGBM"
                    or entry["robust_training"] is not (key == "robust")
                    or entry["max_lead_hours"] != 48 or entry["interval_level"] != 0.90):
                raise ValueError("unsupported model capabilities")
            boosters = {}
            for role, expected in NATIVE_FILES[key].items():
                artifact = entry["artifacts"][role]
                if artifact["file"] != expected:
                    raise ValueError("unexpected artifact path")
                data = (self.directory / expected).read_bytes()
                if digest(data) != artifact["sha256"]:
                    raise ValueError("artifact hash mismatch")
                boosters[role] = Booster(model_str=data.decode("utf-8"))
            intervals = {int(k): tuple(v) for k, v in entry["intervals"].items()}
            version = json_digest({"entry": entry, "validation_start": self.metadata["validation_start"],
                                   "testing_start": self.metadata["testing_start"],
                                   "feature_contract": FEATURE_CONTRACT})
            info = ModelInfo(key, entry["family"], version, entry["artifact_format"],
                             FEATURE_CONTRACT, self.available_from.isoformat(), entry["robust_training"])
            return LightGBMForecast(info, boosters["forecaster"], boosters["one_step"], intervals)
        except FileNotFoundError:
            raise
        except (KeyError, TypeError, ValueError, OSError, LightGBMError) as error:
            raise ModelMetadataError("模型文件、校验值或训练清单不一致，请重新训练模型。") from error

    def _load_legacy(self, key):
        # Compatibility only: pickle can execute code. Never load untrusted files.
        data = (self.directory / MODEL_FILES[key]).read_bytes()
        try:
            trained = pickle.loads(data)
            if replay_available_from(trained) != self.available_from:
                raise ModelMetadataError("模型与训练摘要的时间边界不一致，请重新训练模型。")
            if trained.get("metadata") != self.metadata["models"][key]:
                raise ModelMetadataError("模型与训练摘要的训练记录不一致，请重新训练模型。")
            info = ModelInfo(key, "LightGBM", digest(data), "legacy-trusted-pickle",
                             FEATURE_CONTRACT, self.available_from.isoformat(), key == "robust")
            return LightGBMForecast(info, trained["forecaster"].booster_, trained["one_step"].booster_,
                                    trained["intervals"])
        except (pickle.UnpicklingError, EOFError, KeyError, TypeError, AttributeError, ValueError) as error:
            raise ModelMetadataError("旧模型文件无效，请重新训练模型。") from error
