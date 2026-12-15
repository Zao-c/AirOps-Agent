"""Verify native artifact parity, integrity and replaceable prediction slots."""
from dataclasses import replace
import json
import shutil

import numpy as np
import pytest

from backend.demo import build_demo
from backend.models.features import FEATURES
from backend.models.registry import (FEATURE_CONTRACT, ModelInfo, ModelRegistry,
                                     LEAD_CEILINGS, NATIVE_FILES, save_native_bundle, predict_checked)
from backend.models.replay import ModelMetadataError
from backend.models.training import clipped_prediction, model
from backend.tools import AirQualityTools

STAMP = "2024-12-16T08:00:00"


@pytest.fixture(scope="module")
def trained_demo(tmp_path_factory):
    return build_demo(tmp_path_factory.mktemp("registry-demo"))


def test_native_roundtrip_matches_actual_trained_estimators(tmp_path):
    rng = np.random.default_rng(31)
    x = rng.normal(size=(160, len(FEATURES))).astype(np.float32)
    y = np.maximum(10 + 5 * x[:, 0], 0)
    main = model(10, 1, 1).fit(x, y, feature_name=list(FEATURES))
    one = model(8, 2, 1).fit(x, y + 4, feature_name=list(FEATURES))
    intervals = {lead: (-5.0, 7.0) for lead in LEAD_CEILINGS}
    manifest = {"format_version": 2, "feature_contract": FEATURE_CONTRACT, "feature_names": list(FEATURES),
                "validation_start": "2024-12-08T00:00:00", "testing_start": "2024-12-12T00:00:00",
                "models": {"standard": save_native_bundle(tmp_path, "standard", main, one, intervals)}}
    adapter = ModelRegistry(tmp_path, manifest).get("standard")
    assert np.array_equal(predict_checked(adapter, x), clipped_prediction(main, x))
    assert np.array_equal(predict_checked(adapter, x, one_step=True), clipped_prediction(one, x))
    assert adapter.interval_for(24) == (-5, 7)
    assert adapter.info.version == ModelRegistry(tmp_path, manifest).get("standard").info.version
    assert not list(tmp_path.glob("*.pkl"))


def test_reject_tampered_native_artifact_and_wrong_feature_order(trained_demo, tmp_path):
    for filename in NATIVE_FILES["standard"].values():
        shutil.copyfile(trained_demo.artifacts_dir / filename, tmp_path / filename)
    metadata = json.loads(json.dumps(trained_demo.metadata))
    wrong = {**metadata, "feature_names": list(reversed(FEATURES))}
    with pytest.raises(ModelMetadataError, match="特征契约"):
        ModelRegistry(tmp_path, wrong)
    path = tmp_path / NATIVE_FILES["standard"]["forecaster"]
    path.write_bytes(path.read_bytes() + b"\nmodified")
    with pytest.raises(ModelMetadataError, match="校验值"):
        ModelRegistry(tmp_path, metadata).get("standard")


class TestAdapter:
    # Independently known numeric outputs, not a research model.
    __test__ = False

    def __init__(self, info):
        self.info = info
        self.calls = []

    def predict(self, features, *, one_step=False):
        leads = features[:, FEATURES.index("lead_hours")]
        self.calls.append((one_step, leads.copy()))
        return np.full(len(features), 77.0) if one_step else 100.0 + leads

    def interval_for(self, lead):
        return -10.0, 20.0


def test_replacement_adapter_reaches_forecast_and_historical_residuals(trained_demo):
    info = ModelInfo("standard", "test-fixture", "fixture-v1", "in-memory", FEATURE_CONTRACT,
                     trained_demo.replay_available_from.isoformat(), False)
    adapter = TestAdapter(info)
    runtime = AirQualityTools(data_path=trained_demo.artifacts_dir.parent / "synthetic.parquet",
                              artifacts_dir=trained_demo.artifacts_dir, model_adapters={"standard": adapter})
    result = runtime.execute("predict_standard_model", {"city": "郑州", "as_of": STAMP, "horizon": 24})
    assert result["model_info"]["family"] == "test-fixture"
    assert [p["pm25"] for p in result["forecast"]] == list(range(101, 125))
    assert [p["lower"] for p in result["forecast"]] == list(range(91, 115))
    assert [p["upper"] for p in result["forecast"]] == list(range(121, 145))
    assert result["residuals"] and all(r["predicted"] == 77 for r in result["residuals"])
    assert result["long_residuals"] and all(r["predicted"] == 124 for r in result["long_residuals"])
    assert runtime.models.get("robust").info.family == "LightGBM"
    with pytest.raises(ModelMetadataError, match="能力"):
        ModelRegistry(trained_demo.artifacts_dir, trained_demo.metadata,
                      adapters={"robust": TestAdapter(replace(info, key="robust"))})
    with pytest.raises(ModelMetadataError, match="能力"):
        ModelRegistry(trained_demo.artifacts_dir, trained_demo.metadata,
                      adapters={"standard": TestAdapter(replace(info, available_from="2024-01-01T00:00:00"))})


@pytest.mark.parametrize("output", [np.array([1.0]), np.array([1.0, np.nan]), np.array([1.0, -1.0])])
def test_invalid_model_output_is_rejected(output):
    class Invalid:
        def predict(self, features, *, one_step=False):
            return output
    with pytest.raises(ModelMetadataError, match="浓度序列"):
        predict_checked(Invalid(), np.zeros((2, len(FEATURES)), dtype=np.float32))


@pytest.mark.parametrize("tool", ["predict_standard_model", "predict_missing_robust_model"])
def test_future_raw_observations_and_weather_cannot_change_forecast(trained_demo, monkeypatch, tool):
    store = trained_demo.store
    issue = store.time_index(STAMP)
    args = {"city": "郑州", "as_of": STAMP, "horizon": 24}
    before = trained_demo.execute(tool, args)
    pm25, weather = store.pm25.copy(), store.weather.copy()
    pm25[issue + 1:] = 99999
    weather[issue + 1:] = -99999
    monkeypatch.setattr(store, "pm25", pm25)
    monkeypatch.setattr(store, "weather", weather)
    assert trained_demo.execute(tool, args) == before


def test_invalid_adapter_interval_is_rejected_at_registration(trained_demo):
    class BadInterval(TestAdapter):
        def interval_for(self, lead):
            return (1.0, 20.0) if lead == 17 else super().interval_for(lead)

    info = ModelInfo("standard", "test-fixture", "fixture-v1", "in-memory", FEATURE_CONTRACT,
                     trained_demo.replay_available_from.isoformat(), False)
    with pytest.raises(ModelMetadataError, match="区间"):
        ModelRegistry(trained_demo.artifacts_dir, trained_demo.metadata,
                      adapters={"standard": BadInterval(info)})
