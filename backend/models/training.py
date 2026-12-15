import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor

from .features import ARTIFACTS, DATA_PATH, FEATURES, FeatureStore
from .registry import FEATURE_CONTRACT, LEAD_CEILINGS, MODEL_FILES, digest, save_native_bundle


TRAIN_END = "2024-11-01T00:00:00"
TEST_START = "2024-12-01T00:00:00"


def training_rows(store, issue_from, target_before, leads, stride, observations):
    issues = np.arange(issue_from, target_before - 1, stride)
    cities = np.arange(len(store.cities))
    issue_ids, city_ids, lead_hours = map(np.ravel, np.meshgrid(issues, cities, leads, indexing="ij"))
    # Leave every label after a split boundary for the following split.
    eligible = issue_ids + lead_hours < target_before
    issue_ids, city_ids, lead_hours = issue_ids[eligible], city_ids[eligible], lead_hours[eligible]
    target = store.pm25[issue_ids + lead_hours, city_ids]
    eligible = np.isfinite(target)
    issue_ids, city_ids, lead_hours, target = (column[eligible] for column in (issue_ids, city_ids, lead_hours, target))
    features = np.empty((len(target), len(FEATURES)), dtype=np.float32)
    for start in range(0, len(target), 50_000):
        block = slice(start, start + 50_000)
        features[block] = store.features(issue_ids[block], city_ids[block], lead_hours[block], observations)
    return features, target, lead_hours


def model(estimators, seed, jobs):
    return LGBMRegressor(
        n_estimators=estimators, learning_rate=0.07, num_leaves=31, min_child_samples=35,
        subsample=0.86, subsample_freq=1, colsample_bytree=0.9, reg_lambda=0.8,
        objective="regression_l1", random_state=seed, n_jobs=jobs, verbosity=-1,
    )


def clipped_prediction(estimator, features):
    return np.maximum(estimator.booster_.predict(features, num_threads=1), 0)


def train(data_path=DATA_PATH, output_dir=ARTIFACTS, jobs=4, *,
          validation_start=TRAIN_END, testing_start=TEST_START):
    data_path, output_dir = Path(data_path), Path(output_dir)
    store = FeatureStore(data_path)
    train_end = store.time_index(validation_start)
    test_start = store.time_index(testing_start)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"format_version": 2, "feature_contract": FEATURE_CONTRACT,
                "feature_names": list(FEATURES), "training_data_sha256": digest(data_path.read_bytes()),
                "validation_start": validation_start, "testing_start": testing_start, "models": {}}
    leads = np.arange(1, 49)
    for name in MODEL_FILES:
        observations = store.pm25.copy()
        if name == "robust":
            rng = np.random.default_rng(2024)
            probability = rng.uniform(0.35, 0.5, (len(store.times), 1))
            observations[rng.random(observations.shape) < probability] = np.nan

        features, target, _ = training_rows(store, 23, train_end, leads, 8, observations)
        forecaster = model(155, 41, jobs).fit(features, target, feature_name=list(FEATURES))
        train_count = len(target)
        del features, target
        features, target, _ = training_rows(store, 23, train_end, np.array([1]), 1, observations)
        one_step = model(120, 42, jobs).fit(features, target, feature_name=list(FEATURES))
        del features, target

        features, target, validation_leads = training_rows(store, train_end, test_start, leads, 4, observations)
        residuals = target - clipped_prediction(forecaster, features)
        # Empirical 90% prediction bands: validation residual quantiles by lead-time bucket.
        intervals = {}
        previous = 0
        for ceiling in LEAD_CEILINGS:
            group = residuals[(validation_leads > previous) & (validation_leads <= ceiling)]
            bounds = np.quantile(group, [0.05, 0.95])
            intervals[ceiling] = (min(float(bounds[0]), 0.0), max(float(bounds[1]), 0.0))
            previous = ceiling
        model_metadata = {
            "training_rows": train_count,
            "validation_rows": len(target),
            "validation_mae": float(np.abs(residuals).mean()),
        }
        metadata["models"][name] = {
            **model_metadata, **save_native_bundle(output_dir, name, forecaster, one_step, intervals),
        }
        print(f"{name}: {train_count:,} 条训练样本，{len(target):,} 条验证样本，"
              f"验证 MAE {model_metadata['validation_mae']:.3f} 微克/立方米", flush=True)

    destination = output_dir / "training_summary.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return metadata
