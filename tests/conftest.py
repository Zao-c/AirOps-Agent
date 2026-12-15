import json

import pytest

from backend.models.features import ARTIFACTS, DATA_PATH
from backend.models.registry import MODEL_FILES, NATIVE_FILES
from backend.tools import AirQualityTools


@pytest.fixture(scope="session")
def air_tools():
    summary = ARTIFACTS / "training_summary.json"
    if not DATA_PATH.is_file() or not summary.is_file():
        pytest.skip("Historical integration test requires authorized data and trained models")
    metadata = json.loads(summary.read_text(encoding="utf-8"))
    files = ([name for group in NATIVE_FILES.values() for name in group.values()]
             if metadata.get("format_version") == 2 else list(MODEL_FILES.values()))
    if any(not (ARTIFACTS / filename).is_file() for filename in files):
        pytest.skip("Historical integration test requires authorized data and trained models")
    return AirQualityTools()
