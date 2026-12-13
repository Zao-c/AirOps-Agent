import pytest

from backend.models.features import ARTIFACTS, DATA_PATH
from backend.models.training import MODEL_FILES
from backend.tools import AirQualityTools


@pytest.fixture(scope="session")
def air_tools():
    if not DATA_PATH.is_file() or any(
        not (ARTIFACTS / filename).is_file() for filename in MODEL_FILES.values()
    ):
        pytest.skip("Historical integration test requires authorized data and trained models")
    return AirQualityTools()
