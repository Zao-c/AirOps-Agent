import pytest

from backend.tools import AirQualityTools


@pytest.fixture(scope="session")
def air_tools():
    return AirQualityTools()
