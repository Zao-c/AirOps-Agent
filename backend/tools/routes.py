"""Shared routing contract for health checks, workflow and API responses."""
from enum import StrEnum


class Route(StrEnum):
    STANDARD = "standard"
    ROBUST = "robust"
    SENSOR_CLEANED = "sensor_cleaned"


MISSING_RATE_THRESHOLD = 0.30
