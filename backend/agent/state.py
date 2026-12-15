"""Shared workflow state."""
from collections.abc import Callable
from typing import Any, TypedDict


class Observation(TypedDict):
    city: str
    timestamp: str
    pm25: float | None


class ForecastPoint(TypedDict):
    timestamp: str
    pm25: float
    lower: float
    upper: float


class ResidualPoint(TypedDict):
    timestamp: str
    observed: float
    predicted: float
    residual: float


class WorkflowRequest(TypedDict):
    query: str
    city: str | None
    timestamp: str | None
    hours: int | None
    fault: str | None
    fault_seed: int
    observations: list[Observation] | None


class State(TypedDict, total=False):
    request: WorkflowRequest
    response: dict[str, Any]
    trace: list[dict[str, Any]]
    observations: list[Observation]
    raw_forecast: list[ForecastPoint]
    residuals: list[ResidualPoint]
    long_residuals: list[ResidualPoint]


ToolInvoker = Callable[..., dict[str, Any]]
HistoryReader = Callable[..., list[dict[str, Any]]]
IntroductionGenerator = Callable[[str], tuple[str, int, str]]
FaultInjector = Callable[[str, Any, str, int], list[Observation]]
NodeResult = tuple[dict[str, Any], dict[str, Any]]
NodeHandler = Callable[[State, ToolInvoker], NodeResult]


def chart_series(points):
    return {
        "timestamps": [point["timestamp"] for point in points],
        "values": [point["pm25"] for point in points],
        **({
            "lower": [point["lower"] for point in points],
            "upper": [point["upper"] for point in points],
        } if points and "lower" in points[0] else {}),
    }
