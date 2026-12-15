"""Shared workflow state and typed dependency ports."""
from collections.abc import Callable
from typing import Any, Protocol, TypedDict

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


class ToolInvoker(Protocol):
    def __call__(self, name: str, **arguments: Any) -> dict[str, Any]: ...


class ToolExecutor(Protocol):
    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


class HistoryReader(Protocol):
    def __call__(self, city: str, as_of: str, *, hours: int,
                 observations: list[Observation]) -> list[dict[str, Any]]: ...


IntroductionGenerator = Callable[[str], tuple[str, int, str]]
FaultInjector = Callable[[str, Any, str, int], list[Observation]]
NodeResult = tuple[dict[str, Any], dict[str, Any]]
NodeHandler = Callable[[State, ToolInvoker], NodeResult]
