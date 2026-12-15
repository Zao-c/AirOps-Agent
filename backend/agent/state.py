"""Shared workflow state and typed dependency ports."""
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


class IntroductionGenerator(Protocol):
    def __call__(self, context: str) -> tuple[str, int, str]: ...


class FaultInjector(Protocol):
    def __call__(self, city: str, as_of: Any, fault: str, seed: int) -> list[Observation]: ...


NodeResult = tuple[dict[str, Any], dict[str, Any]]


class NodeHandler(Protocol):
    def __call__(self, state: State, invoke: ToolInvoker) -> NodeResult: ...
