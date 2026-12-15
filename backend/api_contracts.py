"""Public API contracts; additive fields retain compatibility with stored traces."""
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.tools.routes import Route


class AnalysisRequest(BaseModel):
    query: Annotated[str, Field(max_length=1000)]
    city: Annotated[str | None, Field(max_length=24)] = None
    timestamp: Annotated[str | None, Field(max_length=64)] = None
    hours: int | None = None
    fault: Annotated[str | None, Field(max_length=32)] = None
    fault_seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 2024


class ExtensibleModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class ChartSeries(ExtensibleModel):
    timestamps: list[str]
    values: list[float | None]


class ForecastSeries(ChartSeries):
    values: list[float]
    lower: list[float]
    upper: list[float]


class ToolCall(ExtensibleModel):
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    duration_ms: float


class TraceNode(ExtensibleModel):
    node: str
    label: str
    duration_ms: float
    tools: list[ToolCall]
    tokens: int
    detail: dict[str, Any]


class AnalysisEnvelope(ExtensibleModel):
    briefing: str
    trace_id: str
    trace: list[TraceNode]
    tokens: int
    duration_ms: float
    data_mode: Literal["synthetic", "historical"]


class SuccessfulAnalysis(AnalysisEnvelope):
    status: Literal["ok"]
    city: str
    timestamp: str
    hours: Literal[24, 48]
    fault: str | None
    threshold: float
    route: Route
    history: ChartSeries
    prediction: ForecastSeries
    corrected: ForecastSeries | None
    health: dict[str, Any]
    reflection: dict[str, Any]
    policies: dict[str, Any]
    agent_evidence: dict[str, Any] | None = None
    forecast_model: dict[str, Any] | None = None
    # Earlier stored traces predate PR #10.
    model_available_from: str | None = None


class StoppedAnalysis(AnalysisEnvelope):
    status: Literal["clarify", "refused"]


AnalysisResult = Annotated[SuccessfulAnalysis | StoppedAnalysis, Field(discriminator="status")]
