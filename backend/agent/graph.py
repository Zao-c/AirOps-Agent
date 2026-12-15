"""Compose the deterministic workflow and optional Function Calling evidence node."""
from functools import partial, wraps
import logging
from time import perf_counter
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from backend.agent.llm import TextGenerator
from backend.config import ConfigurationError, TraceSettings, settings
from backend.trace_repository import SQLiteTraceRepository
from backend.agent.scenarios import inject_fault, load_events
from backend.tools import AirQualityTools
from backend.standards import HISTORICAL_PM25_DAILY_LIMIT as THRESHOLD

from .briefing import synthesize
from .diagnosis import diagnose, residual_window
from .evidence import collect_evidence
from .intent import resolve_intent
from .routing import route_prediction
# Preserve public imports used by evaluation scripts and existing integrations.
from .state import chart_series, ForecastPoint, NodeHandler, Observation, ResidualPoint, State, WorkflowRequest


logger = logging.getLogger("airops.agent")


NODE_NAMES = {
    "intent": "意图与范围",
    "health_and_route": "观测体检与模型路由",
    "reflect": "残差复核与事件归因",
    "agent_evidence": "Agent 补充证据调用",
    "synthesize": "预案检索与研判简报",
}


def record_node(node: str, handler: NodeHandler, execute: AirQualityTools):
    @wraps(handler)
    def instrument(state):
        calls = []

        def invoke(name, **arguments):
            started = perf_counter()
            result = execute.execute(name, arguments)
            calls.append({
                "name": name, "arguments": arguments, "result": result,
                "duration_ms": round((perf_counter() - started) * 1000, 3),
            })
            return result

        start = perf_counter()
        update, detail = handler(state, invoke)
        entry = {
            "node": node, "label": NODE_NAMES[node],
            "duration_ms": round((perf_counter() - start) * 1000, 3),
            "tools": calls, "tokens": detail.pop("tokens", 0), "detail": detail,
        }
        return {**update, "trace": [*state["trace"], entry]}

    return instrument


def route_next(state):
    return "health_and_route" if state["response"]["status"] == "ok" else END


class AirOpsAgent:
    def __init__(self, offline_mock=None, trace_db=None, tools=None, events=None, trace_max_rows=None,
                 *, trace_repository: SQLiteTraceRepository | None = None, calibration_mode=None, evidence_model=None,
                 event_correction=None):
        self.tools = AirQualityTools() if tools is None else tools
        self.text = TextGenerator(offline_mock)
        self.events = load_events() if events is None else events
        config = settings()
        self.calibration_mode = calibration_mode if calibration_mode is not None else config.get("AIROPS_DRIFT_CALIBRATION", "guarded")
        if self.calibration_mode not in ("guarded", "legacy"):
            raise ConfigurationError("AIROPS_DRIFT_CALIBRATION must be guarded or legacy.")
        self.event_correction = event_correction if event_correction is not None else config.get("AIROPS_EVENT_CORRECTION", "candidate_only")
        if self.event_correction not in ("candidate_only", "legacy"):
            raise ConfigurationError("AIROPS_EVENT_CORRECTION must be candidate_only or legacy.")
        trace_config = TraceSettings.resolve(config, path=trace_db, max_rows=trace_max_rows)
        self.trace_db = trace_config.path
        self.trace_max_rows = trace_config.max_rows
        self.trace_repository = (trace_repository if trace_repository is not None else
                                 SQLiteTraceRepository(trace_config.path, trace_config.max_rows))
        frame = self.tools.frame
        self.date_ranges = frame.groupby("city")["timestamp"].agg(["min", "max"]).to_dict("index")

        graph = StateGraph(State)
        handlers = {
            "intent": partial(resolve_intent, date_ranges=self.date_ranges,
                              available_from=self.tools.replay_available_from,
                              inject=partial(inject_fault, frame)),
            "health_and_route": partial(route_prediction, history_reader=self.tools.get_history),
            "reflect": partial(diagnose, events=self.events, calibration_mode=self.calibration_mode,
                               event_correction=self.event_correction),
            "synthesize": partial(synthesize, introduction=self.text.introduction),
        }
        evidence_model = evidence_model if evidence_model is not None else (None if self.text.offline_mock else self.text.tool_turn)
        if evidence_model is not None:
            handlers["agent_evidence"] = partial(collect_evidence, model=evidence_model)
        for name, handler in handlers.items():
            graph.add_node(name, record_node(name, handler, self.tools))
        graph.add_edge(START, "intent")
        graph.add_conditional_edges("intent", route_next, {"health_and_route": "health_and_route", END: END})
        graph.add_edge("health_and_route", "reflect")
        if evidence_model is not None:
            graph.add_edge("reflect", "agent_evidence")
            graph.add_edge("agent_evidence", "synthesize")
        else:
            graph.add_edge("reflect", "synthesize")
        graph.add_edge("synthesize", END)
        self.graph = graph.compile()

    def run(self, query, *, city=None, timestamp=None, hours=None, fault=None, fault_seed=2024, observations=None):
        start = perf_counter()
        state = self.graph.invoke({
            "request": {
                "query": query, "city": city, "timestamp": timestamp, "hours": hours,
                "fault": fault, "fault_seed": fault_seed, "observations": observations,
            },
            "trace": [],
        })
        trace = state["trace"]
        result = {
            **state["response"], "trace": trace, "trace_id": str(uuid4()),
            "tokens": sum(node["tokens"] for node in trace),
            "duration_ms": round((perf_counter() - start) * 1000, 3),
        }
        self.trace_repository.save(result)
        logger.info("analysis trace_id=%s status=%s route=%s model=%s tokens=%d duration_ms=%.1f",
                    result["trace_id"], result["status"], result.get("route", "-"),
                    (result.get("forecast_model") or {}).get("version", "-"),
                    result["tokens"], result["duration_ms"])
        return result

    def get_trace(self, trace_id):
        return self.trace_repository.get(trace_id)
