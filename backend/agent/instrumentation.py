"""Record the existing node/tool trace contract independently of business services."""
from functools import wraps
from time import perf_counter

from .state import NodeHandler, ToolExecutor


NODE_NAMES = {
    "intent": "意图与范围",
    "health_and_route": "观测体检与模型路由",
    "reflect": "残差复核与事件归因",
    "agent_evidence": "Agent 补充证据调用",
    "synthesize": "预案检索与研判简报",
}


def record_node(node: str, handler: NodeHandler, execute: ToolExecutor):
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
