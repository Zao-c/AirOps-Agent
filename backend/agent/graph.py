"""Four-node orchestration over measured observations and deterministic tools."""
from functools import wraps
import math
import re
from time import perf_counter
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
import pandas as pd

from backend.agent.llm import TextGenerator
from backend.config import ConfigurationError, TraceSettings, settings
from backend.trace_repository import SQLiteTraceRepository, TraceRepository
from backend.agent.scenarios import FAULTS, inject_fault, load_events
from backend.tools import AirQualityTools
from backend.tools.routes import Route
from backend.models.features import local_hour
from backend.standards import HISTORICAL_PM25_DAILY_LIMIT


DATE_PATTERN = re.compile(
    r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})(?:日)?"
    r"(?:[ T]*(\d{1,2})(?::(\d{1,2})(?::\d{1,2})?|时))?"
)
HORIZON_PATTERN = re.compile(r"(\d+)\s*(?:小时|h\b)", re.IGNORECASE)
OTHER_CITY_PATTERN = re.compile(r"北京|上海|广州|深圳|杭州|南京|武汉|成都|重庆|西安|济南|天津|石家庄|长沙|太原|合肥")
CITY_SUFFIX_PATTERN = re.compile(r"(?:^|预测|查询|研判|分析|监测|查看|针对|关于|河南省|和|与|及|、|，|,|\s)([\u4e00-\u9fff]{2,4})市")
THRESHOLD = HISTORICAL_PM25_DAILY_LIMIT
NODE_NAMES = {
    "intent": "意图与范围",
    "health_and_route": "观测体检与模型路由",
    "reflect": "残差复核与事件归因",
    "synthesize": "预案检索与研判简报",
}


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


def chart_series(points):
    return {
        "timestamps": [point["timestamp"] for point in points],
        "values": [point["pm25"] for point in points],
        **({
            "lower": [point["lower"] for point in points],
            "upper": [point["upper"] for point in points],
        } if points and "lower" in points[0] else {}),
    }


def route_next(state):
    return "health_and_route" if state["response"]["status"] == "ok" else END


def residual_window(points, as_of, hours):
    values = [point["residual"] for point in points
              if as_of - pd.Timedelta(hours=hours) < pd.Timestamp(point["timestamp"]) <= as_of]
    return pd.Series(values, dtype=float)


class AirOpsAgent:
    def __init__(self, offline_mock=None, trace_db=None, tools=None, events=None, trace_max_rows=None,
                 *, trace_repository: TraceRepository | None = None, calibration_mode=None):
        self.tools = AirQualityTools() if tools is None else tools
        self.text = TextGenerator(offline_mock)
        self.events = load_events() if events is None else events
        config = settings()
        self.calibration_mode = calibration_mode if calibration_mode is not None else config.get("AIROPS_DRIFT_CALIBRATION", "guarded")
        if self.calibration_mode not in ("guarded", "legacy"):
            raise ConfigurationError("AIROPS_DRIFT_CALIBRATION must be guarded or legacy.")
        trace_config = TraceSettings.resolve(config, path=trace_db, max_rows=trace_max_rows)
        self.trace_db = trace_config.path
        self.trace_max_rows = trace_config.max_rows
        self.trace_repository = (trace_repository if trace_repository is not None else
                                 SQLiteTraceRepository(trace_config.path, trace_config.max_rows))
        frame = self.tools.frame
        self.date_ranges = frame.groupby("city")["timestamp"].agg(["min", "max"]).to_dict("index")

        graph = StateGraph(State)
        graph.add_node("intent", self._record("intent", self._intent))
        graph.add_node("health_and_route", self._record("health_and_route", self._route))
        graph.add_node("reflect", self._record("reflect", self._reflect))
        graph.add_node("synthesize", self._record("synthesize", self._synthesize))
        graph.add_edge(START, "intent")
        graph.add_conditional_edges("intent", route_next, {"health_and_route": "health_and_route", END: END})
        graph.add_edge("health_and_route", "reflect")
        graph.add_edge("reflect", "synthesize")
        graph.add_edge("synthesize", END)
        self.graph = graph.compile()

    def _record(self, node, handler):
        @wraps(handler)
        def instrument(state):
            calls = []

            def invoke(name, **arguments):
                started = perf_counter()
                result = self.tools.execute(name, arguments)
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
        return result

    def get_trace(self, trace_id):
        return self.trace_repository.get(trace_id)

    def _intent(self, state, _invoke):
        request = state["request"]
        query = request["query"]

        def stop(status, message):
            return {"response": {"status": status, "briefing": message}}, {"decision": status, "reason": message}

        explicit_city = request.get("city")
        targets = [name for name in self.date_ranges if name in query]
        location_query = query.replace("北京时间", "").replace("上海时区", "").replace("上海时间", "").replace("中国标准时间", "")
        out_of_scope_city = OTHER_CITY_PATTERN.search(location_query)
        unknown_city_mentions = [match.group(1) for match in CITY_SUFFIX_PATTERN.finditer(location_query)
                                 if match.group(1) not in self.date_ranges]
        if out_of_scope_city or unknown_city_mentions:
            if explicit_city or targets:
                return stop("clarify", "请求同时包含多个或覆盖范围外的城市，请明确唯一目标城市。")
            return stop("refused", "该城市超出河南 18 城的观测覆盖范围。")
        if explicit_city:
            city = explicit_city.strip().removesuffix("市")
            if len(targets) > 1 or (targets and city not in targets):
                return stop("clarify", "结构化城市与文本中的目标城市存在冲突，请统一城市后重试。")
        elif len(targets) > 1:
            return stop("clarify", "识别到多个河南城市。请指定一座本次预测的目标城市。")
        elif targets:
            city = targets[0]
        elif re.search(r"[\u4e00-\u9fff]{2,6}市", query):
            return stop("refused", "该城市超出河南 18 城的观测覆盖范围。")
        else:
            return stop("clarify", "请指定一座河南城市，例如郑州、洛阳或安阳。")
        if city not in self.date_ranges:
            return stop("refused", "该城市超出河南 18 城的观测覆盖范围。")
        date_range = self.date_ranges[city]
        timestamp = request.get("timestamp")
        match = DATE_PATTERN.search(query)
        try:
            text_time = None
            if match:
                year, month, day, hour, minute = (int(part or 0) for part in match.groups())
                text_time = pd.Timestamp(year=year, month=month, day=day, hour=hour, minute=minute)
            parsed = pd.Timestamp(timestamp) if timestamp else (text_time if match else date_range["max"])
            if timestamp and text_time is not None and not pd.isna(parsed):
                if local_hour(parsed) != local_hour(text_time):
                    return stop("clarify", "结构化起报时刻与文本日期存在冲突，请统一后重试。")
        except (TypeError, ValueError, OverflowError):
            return stop("clarify", "无法解析时刻。请提供有效的上海时区日期与小时，例如 2024-12-16 08:00。")
        if pd.isna(parsed):
            return stop("clarify", "请提供有效的预测起报时刻。")
        if parsed.tzinfo is not None:
            parsed = parsed.tz_convert("Asia/Shanghai").tz_localize(None)
        parsed = parsed.floor("h")
        if not date_range["min"] <= parsed <= date_range["max"]:
            return stop("refused", f"{city}的观测范围为 {date_range['min']} 至 {date_range['max']}。")
        available_from = self.tools.replay_available_from
        if parsed < available_from:
            return stop("refused", f"当前模型最早可回放起报时刻为 {available_from}（北京时间），此前数据用于训练或区间校准。")
        horizon_match = HORIZON_PATTERN.search(query)
        text_hours = int(horizon_match.group(1)) if horizon_match else 48 if "两天" in query else None
        hours = request.get("hours")
        if hours is not None and text_hours is not None and hours != text_hours:
            return stop("clarify", "结构化预测时长与文本时长存在冲突，请统一后重试。")
        if hours is None:
            hours = text_hours if text_hours is not None else 24
        if hours not in (24, 48):
            return stop("clarify", "请选择未来 24 小时或 48 小时逐小时预测。")
        fault = request.get("fault")
        if fault and fault not in FAULTS:
            return stop("clarify", "请选择支持的故障回放类型。")
        observations = request.get("observations") or []
        if fault:
            synthetic = inject_fault(self.tools.frame, city, parsed, fault, request["fault_seed"])
            observations = [*synthetic, *observations]
        response = {
            "status": "ok", "city": city, "timestamp": parsed.isoformat(), "hours": hours,
            "fault": fault, "threshold": THRESHOLD, "history": None, "prediction": None,
            "corrected": None, "model_available_from": available_from.isoformat(),
        }
        return {"response": response, "observations": observations}, {
            "city": city, "timestamp": parsed.isoformat(), "hours": hours,
            "fault": fault, "override_count": len(observations),
            "timestamp_defaulted": not timestamp and match is None,
            "model_available_from": available_from.isoformat(),
        }

    def _route(self, state, invoke):
        response = state["response"]
        args = {"city": response["city"], "as_of": response["timestamp"]}
        if state["observations"]:
            args["observations"] = state["observations"]
        health = invoke("inspect_data_health", **args)
        route = Route(health["route"])
        if route == Route.SENSOR_CLEANED:
            args["faulty_timestamps"] = health["faulty_timestamps"]
        name = "predict_standard_model" if route == Route.STANDARD else "predict_missing_robust_model"
        prediction = invoke(name, **args, horizon=response["hours"])
        history = self.tools.get_history(
            response["city"], response["timestamp"], hours=72, observations=state["observations"],
        )
        response = {
            **response, "health": health, "route": route.value, "history": chart_series(history),
            "prediction": chart_series(prediction["forecast"]),
        }
        return {
            "response": response, "raw_forecast": prediction["forecast"],
            "residuals": prediction["residuals"], "long_residuals": prediction["long_residuals"],
        }, {"route": route.value, "reason": health["reasons"]}

    def _reflect(self, state, invoke):
        response = state["response"]
        as_of = pd.Timestamp(response["timestamp"])
        recent = residual_window(state["residuals"], as_of, 6)
        short = residual_window(state["residuals"], as_of, 24)
        sustained = residual_window(state["long_residuals"], as_of, 24)
        median = float(sustained.median()) if len(sustained) else 0.0
        short_median = float(short.median()) if len(short) else 0.0
        triggered = bool(len(recent) and recent.abs().max() >= 25) or abs(median) >= 15
        consistency = float((sustained * median > 0).mean()) if len(sustained) else 0.0
        short_consistency = float((short * short_median > 0).mean()) if len(short) else 0.0
        # Agreement across lead times filters day-ahead misses absorbed by fresh observations.
        drift = (
            len(sustained) >= 16 and abs(median) >= 15 and consistency >= 0.70
            and len(short) >= 16 and abs(short_median) >= 3 and short_consistency >= 0.75
            and short_median * median > 0
        )
        reflection = {
            "classification": "none", "reason": "近期观测残差未达到持续偏移或事件复核条件。",
            "recent_residual_count": len(recent), "sustained_residual_count": len(sustained),
            "median_residual": median, "sign_consistency": consistency, "drift_residual_lead_hours": 24,
            "one_hour_median_residual": short_median, "one_hour_sign_consistency": short_consistency,
        }
        corrected = None
        if response["health"]["sensor_fault"]:
            reflection.update(classification="sensor_fault", reason="体检识别到目标站孤立异常，已隔离异常时点。")
        elif triggered:
            matched_event = next((
                event for event in self.events
                if response["city"] in event["cities"]
                and pd.Timestamp(event["peak_time"]) <= as_of
                and pd.Timestamp(event["end"]) >= as_of - pd.Timedelta(hours=6)
            ), None)
            transport_args = {"city": response["city"], "as_of": response["timestamp"]}
            if state["observations"]:
                transport_args["observations"] = state["observations"]
            transport = invoke("trace_upstream_transport", **transport_args)
            reflection["transport"] = transport
            if matched_event:
                trigger = float(recent.median()) if len(recent) else median
                bound = min(30.0, abs(trigger) * 0.5)
                reflection.update(
                    classification="external_event",
                    reason="近期残差异常与实测突增时段重叠，成因仍需独立证据核实。",
                    event={
                        "id": matched_event["id"], "peak_time": matched_event["peak_time"],
                        "type": matched_event["type"],
                    },
                    correction_range=[round(-bound, 2), round(bound, 2)],
                )
                corrected = []
                for offset, point in enumerate(state["raw_forecast"], start=1):
                    change = math.copysign(bound, trigger) * math.exp(-offset / 6)
                    adjusted = {k: round(max(0.0, point[k] + change), 2) for k in ("pm25", "lower", "upper")}
                    corrected.append({**point, **adjusted})
            elif drift:
                if self.calibration_mode == "legacy":
                    calibration = invoke(
                        "calibrate_online_drift", forecast=state["raw_forecast"], residuals=state["residuals"]
                    )
                    accepted = (calibration["after_mae"] is not None and calibration["before_mae"] is not None
                                and calibration["after_mae"] < calibration["before_mae"])
                else:
                    calibration = invoke("calibrate_lead_specific", **transport_args,
                                         forecast=state["raw_forecast"],
                                         model="standard" if response["route"] == Route.STANDARD else "robust")
                    accepted = calibration["applied"]
                corrected = calibration["forecast"] if accepted else None
                reflection.update(
                    classification="drift", reason="近期 1 小时与 24 小时提前量残差持续同向偏移，提示可能存在漂移。",
                    calibration={key: value for key, value in calibration.items() if key != "forecast"},
                    calibration_applied=accepted,
                )
            else:
                reflection["reason"] = "已复核短时残差异常和上游风场，归因证据不足。"
        response = {**response, "reflection": reflection, "corrected": chart_series(corrected) if corrected else None}
        return {"response": response}, {
            "classification": reflection["classification"], "reason": reflection["reason"],
            "median_residual": median, "sign_consistency": consistency,
            "one_hour_median_residual": short_median, "one_hour_sign_consistency": short_consistency,
        }

    def _synthesize(self, state, invoke):
        response = state["response"]
        values = (response["corrected"] or response["prediction"])["values"]
        quarantined = set(response["health"]["faulty_timestamps"])
        history = [
            None if timestamp in quarantined else value
            for timestamp, value in zip(response["history"]["timestamps"][-23:], response["history"]["values"][-23:])
        ]
        daily = pd.Series([*history, *values], dtype=float).rolling(window=24, min_periods=24).mean().tail(len(values))
        valid_daily = daily.dropna()
        daily_peak = float(valid_daily.max()) if len(valid_daily) else None
        consecutive = maximum = 0
        for value in daily:
            consecutive = consecutive + 1 if value > THRESHOLD else 0
            maximum = max(maximum, consecutive)
        daily_pm25 = [
            round(sum(values[start:start + 24]) / 24, 2)
            for start in range(0, len(values), 24)
        ]
        args = {
            "query": f"{state['request']['query']} PM2.5 二级 24小时平均 AQI 预警 工业源 移动源 扬尘",
            **({"peak": round(daily_peak, 2)} if daily_peak is not None else {}),
            "duration_hours": maximum,
            "daily_pm25": daily_pm25,
        }
        policies = invoke("search_emergency_plan", **args)
        classification = response["reflection"]["classification"]
        intro, tokens, mode = self.text.introduction(classification)
        lines = [
            f"## {response['city']}未来 {response['hours']} 小时 PM2.5 研判",
            intro, "",
            f"- 回放起报时刻为 {response['timestamp'].replace('T', ' ')}（北京时间）。",
            f"- 模型预测小时峰值为 **{max(values):.1f} µg/m³**。"
            + (f"预测窗口内滚动 24 小时均值峰值为 **{daily_peak:.1f} µg/m³**。"
               if daily_peak is not None else "可用观测不足以计算滚动 24 小时均值。"),
            f"- 近窗观测缺失率为 **{response['health']['missing_rate']:.1%}**。"
            f"{response['reflection']['reason']}",
        ]
        if not response["reflection"]["recent_residual_count"]:
            lines.append("- 起报前六小时缺少可用于计算残差的有效本站观测，无法依据近期残差归因。")
        if response["reflection"].get("calibration"):
            calibration = response["reflection"]["calibration"]
            before = calibration.get("before_mae")
            after = calibration.get("after_mae")
            if before is not None and after is not None:
                action = "已采用校准曲线。" if response["reflection"]["calibration_applied"] else "沿用基线预测。"
                label = "分提前量历史验证" if calibration.get("method") == "lead_specific_v1" else "近期提前 1 小时逐点回测"
                lines.append(f"- {label} MAE 从 {before:.2f} 变为 {after:.2f} µg/m³。{action}")
            evidence = calibration.get("evidence", {})
            if evidence.get("status") == "observation_shift_suspected":
                lines.append("- 目标城市与邻城浓度差异常变化，提示可能存在观测偏移；保留基础预测并建议核查设备与局地污染。")
            elif calibration.get("method") == "lead_specific_v1" and not calibration["applied"]:
                lines.append("- 本次保留基础预测，待积累更多可验证的校准证据。")
        lines.extend(["", "### 预案与法规依据", policies["basis"]])
        if not policies["covered"]:
            lines.append("预案库未覆盖本次检索。")
        elif policies["warning_level"] is None:
            lines.append("当前仅提供 PM2.5 筛查，正式预警需全污染物 AQI。")
        for item in policies["matches"]:
            lines.append(f"- {item['title']}。{item['excerpt']} {item['clause']}")
        return {"response": {**response, "policies": policies, "briefing": "\n".join(lines)}}, {
            "warning_level": policies["warning_level"], "covered": policies["covered"],
            "llm_mode": mode, "tokens": tokens,
        }
