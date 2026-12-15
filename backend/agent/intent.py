"""Resolve the historical task and enforce scope before invoking prediction tools."""
import re

import pandas as pd

from backend.agent.scenarios import FAULTS
from backend.models.features import local_hour
from backend.standards import HISTORICAL_PM25_DAILY_LIMIT as THRESHOLD
from .state import FaultInjector, NodeResult, State, ToolInvoker


DATE_PATTERN = re.compile(
    r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})(?:日)?"
    r"(?:[ T]*(\d{1,2})(?::(\d{1,2})(?::\d{1,2})?|时))?"
)
HORIZON_PATTERN = re.compile(r"(\d+)\s*(?:小时|h\b)", re.IGNORECASE)
OTHER_CITY_PATTERN = re.compile(r"北京|上海|广州|深圳|杭州|南京|武汉|成都|重庆|西安|济南|天津|石家庄|长沙|太原|合肥")
CITY_SUFFIX_PATTERN = re.compile(r"(?:^|预测|查询|研判|分析|监测|查看|针对|关于|河南省|和|与|及|、|，|,|\s)([\u4e00-\u9fff]{2,4})市")


def resolve_intent(state: State, _invoke: ToolInvoker, *, date_ranges, available_from,
                   inject: FaultInjector) -> NodeResult:
    request = state["request"]
    query = request["query"]

    def stop(status, message):
        return {"response": {"status": status, "briefing": message}}, {"decision": status, "reason": message}

    explicit_city = request.get("city")
    targets = [name for name in date_ranges if name in query]
    location_query = query.replace("北京时间", "").replace("上海时区", "").replace("上海时间", "").replace("中国标准时间", "")
    out_of_scope_city = OTHER_CITY_PATTERN.search(location_query)
    unknown_city_mentions = [match.group(1) for match in CITY_SUFFIX_PATTERN.finditer(location_query)
                             if match.group(1) not in date_ranges]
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
    if city not in date_ranges:
        return stop("refused", "该城市超出河南 18 城的观测覆盖范围。")
    date_range = date_ranges[city]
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
        synthetic = inject(city, parsed, fault, request["fault_seed"])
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
