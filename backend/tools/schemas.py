CITY = {"type": "string", "minLength": 1}
TIMESTAMP = {"type": "string", "minLength": 1, "description": "ISO 8601；无时区时按北京时间处理"}
NONNEGATIVE = {"type": "number", "minimum": 0}


def object_schema(properties, required):
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


OBSERVATIONS = {"type": "array", "items": object_schema({
    "city": CITY, "timestamp": TIMESTAMP, "pm25": {"type": ["number", "null"], "minimum": 0},
}, ["city", "timestamp", "pm25"])}
CONTEXT = {"city": CITY, "as_of": TIMESTAMP, "observations": OBSERVATIONS}
FORECAST_ARGS = {**CONTEXT, "horizon": {"type": "integer", "enum": [24, 48]},
                 "faulty_timestamps": {"type": "array", "items": TIMESTAMP}}
FORECAST_POINT = object_schema({"timestamp": TIMESTAMP, "pm25": NONNEGATIVE,
                                "lower": NONNEGATIVE, "upper": NONNEGATIVE},
                               ["timestamp", "pm25", "lower", "upper"])
RESIDUAL_POINT = object_schema({"timestamp": TIMESTAMP, "observed": NONNEGATIVE, "predicted": NONNEGATIVE,
                                "residual": {"type": "number"}}, ["timestamp", "observed", "predicted", "residual"])


def function(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
                                                 "parameters": object_schema(properties, required)}}


FUNCTION_SCHEMAS = [
    function("inspect_data_health", "检查站点缺失率和疑似传感器故障，并建议预测路由。", CONTEXT, ["city", "as_of"]),
    function("predict_standard_model", "用常规时空模型直接预测未来 24 或 48 小时 PM2.5。", FORECAST_ARGS, ["city", "as_of"]),
    function("predict_missing_robust_model", "用风向距离插值与高缺失模型预测未来 PM2.5。", FORECAST_ARGS, ["city", "as_of"]),
    function("calibrate_online_drift", "用逐时历史残差与滑动更新校准预测。", {
        "residuals": {"type": "array", "items": RESIDUAL_POINT},
        "forecast": {"type": "array", "items": FORECAST_POINT},
    }, ["residuals", "forecast"]),
    function("trace_upstream_transport", "按风向、距离和同步浓度梯度检索可能的上游输送。", CONTEXT, ["city", "as_of"]),
    function("search_emergency_plan", "混合检索历史空气质量标准和河南应急预案。", {
        "query": {"type": "string"}, "peak": NONNEGATIVE,
        "duration_hours": {"type": "integer", "minimum": 0},
        "daily_aqi": {"type": "array", "items": NONNEGATIVE},
        "daily_pm25": {"type": "array", "items": NONNEGATIVE},
    }, ["query"]),
]
