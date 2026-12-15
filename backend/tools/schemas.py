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
    function("predict_missing_robust_model", "用风向/距离加权区域特征与缺失鲁棒模型预测未来 PM2.5。", FORECAST_ARGS, ["city", "as_of"]),
    function("calibrate_online_drift", "用起报前 1 小时历史残差估计偏差，并将衰减修正应用于多提前量预测。", {
        "residuals": {"type": "array", "items": RESIDUAL_POINT},
        "forecast": {"type": "array", "items": FORECAST_POINT},
    }, ["residuals", "forecast"]),
    function("calibrate_lead_specific", "按各提前量独立验证历史残差，并结合邻城观测证据选择保守校准。", {
        **CONTEXT, "forecast": {"type": "array", "items": FORECAST_POINT, "minItems": 24, "maxItems": 48},
        "model": {"type": "string", "enum": ["standard", "robust"]},
    }, ["city", "as_of", "forecast", "model"]),
    function("trace_upstream_transport", "按风向、距离和同步浓度梯度检索可能的上游输送。", CONTEXT, ["city", "as_of"]),
    function("search_emergency_plan", "按 2024 历史标准（GB 3095-2012 / HJ 633-2012）混合检索河南应急预案。", {
        "query": {"type": "string"},
        "peak": {**NONNEGATIVE, "description": "预测窗口内滚动24小时 PM2.5 均值峰值，仅用于历史标准下的条款检索。"},
        "duration_hours": {"type": "integer", "minimum": 0, "description": "滚动24小时均值连续超过历史日均参考限值的最长小时数，仅作检索提示。"},
        "daily_aqi": {"type": "array", "items": NONNEGATIVE,
                      "description": "按时间顺序排列的连续 24 小时全污染物 AQI 值；由调用方按适用版 HJ 633 计算，用于预警分级筛查。"},
        "daily_pm25": {"type": "array", "items": NONNEGATIVE,
                       "description": "按时间顺序排列的连续 24 小时 PM2.5 均值；仅用于 IAQI 筛查，不参与正式 AQI 预警分级。"},
    }, ["query"]),
]
