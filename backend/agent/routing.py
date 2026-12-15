"""Select the forecast tool from data-health evidence."""
from backend.tools.routes import Route
from .series import chart_series
from .state import HistoryReader, NodeResult, State, ToolInvoker


def route_prediction(state: State, invoke: ToolInvoker, *, history_reader: HistoryReader) -> NodeResult:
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
    history = history_reader(
        response["city"], response["timestamp"], hours=72, observations=state["observations"],
    )
    response = {
        **response, "health": health, "route": route.value, "history": chart_series(history),
        "prediction": chart_series(prediction["forecast"]),
        **({"forecast_model": prediction["model_info"]} if "model_info" in prediction else {}),
    }
    return {
        "response": response, "raw_forecast": prediction["forecast"],
        "residuals": prediction["residuals"], "long_residuals": prediction["long_residuals"],
    }, {"route": route.value, "reason": health["reasons"],
        **({"model": prediction["model_info"]} if "model_info" in prediction else {})}
