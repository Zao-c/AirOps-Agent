"""Run the replay API and dashboard from the same process."""
import argparse
import logging
from time import perf_counter
from uuid import uuid4
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from backend.agent.graph import AirOpsAgent
from backend.api_contracts import AnalysisRequest, AnalysisResult
from backend.config import ConfigurationError
from backend.trace_repository import TraceStorageError
from backend.agent.scenarios import ROOT, presets
from backend.tools import FUNCTION_SCHEMAS
from backend.models.replay import ModelMetadataError
from backend.standards import HISTORICAL_AIR_QUALITY_STANDARD, HISTORICAL_AQI_STANDARD


logger = logging.getLogger("airops.api")
FRONTEND = ROOT / "frontend"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_bind_host(host, *, allow_remote=False, demo=False):
    """Keep the unauthenticated local app loopback-only by default."""
    if demo and host not in LOOPBACK_HOSTS:
        raise ValueError("合成演示仅支持本机回环地址。")
    if host not in LOOPBACK_HOSTS and not allow_remote:
        raise ValueError("远程监听需要显式传入 --allow-remote，并由受保护的网关提供身份认证与限流。")



class APIError(HTTPException):
    def __init__(self, status_code: int, code: str, detail: str):
        super().__init__(status_code=status_code, detail=detail)
        self.code = code


def create_app(offline_mock=None, *, demo_dir=None):
    app = FastAPI(title="AirOps-Agent")
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    initialization_lock = Lock()

    @app.middleware("http")
    async def request_observation(request: Request, call_next):
        request_id = str(uuid4())
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            logger.info("http request_id=%s method=%s route=%s status=%d duration_ms=%.1f",
                        request_id, request.method, route, status, (perf_counter() - started) * 1000)

    @app.exception_handler(APIError)
    async def api_error(_request: Request, error: APIError):
        return JSONResponse(status_code=error.status_code,
                            content={"detail": error.detail, "code": error.code})

    @app.exception_handler(RequestValidationError)
    async def request_error(_request: Request, error: RequestValidationError):
        return JSONResponse(status_code=422,
                            content={"detail": jsonable_encoder(error.errors()),
                                     "code": "INVALID_REQUEST"})

    @app.exception_handler(ConfigurationError)
    async def configuration_error(_request: Request, _error: ConfigurationError):
        return JSONResponse(status_code=503, content={"detail": "服务配置无效，请联系维护者。",
                                                      "code": "INVALID_CONFIGURATION"})

    @app.exception_handler(TraceStorageError)
    async def trace_error(_request: Request, error: TraceStorageError):
        return JSONResponse(status_code=503, content={"detail": str(error),
                                                      "code": "TRACE_STORAGE_UNAVAILABLE"})

    @lru_cache(maxsize=1)
    def build_runtime():
        try:
            if demo_dir is not None:
                from backend.demo import build_demo
                return AirOpsAgent(offline_mock=True, tools=build_demo(demo_dir),
                                   events=[], trace_db=Path(demo_dir) / "trace.sqlite")
            return AirOpsAgent(offline_mock=offline_mock)
        except FileNotFoundError as error:
            raise APIError(503, "ARTIFACTS_UNAVAILABLE", "请先运行数据预处理和模型训练。") from error
        except ModelMetadataError as error:
            raise APIError(503, "INVALID_MODEL_METADATA", str(error)) from error

    def agent():
        # lru_cache alone permits duplicate concurrent first calls.
        with initialization_lock:
            return build_runtime()

    @app.get("/health/live")
    def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready():
        try:
            agent().tools.check_ready()
        except FileNotFoundError as error:
            raise APIError(503, "ARTIFACTS_UNAVAILABLE", "请先运行模型训练。") from error
        except ModelMetadataError as error:
            raise APIError(503, "INVALID_MODEL_METADATA", str(error)) from error
        return {"status": "ready"}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html")

    @app.get("/api/health")
    def health():
        runtime = agent()
        ranges = {city: {"min": max(bounds["min"], runtime.tools.replay_available_from).isoformat(),
                         "max": bounds["max"].isoformat()}
                  for city, bounds in runtime.date_ranges.items()
                  if bounds["max"] >= runtime.tools.replay_available_from}
        return {"status": "ok", "offline_mock": runtime.text.offline_mock, "city_ranges": ranges,
                "model_available_from": runtime.tools.replay_available_from.isoformat(),
                "data_mode": "synthetic" if demo_dir is not None else "historical",
                "standard_profile": {"data_year": 2024, "air_quality": HISTORICAL_AIR_QUALITY_STANDARD,
                                     "aqi": HISTORICAL_AQI_STANDARD}}

    @app.get("/api/models")
    def models():
        try:
            return {"models": agent().tools.describe_models()}
        except FileNotFoundError as error:
            raise APIError(503, "ARTIFACTS_UNAVAILABLE", "请先运行模型训练。") from error
        except ModelMetadataError as error:
            raise APIError(503, "INVALID_MODEL_METADATA", str(error)) from error

    @app.get("/api/tools")
    def tools():
        return FUNCTION_SCHEMAS

    @app.get("/api/scenarios")
    def scenarios():
        if demo_dir is not None:
            from backend.demo import demo_presets
            return demo_presets()
        return presets(agent().events)

    @app.post("/api/scenarios/{scenario_id}", response_model=AnalysisResult, response_model_exclude_unset=True)
    def run_scenario(scenario_id: str):
        scenario = next((entry for entry in scenarios() if entry["id"] == scenario_id), None)
        if scenario is None:
            raise APIError(404, "SCENARIO_NOT_FOUND", "未找到该回放场景。")
        return analyze(AnalysisRequest.model_validate(scenario))

    @app.post("/api/analyze", response_model=AnalysisResult, response_model_exclude_unset=True)
    def analyze(request: AnalysisRequest):
        try:
            result = agent().run(**request.model_dump())
            return {**result, "data_mode": "synthetic" if demo_dir is not None else "historical"}
        except FileNotFoundError as error:
            raise APIError(503, "ARTIFACTS_UNAVAILABLE", "未找到训练好的模型，请先运行模型训练。") from error
        except ModelMetadataError as error:
            raise APIError(503, "INVALID_MODEL_METADATA", str(error)) from error

    @app.get("/api/traces/{trace_id}", response_model=AnalysisResult, response_model_exclude_unset=True)
    def get_trace(trace_id: str):
        trace = agent().get_trace(trace_id)
        if trace is None:
            raise APIError(404, "TRACE_NOT_FOUND", "未找到该研判轨迹。")
        return {**trace, "data_mode": "synthetic" if demo_dir is not None else "historical"}

    return app


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description="启动河南空气质量研判看板")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--allow-remote", action="store_true",
                        help="允许非回环监听；请在带身份认证和限流的受保护网关后使用")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline-mock", action="store_true")
    mode.add_argument("--online", action="store_true")
    mode.add_argument("--demo", action="store_true", help="合成数据本地演示（临时模型）")
    options = parser.parse_args()
    offline = True if options.offline_mock else False if options.online else None
    try:
        validate_bind_host(options.host, allow_remote=options.allow_remote, demo=options.demo)
    except ValueError as error:
        parser.error(str(error))
    if options.demo:
        with TemporaryDirectory(prefix="airops-demo-") as directory:
            uvicorn.run(create_app(demo_dir=directory), host=options.host, port=options.port)
    else:
        uvicorn.run(create_app(offline_mock=offline), host=options.host, port=options.port)
