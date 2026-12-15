"""Run the replay API and dashboard from the same process."""
import argparse
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from backend.agent.graph import AirOpsAgent
from backend.agent.scenarios import ROOT, presets
from backend.tools import FUNCTION_SCHEMAS
from backend.models.replay import ModelMetadataError
from backend.standards import HISTORICAL_AIR_QUALITY_STANDARD, HISTORICAL_AQI_STANDARD


FRONTEND = ROOT / "frontend"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_bind_host(host, *, allow_remote=False, demo=False):
    """Keep the unauthenticated local app loopback-only by default."""
    if demo and host not in LOOPBACK_HOSTS:
        raise ValueError("合成演示仅支持本机回环地址。")
    if host not in LOOPBACK_HOSTS and not allow_remote:
        raise ValueError("远程监听需要显式传入 --allow-remote，并由受保护的网关提供身份认证与限流。")



class AnalysisRequest(BaseModel):
    query: Annotated[str, Field(max_length=1000)]
    city: Annotated[str | None, Field(max_length=24)] = None
    timestamp: Annotated[str | None, Field(max_length=64)] = None
    hours: int | None = None
    fault: Annotated[str | None, Field(max_length=32)] = None
    fault_seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 2024


def create_app(offline_mock=None, *, demo_dir=None):
    app = FastAPI(title="AirOps-Agent")
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @lru_cache(maxsize=1)
    def agent():
        try:
            if demo_dir is not None:
                from backend.demo import build_demo
                return AirOpsAgent(offline_mock=True, tools=build_demo(demo_dir),
                                   events=[], trace_db=Path(demo_dir) / "trace.sqlite")
            return AirOpsAgent(offline_mock=offline_mock)
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail="请先运行数据预处理和模型训练。") from error
        except ModelMetadataError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html")

    @app.get("/api/health")
    def health():
        runtime = agent()
        return {"status": "ok", "offline_mock": runtime.text.offline_mock,
                "model_available_from": runtime.tools.replay_available_from.isoformat(),
                "data_mode": "synthetic" if demo_dir is not None else "historical",
                "standard_profile": {"data_year": 2024, "air_quality": HISTORICAL_AIR_QUALITY_STANDARD,
                                     "aqi": HISTORICAL_AQI_STANDARD}}

    @app.get("/api/tools")
    def tools():
        return FUNCTION_SCHEMAS

    @app.get("/api/scenarios")
    def scenarios():
        if demo_dir is not None:
            from backend.demo import demo_presets
            return demo_presets()
        return presets(agent().events)

    @app.post("/api/scenarios/{scenario_id}")
    def run_scenario(scenario_id: str):
        scenario = next((entry for entry in scenarios() if entry["id"] == scenario_id), None)
        if scenario is None:
            raise HTTPException(status_code=404, detail="未找到该回放场景。")
        return analyze(AnalysisRequest.model_validate(scenario))

    @app.post("/api/analyze")
    def analyze(request: AnalysisRequest):
        try:
            result = agent().run(**request.model_dump())
            return {**result, "data_mode": "synthetic" if demo_dir is not None else "historical"}
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail="未找到训练好的模型，请先运行模型训练。") from error
        except ModelMetadataError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.get("/api/traces/{trace_id}")
    def get_trace(trace_id: str):
        trace = agent().get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="未找到该研判轨迹。")
        return {**trace, "data_mode": "synthetic" if demo_dir is not None else "historical"}

    return app


app = create_app()


if __name__ == "__main__":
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
