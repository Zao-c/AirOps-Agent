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


FRONTEND = ROOT / "frontend"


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

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "offline_mock": agent().text.offline_mock,
                "data_mode": "synthetic" if demo_dir is not None else "historical"}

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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline-mock", action="store_true")
    mode.add_argument("--online", action="store_true")
    mode.add_argument("--demo", action="store_true", help="合成数据本地演示（临时模型）")
    options = parser.parse_args()
    offline = True if options.offline_mock else False if options.online else None
    if options.demo:
        if options.host not in {"127.0.0.1", "localhost", "::1"}:
            parser.error("Synthetic demo is local-only.")
        with TemporaryDirectory(prefix="airops-demo-") as directory:
            uvicorn.run(create_app(demo_dir=directory), host=options.host, port=options.port)
    else:
        uvicorn.run(create_app(offline_mock=offline), host=options.host, port=options.port)
