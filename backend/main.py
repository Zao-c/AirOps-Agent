"""Run the replay API and dashboard from the same process."""
import argparse
from functools import lru_cache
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


def create_app(offline_mock=None):
    app = FastAPI(title="AirOps-Agent")
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @lru_cache(maxsize=1)
    def agent():
        try:
            return AirOpsAgent(offline_mock=offline_mock)
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail="请先运行数据预处理和模型训练。") from error

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "offline_mock": agent().text.offline_mock}

    @app.get("/api/tools")
    def tools():
        return FUNCTION_SCHEMAS

    @app.get("/api/scenarios")
    def scenarios():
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
            return agent().run(**request.model_dump())
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail="未找到训练好的模型，请先运行模型训练。") from error

    @app.get("/api/traces/{trace_id}")
    def get_trace(trace_id: str):
        trace = agent().get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="未找到该研判轨迹。")
        return trace

    return app


app = create_app()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动河南空气质量研判看板")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline-mock", action="store_true")
    mode.add_argument("--online", action="store_true")
    options = parser.parse_args()
    offline = True if options.offline_mock else False if options.online else None
    uvicorn.run(create_app(offline_mock=offline), host=options.host, port=options.port)
