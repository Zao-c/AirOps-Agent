"""Historical forecast lab, independent of production registry and agent credentials."""

from datetime import date
import logging
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from backend.models import comparison

router = APIRouter(prefix="/api/forecast")


class Window(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str = Field(min_length=1, max_length=12)
    start: date
    horizon: Literal[24, 168]


class Selection(Window):
    models: list[Literal["LightGBM", "ST-NHA", "Blend"]] = Field(
        min_length=1, max_length=3
    )


def execute(fn, request):
    try:
        comparison.window(request.city, request.start, request.horizon)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        return fn(**request.model_dump())
    except ValueError as exc:
        if str(exc).startswith("起报前"):
            raise HTTPException(422, str(exc)) from exc
        raise HTTPException(503, "实验数据或模型不兼容，请核查权重。") from exc
    except Exception as exc:
        logging.getLogger(__name__).exception("Forecast replay failed")
        raise HTTPException(503, "实验数据、模型或依赖未就绪。") from exc


@router.post("/compare")
def compare(request: Selection):
    if len(set(request.models)) != len(request.models):
        raise HTTPException(422, "模型不能重复。")
    return execute(comparison.compare, request)


@router.post("/surge")
def surge(request: Window):
    return execute(comparison.alerts, request)
