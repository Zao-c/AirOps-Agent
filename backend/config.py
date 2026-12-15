"""Configuration shared by the API, workflow and model provider."""
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[1]


class ConfigurationError(ValueError):
    """Invalid operator configuration."""


def settings() -> dict[str, str]:
    file_values = {key: value for key, value in
                   dotenv_values(ROOT / ".env", encoding="utf-8-sig").items()
                   if value is not None}
    return {**file_values, **os.environ}


def nonnegative_integer(value, name: str) -> int:
    try:
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError
        parsed = int(value)
        if parsed < 0:
            raise ValueError
        return parsed
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"{name} must be a non-negative integer.") from error


@dataclass(frozen=True)
class TraceSettings:
    path: Path
    max_rows: int

    @classmethod
    def resolve(cls, config: Mapping[str, str], *, path=None, max_rows=None):
        raw_limit = config.get("AIROPS_TRACE_MAX_ROWS", "1000") if max_rows is None else max_rows
        return cls(Path(path if path is not None else
                        config.get("AIROPS_TRACE_DB", ROOT / "artifacts/agent_trace.sqlite")),
                   nonnegative_integer(raw_limit, "AIROPS_TRACE_MAX_ROWS"))


@dataclass(frozen=True)
class LLMExecutionSettings:
    timeout_seconds: float
    max_retries: int

    @classmethod
    def resolve(cls, config: Mapping[str, str]):
        try:
            timeout = float(config.get("AIROPS_LLM_TIMEOUT_SECONDS", "45"))
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ConfigurationError("AIROPS_LLM_TIMEOUT_SECONDS must be a positive finite number.") from error
        retries = nonnegative_integer(config.get("AIROPS_LLM_MAX_RETRIES", "2"),
                                      "AIROPS_LLM_MAX_RETRIES")
        return cls(timeout, retries)
