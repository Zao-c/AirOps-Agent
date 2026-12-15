"""OpenAI-compatible text generation with a deterministic offline substitute."""
from urllib.parse import urlparse

from openai import OpenAI, OpenAIError


from backend.config import ConfigurationError, LLMExecutionSettings, settings


INTRODUCTIONS = (
    "以下研判基于实测、模型推理与可核对的法规条款。",
    "本次研判汇总近期观测、预测曲线和适用条款。",
)


class TextGenerator:
    def __init__(self, offline_mock=None):
        config = settings()
        base = config.get("OPENAI_BASE_URL") or config.get("OLLAMA_BASE_URL")
        if offline_mock is None:
            configured = config.get("AIROPS_OFFLINE_MOCK")
            offline_mock = configured.lower() in {"1", "true", "yes", "on"} if configured else not base
        self.offline_mock = offline_mock
        self.model = config.get("OPENAI_MODEL", "qwen2.5:7b")
        self.client = None
        if not self.offline_mock:
            execution = LLMExecutionSettings.resolve(config)
            base = (base or "http://localhost:11434/v1").rstrip("/")
            if not config.get("OPENAI_BASE_URL") and not base.endswith("/v1"):
                base += "/v1"
            api_key = config.get("OPENAI_API_KEY") or "ollama"
            import httpx
            is_local = urlparse(base).hostname in {"localhost", "127.0.0.1", "::1"}
            if not is_local and urlparse(base).scheme != "https":
                raise ConfigurationError("Remote model endpoints must use HTTPS.")
            self.client = OpenAI(
                base_url=base,
                api_key=api_key,
                timeout=execution.timeout_seconds,
                max_retries=execution.max_retries,
                http_client=httpx.Client(trust_env=(not is_local), timeout=execution.timeout_seconds),
            )

    def complete(self, system, query, *, max_tokens):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": query},
        ]
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0, max_tokens=max_tokens,
        )
        message = response.choices[0].message
        return {
            "text": message.content or "",
            "tokens": response.usage.total_tokens if response.usage else 0,
        }

    def direct(self, query):
        if self.offline_mock:
            return {
                "text": "离线文本替身没有观测或工具依据，无法给出可验证的预测数值与预案条款。",
                "tokens": 0,
                "mode": "offline-mock",
            }
        result = self.complete(
            "你是空气质量研判助手。直接回答用户，给出能确认的具体预测数值与预案条款编号。"
            "如果能够给出预测，请使用 JSON 对象的 forecast_pm25 数组，每个元素是从下一小时开始的逐小时数值。"
            "用文本明示不确定性。",
            query, max_tokens=700,
        )
        return {"text": result["text"], "tokens": result["tokens"], "mode": "online"}

    def introduction(self, context):
        if self.offline_mock:
            return INTRODUCTIONS[0], 0, "offline-mock"
        try:
            result = self.complete(
                "根据输入选择引言，仅输出 0 或 1。常规观测输出 0，异常观测输出 1。",
                context, max_tokens=8,
            )
        except OpenAIError as error:
            return INTRODUCTIONS[0], 0, f"fallback ({type(error).__name__})"
        index = 1 if result["text"].strip() == "1" else 0
        return INTRODUCTIONS[index], result["tokens"], "online"
