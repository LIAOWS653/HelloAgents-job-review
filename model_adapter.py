"""与现有 HelloAgentsLLM 共享配置的最小模型适配层。"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from hello_agents import HelloAgentsLLM

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=False)

STRUCTURED_MIN_TIMEOUT = 300
STRUCTURED_MAX_RETRIES = 0


class ModelNotConfiguredError(Exception):
    """模型配置缺失，但不会影响手工功能。"""


class ModelCallError(Exception):
    """模型调用失败，错误文本已经移除认证信息。"""


class ModelOutputError(Exception):
    """模型返回了无法解析的 JSON。"""


_SECRET_ENV_NAMES = (
    "LLM_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "DASHSCOPE_API_KEY",
    "MODELSCOPE_API_KEY",
    "KIMI_API_KEY",
    "MOONSHOT_API_KEY",
    "ZHIPU_API_KEY",
    "GLM_API_KEY",
    "VLLM_API_KEY",
    "OLLAMA_API_KEY",
)


def redact_secrets(value: Any) -> str:
    text = str(value)
    for name in _SECRET_ENV_NAMES:
        secret = os.getenv(name)
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    text = re.sub(r"(?i)(api[_-]?key|authorization|bearer)\s*[:=]?\s*['\"]?[^\s'\",}]+", r"\1=***", text)
    return text


def get_model_status() -> dict[str, Any]:
    """返回不包含密钥的模型配置状态。"""
    try:
        llm = HelloAgentsLLM()
    except Exception as exc:
        return {"ok": False, "error": redact_secrets(exc)}
    return {
        "ok": True,
        "provider": llm.provider,
        "model": llm.model,
        "base_url": llm.base_url,
    }


def _configured_timeout() -> int:
    raw = os.getenv("LLM_TIMEOUT", "60")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return 60
    return value if value > 0 else 60


def create_llm(
    *,
    temperature: float = 0.1,
    timeout: int | None = None,
    max_retries: int | None = STRUCTURED_MAX_RETRIES,
) -> HelloAgentsLLM:
    """创建复用现有 .env 的模型客户端，为长结构化请求提供保底超时。"""
    effective_timeout = timeout or max(_configured_timeout(), STRUCTURED_MIN_TIMEOUT)
    try:
        llm = HelloAgentsLLM(temperature=temperature, timeout=effective_timeout)
        if max_retries is not None:
            client = getattr(llm, "_client", None)
            if client is not None and hasattr(client, "with_options"):
                llm._client = client.with_options(max_retries=max_retries)
        return llm
    except Exception as exc:
        raise ModelNotConfiguredError(redact_secrets(exc)) from exc


def _extract_json_candidate(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned
    starts = [index for index in (cleaned.find("{"), cleaned.find("[")) if index >= 0]
    if not starts:
        return cleaned
    start = min(starts)
    closer = "}" if cleaned[start] == "{" else "]"
    end = cleaned.rfind(closer)
    return cleaned[start : end + 1] if end > start else cleaned


def parse_json_text(text: str) -> Any:
    candidate = _extract_json_candidate(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ModelOutputError("模型未返回合法 JSON，已保留原数据并允许手工编辑。") from exc


class HelloAgentsJsonClient:
    """复用 HelloAgentsLLM 的 OpenAI 兼容配置，返回已解析的 JSON。"""

    def __init__(self, *, temperature: float = 0.1, timeout: int | None = None) -> None:
        self._llm = create_llm(temperature=temperature, timeout=timeout)
        self.model = str(self._llm.model or "unknown")

    def generate_json(self, system: str, user: str, *, temperature: float = 0.1) -> Any:
        try:
            content = self._llm.invoke(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
            )
        except Exception as exc:
            raise ModelCallError(redact_secrets(exc)) from exc
        if not isinstance(content, str) or not content.strip():
            raise ModelOutputError("模型未返回内容，请稍后重试或改用手工编辑。")
        return parse_json_text(content)
