"""HelloAgents 浏览器界面的智能体服务层。"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from hello_agents import (
    CalculatorTool,
    HelloAgentsLLM,
    PlanAndSolveAgent,
    ReActAgent,
    ReflectionAgent,
    SimpleAgent,
    ToolRegistry,
)
from model_adapter import get_model_status as adapter_model_status

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=False)

DEFAULT_MODE = "基础对话（SimpleAgent）"
CALCULATOR_MODE = "计算助手（SimpleAgent + 计算器）"
REACT_MODE = "推理行动（ReActAgent）"
PLAN_SOLVE_MODE = "规划求解（PlanAndSolveAgent）"
REFLECTION_MODE = "反思优化（ReflectionAgent）"

MODES = {
    DEFAULT_MODE: "simple",
    CALCULATOR_MODE: "calculator",
    REACT_MODE: "react",
    PLAN_SOLVE_MODE: "plan_solve",
    REFLECTION_MODE: "reflection",
}
MAX_SESSIONS = 128

MODE_DESCRIPTIONS = """
- **基础对话**：轻量、直接的单轮/多轮对话。
- **计算助手**：自动调用计算器，避免心算误差。
- **推理行动**：ReAct 范式，边推理边调用计算器。
- **规划求解**：先拆解步骤，再逐步执行。
- **反思优化**：生成回答后自我审查并改进（耗时较长）。
"""


@dataclass
class AgentSession:
    mode: str
    agent: Any
    lock: threading.Lock = field(default_factory=threading.Lock)


_sessions: OrderedDict[str, AgentSession] = OrderedDict()
_sessions_lock = threading.Lock()


def get_model_status() -> dict[str, Any]:
    """返回模型配置状态，不包含 API 密钥。"""
    return adapter_model_status()


def build_agent(mode_key: str) -> Any:
    """按模式创建独立的智能体实例。"""
    llm = HelloAgentsLLM()

    if mode_key == "simple":
        return SimpleAgent(
            name="HelloAgents 助手",
            llm=llm,
            system_prompt="你是一个准确、友好、简洁的中文 AI 助手。",
        )

    if mode_key == "calculator":
        registry = ToolRegistry()
        registry.register_tool(CalculatorTool())
        return SimpleAgent(
            name="计算助手",
            llm=llm,
            system_prompt="你是计算与推理助手。遇到精确计算时必须调用可用工具，不要直接心算。",
            tool_registry=registry,
        )

    if mode_key == "react":
        registry = ToolRegistry()
        registry.register_tool(CalculatorTool())
        return ReActAgent(
            name="ReAct 推理助手",
            llm=llm,
            tool_registry=registry,
            max_steps=5,
        )

    if mode_key == "plan_solve":
        return PlanAndSolveAgent(name="规划求解助手", llm=llm)

    if mode_key == "reflection":
        return ReflectionAgent(
            name="反思优化助手",
            llm=llm,
            max_iterations=1,
        )

    raise ValueError(f"未知的智能体模式：{mode_key}")


def _get_session(session_id: str | None, mode_label: str) -> tuple[str, AgentSession]:
    mode_key = MODES.get(mode_label, MODES[DEFAULT_MODE])
    resolved_id = session_id if isinstance(session_id, str) and session_id else uuid.uuid4().hex

    with _sessions_lock:
        current = _sessions.get(resolved_id)
        if current is not None and current.mode == mode_key:
            _sessions.move_to_end(resolved_id)
            return resolved_id, current

        fresh = AgentSession(mode=mode_key, agent=build_agent(mode_key))
        _sessions[resolved_id] = fresh
        _sessions.move_to_end(resolved_id)
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
        return resolved_id, fresh


def drop_session(session_id: str | None) -> None:
    """移除指定会话，释放对应智能体实例。"""
    if not isinstance(session_id, str) or not session_id:
        return
    with _sessions_lock:
        _sessions.pop(session_id, None)


def run_turn(session_id: str | None, mode_label: str, prompt: str) -> tuple[str, str]:
    """在指定会话中执行一轮智能体调用。"""
    resolved_id, session = _get_session(session_id, mode_label)
    try:
        with session.lock:
            reply = session.agent.run(prompt)
    except Exception:
        drop_session(resolved_id)
        raise

    reply_text = str(reply).strip() if reply is not None else ""
    if not reply_text:
        reply_text = "（模型未返回内容，请重试或检查模型服务日志。）"
    return resolved_id, reply_text
