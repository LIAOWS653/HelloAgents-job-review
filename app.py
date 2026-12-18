"""HelloAgents 本地浏览器界面的前端展示层。"""

from __future__ import annotations

import html
import os
import queue
import sys
import threading
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import gradio as gr

from agent_service import (
    CALCULATOR_MODE,
    DEFAULT_MODE,
    MODE_DESCRIPTIONS,
    MODES,
    PLAN_SOLVE_MODE,
    drop_session,
    get_model_status,
    run_turn,
)
from job_ui import create_job_review_ui

CUSTOM_CSS = """
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding-top: 18px !important;
}
#ha-hero {
    background-color: #e8f1ff;
    color: #0f172a;
    border: 1px solid #bfd4f5;
    border-radius: 18px;
    padding: 22px 26px;
    margin-bottom: 16px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.07);
}
#ha-hero h1 {
    margin: 0 0 6px 0;
    color: #0f172a;
    font-size: 1.65rem;
    letter-spacing: 0.02em;
}
#ha-hero p {
    margin: 0;
    color: #334155;
    opacity: 1;
    line-height: 1.55;
}
.ha-card {
    border: 1px solid #dbe4f0;
    background: #f8fafc;
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 8px;
    line-height: 1.65;
}
.ha-card-error {
    border-color: #fecaca;
    background: #fef2f2;
    color: #991b1b;
}
.ha-status {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    background: #dcfce7;
    color: #166534;
    font-size: 0.82rem;
    font-weight: 600;
}
.ha-label {
    color: #64748b;
    font-size: 0.82rem;
}
#ha-chat {
    min-height: 540px;
}
#ha-wait-status {
    min-height: 24px;
    margin: 2px 4px 4px 4px;
    color: #1d4ed8;
    font-size: 0.92rem;
}
#ha-wait-status p {
    margin: 0 !important;
}
.jr-card {
    border: 1px solid #dbe4f0;
    background: #f8fafc;
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 10px;
    line-height: 1.65;
    color: #0f172a;
}
.jr-card-error {
    border-color: #fecaca;
    background: #fef2f2;
    color: #991b1b;
}
.jr-card-warning {
    border-color: #fde68a;
    background: #fffbeb;
    color: #92400e;
}
.jr-card-success {
    border-color: #bbf7d0;
    background: #f0fdf4;
    color: #166534;
}
.jr-section-title {
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 6px;
}
.jr-badge {
    display: inline-block;
    padding: 1px 9px;
    border-radius: 999px;
    background: #e8f1ff;
    color: #1d4ed8;
    border: 1px solid #bfd4f5;
    font-size: 0.82rem;
    font-weight: 600;
}
.jr-muted {
    color: #64748b;
    font-size: 0.86rem;
}
.jr-kv {
    margin: 4px 0;
    line-height: 1.6;
}
.jr-kv span:first-child {
    display: inline-block;
    min-width: 112px;
    color: #64748b;
    font-size: 0.86rem;
}
.jr-list {
    margin: 6px 0 6px 18px;
    padding: 0;
}
.jr-list li {
    margin: 5px 0;
    line-height: 1.6;
}
.jr-clause {
    border-left: 3px solid #bfd4f5;
    background: #f8fafc;
    border-radius: 0 10px 10px 0;
    padding: 8px 12px;
    margin: 8px 0;
    line-height: 1.6;
}
.jr-progress {
    height: 10px;
    border-radius: 999px;
    background: #e2e8f0;
    overflow: hidden;
    margin: 8px 0;
}
.jr-progress span {
    display: block;
    height: 100%;
    background: #2563eb;
    border-radius: 999px;
}
.jr-alert {
    border-radius: 10px;
    padding: 8px 12px;
    margin: 8px 0;
    background: #eff6ff;
    color: #1e3a8a;
}
.jr-alert-error {
    background: #fef2f2;
    color: #991b1b;
}
#jr-root {
    margin-top: 6px;
}
footer {
    display: none !important;
}
"""


def model_status_html() -> str:
    """生成不包含密钥的模型配置状态卡片。"""
    status = get_model_status()
    if not status["ok"]:
        message = html.escape(str(status["error"]))
        return (
            '<div class="ha-card ha-card-error">'
            '<strong>模型配置未就绪</strong><br>'
            f"{message}<br>"
            '<span class="ha-label">请检查项目根目录下的 .env 文件。</span>'
            "</div>"
        )

    provider = html.escape(str(status["provider"]))
    model = html.escape(str(status["model"]))
    base_url = html.escape(str(status["base_url"]))
    return (
        '<div class="ha-card">'
        "<strong>模型连接</strong> "
        '<span class="ha-status">已配置</span><br>'
        f'<span class="ha-label">Provider</span> {provider}<br>'
        f'<span class="ha-label">Model</span> {model}<br>'
        f'<span class="ha-label">Endpoint</span> {base_url}'
        "</div>"
    )


def chat_response(
    message: str,
    history: list[dict[str, str]] | None,
    mode_label: str,
    session_id: str | None,
):
    """处理一轮前端对话，并在等待模型期间持续更新等待时长。"""
    conversation = list(history or [])
    prompt = (message or "").strip()
    if not prompt:
        yield "", conversation, session_id, ""
        return

    conversation.append({"role": "user", "content": prompt})
    started_at = time.monotonic()
    result_queue: queue.Queue = queue.Queue(maxsize=1)

    def worker() -> None:
        worker_started = time.monotonic()
        try:
            resolved_id, reply_text = run_turn(session_id, mode_label, prompt)
            result_queue.put(
                ("ok", (resolved_id, reply_text), time.monotonic() - worker_started)
            )
        except Exception as exc:
            result_queue.put(("error", str(exc), time.monotonic() - worker_started))

    threading.Thread(target=worker, name="agent-turn", daemon=True).start()
    yield "", conversation, session_id, "⏳ 模型正在思考，已等待 **0 秒**…"

    last_second = 0
    outcome = None
    while outcome is None:
        try:
            outcome = result_queue.get(timeout=0.25)
        except queue.Empty:
            elapsed_seconds = int(time.monotonic() - started_at)
            if elapsed_seconds != last_second:
                last_second = elapsed_seconds
                extra_hint = (
                    "（部分模式会多次调用模型，请耐心等待）"
                    if elapsed_seconds >= 10
                    else ""
                )
                yield (
                    "",
                    conversation,
                    session_id,
                    f"⏳ 模型正在思考，已等待 **{elapsed_seconds} 秒**…{extra_hint}",
                )

    kind, payload, duration = outcome
    if kind == "ok":
        resolved_id, reply_text = payload
        conversation.append(
            {
                "role": "assistant",
                "content": (
                    f"{reply_text}\n\n---\n"
                    f"⏱️ 本次思考用时：**{duration:.1f} 秒**"
                ),
            }
        )
        yield (
            "",
            conversation,
            resolved_id,
            f"✅ 回复完成，用时 **{duration:.1f} 秒**",
        )
        return

    conversation.append(
        {
            "role": "assistant",
            "content": (
                f"调用模型失败：{payload}\n\n"
                "已重置当前会话，你可以检查模型服务后重试。"
            ),
        }
    )
    yield "", conversation, session_id, f"⚠️ 调用失败，用时 **{duration:.1f} 秒**"


def clear_conversation(session_id: str | None):
    drop_session(session_id)
    return "", [], "已开始新对话。"


def handle_mode_change(session_id: str | None, mode_label: str | None):
    drop_session(session_id)
    if mode_label:
        return [], f"已切换到「{mode_label}」，已开始新对话。"
    return [], "已切换模式，已开始新对话。"


def create_demo() -> gr.Blocks:
    with gr.Blocks(
        title="HelloAgents 浏览器工作台",
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        analytics_enabled=False,
    ) as demo:
        gr.HTML(
            """
            <div id="ha-hero">
                <h1>HelloAgents 浏览器工作台</h1>
                <p>选择智能体模式，直接与已配置的模型对话。无需修改代码，也无需手动拼接提示词。</p>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Agent 对话"):
                session_id = gr.State(None)

                with gr.Row():
                    with gr.Column(scale=1, min_width=280):
                        gr.HTML(model_status_html())
                        mode = gr.Dropdown(
                            choices=list(MODES.keys()),
                            value=DEFAULT_MODE,
                            label="智能体模式",
                            info="切换模式会清空当前界面并开启新对话。",
                        )
                        clear_button = gr.Button("开始新对话", variant="secondary")
                        with gr.Accordion("模式说明", open=False):
                            gr.Markdown(MODE_DESCRIPTIONS)

                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(
                            type="messages",
                            label="对话",
                            height=560,
                            show_copy_button=True,
                            placeholder="在下方输入问题，开始新的对话。",
                            elem_id="ha-chat",
                        )
                        wait_status = gr.Markdown("", elem_id="ha-wait-status")
                        with gr.Row():
                            message = gr.Textbox(
                                show_label=False,
                                placeholder="输入你的问题，按 Enter 发送…",
                                lines=2,
                                max_lines=8,
                                scale=5,
                                autofocus=True,
                            )
                            send_button = gr.Button("发送", variant="primary", scale=1)

                with gr.Accordion("示例提示", open=False):
                    gr.Examples(
                        examples=[
                            ["用三句话解释什么是 ReAct 智能体。", DEFAULT_MODE],
                            [
                                "请计算 (125 + 75) * 16 / 8，并给出简要过程。",
                                CALCULATOR_MODE,
                            ],
                            [
                                "一个水池有甲、乙两根进水管，单独开甲管 6 小时注满，单独开乙管 4 小时注满。两管同时开，几小时注满？",
                                PLAN_SOLVE_MODE,
                            ],
                        ],
                        inputs=[message, mode],
                        label="点击填入输入框",
                    )

                clear_button.click(
                    clear_conversation,
                    inputs=[session_id],
                    outputs=[message, chatbot, wait_status],
                    queue=False,
                )
                mode.change(
                    handle_mode_change,
                    inputs=[session_id, mode],
                    outputs=[chatbot, wait_status],
                    queue=False,
                )

                for trigger in (send_button.click, message.submit):
                    trigger(
                        chat_response,
                        inputs=[message, chatbot, mode, session_id],
                        outputs=[message, chatbot, session_id, wait_status],
                        concurrency_limit=8,
                    )

            with gr.Tab("求职复盘"):
                create_job_review_ui()

    return demo


demo = create_demo()


def main() -> None:
    host = os.getenv("HELLOAGENTS_WEB_HOST", "127.0.0.1")
    port_text = os.getenv("HELLOAGENTS_WEB_PORT", "7860")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise SystemExit(f"HELLOAGENTS_WEB_PORT 必须是整数，当前值：{port_text}") from exc
    if not 1 <= port <= 65535:
        raise SystemExit(f"HELLOAGENTS_WEB_PORT 超出端口范围：{port}")

    if host not in {"127.0.0.1", "localhost", "::1"}:
        print("提示：当前界面未启用身份验证，公开监听前请配置访问控制或反向代理认证。")

    demo.queue()
    demo.launch(
        server_name=host,
        server_port=port,
        share=False,
        inbrowser=False,
        show_api=False,
    )


if __name__ == "__main__":
    main()
