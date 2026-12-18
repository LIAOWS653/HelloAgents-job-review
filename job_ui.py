"""求职复盘 Gradio 展示层：只收集输入、调用 job_service 并渲染结果。"""

from __future__ import annotations

import html
import json
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

import gradio as gr

from job_models import (
    CATEGORIES,
    HR_STAGES,
    HR_STAGE_LABELS,
    INTERVIEW_RESULTS,
    PRIORITY_LABELS,
    SELF_RATING_LABELS,
    today_shanghai,
)
from job_service import JobService, get_job_service, safe_error_message

RATING_FROM_LABEL = {label: key for key, label in SELF_RATING_LABELS.items()}
RATING_CHOICES = [(label, key) for key, label in SELF_RATING_LABELS.items()]
STAGE_CHOICES = [(HR_STAGE_LABELS[code], code) for code in HR_STAGES]
STATUS_SELECTION_LABEL = "请选择投递"


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _card(body: str, *, kind: str = "") -> str:
    cls = "jr-card" + (f" jr-card-{kind}" if kind else "")
    return f'<div class="{cls}">{body}</div>'


def _message(body: str, *, kind: str = "info") -> str:
    return _card(body, kind=kind)


def _error_html(exc: BaseException | str) -> str:
    text = safe_error_message(exc) if isinstance(exc, BaseException) else str(exc)
    return _message(f"<strong>操作未完成</strong><br>{_esc(text)}", kind="error")


def _success_html(text: str) -> str:
    return _message(_esc(text), kind="success")


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _service() -> JobService:
    return get_job_service()


def _app_choices(service: JobService) -> list[tuple[str, int]]:
    rows = service.list_applications_view()
    return [
        (
            f"#{row['id']} · {row['company']} · {row['job_title']} "
            f"[{row['analysis_status_label']}]",
            int(row["id"]),
        )
        for row in rows
    ]


def _family_choices(
    service: JobService,
    *,
    include_auto: bool = False,
    include_new: bool = False,
) -> list[tuple[str, Any]]:
    choices: list[tuple[str, Any]] = []
    if include_auto:
        choices.append(("自动判断（仅建议，不自动确认）", ""))
    if include_new:
        choices.append(("＋ 新建岗位大类", "__new__"))
    for family in service.list_job_families():
        choices.append((str(family["name"]), int(family["id"])))
    return choices


def _version_choices(service: JobService, *, include_blank: bool = True) -> list[tuple[str, Any]]:
    choices: list[tuple[str, Any]] = []
    if include_blank:
        choices.append(("暂不关联", ""))
    for version in service.list_resume_versions():
        choices.append((str(version["label"]), int(version["id"])))
    return choices


def _status_choices(service: JobService) -> list[str]:
    return [str(item["name"]) for item in service.list_status_options()]


def _applications_table(service: JobService) -> list[list[Any]]:
    rows = []
    for item in service.list_applications_view():
        rows.append(
            [
                item["id"],
                item["company"],
                item["job_title"],
                item["applied_date"],
                item["channel"],
                item.get("job_family_name") or "未分类",
                item["family_confirmed_label"],
                item["current_hr_status"],
                item.get("resume_label") or "未关联",
                item["analysis_status_label"],
                item["assessment_completion"],
                item["unrated_count"],
                item["latest_change"],
            ]
        )
    return rows


APPLICATION_HEADERS = [
    "ID",
    "公司",
    "岗位",
    "投递日期",
    "渠道",
    "岗位大类",
    "大类确认",
    "当前 HR 反应",
    "简历版本",
    "分析状态",
    "自评完成度",
    "未检查项",
    "最新变化",
]


def _model_status_html(service: JobService | None = None) -> str:
    service = service or _service()
    status = service.get_model_status()
    if not status.get("ok"):
        error_text = safe_error_message(
            RuntimeError(str(status.get("error") or "请检查项目根目录 .env"))
        )
        return _card(
            "<strong>模型配置未就绪</strong><br>"
            f"{_esc(error_text)}<br>"
            '<span class="jr-muted">仍可录入投递、手工编辑抽取结果、做自评和查看统计。</span>',
            kind="warning",
        )
    return _card(
        '<strong>模型连接</strong> <span class="jr-badge">已配置</span><br>'
        f'<span class="jr-muted">Provider</span> {_esc(status.get("provider"))}<br>'
        f'<span class="jr-muted">Model</span> {_esc(status.get("model"))}<br>'
        f'<span class="jr-muted">Endpoint</span> {_esc(status.get("base_url"))}<br>'
        '<span class="jr-muted">认证密钥不会显示或写入数据库。</span>'
    )


def _format_offset(start: Any, end: Any) -> str:
    if start is None or end is None:
        return "-"
    return f"{start}–{end}"


def _matrix(rows: list[list[Any]], width: int) -> list[list[Any]]:
    if not rows:
        return []
    return [list(row[:width]) + [""] * max(0, width - len(row)) for row in rows]


def _worker_stream(worker: Callable[[], Any]):
    result_queue: queue.Queue = queue.Queue(maxsize=1)
    started = time.monotonic()

    def run() -> None:
        try:
            result_queue.put(("ok", worker()))
        except Exception as exc:  # 交给界面层转成中文提示，不抛 traceback。
            result_queue.put(("error", exc))

    threading.Thread(target=run, name="job-review-worker", daemon=True).start()
    while True:
        try:
            outcome = result_queue.get(timeout=0.25)
        except queue.Empty:
            yield int(time.monotonic() - started)
            continue
        return outcome


def _pending_html(elapsed: int, label: str) -> str:
    if elapsed >= 60:
        hint = "（结构化解析通常需要 1–3 分钟，请保持页面打开并勿重复提交）"
    elif elapsed >= 5:
        hint = "（模型调用可能需要一些时间，请勿重复提交）"
    else:
        hint = ""
    return _message(
        f"⏳ {_esc(label)}，已等待 <strong>{elapsed}</strong> 秒…{hint}", kind="info"
    )


def _update_count(n: int) -> tuple[Any, ...]:
    return tuple(gr.update() for _ in range(n))


# ----------------------------------------------------------------------
# 投递详情/抽取确认渲染
# ----------------------------------------------------------------------
def _detail_rows_html(detail: dict[str, Any]) -> str:
    app = detail["application"]
    events = detail["events"]
    event_rows = []
    for event in events:
        event_type = {"status": "状态", "note": "备注", "interruption": "中断"}.get(
            event.get("event_type"), str(event.get("event_type"))
        )
        status = event.get("status") or "-"
        note = event.get("note") or ""
        event_rows.append(
            "<li>"
            f"<strong>{_esc(event.get('happened_at'))}</strong> "
            f"<span class=\"jr-badge\">{_esc(event_type)}</span> "
            f"{_esc(status)}"
            + (f" · {_esc(note)}" if note else "")
            + "</li>"
        )
    timeline = (
        '<ul class="jr-list">' + "".join(event_rows) + "</ul>"
        if event_rows
        else '<span class="jr-muted">暂无事件。</span>'
    )
    return (
        f'<div class="jr-kv"><span>公司</span><strong>{_esc(app["company"])}</strong></div>'
        f'<div class="jr-kv"><span>岗位</span><strong>{_esc(app["job_title"])}</strong></div>'
        f'<div class="jr-kv"><span>投递日期</span>{_esc(app["applied_date"])} · {_esc(app["channel"])}</div>'
        f'<div class="jr-kv"><span>岗位大类</span>{_esc(app.get("job_family_name") or "未分类")} '
        f'（{_esc(app["family_confirmed_label"])}）</div>'
        f'<div class="jr-kv"><span>HR 状态</span>{_esc(app["current_hr_status"])} · '
        f'分析状态：{_esc(app["analysis_status_label"])}</div>'
        f'<div class="jr-kv"><span>简历版本</span>{_esc(app.get("resume_label") or "未关联")}</div>'
        f'<div class="jr-kv"><span>中断/暂停原因</span>{_esc(app.get("interruption_reason") or "无")}</div>'
        f'<div class="jr-kv"><span>数据版本</span>v{_esc(app.get("data_version"))}</div>'
        + (
            f'<div class="jr-alert jr-alert-error">解析错误：{_esc(app.get("analysis_error"))}</div>'
            if app.get("analysis_error")
            else ""
        )
        + f"<h4>事件时间线</h4>{timeline}"
    )


def _confirm_state(
    service: JobService, application_id: int | None
) -> tuple[Any, ...]:
    """返回 12 项确认页状态：消息 + 11 个组件更新。"""
    if application_id is None:
        return (
            _message("请选择一个投递记录。", kind="info"),
            "",
            "",
            [],
            [],
            [],
            [],
            "",
            "",
            "",
            gr.update(),
            gr.update(),
        )
    try:
        detail = service.get_application_detail(application_id)
        editable = service.get_editable_extraction(application_id)
    except Exception as exc:
        return (
            _error_html(exc),
            "",
            "",
            [],
            [],
            [],
            [],
            "",
            "",
            "",
            gr.update(),
            gr.update(),
        )
    app = detail["application"]
    unprocessed = detail["unprocessed_clauses"]
    if detail["application"]["analysis_status"] == "confirmed":
        header = _success_html("该投递的抽取结果已确认；自评和归类统计可继续使用。")
    elif unprocessed:
        header = _message(
            f"还有 <strong>{len(unprocessed)}</strong> 个原文片段未处理。"
            "请先手工编辑 JSON 为每个片段选择 skill / identity / signal / noise / duplicate，再保存。",
            kind="warning",
        )
    else:
        header = _message(
            "请核对原文依据、偏移、任选关系、类别和优先级；确认后系统会用 Python 重新计算权重。",
            kind="info",
        )
    if app.get("analysis_error"):
        header += _message(
            f"最近一次模型处理未成功：{_esc(app['analysis_error'])}<br>"
            "已保存的原始 JD 和片段仍在，可以手工编辑后保存。",
            kind="warning",
        )

    summary_text = detail.get("summary") or "（尚未生成摘要；可手工在 JSON 的 summary 字段填写。）"
    category_counts = {
        category: sum(
            1
            for item in detail["skills"]
            if item.get("category") == category
            and not int(item.get("is_duplicate_mention") or 0)
        )
        for category in CATEGORIES
    }
    summary_html = _card(
        f'<div class="jr-section-title">这份 JD 想要什么人</div>'
        f"<p>{_esc(summary_text)}</p>"
        f'<div class="jr-kv"><span>建议岗位大类</span>'
        f'{_esc(editable.get("job_family_suggestion") or "未分类")}</div>'
        f'<div class="jr-kv"><span>四类能力项数（主项）</span>'
        + " · ".join(
            f"{category} {category_counts[category]}" for category in CATEGORIES
        )
        + "</div>"
        '<span class="jr-muted">摘要只描述 JD 的招聘倾向，不评价求职者，也不代表读过简历。</span>'
    )

    clause_rows = []
    for clause in detail["clauses"]:
        clause_rows.append(
            f'<div class="jr-clause">'
            f'<div><strong>{_esc(clause["clause_key"])}</strong> · '
            f'{_esc(clause["section"])} {_esc(clause["item_no"])} · '
            f'<span class="jr-badge">{_esc(clause["disposition_label"])}</span> '
            f'<span class="jr-muted">[{clause["start_offset"]}, {clause["end_offset"]})</span></div>'
            f'<div>{_esc(clause["raw_text"])}</div></div>'
        )
    clauses_html = _card(
        '<div class="jr-section-title">原文片段去向（全部片段必须覆盖）</div>'
        + ("".join(clause_rows) or '<span class="jr-muted">暂无片段。</span>')
    )

    identity_rows = []
    for item in detail["identity_profile"]:
        identity_rows.append(
            [
                item["field_name"],
                item.get("raw_value", ""),
                item.get("normalized_value", ""),
                item.get("priority_label", PRIORITY_LABELS.get(item.get("priority"), "")),
                item.get("preferred_marker", ""),
                item.get("evidence_text", ""),
                _format_offset(item.get("start_offset"), item.get("end_offset")),
            ]
        )

    group_by_id = {int(group["id"]): group for group in detail["groups"]}
    skill_rows = []
    ordered_skills = sorted(
        detail["skills"],
        key=lambda item: (
            CATEGORIES.index(item["category"])
            if item["category"] in CATEGORIES
            else len(CATEGORIES),
            str(item.get("normalized_name") or ""),
            int(item.get("id") or 0),
        ),
    )
    for skill in ordered_skills:
        group = group_by_id.get(int(skill["requirement_group_id"]), {})
        skill_rows.append(
            [
                skill["category"],
                skill["raw_name"],
                skill["normalized_name"],
                group.get("group_key", ""),
                group.get("mode_label", ""),
                skill.get("priority_label", ""),
                group.get("weight", ""),
                skill["vague_label"],
                skill.get("check_rule") or "",
                skill.get("preferred_marker", ""),
                skill["evidence_text"],
                _format_offset(skill.get("start_offset"), skill.get("end_offset")),
                "重复提及" if skill.get("is_duplicate_mention") else "主项",
            ]
        )
    group_rows = []
    for group in detail["groups"]:
        group_rows.append(
            [
                group.get("group_key"),
                group.get("mode_label"),
                group.get("priority_label"),
                group.get("weight"),
                group.get("primary_count"),
                group.get("duplicate_count"),
                group.get("self_rating_label"),
                group.get("priority_reason", ""),
            ]
        )
    signal_rows = [
        [
            signal["signal_type"],
            signal["raw_value"],
            signal["normalized_value"],
            signal.get("priority_label", ""),
            signal["evidence_text"],
            signal.get("source_field", "jd"),
            signal.get("clause_key") or "岗位名称",
        ]
        for signal in detail["signals"]
    ]
    if detail["noise_clauses"]:
        noise_inner = "<ul class=\"jr-list\">" + "".join(
            f"<li><strong>{_esc(clause['clause_key'])}</strong> "
            f"{_esc(clause['section'])}：{_esc(clause['raw_text'])}</li>"
            for clause in detail["noise_clauses"]
        ) + "</ul>"
        noise_html = _card(
            '<div class="jr-section-title">已忽略的噪音（不进入能力统计）</div>'
            + noise_inner
        )
    else:
        noise_html = _card(
            '<div class="jr-section-title">已忽略的噪音</div>'
            '<span class="jr-muted">当前没有噪音片段。</span>'
        )
    family_id = app.get("job_family_id")
    return (
        header,
        summary_html,
        clauses_html,
        identity_rows,
        _matrix(skill_rows, 13),
        _matrix(group_rows, 8),
        _matrix(signal_rows, 7),
        noise_html,
        app["raw_jd"],
        editable["json_text"],
        gr.update(value=family_id),
        gr.update(value=bool(app.get("job_family_confirmed"))),
    )


CONFIRM_OUTPUT_COUNT = 12
IDENTITY_HEADERS = ["字段", "原文值", "规范化值", "优先级", "命中标记", "原文依据", "偏移"]
SKILL_HEADERS = [
    "类别",
    "原文能力名",
    "标准名",
    "要求组",
    "组模式",
    "优先级",
    "组权重",
    "vague",
    "核验建议 check_rule",
    "命中标记",
    "原文依据",
    "偏移",
    "主项/重复",
]
GROUP_HEADERS = ["组", "模式", "优先级", "权重", "主能力数", "重复提及数", "自评", "判定说明"]
SIGNAL_HEADERS = ["类型", "原始写法", "标准名", "优先级", "原文依据", "来源", "片段"]


# ----------------------------------------------------------------------
# 投递列表状态
# ----------------------------------------------------------------------
def _list_select_state(service: JobService, application_id: int | None) -> tuple[Any, ...]:
    if application_id is None:
        return (
            _message("请选择一个投递。", kind="info"),
            _message("未选择投递。", kind="info"),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            _message("请选择一个投递记录。", kind="info"),
        )
    try:
        detail = service.get_application_detail(application_id)
        app = detail["application"]
        impact = service.delete_impact_text(application_id)
        first_rounds = service.list_interview_rounds_view(application_id)
        coverage = detail["assessment"]
        groups_inline = "".join(
            f"<li><strong>{_esc(group['group_key'])}</strong> "
            f"{_esc(group.get('priority_label'))} / 权重 {_esc(group.get('weight'))} / "
            f"{_esc(group.get('mode_label'))} · <span class=\"jr-badge\">{_esc(group.get('self_rating_label'))}</span> · "
            + "；".join(
                _esc(item["normalized_name"])
                for item in group["items"]
                if not item.get("is_duplicate_mention")
            )
            + "</li>"
            for group in detail["groups"]
        )
        detail_html = _card(
            _detail_rows_html(detail)
            + f"<h4>自评进度</h4><p>已检查 {coverage['rated_count']} / {coverage['group_count']} 组，"
            f"未检查 {coverage['unrated_count']} 组（未检查不会当成缺失）。覆盖率 {coverage['coverage_percent']:.1f}%。</p>"
            + (f"<h4>要求清单</h4><ul class=\"jr-list\">{groups_inline}</ul>" if groups_inline else "")
            + f"<h4>面试记录</h4><p>{len(first_rounds)} 轮</p>"
        )
        impact_html = _message(_esc(impact), kind="warning")
        return (
            detail_html,
            impact_html,
            gr.update(value=app.get("job_family_id")),
            gr.update(value=bool(app.get("job_family_confirmed"))),
            gr.update(value=app.get("current_hr_status")),
            gr.update(value=app.get("interruption_reason") or ""),
            _success_html(f"已载入投递 #{application_id}。"),
        )
    except Exception as exc:
        return (
            _error_html(exc),
            _message("删除影响不可用。", kind="warning"),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            _error_html(exc),
        )


def _list_mutation_state(
    service: JobService, application_id: int | None, message_html: str
) -> tuple[Any, ...]:
    rows = _applications_table(service)
    if application_id is not None:
        try:
            detail = service.get_application_detail(application_id)
            coverage = detail["assessment"]
            detail_html = _card(
                _detail_rows_html(detail)
                + f"<h4>自评进度</h4><p>已检查 {coverage['rated_count']} / {coverage['group_count']} 组，"
                f"未检查 {coverage['unrated_count']} 组。覆盖率 {coverage['coverage_percent']:.1f}%。</p>"
            )
            impact_html = _message(_esc(service.delete_impact_text(application_id)), kind="warning")
        except Exception:
            detail_html = _card('<span class="jr-muted">请选择一个投递记录。</span>')
            impact_html = _message("未选择有效投递。", kind="info")
    else:
        detail_html = _card('<span class="jr-muted">请选择一个投递记录。</span>')
        impact_html = _message("未选择有效投递。", kind="info")
    return (
        message_html,
        rows,
        detail_html,
        impact_html,
        gr.update(value=""),
        gr.update(value=""),
    )


def _list_error_state(exc: BaseException) -> tuple[Any, ...]:
    return (
        _error_html(exc),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
    )


# ----------------------------------------------------------------------
# 自评页渲染
# ----------------------------------------------------------------------
def _self_group_detail(
    detail: dict[str, Any], group_id: int | None
) -> tuple[str, str, str]:
    groups = detail.get("groups", [])
    target = next(
        (group for group in groups if int(group["id"]) == int(group_id or -1)),
        groups[0] if groups else None,
    )
    if target is None:
        return (
            _card(
                '<div class="jr-section-title">逐项自评</div>'
                '<span class="jr-muted">该投递还没有要求组。请先在抽取确认页手工补充并保存。</span>'
            ),
            "unrated",
            "",
        )
    items = target["items"]
    primary = [item for item in items if not item.get("is_duplicate_mention")]
    duplicate = [item for item in items if item.get("is_duplicate_mention")]
    item_html = []
    for item in primary:
        item_html.append(
            f'<div class="jr-clause"><div><strong>{_esc(item["normalized_name"])}</strong> '
            f'<span class="jr-badge">{_esc(item["category"])}</span> '
            f'<span class="jr-badge">{_esc(item["priority_label"])}</span> '
            f'<span class="jr-muted">{_esc(item["vague_label"])}</span></div>'
            f'<div><span class="jr-muted">原文</span> {_esc(item["raw_name"])} · '
            f'<span class="jr-muted">依据</span> {_esc(item["evidence_text"])} '
            f'<span class="jr-muted">[{item["start_offset"]}, {item["end_offset"]})</span></div>'
            + (
                f'<div><span class="jr-muted">核验建议（仅建议，不改原要求）</span> '
                f'{_esc(item.get("check_rule") or "暂无，可自行补充核验动作")}</div>'
                if item.get("vague")
                else ""
            )
            + "</div>"
        )
    if duplicate:
        item_html.append(
            '<div class="jr-muted">同一能力的重复提及：'
            + "；".join(_esc(item["evidence_text"]) for item in duplicate)
            + "</div>"
        )
    mode_hint = (
        "这是一个任选组：整组只需至少掌握一个可行选项，自评按整组进行，组权重只计一次。"
        if target["mode"] == "any"
        else "这是一个单项/复合要求组。请按整组是否有可出示的项目、作品或经历自评。"
    )
    body = (
        f'<div class="jr-section-title">{_esc(target["group_key"])} · '
        f'{_esc(target["mode_label"])} · {_esc(target["priority_label"])} / 权重 {_esc(target["weight"])}</div>'
        f'<p>{_esc(mode_hint)}</p>'
        + "".join(item_html)
        + f'<div class="jr-kv"><span>当前自评</span>'
        f'{_esc(SELF_RATING_LABELS.get(target["self_rating"], target["self_rating"]))}</div>'
        + (
            f'<div class="jr-kv"><span>自评备注</span>{_esc(target["self_note"])}</div>'
            if target.get("self_note")
            else ""
        )
        + f'<div class="jr-kv"><span>优先级判定</span>{_esc(target.get("priority_reason") or "")}</div>'
    )
    return _card(body), target["self_rating"], target.get("self_note") or ""


def _self_state(
    service: JobService,
    application_id: int | None,
    selected_group_id: int | None = None,
) -> tuple[Any, ...]:
    """返回 9 项自评状态：概览、进度、表、下拉、详情、信号、时间线、自评、备注。"""
    if application_id is None:
        return (
            _message("请选择一个投递。", kind="info"),
            _message("未选择投递。", kind="info"),
            [],
            gr.update(choices=[], value=None),
            _message("请选择投递查看要求。", kind="info"),
            [],
            [],
            gr.update(value="unrated"),
            gr.update(value=""),
        )
    try:
        detail = service.get_application_detail(application_id)
    except Exception as exc:
        return (
            _error_html(exc),
            _message("自评进度不可用。", kind="warning"),
            [],
            gr.update(choices=[], value=None),
            _error_html(exc),
            [],
            [],
            gr.update(value="unrated"),
            gr.update(value=""),
        )
    app = detail["application"]
    summary = detail.get("summary") or "尚未生成 JD 想要什么人摘要。"
    overview_html = _card(
        f'<div class="jr-section-title">{_esc(app["company"])} · {_esc(app["job_title"])}</div>'
        f"<p>{_esc(summary)}</p>"
        f'<div class="jr-kv"><span>岗位大类</span>'
        f'{_esc(app.get("job_family_name") or "未分类")}（{_esc(app["family_confirmed_label"])}）</div>'
        f'<div class="jr-kv"><span>分析状态</span>{_esc(app["analysis_status_label"])}</div>'
        '<span class="jr-muted">系统不读取简历，也不替你判断是否具备某项能力；下方自评完全由你亲自选择。</span>'
    )
    assessment = detail["assessment"]
    progress_html = _card(
        f'<div class="jr-section-title">自评覆盖率</div>'
        f"<p>已检查 <strong>{assessment['rated_count']}</strong> / {assessment['group_count']} 组，"
        f"未检查 <strong>{assessment['unrated_count']}</strong> 组；覆盖率 "
        f"<strong>{assessment['coverage_percent']:.1f}%</strong>。</p>"
        '<div class="jr-progress"><span style="width:'
        f'{min(100.0, assessment["coverage_percent"]):.1f}%"></span></div>'
        '<span class="jr-muted">“未检查”不会被当成“暂不具备”，不会进入缺口权重。</span>'
    )
    groups = detail["groups"]
    group_rows = []
    for group in groups:
        names = [
            item["normalized_name"]
            for item in group["items"]
            if not item.get("is_duplicate_mention")
        ]
        group_rows.append(
            [
                group["group_key"],
                " / ".join(names),
                group["mode_label"],
                group["priority_label"],
                group["weight"],
                group["self_rating_label"],
                group.get("self_note") or "",
            ]
        )
    choices = [
        (
            f"{group['group_key']} · {' / '.join(item['normalized_name'] for item in group['items'] if not item.get('is_duplicate_mention'))}",
            int(group["id"]),
        )
        for group in groups
    ]
    target_id = _int_or_none(selected_group_id)
    if target_id is None and groups:
        target_id = int(groups[0]["id"])
    if groups and not any(int(group["id"]) == target_id for group in groups):
        target_id = int(groups[0]["id"])
    detail_html, rating, note = _self_group_detail(detail, target_id)
    signal_rows = [
        [
            signal["signal_type"],
            signal["raw_value"],
            signal["normalized_value"],
            signal.get("priority_label", ""),
            signal["evidence_text"],
        ]
        for signal in detail["signals"]
    ]
    timeline_rows = [
        [
            event.get("happened_at"),
            event.get("event_type"),
            event.get("status"),
            event.get("note"),
        ]
        for event in detail["events"]
    ]
    return (
        overview_html,
        progress_html,
        _matrix(group_rows, 7),
        gr.update(choices=choices, value=target_id),
        detail_html,
        _matrix(signal_rows, 5),
        _matrix(timeline_rows, 4),
        gr.update(value=rating),
        gr.update(value=note),
    )


SELF_HEADERS = ["组", "要求内容", "模式", "优先级", "权重", "自评", "备注"]
SELF_SIGNAL_HEADERS = ["类型", "原始写法", "标准名", "优先级", "原文依据"]
SELF_TIMELINE_HEADERS = ["发生时间", "类型", "状态", "备注"]


# ----------------------------------------------------------------------
# 归类分析渲染
# ----------------------------------------------------------------------
def _format_family_summary(result: dict[str, Any]) -> str:
    output = result.get("output") or {}
    summary = output.get("summary") or ""
    notes = output.get("cluster_notes") or []
    note_html = "".join(
        f"<li><strong>簇 #{_esc(note.get('cluster_id'))}</strong>：{_esc(note.get('note'))}</li>"
        for note in notes
    )
    cached = "来自缓存，未重复调用模型" if result.get("from_cache") else "本次由模型生成"
    return _card(
        '<div class="jr-section-title">模型对已算统计的解释（不改变排序和数字）</div>'
        f"<p>{_esc(summary)}</p>"
        + (f'<ul class="jr-list">{note_html}</ul>' if note_html else "")
        + f'<span class="jr-muted">模型：{_esc(result.get("model"))} · {cached} · '
        f'{_esc(result.get("generated_at"))}</span>'
    )


def _analytics_state(
    service: JobService, family_id: int | None
) -> tuple[str, Any, Any, Any, Any, Any]:
    """返回 6 项：消息、sample进度、cluster表、repeated、unclustered、summary。"""
    if family_id is None:
        return (
            _message("请选择一个岗位大类。", kind="info"),
            _message("未选择岗位大类。", kind="info"),
            [],
            _message("未选择岗位大类。", kind="info"),
            [],
            _message("暂无解释。", kind="info"),
        )
    try:
        analytics = service.get_family_analytics(family_id)
    except Exception as exc:
        return (
            _error_html(exc),
            _message("样本进度不可用。", kind="warning"),
            [],
            _message("归类分析不可用。", kind="warning"),
            [],
            _message("暂无解释。", kind="info"),
        )
    progress_percent = analytics["progress"] * 100.0
    progress_html = _card(
        f'<div class="jr-section-title">{_esc(analytics["family"]["name"])} · 跨 JD 归类分析</div>'
        f"<p>{_esc(analytics['threshold_message'])}</p>"
        '<div class="jr-progress"><span style="width:'
        f'{progress_percent:.1f}%"></span></div>'
        f'<div class="jr-kv"><span>有效记录 / 分母</span>{analytics["valid_records"]} / {analytics["min_records"]}</div>'
        f'<div class="jr-kv"><span>反复缺阈值</span>至少 {analytics["repeat_missing_threshold"]} 份不同 JD</div>'
        f'<div class="jr-kv"><span>该大类全部投递</span>{analytics["total_applications"]} 条</div>'
        '<span class="jr-muted">只有“抽取已确认 + 大类已确认且非未分类”的记录计入有效样本。'
        "HR 反应和面试结果不参与能力权重计算。</span>"
    )
    if not analytics["threshold_met"]:
        cluster_rows: list[list[Any]] = []
        unclustered_rows: list[list[Any]] = []
        repeated_html = _message(
            f"尚未达到 {analytics['min_records']} 条有效记录门槛：当前 {analytics['valid_records']} 条，"
            f"还差 {analytics['remaining_to_threshold']} 条。此时不生成跨 JD 能力排名或“反复缺”结论。",
            kind="warning",
        )
    else:
        cluster_rows = []
        for index, cluster in enumerate(analytics["clusters"], start=1):
            cluster_rows.append(
                [
                    index,
                    cluster["name"],
                    cluster["version"],
                    f"{cluster['demand_jd_count']} / {analytics['valid_records']}",
                    cluster["required_jd_count"],
                    cluster["bonus_jd_count"],
                    cluster["missing_jd_count"],
                    cluster["uncertain_jd_count"],
                    cluster["unrated_jd_count"],
                    cluster["demand_weight"],
                    cluster["gap_weight"],
                    "是" if cluster["repeated_missing"] else "否",
                ]
            )
        if analytics["repeated_missing"]:
            repeated_items = "".join(
                f"<li><strong>{_esc(cluster['name'])}</strong>：在 "
                f"{cluster['missing_jd_count']} / {analytics['valid_records']} 份 JD 中被你标为暂不具备，"
                f"缺口权重 {cluster['gap_weight']}（暂不具备权重之和）</li>"
                for cluster in analytics["repeated_missing"]
            )
            repeated_html = _card(
                '<div class="jr-section-title">反复缺的能力簇</div>'
                f'<ul class="jr-list">{repeated_items}</ul>'
                f'<span class="jr-muted">“反复缺”= 同一能力簇至少 {analytics["repeat_missing_threshold"]} '
                "份不同 JD 中被标为暂不具备；排序按缺口权重 → 缺失 JD 数 → 需求权重。</span>"
            )
        else:
            repeated_html = _message(
                "当前没有能力簇达到“反复缺”阈值。可继续记录并自评更多 JD。",
                kind="info",
            )
        unclustered_rows = [
            [
                skill["normalized_name"],
                " / ".join(skill["raw_names"][:3]),
                " / ".join(skill["categories"]),
                skill["demand_jd_count"],
                skill["missing_jd_count"],
                skill["gap_weight"],
            ]
            for skill in analytics["unclustered_skills"]
        ]
    summary_html = _message(
        "尚未生成模型解释。达到阈值后可点击“生成统计解释”；模型只能解释上面的数字，不能修改数字或排序。",
        kind="info",
    )
    cached_summary = service.get_cached_family_summary(family_id)
    if cached_summary is not None:
        summary_html = _format_family_summary(cached_summary)
    return (
        "",
        progress_html,
        _matrix(cluster_rows, 12),
        repeated_html,
        _matrix(unclustered_rows, 6),
        summary_html,
    )


CLUSTER_HEADERS = [
    "排名",
    "能力簇",
    "快照版本",
    "涉及 JD / 有效样本",
    "必选 JD",
    "加分 JD",
    "暂不具备 JD",
    "不确定 JD",
    "未检查 JD",
    "需求权重",
    "缺口权重",
    "反复缺",
]
UNCLUSTERED_HEADERS = ["未归簇能力", "原始写法示例", "类别", "涉及 JD", "暂不具备 JD", "缺口权重"]


# ----------------------------------------------------------------------
# 面试复盘渲染
# ----------------------------------------------------------------------
def _structured_result_html(structured: dict[str, Any] | None) -> str:
    if not structured:
        return _message("尚未抽取结构化结果；可填写笔记后调用模型，或手工编辑 JSON。", kind="info")
    questions = structured.get("questions") or []
    question_html = []
    for question in questions:
        question_html.append(
            '<div class="jr-clause">'
            f'<div><strong>{_esc(question.get("question"))}</strong> '
            f'<span class="jr-badge">{_esc(question.get("topic") or "未分类主题")}</span> '
            f'<span class="jr-muted">{_esc(question.get("cluster_name") or "未关联能力簇")}</span></div>'
            f'<div><span class="jr-muted">回答摘要</span> {_esc(question.get("answer_summary") or "未知")}</div>'
            f'<div><span class="jr-muted">面试官反馈</span> {_esc(question.get("feedback") or "未知")}</div>'
            f'<div><span class="jr-muted">自评薄弱</span> {_esc(question.get("self_weakness") or "未知")} · '
            f'<span class="jr-muted">改进项</span> {_esc(question.get("improvement") or "未知")}</div>'
            + (
                f'<div><span class="jr-muted">笔记原文引用</span> {_esc(question.get("source_quote"))}</div>'
                if question.get("source_quote")
                else ""
            )
            + "</div>"
        )
    lists = (
        f"<p><strong>优势</strong>：{'；'.join(_esc(x) for x in structured.get('strengths') or []) or '未填写'}</p>"
        f"<p><strong>薄弱点</strong>：{'；'.join(_esc(x) for x in structured.get('weaknesses') or []) or '未填写'}</p>"
        f"<p><strong>下一步</strong>：{'；'.join(_esc(x) for x in structured.get('next_actions') or []) or '未填写'}</p>"
    )
    return _card(
        '<div class="jr-section-title">结构化复盘</div>'
        f"<p>{_esc(structured.get('summary') or '未填写总结')}</p>"
        + "".join(question_html)
        + lists
        + f'<span class="jr-muted">抽取来源：{_esc(structured.get("model") or "manual-edit")} · '
        f'{_esc(structured.get("generated_at") or "")}</span>'
    )


def _interview_app_state(
    service: JobService,
    application_id: int | None,
    preferred_round_id: int | None = None,
) -> tuple[Any, ...]:
    """返回 11 项：轮次下拉 + 表单 8 项 + 结构化 HTML/JSON。"""
    default_form = (
        0,
        "技术面",
        today_shanghai(),
        "",
        "线上",
        "",
        "未知",
        "",
    )
    if application_id is None:
        return (
            gr.update(choices=[], value=None),
            *[gr.update(value=value) for value in default_form],
            _message("请选择投递并新增面试轮次。", kind="info"),
            "",
        )
    try:
        rounds = service.list_interview_rounds_view(application_id)
    except Exception as exc:
        return (
            gr.update(choices=[], value=None),
            *[gr.update(value=value) for value in default_form],
            _error_html(exc),
            "",
        )
    choices = [
        (
            f"第 {row['round_no']} 轮 · {row['round_type']} · {row['round_date']} · {row['result']}",
            int(row["id"]),
        )
        for row in rounds
    ]
    target = next(
        (row for row in rounds if int(row["id"]) == int(preferred_round_id or -1)),
        rounds[0] if rounds else None,
    )
    if target is None:
        return (
            gr.update(choices=[], value=None),
            *[gr.update(value=value) for value in default_form],
            _message("当前投递还没有面试记录；填写表单后点击“新增面试轮次”。", kind="info"),
            "",
        )
    return (
        gr.update(choices=choices, value=int(target["id"])),
        gr.update(value=int(target["round_no"])),
        gr.update(value=target["round_type"]),
        gr.update(value=target["round_date"]),
        gr.update(value=target.get("interviewer_type") or ""),
        gr.update(value=target.get("format") or ""),
        gr.update(value=target.get("raw_notes") or ""),
        gr.update(value=target.get("result") or "未知"),
        gr.update(value=target.get("next_action") or ""),
        _structured_result_html(target.get("structured_result")),
        target.get("structured_json") or "",
    )


def _interview_round_form_state(service: JobService, round_id: int | None) -> tuple[Any, ...]:
    if round_id is None:
        return (
            gr.update(value=0),
            gr.update(value="技术面"),
            gr.update(value=today_shanghai()),
            gr.update(value=""),
            gr.update(value="线上"),
            gr.update(value=""),
            gr.update(value="未知"),
            gr.update(value=""),
            _message("未选择面试轮次。", kind="info"),
            "",
        )
    try:
        row = service.get_interview_round_view(round_id)
    except Exception as exc:
        return (
            *[gr.update() for _ in range(8)],
            _error_html(exc),
            gr.update(),
        )
    return (
        gr.update(value=int(row["round_no"])),
        gr.update(value=row["round_type"]),
        gr.update(value=row["round_date"]),
        gr.update(value=row.get("interviewer_type") or ""),
        gr.update(value=row.get("format") or ""),
        gr.update(value=row.get("raw_notes") or ""),
        gr.update(value=row.get("result") or "未知"),
        gr.update(value=row.get("next_action") or ""),
        _structured_result_html(row.get("structured_result")),
        row.get("structured_json") or "",
    )


def _interview_analytics_state(
    service: JobService,
) -> tuple[Any, ...]:
    """返回 7 项：消息、统计、主题表、薄弱表、JD覆盖、大类覆盖、免责声明。"""
    try:
        analytics = service.get_interview_analytics()
    except Exception as exc:
        return (
            _error_html(exc),
            _message("跨面试统计不可用。", kind="warning"),
            [],
            [],
            [],
            [],
            "",
        )
    stats = _card(
        '<div class="jr-section-title">跨面试复盘统计</div>'
        f'<div class="jr-kv"><span>总轮次</span>{analytics["total_rounds"]}</div>'
        f'<div class="jr-kv"><span>有文字笔记</span>{analytics["rounds_with_notes"]}</div>'
        f'<div class="jr-kv"><span>已完成结构抽取</span>{analytics["analyzed_rounds"]}</div>'
        '<span class="jr-muted">重复主题/薄弱项按至少 2 轮不同面试记录统计；仅基于已抽取结果。</span>'
    )
    topic_rows = [
        [
            item["topic"],
            item["round_count"],
            item["application_count"],
            item["weak_round_count"],
            " / ".join(item["clusters"]),
            "；".join(
                f"{app['company']}·{app['job_title']}" for app in item["applications"]
            ),
        ]
        for item in analytics["repeated_topics"]
    ]
    weak_rows = [
        [
            item.get("cluster_name") or item["topic"],
            item["round_count"],
            item["application_count"],
            "；".join(item["samples"]),
            "；".join(
                f"{app['company']}·{app['job_title']}" for app in item["applications"]
            ),
        ]
        for item in analytics["repeated_weaknesses"]
    ]
    coverage_rows = [
        [
            item["company"],
            item["job_title"],
            item["family_name"],
            item["analyzed_round_count"],
            " / ".join(item["demanded_clusters"]),
            " / ".join(item["asked_clusters"]),
            " / ".join(item["unasked_clusters"]),
        ]
        for item in analytics["jd_coverage"]
    ]
    family_rows = []
    for family in analytics["family_coverage"]:
        for cluster in family["clusters"]:
            family_rows.append(
                [
                    family["family_name"],
                    cluster["cluster_name"],
                    cluster["demanded_application_count"],
                    cluster["asked_application_count"],
                    cluster["not_asked_application_count"],
                ]
            )
    return (
        "",
        stats,
        _matrix(topic_rows, 6),
        _matrix(weak_rows, 5),
        _matrix(coverage_rows, 7),
        _matrix(family_rows, 5),
        _message(_esc(analytics["disclaimer"]), kind="info"),
    )


INTERVIEW_TOPIC_HEADERS = ["问题主题", "出现轮次", "涉及投递", "暴露薄弱轮次", "关联能力簇", "关联投递与 JD"]
INTERVIEW_WEAK_HEADERS = ["薄弱能力/主题", "暴露轮次", "涉及投递", "薄弱描述示例", "关联投递与 JD"]
INTERVIEW_COVERAGE_HEADERS = ["公司", "岗位", "大类", "已分析轮次", "JD 要求簇", "实际问到的簇", "未被问到的簇"]
INTERVIEW_FAMILY_HEADERS = ["岗位大类", "能力簇", "要求该簇的投递数", "已考察投递数", "未考察投递数"]


# ----------------------------------------------------------------------
# 漏斗与归因渲染
# ----------------------------------------------------------------------
def _rate_text(rate: float | None, numerator: int, denominator: int, sufficient: bool) -> str:
    if not sufficient or rate is None:
        return f"样本不足，仅展示描述性计数 {numerator}/{denominator}"
    return f"{rate * 100:.1f}%（{numerator}/{denominator}）"


def _reports_state(service: JobService) -> tuple[Any, ...]:
    """返回 7 项：归因概览、归因明细、漏斗阶段、耗时、状态分布、渠道、免责声明。"""
    try:
        attribution = service.get_resume_attribution_report()
        funnel = service.get_funnel_report()
    except Exception as exc:
        return (
            _error_html(exc),
            [],
            [],
            "",
            [],
            [],
            "",
        )
    version_rows = []
    for version in attribution["versions"]:
        overall = version["overall"]
        sufficient = overall["sample_sufficient"]
        comparison = version.get("highlight_comparison") or {}
        version_rows.append(
            [
                version["label"],
                version.get("target_job_family_name") or "未指定",
                "；".join(version["highlights"]),
                overall["total_applications"],
                overall["replied_count"],
                overall["interviewed_count"],
                overall["passed_count"],
                _rate_text(
                    overall["response_rate"],
                    overall["replied_count"],
                    overall["total_applications"],
                    sufficient,
                ),
                _rate_text(
                    overall["interview_rate"],
                    overall["interviewed_count"],
                    overall["total_applications"],
                    sufficient,
                ),
                _rate_text(
                    overall["pass_rate"],
                    overall["passed_count"],
                    overall["total_applications"],
                    sufficient,
                ),
                "；".join(
                    cluster["name"] for cluster in comparison.get("matched_clusters", [])
                ),
                "；".join(
                    f"{cluster['name']}(缺口权重 {cluster['gap_weight']})"
                    for cluster in comparison.get("suggested_gap_clusters", [])
                ),
                "；".join(comparison.get("unmatched_highlights", [])),
            ]
        )
    cell_rows = []
    for cell in attribution["cells"]:
        sufficient = cell["sample_sufficient"]
        cell_rows.append(
            [
                cell["resume_label"],
                cell["family_name"],
                cell["channel"],
                cell["total_applications"],
                cell["replied_count"],
                cell["interviewed_count"],
                cell["passed_count"],
                _rate_text(
                    cell["response_rate"],
                    cell["replied_count"],
                    cell["total_applications"],
                    sufficient,
                ),
                _rate_text(
                    cell["interview_rate"],
                    cell["interviewed_count"],
                    cell["total_applications"],
                    sufficient,
                ),
                _rate_text(
                    cell["pass_rate"],
                    cell["passed_count"],
                    cell["total_applications"],
                    sufficient,
                ),
            ]
        )
    stage_rows = [
        [
            stage["label"],
            stage["count"],
            stage["denominator"],
            stage["denominator_label"],
            "仅展示计数和分母"
            if not funnel["rates_enabled"] or stage["rate"] is None
            else f"{stage['rate'] * 100:.1f}%",
        ]
        for stage in funnel["stages"]
    ]
    reply = funnel["timing"]["reply"]
    interview = funnel["timing"]["interview"]

    def duration_line(label: str, item: dict[str, Any]) -> str:
        if item["sample_count"] == 0:
            return f"<li><strong>{label}</strong>：暂无可用耗时样本</li>"
        return (
            f"<li><strong>{label}</strong>：样本 {item['sample_count']} 条，"
            f"平均 {item['average_days']:.2f} 天，中位 {item['median_days']:.2f} 天，"
            f"范围 {item['min_days']:.2f}–{item['max_days']:.2f} 天</li>"
        )

    timing_html = _card(
        '<div class="jr-section-title">环节耗时（投递日期 09:00 → 首次事件）</div>'
        '<ul class="jr-list">'
        + duration_line("投递到首次回复", reply)
        + duration_line("投递到首次约面/面试", interview)
        + "</ul>"
        '<span class="jr-muted">没有对应事件或日期逆序的投递不计入该耗时样本，分母始终展示样本数。</span>'
    )
    status_rows = [
        [item["status"], HR_STAGE_LABELS.get(item.get("stage") or "", item.get("stage") or ""), item["count"]]
        for item in funnel["current_status_distribution"]
    ]
    channel_rows = [
        [
            item["channel"],
            item["total_applications"],
            item["replied_count"],
            item["interviewed_count"],
            item["passed_count"],
            _rate_text(
                item["response_rate"],
                item["replied_count"],
                item["total_applications"],
                item["sample_sufficient"],
            ),
            _rate_text(
                item["interview_rate"],
                item["interviewed_count"],
                item["total_applications"],
                item["sample_sufficient"],
            ),
            _rate_text(
                item["pass_rate"],
                item["passed_count"],
                item["total_applications"],
                item["sample_sufficient"],
            ),
        ]
        for item in funnel["channels"]
    ]
    disclaimer = _message(
        _esc(attribution["disclaimer"]) + "<br>" + _esc(funnel["note"]), kind="info"
    )
    return (
        _matrix(version_rows, 13),
        _matrix(cell_rows, 10),
        _matrix(stage_rows, 5),
        timing_html,
        _matrix(status_rows, 3),
        _matrix(channel_rows, 8),
        disclaimer,
    )


RESUME_OVERVIEW_HEADERS = [
    "匿名版本",
    "目标大类",
    "声明重点主题",
    "投递数",
    "获回复数",
    "约面数",
    "面试通过数",
    "回复",
    "约面",
    "通过",
    "已匹配需求簇",
    "建议补充证据主题",
    "未匹配声明主题",
]
RESUME_CELL_HEADERS = [
    "版本",
    "岗位大类",
    "渠道",
    "投递数",
    "获回复数",
    "约面数",
    "面试通过数",
    "回复",
    "约面",
    "通过",
]
FUNNEL_STAGE_HEADERS = ["环节", "人数", "分母", "分母说明", "比例"]
FUNNEL_STATUS_HEADERS = ["当前 HR 反应", "阶段", "人数"]
FUNNEL_CHANNEL_HEADERS = ["渠道", "投递数", "获回复数", "约面数", "通过数", "回复", "约面", "通过"]


# ----------------------------------------------------------------------
# 页面回调辅助：统一返回结构，业务逻辑全部委托给 JobService
# ----------------------------------------------------------------------
_UNSET = object()
DEFAULT_CLUSTER_MEMBERS_TEMPLATE = '[{"member_key": "示例能力", "keywords": ["关键词"]}]'
VERSION_HEADERS = ["ID", "版本标签", "目标大类", "声明重点主题", "备注"]
ALIAS_HEADERS = ["ID", "别名", "标准名"]
FAMILY_HEADERS = ["ID", "岗位大类", "说明", "系统内置"]
STATUS_OPTION_HEADERS = ["ID", "状态", "所属阶段", "系统内置"]
CLUSTER_EDITOR_HEADERS = ["ID", "能力簇", "版本", "成员快照 JSON", "说明"]


def _choices_update(choices: list[tuple[str, Any]], value: Any = _UNSET):
    if value is _UNSET:
        return gr.update(choices=choices)
    return gr.update(choices=choices, value=value)


def _analytics_family_choices(service: JobService) -> list[tuple[str, int]]:
    return [
        (str(item["name"]), int(item["id"]))
        for item in service.list_job_families()
        if item["name"] != "未分类"
    ]


def _cluster_family_choices(service: JobService) -> list[tuple[str, int]]:
    return _analytics_family_choices(service)


def _version_label_choices(service: JobService) -> list[tuple[str, int]]:
    return [
        (f"#{item['id']} · {item['label']}", int(item["id"]))
        for item in service.list_resume_versions()
    ]


def _version_target_family_choices(service: JobService) -> list[tuple[str, Any]]:
    return [("暂不指定", "")] + _family_choices(service)


def _versions_table(service: JobService) -> list[list[Any]]:
    return [
        [
            item["id"],
            item["label"],
            item.get("target_job_family_name") or "未指定",
            "；".join(item.get("highlights") or []),
            item.get("note") or "",
        ]
        for item in service.list_resume_versions()
    ]


def _aliases_table(service: JobService) -> list[list[Any]]:
    return [
        [item["id"], item["alias"], item["normalized"]]
        for item in service.list_engine_aliases()
    ]


def _families_table(service: JobService) -> list[list[Any]]:
    return [
        [
            item["id"],
            item["name"],
            item.get("description") or "",
            "是" if item.get("is_system") else "否",
        ]
        for item in service.list_job_families()
    ]


def _status_options_table(service: JobService) -> list[list[Any]]:
    return [
        [
            item["id"],
            item["name"],
            HR_STAGE_LABELS.get(item.get("stage") or "", item.get("stage") or ""),
            "是" if item.get("is_system") else "否",
        ]
        for item in service.list_status_options()
    ]


def _app_overview_tuple(
    service: JobService,
    *,
    confirm_value: Any = _UNSET,
    list_value: Any = _UNSET,
    self_value: Any = _UNSET,
    interview_value: Any = _UNSET,
) -> tuple[Any, ...]:
    choices = _app_choices(service)
    return (
        _choices_update(choices, confirm_value),
        _choices_update(choices, list_value),
        _choices_update(choices, self_value),
        _choices_update(choices, interview_value),
        _applications_table(service),
    )


def _add_success_tuple(
    service: JobService, application_id: int, message_html: str
) -> tuple[Any, ...]:
    choices = _app_choices(service)
    return (
        message_html,
        gr.update(choices=choices, value=application_id),
        gr.update(choices=choices),
        gr.update(choices=choices),
        gr.update(choices=choices),
        _applications_table(service),
    )


def _application_kwargs(
    *,
    company: str,
    job_title: str,
    raw_jd: str,
    applied_date: str | None,
    channel: str | None,
    current_hr_status: str | None,
    resume_version_id: Any,
    job_family_id: Any,
    family_confirmed: bool,
) -> dict[str, Any]:
    family_id = _int_or_none(job_family_id)
    return {
        "company": company or "",
        "job_title": job_title or "",
        "raw_jd": raw_jd or "",
        "applied_date": (applied_date or "").strip() or None,
        "channel": (channel or "").strip() or "其他",
        "current_hr_status": (current_hr_status or "").strip() or "已投递",
        "resume_version_id": _int_or_none(resume_version_id),
        "job_family_id": family_id,
        "job_family_confirmed": bool(family_confirmed and family_id is not None),
    }


def submit_application_only(
    service: JobService,
    *,
    company: str,
    job_title: str,
    raw_jd: str,
    applied_date: str | None,
    channel: str | None,
    current_hr_status: str | None,
    resume_version_id: Any,
    job_family_id: Any,
    family_confirmed: bool,
) -> tuple[Any, ...]:
    try:
        created = service.create_application(
            **_application_kwargs(
                company=company,
                job_title=job_title,
                raw_jd=raw_jd,
                applied_date=applied_date,
                channel=channel,
                current_hr_status=current_hr_status,
                resume_version_id=resume_version_id,
                job_family_id=job_family_id,
                family_confirmed=family_confirmed,
            )
        )
        app_id = int(created["application_id"])
        message = _success_html(
            f"已保存投递 #{app_id}，切分 {created['clause_count']} 个原文片段；"
            "可稍后在「抽取确认」页调用模型解析或直接手工编辑。"
        )
        return _add_success_tuple(service, app_id, message)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(5)


def submit_application_and_analyze(
    service: JobService,
    *,
    company: str,
    job_title: str,
    raw_jd: str,
    applied_date: str | None,
    channel: str | None,
    current_hr_status: str | None,
    resume_version_id: Any,
    job_family_id: Any,
    family_confirmed: bool,
):
    kwargs = _application_kwargs(
        company=company,
        job_title=job_title,
        raw_jd=raw_jd,
        applied_date=applied_date,
        channel=channel,
        current_hr_status=current_hr_status,
        resume_version_id=resume_version_id,
        job_family_id=job_family_id,
        family_confirmed=family_confirmed,
    )
    stream = _worker_stream(lambda: service.create_and_analyze_application(**kwargs))
    while True:
        try:
            elapsed = next(stream)
        except StopIteration as stop:
            kind, payload = stop.value
            break
        yield (
            _pending_html(elapsed, "正在解析 JD、校验原文依据并生成需求画像"),
        ) + _update_count(5)

    if kind == "error":
        yield (_error_html(payload),) + _update_count(5)
        return

    result = payload
    app_id = int(result["application_id"])
    if result.get("analysis_ok"):
        suggestion = (result.get("analysis") or {}).get("suggested_family") or "未分类"
        message = _success_html(
            f"已保存投递 #{app_id} 并完成 JD 解析与原文校验（建议大类：{suggestion}）。"
            "请前往「抽取确认」核对原文依据、任选关系与优先级后确认。"
        )
    else:
        reason = result.get("analysis_error") or "模型未完成解析"
        message = _message(
            f"已保存投递 #{app_id} 与原始 JD 片段，但模型解析未完成：{_esc(reason)}<br>"
            "原始数据已保留，可前往「抽取确认」手工编辑 JSON 或稍后重试。",
            kind="warning",
        )
    yield _add_success_tuple(service, app_id, message)


def _confirm_load(service: JobService, application_id: int | None) -> tuple[Any, ...]:
    try:
        return _confirm_state(service, application_id)
    except Exception as exc:
        return (
            _error_html(exc),
            "",
            "",
            [],
            [],
            [],
            [],
            "",
            "",
            "",
            gr.update(),
            gr.update(),
        )


def _confirm_after_action(
    service: JobService,
    application_id: int,
    message_html: str,
    *,
    preserve_family: Any = _UNSET,
    preserve_checked: Any = _UNSET,
) -> tuple[Any, ...]:
    try:
        state = list(_confirm_state(service, application_id))
        state[0] = message_html
    except Exception as exc:
        state = list(_confirm_load(service, application_id))
        state[0] = message_html + _error_html(exc)
    if preserve_family is not _UNSET:
        state[10] = gr.update(
            choices=_family_choices(service), value=_int_or_none(preserve_family)
        )
        state[11] = gr.update(value=bool(preserve_checked))
    return tuple(state)


def confirm_save_extraction(
    service: JobService,
    application_id: int | None,
    json_text: str,
    family_id: Any,
    family_checked: bool,
) -> tuple[Any, ...]:
    if application_id is None:
        return (_message("请先选择一个投递记录。", kind="warning"),) + _update_count(11)
    try:
        service.save_edited_extraction_text(application_id, json_text or "")
        message = _success_html(
            "已校验并保存手工修改：原文依据、偏移与片段去向已重新核对，"
            "优先级与权重由 Python 重新计算。请核对大类后点击“确认抽取结果”。"
        )
        return _confirm_after_action(
            service,
            application_id,
            message,
            preserve_family=family_id,
            preserve_checked=family_checked,
        )
    except Exception as exc:
        return (_error_html(exc),) + _update_count(11)


def confirm_reanalyze_application(
    service: JobService, application_id: int | None
):
    if application_id is None:
        yield (_message("请先选择一个投递记录。", kind="warning"),) + _update_count(11)
        return
    stream = _worker_stream(lambda: service.analyze_application(application_id))
    while True:
        try:
            elapsed = next(stream)
        except StopIteration as stop:
            kind, payload = stop.value
            break
        yield (
            _pending_html(elapsed, "正在重新解析 JD 并校验全部原文片段"),
        ) + _update_count(11)

    if kind == "error":
        state = list(_confirm_load(service, application_id))
        state[0] = _error_html(payload) + _message(
            "原始 JD 和已保存的片段仍然保留，可手工编辑后保存。", kind="info"
        )
        yield tuple(state)
        return

    result = payload
    source = "来自缓存，未重复调用模型" if result.get("from_cache") else "本次由模型生成"
    message = _success_html(
        f"已完成 JD 重新解析并通过校验（{source}，建议大类：{result.get('suggested_family') or '未分类'}）。"
        "请核对全部原文依据后确认。"
    )
    yield _confirm_after_action(service, application_id, message)


def confirm_save_application(
    service: JobService,
    application_id: int | None,
    family_id: Any,
    family_checked: bool,
) -> tuple[Any, ...]:
    if application_id is None:
        return (_message("请先选择一个投递记录。", kind="warning"),) + _update_count(11)
    try:
        result = service.confirm_application(
            application_id,
            job_family_id=_int_or_none(family_id),
            family_confirmed=bool(family_checked),
        )
        family_note = (
            "岗位大类已确认，可在达到样本门槛后进入跨 JD 统计。"
            if result.get("job_family_confirmed")
            else "岗位大类尚未确认，不会进入跨 JD 统计。"
        )
        message = _success_html(
            f"已确认抽取结果：{result['groups']} 个要求组、{result['skills']} 条能力项、"
            f"{result['identities']} 条身份条件和 {result['signals']} 条岗位信号。"
            f"优先级与权重已按规则重新计算；{family_note}"
        )
        return _confirm_after_action(service, application_id, message)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(11)


def _list_full_state(
    service: JobService,
    application_id: int | None,
    message_html: str | None = None,
    *,
    clear_status_inputs: bool = False,
    clear_note: bool = False,
) -> tuple[Any, ...]:
    """返回 15 项列表页状态，顺序与 create_job_review_ui 中 LIST_COMPONENTS 一致。"""
    if application_id is None:
        return (
            _card('<span class="jr-muted">请选择一个投递记录。</span>'),
            _message("选择投递后会显示删除影响。", kind="info"),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            message_html
            if message_html is not None
            else _message("请选择一个投递记录。", kind="info"),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
        )
    try:
        base = _list_select_state(service, application_id)
        detail = service.get_application_detail(application_id)
        app = detail["application"]
    except Exception as exc:
        return (
            _message("投递详情不可用。", kind="warning"),
            _message("删除影响不可用。", kind="warning"),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            _error_html(exc),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )
    resume_update = gr.update(
        choices=_version_choices(service),
        value=(
            int(app["resume_version_id"])
            if app.get("resume_version_id") is not None
            else ""
        ),
    )
    return (
        base[0],
        base[1],
        base[2],
        base[3],
        base[4],
        base[5],
        message_html if message_html is not None else base[6],
        gr.update(value=app["company"]),
        gr.update(value=app["job_title"]),
        gr.update(value=app["applied_date"]),
        gr.update(value=app["channel"]),
        resume_update,
        gr.update(value="") if clear_status_inputs else gr.update(),
        gr.update(value="") if clear_status_inputs else gr.update(),
        gr.update(value="") if clear_note else gr.update(),
    )


def list_load_application(
    service: JobService, application_id: int | None
) -> tuple[Any, ...]:
    return _list_full_state(service, _int_or_none(application_id))


def _list_message_state(message_html: str) -> tuple[Any, ...]:
    """仅在列表页消息区显示提示，其余 14 个组件保持不变。"""
    return tuple(
        [gr.update() for _ in range(6)]
        + [message_html]
        + [gr.update() for _ in range(8)]
    )


def list_save_family(
    service: JobService,
    application_id: int | None,
    family_id: Any,
    family_checked: bool,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return _list_message_state(_message("请先选择一个投递记录。", kind="warning"))
    try:
        service.set_job_family(
            app_id, family_id=_int_or_none(family_id), confirmed=bool(family_checked)
        )
        message = _success_html(
            "已保存岗位大类设置。只有抽取已确认、大类已确认且非“未分类”的记录才计入跨 JD 统计。"
        )
        return _list_full_state(service, app_id, message)
    except Exception as exc:
        return _list_message_state(_error_html(exc))


def list_add_status_event(
    service: JobService,
    application_id: int | None,
    status: str,
    note: str,
    happened_at: str,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return _list_message_state(_message("请先选择一个投递记录。", kind="warning"))
    try:
        service.add_status_event(
            app_id,
            status=status or "",
            note=note or "",
            happened_at=(happened_at or "").strip() or None,
        )
        message = _success_html(
            f"已追加 HR 反应变化“{(status or '').strip()}”，原事件仍保留在时间线中。"
        )
        return _list_full_state(
            service, app_id, message, clear_status_inputs=True
        )
    except Exception as exc:
        return _list_message_state(_error_html(exc))


def list_add_note_event(
    service: JobService, application_id: int | None, note: str
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return _list_message_state(_message("请先选择一个投递记录。", kind="warning"))
    try:
        service.add_note_event(app_id, note or "")
        message = _success_html("已追加备注事件，不会覆盖历史 HR 反应。")
        return _list_full_state(service, app_id, message, clear_note=True)
    except Exception as exc:
        return _list_message_state(_error_html(exc))


def list_save_interruption(
    service: JobService, application_id: int | None, reason: str
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return _list_message_state(_message("请先选择一个投递记录。", kind="warning"))
    try:
        service.update_application_metadata(app_id, interruption_reason=reason or "")
        message = _success_html(
            "已保存中断或暂停原因；填写新原因时会同时在时间线追加一条中断事件。"
        )
        return _list_full_state(service, app_id, message)
    except Exception as exc:
        return _list_message_state(_error_html(exc))


def list_save_metadata(
    service: JobService,
    application_id: int | None,
    company: str,
    job_title: str,
    applied_date: str,
    channel: str,
    resume_version_id: Any,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return _list_message_state(_message("请先选择一个投递记录。", kind="warning"))
    try:
        service.update_application_metadata(
            app_id,
            company=company or "",
            job_title=job_title or "",
            applied_date=applied_date or "",
            channel=channel or "",
            resume_version_id=_int_or_none(resume_version_id),
            update_resume_version=True,
        )
        message = _success_html(
            "已保存公司、岗位、日期、渠道与匿名简历版本关联；原始 JD 保持不可变。"
        )
        return _list_full_state(service, app_id, message)
    except Exception as exc:
        return _list_message_state(_error_html(exc))


def list_delete_application(
    service: JobService, application_id: int | None, confirmed: bool
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return _list_message_state(_message("请先选择一个投递记录。", kind="warning"))
    try:
        message_text = service.delete_application(app_id, confirmed=bool(confirmed))
        state = list(_list_full_state(service, None, _success_html(message_text)))
        state[14] = gr.update(value="")
        return tuple(state)
    except Exception as exc:
        return _list_message_state(_error_html(exc))


def _self_full_state(
    service: JobService,
    application_id: int | None,
    selected_group_id: int | None = None,
    message_html: str = "",
) -> tuple[Any, ...]:
    state = _self_state(service, application_id, selected_group_id)
    return (message_html,) + tuple(state)


def self_load(service: JobService, application_id: int | None) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return _self_full_state(service, None, None, "")
    return _self_full_state(service, app_id, None, "")


def self_select_group(
    service: JobService,
    application_id: int | None,
    group_id: int | None,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return (
            _message("请先选择一个投递记录。", kind="warning"),
            _message("请选择投递查看要求。", kind="info"),
            gr.update(value="unrated"),
            gr.update(value=""),
        )
    try:
        detail = service.get_application_detail(app_id)
        detail_html, rating, note = _self_group_detail(detail, _int_or_none(group_id))
        return ("", detail_html, gr.update(value=rating), gr.update(value=note))
    except Exception as exc:
        return (
            _error_html(exc),
            _message("本组详情不可用。", kind="warning"),
            gr.update(),
            gr.update(),
        )


def self_save_assessment(
    service: JobService,
    application_id: int | None,
    group_id: int | None,
    rating: str,
    note: str,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    gid = _int_or_none(group_id)
    if app_id is None:
        return (_message("请先选择一个投递记录。", kind="warning"),) + _update_count(9)
    if gid is None:
        return (_message("请先选择一个要求组。", kind="warning"),) + _update_count(9)
    try:
        service.update_self_assessment(
            app_id, gid, rating or "unrated", note=note or ""
        )
        label = SELF_RATING_LABELS.get(rating, rating)
        state = _self_state(service, app_id, gid)
        message = _success_html(
            f"已保存本组自评：{label}。“未检查”不会被当成“暂不具备”，不会进入缺口权重。"
        )
        return (message,) + tuple(state)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(9)


def _proposals_text(result: dict[str, Any]) -> str:
    return json.dumps(result.get("output") or {}, ensure_ascii=False, indent=2)


def _cached_proposals_text(service: JobService, family_id: int | None) -> str:
    if family_id is None:
        return ""
    try:
        cached = service.get_cached_cluster_proposals(family_id)
    except Exception:
        return ""
    return _proposals_text(cached) if cached else ""


def load_analytics_state(
    service: JobService, family_id: int | None
) -> tuple[Any, ...]:
    fid = _int_or_none(family_id)
    return tuple(_analytics_state(service, fid)) + (
        _cached_proposals_text(service, fid),
    )


def generate_analytics_summary(
    service: JobService, family_id: int | None
):
    fid = _int_or_none(family_id)
    if fid is None:
        yield (_message("请先选择一个岗位大类。", kind="warning"),) + _update_count(5)
        return
    stream = _worker_stream(lambda: service.generate_family_summary(fid))
    while True:
        try:
            elapsed = next(stream)
        except StopIteration as stop:
            kind, payload = stop.value
            break
        yield (
            _pending_html(elapsed, "正在生成归类统计解释"),
        ) + _update_count(5)
    if kind == "error":
        yield (_error_html(payload),) + _update_count(5)
        return
    state = _analytics_state(service, fid)
    source = "来自缓存，未重复调用模型" if payload.get("from_cache") else "本次由模型生成"
    message = _success_html(
        f"模型解释已生成（{source}）。模型只能解释 Python 已计算的数字、排序与证据。"
    )
    yield (message,) + tuple(state)[1:]


def generate_analytics_proposals(
    service: JobService, family_id: int | None
):
    fid = _int_or_none(family_id)
    if fid is None:
        yield (
            _message("请先选择一个岗位大类。", kind="warning"),
            gr.update(),
        )
        return
    stream = _worker_stream(lambda: service.generate_cluster_proposals(fid))
    while True:
        try:
            elapsed = next(stream)
        except StopIteration as stop:
            kind, payload = stop.value
            break
        yield (
            _pending_html(elapsed, "正在生成能力簇调整建议"),
            gr.update(),
        )
    if kind == "error":
        yield (_error_html(payload), gr.update())
        return
    proposals = (payload.get("output") or {}).get("proposals") or []
    if not proposals:
        yield (
            _message("模型没有返回可应用的聚类建议，数据库未发生变化。", kind="warning"),
            gr.update(),
        )
        return
    source = "来自缓存，未重复调用模型" if payload.get("from_cache") else "本次由模型生成"
    yield (
        _success_html(
            f"已生成 {len(proposals)} 条聚类建议（{source}，尚未生效）。"
            "请核对或编辑下方 JSON，确认后点击“确认并应用聚类建议”。"
        ),
        _proposals_text(payload),
    )


def apply_analytics_proposals(
    service: JobService, family_id: int | None, proposals_json: str
) -> tuple[Any, ...]:
    fid = _int_or_none(family_id)
    if fid is None:
        return (_message("请先选择一个岗位大类。", kind="warning"),) + _update_count(6)
    try:
        applied = service.apply_cluster_proposals_json(fid, proposals_json or "")
        state = _analytics_state(service, fid)
        message = _success_html(
            f"已确认并应用 {len(applied)} 条聚类建议；能力簇已生成新的确认快照，"
            "旧版本已归档，未确认的建议不会生效。"
        )
        return (message,) + tuple(state)[1:] + ("",)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(6)


def _interview_full_state(
    service: JobService,
    application_id: int | None,
    preferred_round_id: int | None = None,
    message_html: str = "",
) -> tuple[Any, ...]:
    state = _interview_app_state(service, application_id, preferred_round_id)
    return (message_html,) + tuple(state)


def interview_load_app(
    service: JobService, application_id: int | None
) -> tuple[Any, ...]:
    return _interview_full_state(
        service, _int_or_none(application_id), None, ""
    )


def interview_new_form() -> tuple[Any, ...]:
    return (
        _message("正在填写新的面试轮次表单；点击“新增面试轮次”后保存并自动编号。", kind="info"),
        gr.update(value=None),
        gr.update(value=0),
        gr.update(value="技术面"),
        gr.update(value=today_shanghai()),
        gr.update(value=""),
        gr.update(value="线上"),
        gr.update(value=""),
        gr.update(value="未知"),
        gr.update(value=""),
        _message("尚未抽取结构化结果；可填写笔记后调用模型或手工编辑 JSON。", kind="info"),
        "",
    )


def interview_load_round(
    service: JobService, round_id: int | None
) -> tuple[Any, ...]:
    rid = _int_or_none(round_id)
    if rid is None:
        return (_message("请选择一个面试轮次。", kind="info"),) + _update_count(10)
    try:
        state = _interview_round_form_state(service, rid)
        return (_success_html(f"已载入面试轮次 #{rid}。"),) + tuple(state)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(10)


def _positive_round_no(value: Any) -> int | None:
    parsed = _int_or_none(value)
    return parsed if parsed is not None and parsed > 0 else None


def interview_add_round(
    service: JobService,
    application_id: int | None,
    round_no: Any,
    round_type: str,
    round_date: str,
    interviewer_type: str,
    interview_format: str,
    raw_notes: str,
    result: str,
    next_action: str,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    if app_id is None:
        return (_message("请先选择一个投递记录。", kind="warning"),) + _update_count(11)
    try:
        new_id = service.add_interview_round(
            app_id,
            round_no=_positive_round_no(round_no),
            round_type=round_type or "面试",
            round_date=(round_date or "").strip() or None,
            interviewer_type=interviewer_type or "",
            format=interview_format or "",
            raw_notes=raw_notes or "",
            result=result or "未知",
            next_action=next_action or "",
        )
        state = _interview_app_state(service, app_id, preferred_round_id=new_id)
        message = _success_html(
            f"已新增面试轮次 #{new_id} 并载入表单；如需复盘请继续填写文字笔记。"
        )
        return (message,) + tuple(state)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(11)


def interview_update_round(
    service: JobService,
    application_id: int | None,
    round_id: int | None,
    round_no: Any,
    round_type: str,
    round_date: str,
    interviewer_type: str,
    interview_format: str,
    raw_notes: str,
    result: str,
    next_action: str,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    rid = _int_or_none(round_id)
    if app_id is None:
        return (_message("请先选择一个投递记录。", kind="warning"),) + _update_count(11)
    if rid is None:
        return (_message("请先选择一个已保存的面试轮次。", kind="warning"),) + _update_count(11)
    positive_no = _positive_round_no(round_no)
    if positive_no is None:
        return (_message("面试轮次必须是正整数。", kind="warning"),) + _update_count(11)
    try:
        service.update_interview_round(
            rid,
            round_no=positive_no,
            round_type=round_type or "面试",
            round_date=(round_date or "").strip() or today_shanghai(),
            interviewer_type=interviewer_type or "",
            format=interview_format or "",
            raw_notes=raw_notes or "",
            result=result or "未知",
            next_action=next_action or "",
        )
        state = _interview_app_state(service, app_id, preferred_round_id=rid)
        message = _success_html(
            "已保存面试轮次信息与文字笔记；结构化复盘结果未改变。"
        )
        return (message,) + tuple(state)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(11)


def interview_delete_round(
    service: JobService,
    application_id: int | None,
    round_id: int | None,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    rid = _int_or_none(round_id)
    if app_id is None:
        return (_message("请先选择一个投递记录。", kind="warning"),) + _update_count(11)
    if rid is None:
        return (_message("请先选择一个已保存的面试轮次。", kind="warning"),) + _update_count(11)
    try:
        text = service.delete_interview_round(rid)
        state = _interview_app_state(service, app_id, preferred_round_id=None)
        return (_success_html(text),) + tuple(state)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(11)


def interview_extract_round(
    service: JobService,
    application_id: int | None,
    round_id: int | None,
    round_no: Any,
    round_type: str,
    round_date: str,
    interviewer_type: str,
    interview_format: str,
    raw_notes: str,
    result: str,
    next_action: str,
):
    app_id = _int_or_none(application_id)
    rid = _int_or_none(round_id)
    if app_id is None or rid is None:
        yield (
            _message("请先选择一个投递和已保存的面试轮次。", kind="warning"),
        ) + _update_count(11)
        return
    positive_no = _positive_round_no(round_no)

    def worker():
        update_fields: dict[str, Any] = {
            "round_type": round_type or "面试",
            "round_date": (round_date or "").strip() or today_shanghai(),
            "interviewer_type": interviewer_type or "",
            "format": interview_format or "",
            "raw_notes": raw_notes or "",
            "result": result or "未知",
            "next_action": next_action or "",
        }
        if positive_no is not None:
            update_fields["round_no"] = positive_no
        service.update_interview_round(rid, **update_fields)
        return service.extract_interview_round(rid)

    stream = _worker_stream(worker)
    while True:
        try:
            elapsed = next(stream)
        except StopIteration as stop:
            kind, payload = stop.value
            break
        yield (
            _pending_html(elapsed, "正在抽取面试问题、反馈与薄弱点并校验原文引用"),
        ) + _update_count(11)

    if kind == "error":
        state = _interview_app_state(service, app_id, preferred_round_id=rid)
        yield (
            _error_html(payload)
            + _message("原始文字笔记已保留，可稍后重试或手工填写结构化 JSON。", kind="info"),
        ) + tuple(state)
        return

    result_data = payload
    warnings = result_data.get("warnings") or []
    source = (
        "来自缓存，未重复调用模型" if result_data.get("from_cache") else "本次由模型生成"
    )
    note = f"；校验提示 {len(warnings)} 条" if warnings else ""
    state = _interview_app_state(service, app_id, preferred_round_id=rid)
    yield (
        _success_html(
            f"已完成面试笔记结构化抽取（{source}{note}）。请核对问题、反馈与未知项，可手工修改 JSON。"
        ),
    ) + tuple(state)


def interview_save_structured(
    service: JobService,
    application_id: int | None,
    round_id: int | None,
    structured_json: str,
) -> tuple[Any, ...]:
    app_id = _int_or_none(application_id)
    rid = _int_or_none(round_id)
    if app_id is None or rid is None:
        return (
            _message("请先选择一个投递和已保存的面试轮次。", kind="warning"),
        ) + _update_count(11)
    if not (structured_json or "").strip():
        return (
            _message("结构化复盘 JSON 不能为空；如需重新抽取请点击“AI 抽取结构化复盘”。", kind="warning"),
        ) + _update_count(11)
    try:
        service.update_interview_round(rid, structured_result_json=structured_json)
        state = _interview_app_state(service, app_id, preferred_round_id=rid)
        return (
            _success_html("已保存手工修改的结构化复盘 JSON；原始文字笔记未被覆盖。"),
        ) + tuple(state)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(11)


def refresh_interview_analytics(service: JobService) -> tuple[Any, ...]:
    return _interview_analytics_state(service)


def load_reports_outputs(
    service: JobService, message_html: str = ""
) -> tuple[Any, ...]:
    state = list(_reports_state(service))
    if isinstance(state[0], str):
        if not message_html:
            message_html = state[0]
        state[0] = []
    return (message_html,) + tuple(state)


def _version_error_outputs(exc: BaseException) -> tuple[Any, ...]:
    return (_error_html(exc),) + _update_count(12)


def _version_action_outputs(
    service: JobService,
    message_html: str,
    *,
    selected_id: Any = _UNSET,
    clear_selection: bool = False,
) -> tuple[Any, ...]:
    versions = service.list_resume_versions()
    choices = [
        (f"#{item['id']} · {item['label']}", int(item["id"])) for item in versions
    ]
    if clear_selection:
        select_update = gr.update(choices=choices, value=None)
    elif selected_id is _UNSET:
        select_update = gr.update(choices=choices)
    else:
        wanted = _int_or_none(selected_id)
        valid = any(int(item["id"]) == wanted for item in versions)
        select_update = gr.update(choices=choices, value=wanted if valid else None)
    app_version_choices = _version_choices(service)
    return (
        message_html,
        select_update,
        _versions_table(service),
        gr.update(choices=app_version_choices),
        gr.update(choices=app_version_choices),
    ) + load_reports_outputs(service, "")


def version_create(
    service: JobService,
    label: str,
    target_family_id: Any,
    highlights: str,
    note: str,
) -> tuple[Any, ...]:
    try:
        version_id = service.create_resume_version(
            label=label or "",
            target_job_family_id=_int_or_none(target_family_id),
            highlights=highlights or "",
            note=note or "",
        )
        message = _success_html(
            f"已创建匿名简历版本 #{version_id}；只保存标签、目标大类和声明重点主题，"
            "不保存简历正文、附件或截图。"
        )
        return _version_action_outputs(service, message, selected_id=version_id)
    except Exception as exc:
        return _version_error_outputs(exc)


def version_update(
    service: JobService,
    version_id: int | None,
    label: str,
    target_family_id: Any,
    highlights: str,
    note: str,
) -> tuple[Any, ...]:
    vid = _int_or_none(version_id)
    if vid is None:
        return _version_error_outputs(RuntimeError("请先选择一个匿名简历版本。"))
    try:
        service.update_resume_version(
            vid,
            label=label or "",
            target_job_family_id=_int_or_none(target_family_id),
            highlights=highlights or "",
            note=note or "",
        )
        message = _success_html("已保存匿名简历版本的标签、目标大类与声明重点主题。")
        return _version_action_outputs(service, message, selected_id=vid)
    except Exception as exc:
        return _version_error_outputs(exc)


def version_delete(
    service: JobService, version_id: int | None
) -> tuple[Any, ...]:
    vid = _int_or_none(version_id)
    if vid is None:
        return (_message("请先选择一个匿名简历版本。", kind="warning"),) + _update_count(16)
    try:
        message = service.delete_resume_version(vid)
        base = _version_action_outputs(
            service, _success_html(message), clear_selection=True
        )
        return base + (
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
        )
    except Exception as exc:
        return (_error_html(exc),) + _update_count(16)


def version_select_load(
    service: JobService, version_id: int | None
) -> tuple[Any, ...]:
    vid = _int_or_none(version_id)
    if vid is None:
        return (
            _message("请选择或新建一个匿名版本。", kind="info"),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
        )
    try:
        version = service.get_resume_version(vid)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(4)
    if version is None:
        return (
            _message("所选匿名版本不存在。", kind="warning"),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
        )
    return (
        _message(f"已载入匿名版本 #{vid}；仅包含标签与声明主题，不包含简历正文。", kind="info"),
        gr.update(value=version["label"]),
        gr.update(value=version.get("target_job_family_id") or ""),
        gr.update(value="，".join(version.get("highlights") or [])),
        gr.update(value=version.get("note") or ""),
    )


def version_new_form() -> tuple[Any, ...]:
    return (
        _message("正在新建匿名版本表单；不要粘贴简历正文、附件或截图。", kind="info"),
        gr.update(value=""),
        gr.update(value=""),
        gr.update(value=""),
        gr.update(value=""),
    )


def _alias_panel(
    service: JobService, selected_id: Any = _UNSET
) -> tuple[Any, ...]:
    aliases = service.list_engine_aliases()
    choices = [
        (f"#{item['id']} · {item['alias']} → {item['normalized']}", int(item["id"]))
        for item in aliases
    ]
    return (
        _aliases_table(service),
        _choices_update(choices, selected_id),
    )


def _family_panel(
    service: JobService, selected_id: Any = _UNSET
) -> tuple[Any, ...]:
    families = _family_choices(service)
    auto_choices = _family_choices(service, include_auto=True)
    analytics_choices = _analytics_family_choices(service)
    cluster_choices = _cluster_family_choices(service)
    target_choices = _version_target_family_choices(service)
    return (
        _families_table(service),
        _choices_update(families, selected_id),
        gr.update(choices=auto_choices),
        gr.update(choices=families),
        gr.update(choices=families),
        gr.update(choices=analytics_choices),
        gr.update(choices=cluster_choices),
        gr.update(choices=target_choices),
    )


def _status_panel(
    service: JobService, selected_id: Any = _UNSET
) -> tuple[Any, ...]:
    options = service.list_status_options()
    names = [str(item["name"]) for item in options]
    choices = [
        (f"#{item['id']} · {item['name']}", int(item["id"])) for item in options
    ]
    return (
        _status_options_table(service),
        _choices_update(choices, selected_id),
        gr.update(choices=names),
        gr.update(choices=names),
    )


def _cluster_panel(
    service: JobService, family_id: Any, selected_id: Any = _UNSET
) -> tuple[Any, ...]:
    fid = _int_or_none(family_id)
    clusters: list[dict[str, Any]] = []
    if fid is not None:
        clusters = service.get_cluster_editor_data(fid)
    choices = [
        (f"#{item['id']} · {item['name']} v{item['version']}", int(item["id"]))
        for item in clusters
    ]
    if selected_id is _UNSET:
        target = clusters[0] if clusters else None
    elif selected_id is None:
        target = None
    else:
        wanted = _int_or_none(selected_id)
        target = next(
            (item for item in clusters if int(item["id"]) == wanted),
            None,
        )
    rows = [
        [
            item["id"],
            item["name"],
            item["version"],
            item["members_json"],
            item.get("description") or "",
        ]
        for item in clusters
    ]
    return (
        rows,
        _choices_update(choices, None if target is None else int(target["id"])),
        gr.update(value=target["name"] if target else ""),
        gr.update(value=(target.get("description") or "") if target else ""),
        gr.update(
            value=target["members_json"] if target else DEFAULT_CLUSTER_MEMBERS_TEMPLATE
        ),
    )


def alias_save(
    service: JobService, alias: str, normalized: str
) -> tuple[Any, ...]:
    try:
        service.upsert_engine_alias(alias or "", normalized or "")
        stored = next(
            (
                item
                for item in service.list_engine_aliases()
                if item["alias"] == (alias or "").strip()
            ),
            None,
        )
        table, select_update = _alias_panel(
            service, int(stored["id"]) if stored is not None else _UNSET
        )
        message = _success_html(
            f"已保存引擎别名“{(alias or '').strip()}” → “{(normalized or '').strip()}”；"
            "后续抽取会按最新别名表统一标准名。"
        )
        return (
            message,
            table,
            select_update,
            gr.update(value=""),
            gr.update(value=""),
        )
    except Exception as exc:
        return (_error_html(exc),) + _update_count(4)


def alias_delete(
    service: JobService, alias_id: int | None
) -> tuple[Any, ...]:
    aid = _int_or_none(alias_id)
    if aid is None:
        return (_message("请先选择要删除的别名。", kind="warning"),) + _update_count(2)
    try:
        message = service.delete_engine_alias(aid)
        table, select_update = _alias_panel(service, None)
        return (_success_html(message), table, select_update)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(2)


def family_create(
    service: JobService, name: str, description: str
) -> tuple[Any, ...]:
    try:
        family_id = service.create_job_family(name or "", description or "")
        message = _success_html(f"已新增岗位大类 #{family_id}“{(name or '').strip()}”。")
        return (message,) + _family_panel(service, selected_id=family_id)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(8)


def family_update(
    service: JobService, family_id: int | None, name: str, description: str
) -> tuple[Any, ...]:
    fid = _int_or_none(family_id)
    if fid is None:
        return (_message("请先选择要修改的岗位大类。", kind="warning"),) + _update_count(8)
    try:
        service.update_job_family(fid, name=name or "", description=description or "")
        message = _success_html("已保存岗位大类名称与说明。")
        return (message,) + _family_panel(service, selected_id=fid)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(8)


def family_delete(
    service: JobService, family_id: int | None
) -> tuple[Any, ...]:
    fid = _int_or_none(family_id)
    if fid is None:
        return (_message("请先选择要删除的岗位大类。", kind="warning"),) + _update_count(8)
    try:
        message = service.delete_job_family(fid)
        return (_success_html(message),) + _family_panel(service, selected_id=None)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(8)


def family_select_load(
    service: JobService, family_id: int | None
) -> tuple[Any, ...]:
    fid = _int_or_none(family_id)
    if fid is None:
        return (
            _message("请选择或新建一个岗位大类。", kind="info"),
            gr.update(value=""),
            gr.update(value=""),
        )
    family = next(
        (item for item in service.list_job_families() if int(item["id"]) == fid),
        None,
    )
    if family is None:
        return (
            _message("所选岗位大类不存在。", kind="warning"),
            gr.update(value=""),
            gr.update(value=""),
        )
    return (
        _message(f"已载入岗位大类 #{fid}。", kind="info"),
        gr.update(value=family["name"]),
        gr.update(value=family.get("description") or ""),
    )


def status_create(
    service: JobService, name: str, stage: str
) -> tuple[Any, ...]:
    try:
        option_id = service.create_status_option(name or "", stage or "other")
        message = _success_html(f"已新增状态选项“{(name or '').strip()}”。")
        return (message,) + _status_panel(service, selected_id=option_id)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(4)


def status_delete(
    service: JobService, option_id: int | None
) -> tuple[Any, ...]:
    oid = _int_or_none(option_id)
    if oid is None:
        return (_message("请先选择要删除的自定义状态。", kind="warning"),) + _update_count(4)
    try:
        message = service.delete_status_option(oid)
        return (_success_html(message),) + _status_panel(service, selected_id=None)
    except Exception as exc:
        return (_error_html(exc),) + _update_count(4)


def cluster_save(
    service: JobService,
    family_id: int | None,
    existing_cluster_id: int | None,
    name: str,
    description: str,
    members_json: str,
) -> tuple[Any, ...]:
    fid = _int_or_none(family_id)
    if fid is None:
        return (_message("请先选择岗位大类。", kind="warning"),) + _update_count(5)
    existing = _int_or_none(existing_cluster_id)
    if existing_cluster_id is not None and existing is None:
        return (_message("所选能力簇无效。", kind="warning"),) + _update_count(5)
    try:
        result = service.save_cluster_snapshot(
            fid,
            name=name or "",
            description=description or "",
            members_json=members_json or "",
            existing_cluster_id=existing,
        )
        message = _success_html(
            f"已保存能力簇“{result['name']}”v{result['version']} 的确认快照；"
            "旧版本已归档，历史统计可继续按当时快照复现。"
        )
        return (message,) + _cluster_panel(
            service, fid, selected_id=result["id"]
        )
    except Exception as exc:
        return (_error_html(exc),) + _update_count(5)


def cluster_select_load(
    service: JobService, family_id: int | None, cluster_id: int | None
) -> tuple[Any, ...]:
    cid = _int_or_none(cluster_id)
    if cid is None:
        return (
            _message("请选择一个已确认能力簇；或直接填写下方表单新建。", kind="info"),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=DEFAULT_CLUSTER_MEMBERS_TEMPLATE),
        )
    panel = _cluster_panel(service, family_id, selected_id=cid)
    return ("", panel[2], panel[3], panel[4])


def threshold_save(
    service: JobService, value: Any
) -> tuple[Any, ...]:
    try:
        parsed = service.set_repeat_missing_threshold(value)
        return (
            _success_html(
                f"已保存“反复缺”阈值：至少 {parsed} 份不同 JD。归类分析会按新阈值重新计算。"
            ),
            gr.update(value=parsed),
        )
    except Exception as exc:
        return (_error_html(exc), gr.update())


# ----------------------------------------------------------------------
# 求职复盘顶层界面
# ----------------------------------------------------------------------
def create_job_review_ui(service: JobService | None = None) -> None:
    """在现有 Gradio Blocks 内创建“求职复盘”界面；只调用 JobService。"""

    def current_service() -> JobService:
        return service if service is not None else _service()

    svc = current_service()
    initial_app_choices = _app_choices(svc)
    initial_status_choices = _status_choices(svc)
    initial_version_choices = _version_choices(svc)
    initial_family_choices = _family_choices(svc)
    initial_family_auto_choices = _family_choices(svc, include_auto=True)
    initial_analytics_families = _analytics_family_choices(svc)
    initial_cluster_families = _cluster_family_choices(svc)
    initial_version_targets = _version_target_family_choices(svc)
    initial_applications = _applications_table(svc)
    initial_versions = _version_label_choices(svc)
    initial_versions_table = _versions_table(svc)
    initial_reports = load_reports_outputs(svc, "")
    initial_alias_panel = _alias_panel(svc)
    initial_family_panel = _family_panel(svc)
    initial_status_panel = _status_panel(svc)
    initial_cluster_family = (
        int(initial_cluster_families[0][1]) if initial_cluster_families else None
    )
    initial_cluster_panel = _cluster_panel(svc, initial_cluster_family)
    initial_interview_analytics = _interview_analytics_state(svc)

    def json_box(**kwargs: Any) -> gr.Textbox:
        return gr.Textbox(
            lines=kwargs.pop("lines", 18),
            max_lines=kwargs.pop("max_lines", 40),
            **kwargs,
        )

    def data_table(headers: list[str], value: Any, **kwargs: Any) -> gr.Dataframe:
        return gr.Dataframe(
            headers=headers,
            value=value,
            type="array",
            interactive=False,
            wrap=True,
            max_height=kwargs.pop("max_height", 380),
            **kwargs,
        )

    with gr.Column(elem_id="jr-root"):
        gr.HTML(
            _card(
                '<div class="jr-section-title">求职复盘</div>'
                "<p>把粘贴的原始 JD 拆成可核验的岗位需求画像，由你亲自完成逐项自评，"
                "再按岗位大类做可解释的跨 JD 归类统计与面试复盘。</p>"
                '<span class="jr-muted">系统不读取或保存简历正文、附件、截图、录音和视频；'
                "不自动抓取招聘平台、不自动投递、不联系 HR。模型只负责语义抽取与解释，"
                "必选/加分、权重、20 条门槛、计数与排序均由 Python 规则决定。</span>"
            )
        )

        with gr.Tabs():
            # ----------------------------------------------------------
            # 1. 新增投递
            # ----------------------------------------------------------
            with gr.Tab("新增投递"):
                add_message = gr.HTML("")
                with gr.Row():
                    with gr.Column(scale=1):
                        add_company = gr.Textbox(
                            label="公司", placeholder="例如：星海互娱"
                        )
                        add_title = gr.Textbox(
                            label="岗位名称",
                            placeholder="例如：H5 游戏前端开发工程师",
                        )
                    with gr.Column(scale=1):
                        add_date = gr.Textbox(
                            label="投递日期",
                            value=today_shanghai(),
                            info="格式 YYYY-MM-DD，时区 Asia/Shanghai。",
                        )
                        add_channel = gr.Dropdown(
                            choices=[
                                "BOSS直聘",
                                "拉勾",
                                "猎聘",
                                "内推",
                                "官网",
                                "校招",
                                "其他",
                            ],
                            value="BOSS直聘",
                            label="渠道",
                            allow_custom_value=True,
                        )
                with gr.Row():
                    with gr.Column(scale=1):
                        add_status = gr.Dropdown(
                            choices=initial_status_choices,
                            value="已投递",
                            label="当前 HR 反应",
                            allow_custom_value=True,
                        )
                        add_resume = gr.Dropdown(
                            choices=initial_version_choices,
                            value="",
                            label="关联匿名简历版本",
                            info="只记录版本标签与声明主题，不读取或保存简历正文。",
                        )
                    with gr.Column(scale=1):
                        add_family = gr.Dropdown(
                            choices=initial_family_auto_choices,
                            value="",
                            label="岗位大类",
                            info="自动判断仅给出建议，不会自动确认。",
                        )
                        add_family_checked = gr.Checkbox(
                            value=False,
                            label="确认所选岗位大类",
                            info="未确认或“未分类”的记录不会进入跨 JD 统计。",
                        )
                add_raw_jd = gr.Textbox(
                    label="原始 JD 原文（保存后不可修改）",
                    lines=14,
                    max_lines=30,
                    placeholder="粘贴完整 JD 原文，包含岗位职责、任职要求、加分项等…",
                )
                with gr.Row():
                    add_analyze_btn = gr.Button(
                        "保存并解析 JD（模型）", variant="primary"
                    )
                    add_only_btn = gr.Button(
                        "仅保存投递（稍后解析）", variant="secondary"
                    )
                    add_clear_btn = gr.Button("清空表单", variant="secondary")
                gr.HTML(
                    _message(
                        "“保存并解析 JD”会先完整保存原始 JD 与确定性切分片段，再调用项目现有 .env "
                        "配置的模型；模型未配置、超时或校验失败时已保存数据不会丢失，可到"
                        "「抽取确认」手工编辑。",
                        kind="info",
                    )
                )

            # ----------------------------------------------------------
            # 2. 抽取确认
            # ----------------------------------------------------------
            with gr.Tab("抽取确认"):
                confirm_app = gr.Dropdown(
                    choices=initial_app_choices,
                    value=None,
                    label="选择要核对的投递",
                    info="选择后显示原文片段去向、身份条件、四类能力项、要求组与信号。",
                )
                confirm_header = gr.HTML(
                    _message("请选择一个投递记录。", kind="info")
                )
                confirm_summary = gr.HTML("")
                with gr.Accordion("原文片段去向（全部片段必须覆盖）", open=True):
                    confirm_clauses = gr.HTML("")
                with gr.Accordion("身份与岗位条件（不进入能力权重）", open=True):
                    confirm_identities = data_table(IDENTITY_HEADERS, [])
                with gr.Accordion("能力项（按四类分组，可编辑后保存）", open=True):
                    confirm_skills = data_table(SKILL_HEADERS, [], max_height=420)
                with gr.Accordion("要求组与权重（由 Python 重算）", open=True):
                    confirm_groups = data_table(GROUP_HEADERS, [])
                with gr.Accordion("岗位信号（引擎 / 上线项目 / 策划工种）", open=True):
                    confirm_signals = data_table(SIGNAL_HEADERS, [])
                with gr.Accordion("已忽略的噪音（不进入能力统计）", open=False):
                    confirm_noise = gr.HTML("")
                with gr.Accordion("原始 JD（只读，不可修改）", open=False):
                    confirm_raw_jd = gr.Textbox(
                        label="原始 JD",
                        lines=10,
                        max_lines=24,
                        interactive=False,
                    )
                with gr.Accordion(
                    "编辑抽取结果 JSON（拆分、合并、修改、删除、补充）",
                    open=False,
                ):
                    gr.Markdown(
                        "编辑下方 JSON 后点击“校验并保存手工修改”。`clauses[].disposition` "
                        "必填 `skill` / `identity` / `signal` / `noise` / `duplicate`，"
                        "每个原文片段都必须有去向。\n\n"
                        "- `skill_spans[]`：`raw_name`、`normalized_name`、`category`"
                        "（仅允许 `编程工程` / `引擎工具` / `设计策划` / `软素质沟通`）、"
                        "`vague`、`check_rule`、`evidence_text`、`start_offset`、`end_offset`、"
                        "`group_key`；重复提及可用 `duplicate_of_group_key` 指向已有组。\n"
                        "- `identity_spans[]`：`field_name`、`raw_value`、`normalized_value`、"
                        "`evidence_text`、`start_offset`、`end_offset`。\n"
                        "- `signal_spans[]`：`signal_type`（`engine` / `shipped_project` / "
                        "`planning_subtype`）、`raw_value`、`normalized_value`、"
                        "`evidence_text`、`start_offset`、`end_offset`。\n"
                        "- `groups[]`：`group_key` 与 `mode`（`single` / `any`）。\n\n"
                        "`evidence_text` 必须是原始 JD 的连续子串，偏移为原文全局字符位置；"
                        "优先级、权重、任选关系与信号标准名会在保存/确认时由 Python 重新校验和计算。"
                    )
                    confirm_json = json_box(
                        label="抽取结果 JSON", lines=24, max_lines=48
                    )
                with gr.Row():
                    confirm_family = gr.Dropdown(
                        choices=initial_family_choices,
                        value=None,
                        label="岗位大类",
                        info="模型建议仅作参考，必须由你确认；未分类不进入跨 JD 统计。",
                    )
                    confirm_family_checked = gr.Checkbox(
                        value=False,
                        label="确认该岗位大类",
                        info="抽取已确认 + 大类已确认 + 非未分类才会进入跨 JD 样本。",
                    )
                with gr.Row():
                    confirm_save_btn = gr.Button(
                        "校验并保存手工修改", variant="secondary"
                    )
                    confirm_reanalyze_btn = gr.Button(
                        "重新调用模型解析", variant="secondary"
                    )
                    confirm_confirm_btn = gr.Button(
                        "确认抽取结果", variant="primary"
                    )
                    confirm_revert_btn = gr.Button("放弃未保存修改", variant="secondary")

            # ----------------------------------------------------------
            # 3. 投递列表
            # ----------------------------------------------------------
            with gr.Tab("投递列表"):
                list_refresh_btn = gr.Button("刷新投递列表与选项", variant="secondary")
                list_table = data_table(
                    APPLICATION_HEADERS,
                    initial_applications,
                    max_height=360,
                    label="投递记录",
                )
                list_app = gr.Dropdown(
                    choices=initial_app_choices,
                    value=None,
                    label="选择投递查看 / 更新 / 删除",
                )
                list_message = gr.HTML("")
                list_detail = gr.HTML(
                    _message("请选择一个投递记录。", kind="info")
                )
                with gr.Accordion("岗位大类与基础信息", open=True):
                    with gr.Row():
                        list_family = gr.Dropdown(
                            choices=initial_family_choices,
                            value=None,
                            label="岗位大类",
                        )
                        list_family_checked = gr.Checkbox(
                            value=False, label="确认该岗位大类"
                        )
                        list_save_family_btn = gr.Button("保存大类设置", variant="secondary")
                    with gr.Row():
                        list_company = gr.Textbox(label="公司")
                        list_title = gr.Textbox(label="岗位名称")
                    with gr.Row():
                        list_date = gr.Textbox(label="投递日期（YYYY-MM-DD）")
                        list_channel = gr.Textbox(label="渠道")
                        list_resume = gr.Dropdown(
                            choices=initial_version_choices,
                            value="",
                            label="匿名简历版本",
                        )
                    list_save_meta_btn = gr.Button(
                        "保存基础信息（原始 JD 不可修改）", variant="secondary"
                    )
                with gr.Accordion("更新 HR 反应、时间线与中断原因", open=True):
                    with gr.Row():
                        list_status = gr.Dropdown(
                            choices=initial_status_choices,
                            value=None,
                            label="新的 HR 反应 / 状态",
                            allow_custom_value=True,
                        )
                        list_status_time = gr.Textbox(
                            label="发生时间（可留空）",
                            placeholder="YYYY-MM-DD HH:MM:SS 或 ISO 时间",
                        )
                    list_status_note = gr.Textbox(
                        label="本次状态变化备注",
                        placeholder="例如：HR 电话沟通，约技术面",
                    )
                    list_add_status_btn = gr.Button(
                        "记录 HR 反应变化（追加事件）", variant="primary"
                    )
                    list_note = gr.Textbox(
                        label="追加备注（不改变当前 HR 反应）",
                        placeholder="例如：补充作品集链接说明、跟进时间等",
                    )
                    list_add_note_btn = gr.Button("追加备注事件", variant="secondary")
                    list_interruption = gr.Textbox(
                        label="中断 / 暂停原因",
                        placeholder="例如：薪资谈不拢、地点不合适、停止招聘",
                    )
                    list_save_interruption_btn = gr.Button(
                        "保存中断 / 暂停原因", variant="secondary"
                    )
                with gr.Accordion("删除投递（不可撤销）", open=False):
                    delete_impact = gr.HTML(
                        _message("选择投递后会显示删除影响。", kind="info")
                    )
                    list_delete_confirm = gr.Checkbox(
                        value=False,
                        label="我已核对删除影响，确认永久删除该投递及其子记录",
                    )
                    list_delete_btn = gr.Button("永久删除投递", variant="stop")

            # ----------------------------------------------------------
            # 4. JD 需求解读与自评
            # ----------------------------------------------------------
            with gr.Tab("需求解读与自评"):
                with gr.Row():
                    self_app = gr.Dropdown(
                        choices=initial_app_choices,
                        value=None,
                        label="选择投递",
                        scale=4,
                    )
                    self_refresh_btn = gr.Button("刷新", variant="secondary", scale=1)
                self_message = gr.HTML("")
                self_overview = gr.HTML(
                    _card('<span class="jr-muted">请选择一个投递查看“这份 JD 想要什么人”。</span>')
                )
                self_progress = gr.HTML(
                    _message("未选择投递。", kind="info")
                )
                self_groups_table = data_table(SELF_HEADERS, [], max_height=300)
                with gr.Row():
                    self_group = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="选择要求组（按整组自评）",
                        scale=3,
                    )
                    self_rating = gr.Dropdown(
                        choices=RATING_CHOICES,
                        value="unrated",
                        label="本组自评",
                        scale=2,
                    )
                self_group_detail = gr.HTML(
                    _message("请选择投递查看要求。", kind="info")
                )
                self_note = gr.Textbox(
                    label="自评备注（可选）",
                    placeholder="例如：可出示的项目 / 需要核实的内容",
                )
                with gr.Row():
                    self_have_btn = gr.Button("有证据", variant="primary")
                    self_uncertain_btn = gr.Button("不确定", variant="secondary")
                    self_missing_btn = gr.Button("暂不具备", variant="secondary")
                    self_unrated_btn = gr.Button("未检查", variant="secondary")
                self_save_btn = gr.Button("保存所选自评与备注", variant="primary")
                with gr.Accordion("岗位信号", open=False):
                    self_signals_table = data_table(SELF_SIGNAL_HEADERS, [])
                with gr.Accordion("投递与 HR 事件时间线", open=False):
                    self_timeline_table = data_table(SELF_TIMELINE_HEADERS, [])

            # ----------------------------------------------------------
            # 5. 归类分析
            # ----------------------------------------------------------
            with gr.Tab("归类分析"):
                with gr.Row():
                    analytics_family = gr.Dropdown(
                        choices=initial_analytics_families,
                        value=None,
                        label="选择岗位大类",
                        scale=4,
                    )
                    analytics_refresh_btn = gr.Button(
                        "刷新统计", variant="secondary", scale=1
                    )
                analytics_message = gr.HTML(
                    _message("请选择一个岗位大类查看样本进度。", kind="info")
                )
                analytics_progress = gr.HTML(
                    _message("未选择岗位大类。", kind="info")
                )
                analytics_clusters = data_table(
                    CLUSTER_HEADERS, [], max_height=420, label="能力簇需求与缺口排名"
                )
                analytics_repeated = gr.HTML(
                    _message("未选择岗位大类。", kind="info")
                )
                with gr.Accordion("未归簇能力（不强制归簇，可提供聚类建议依据）", open=False):
                    analytics_unclustered = data_table(UNCLUSTERED_HEADERS, [])
                with gr.Row():
                    analytics_summary_btn = gr.Button(
                        "生成统计解释（模型）", variant="secondary"
                    )
                analytics_summary = gr.HTML(
                    _message(
                        "尚未生成模型解释；达到 20 条门槛后可点击上方按钮。", kind="info"
                    )
                )
                with gr.Accordion(
                    "AI 聚类建议（仅建议，必须由你确认后生成新版本快照）",
                    open=False,
                ):
                    analytics_propose_btn = gr.Button(
                        "生成聚类建议（模型）", variant="secondary"
                    )
                    analytics_proposals_json = json_box(
                        label="聚类建议 JSON（可编辑）", lines=14, max_lines=30
                    )
                    analytics_apply_proposals_btn = gr.Button(
                        "确认并应用聚类建议（版本化）", variant="primary"
                    )

            # ----------------------------------------------------------
            # 6. 面试复盘
            # ----------------------------------------------------------
            with gr.Tab("面试复盘"):
                interview_app = gr.Dropdown(
                    choices=initial_app_choices,
                    value=None,
                    label="选择投递",
                )
                interview_message = gr.HTML("")
                interview_round = gr.Dropdown(
                    choices=[],
                    value=None,
                    label="选择已保存的面试轮次",
                )
                with gr.Row():
                    interview_new_btn = gr.Button("新建空白轮次", variant="secondary")
                    interview_add_btn = gr.Button("新增面试轮次", variant="primary")
                    interview_save_btn = gr.Button("保存所选轮次修改", variant="secondary")
                    interview_delete_btn = gr.Button("删除所选轮次", variant="stop")
                with gr.Row():
                    interview_round_no = gr.Number(
                        value=0,
                        precision=0,
                        minimum=0,
                        label="轮次编号（新增时 0 表示自动编号）",
                    )
                    interview_round_type = gr.Dropdown(
                        choices=["HR 面", "技术面", "主管面", "总监面", "终面", "其他"],
                        value="技术面",
                        label="面试轮次类型",
                        allow_custom_value=True,
                    )
                    interview_round_date = gr.Textbox(
                        label="面试日期（YYYY-MM-DD）", value=today_shanghai()
                    )
                with gr.Row():
                    interview_interviewer = gr.Textbox(
                        label="面试官类型", placeholder="例如：技术负责人 / HR"
                    )
                    interview_format = gr.Dropdown(
                        choices=["线上", "线下", "电话", "其他"],
                        value="线上",
                        label="面试形式",
                        allow_custom_value=True,
                    )
                    interview_result = gr.Dropdown(
                        choices=list(INTERVIEW_RESULTS),
                        value="未知",
                        label="面试结果",
                    )
                interview_next_action = gr.Textbox(
                    label="下一步动作",
                    placeholder="例如：补充性能优化案例、等待二面通知",
                )
                interview_notes = gr.Textbox(
                    label="面试文字笔记（仅文字；请勿粘贴录音转写或上传音视频）",
                    lines=9,
                    max_lines=20,
                    placeholder="粘贴面试问题、回答要点、面试官反馈、自己的薄弱点…",
                )
                interview_extract_btn = gr.Button(
                    "AI 抽取结构化复盘（模型）", variant="primary"
                )
                interview_structured_html = gr.HTML(
                    _message(
                        "尚未抽取结构化结果；可填写笔记后调用模型，或手工编辑 JSON。",
                        kind="info",
                    )
                )
                interview_structured_json = json_box(
                    label="结构化复盘 JSON（可手工修改后保存）",
                    lines=12,
                    max_lines=28,
                )
                interview_save_structured_btn = gr.Button(
                    "保存手工修改的结构化 JSON", variant="secondary"
                )
                with gr.Accordion("跨面试复盘统计", open=True):
                    interview_analytics_refresh_btn = gr.Button(
                        "刷新跨面试统计", variant="secondary"
                    )
                    interview_analytics_message = gr.HTML(
                        initial_interview_analytics[0]
                    )
                    interview_stats = gr.HTML(initial_interview_analytics[1])
                    interview_topic_table = data_table(
                        INTERVIEW_TOPIC_HEADERS,
                        initial_interview_analytics[2],
                        max_height=300,
                        label="反复出现的问题主题（至少 2 轮）",
                    )
                    interview_weak_table = data_table(
                        INTERVIEW_WEAK_HEADERS,
                        initial_interview_analytics[3],
                        max_height=300,
                        label="反复暴露的薄弱能力 / 主题（至少 2 轮）",
                    )
                    interview_coverage_table = data_table(
                        INTERVIEW_COVERAGE_HEADERS,
                        initial_interview_analytics[4],
                        max_height=320,
                        label="JD 要求与实际考察覆盖对照",
                    )
                    interview_family_table = data_table(
                        INTERVIEW_FAMILY_HEADERS,
                        initial_interview_analytics[5],
                        max_height=300,
                        label="按岗位大类的能力簇考察覆盖",
                    )
                    interview_disclaimer = gr.HTML(
                        initial_interview_analytics[6]
                    )

            # ----------------------------------------------------------
            # 7. 简历版本与漏斗
            # ----------------------------------------------------------
            with gr.Tab("简历版本与漏斗"):
                gr.HTML(
                    _message(
                        "匿名简历版本只保存版本编号、标签、目标岗位大类、声明的重点能力/主题和备注。"
                        "系统不提供简历上传、解析或正文存储，也不声称读过简历或存在因果关系。",
                        kind="info",
                    )
                )
                with gr.Accordion("匿名简历版本管理", open=True):
                    version_message = gr.HTML("")
                    with gr.Row():
                        version_select = gr.Dropdown(
                            choices=initial_versions,
                            value=None,
                            label="选择已有匿名版本",
                            scale=4,
                        )
                        version_new_btn = gr.Button("新建版本表单", variant="secondary")
                        version_delete_btn = gr.Button("删除所选版本", variant="stop")
                    with gr.Row():
                        version_label = gr.Textbox(
                            label="版本标签",
                            placeholder="例如：v2-游戏前端-突出Cocos上线项目",
                        )
                        version_family = gr.Dropdown(
                            choices=initial_version_targets,
                            value="",
                            label="目标岗位大类",
                        )
                    version_highlights = gr.Textbox(
                        label="声明重点突出的能力簇或主题（逗号分隔）",
                        placeholder="例如：Cocos Creator, 性能优化, 上线项目交付",
                        info="只声明主题，不要粘贴简历句子或正文。",
                    )
                    version_note = gr.Textbox(
                        label="备注（可选）",
                        placeholder="例如：仅调整项目排序，不涉及正文内容",
                    )
                    with gr.Row():
                        version_create_btn = gr.Button(
                            "新增匿名版本", variant="primary"
                        )
                        version_update_btn = gr.Button(
                            "保存所选版本修改", variant="secondary"
                        )
                    version_table = data_table(
                        VERSION_HEADERS,
                        initial_versions_table,
                        label="已声明的匿名简历版本（不含正文）",
                    )
                with gr.Accordion("漏斗与版本归因统计", open=True):
                    reports_refresh_btn = gr.Button(
                        "刷新漏斗与归因统计", variant="secondary"
                    )
                    reports_message = gr.HTML(initial_reports[0])
                    gr.Markdown("#### 各匿名版本总览与需求重点对照")
                    version_overview_table = data_table(
                        RESUME_OVERVIEW_HEADERS,
                        initial_reports[1],
                        max_height=320,
                        label="版本总体归因（仅描述性关联）",
                    )
                    gr.Markdown("#### 版本 × 岗位大类 × 渠道")
                    attribution_cells_table = data_table(
                        RESUME_CELL_HEADERS,
                        initial_reports[2],
                        max_height=320,
                        label="分岗位大类与渠道的版本投递计数",
                    )
                    gr.Markdown("#### 投递漏斗阶段")
                    funnel_stage_table = data_table(
                        FUNNEL_STAGE_HEADERS,
                        initial_reports[3],
                        label="各阶段人数与分母",
                    )
                    timing_html = gr.HTML(initial_reports[4])
                    with gr.Row():
                        status_dist_table = data_table(
                            FUNNEL_STATUS_HEADERS,
                            initial_reports[5],
                            label="当前 HR 反应分布",
                        )
                        channel_table = data_table(
                            FUNNEL_CHANNEL_HEADERS,
                            initial_reports[6],
                            max_height=320,
                            label="按渠道的漏斗计数",
                        )
                    disclaimer_html = gr.HTML(initial_reports[7])

            # ----------------------------------------------------------
            # 8. 设置
            # ----------------------------------------------------------
            with gr.Tab("设置"):
                settings_message = gr.HTML("")
                with gr.Accordion("模型配置状态（不含密钥）", open=True):
                    settings_model_status = gr.HTML(_model_status_html(svc))
                    settings_model_refresh_btn = gr.Button(
                        "刷新模型配置状态", variant="secondary"
                    )
                    gr.Markdown(
                        "复用项目根目录 `.env` 的 `LLM_MODEL_ID`、`LLM_API_KEY`、"
                        "`LLM_BASE_URL`、`LLM_TIMEOUT`，由现有 `HelloAgentsLLM` 读取；"
                        "求职复盘的结构化 JSON 调用保底超时 300 秒并关闭 SDK 自动重试，"
                        "普通 Agent 对话仍按 `LLM_TIMEOUT` 生效；"
                        "密钥不会显示在页面、日志或数据库。"
                    )
                with gr.Accordion("跨 JD 统计规则", open=True):
                    settings_threshold = gr.Number(
                        value=svc.get_repeat_missing_threshold(),
                        precision=0,
                        minimum=1,
                        maximum=1000,
                        label="“反复缺”阈值（至少多少份不同 JD 标为暂不具备）",
                    )
                    settings_threshold_btn = gr.Button(
                        "保存阈值", variant="secondary"
                    )
                    gr.Markdown(
                        "跨 JD 总结始终要求同一岗位大类至少 20 条"
                        "“抽取已确认 + 大类已确认且非未分类”的有效记录；"
                        "样本不足时只显示进度，不输出排名或“反复缺”结论。"
                    )
                with gr.Accordion("引擎别名表", open=False):
                    settings_aliases_table = data_table(
                        ALIAS_HEADERS, initial_alias_panel[0]
                    )
                    settings_alias_select = gr.Dropdown(
                        choices=initial_alias_panel[1].get("choices", [])
                        if isinstance(initial_alias_panel[1], dict)
                        else [],
                        value=None,
                        label="选择要删除的别名",
                    )
                    with gr.Row():
                        settings_alias_input = gr.Textbox(
                            label="原始写法 / 别名", placeholder="例如：Unity3D"
                        )
                        settings_alias_normalized = gr.Textbox(
                            label="统一标准名", placeholder="例如：Unity"
                        )
                    with gr.Row():
                        settings_alias_save_btn = gr.Button(
                            "新增 / 更新别名", variant="primary"
                        )
                        settings_alias_delete_btn = gr.Button(
                            "删除所选别名", variant="stop"
                        )
                with gr.Accordion("岗位大类字典", open=False):
                    settings_families_table = data_table(
                        FAMILY_HEADERS, initial_family_panel[0]
                    )
                    settings_family_select = gr.Dropdown(
                        choices=initial_family_choices,
                        value=None,
                        label="选择岗位大类",
                    )
                    settings_family_name = gr.Textbox(label="岗位大类名称")
                    settings_family_desc = gr.Textbox(label="说明")
                    with gr.Row():
                        settings_family_create_btn = gr.Button(
                            "新建岗位大类", variant="primary"
                        )
                        settings_family_update_btn = gr.Button(
                            "保存所选大类修改", variant="secondary"
                        )
                        settings_family_delete_btn = gr.Button(
                            "删除所选大类", variant="stop"
                        )
                    gr.Markdown(
                        "删除岗位大类会将相关投递转回“未分类”并取消大类确认，"
                        "同时删除该大类的能力簇快照；“未分类”为系统保留，不能删除。"
                    )
                with gr.Accordion("HR 状态选项", open=False):
                    settings_status_table = data_table(
                        STATUS_OPTION_HEADERS, initial_status_panel[0]
                    )
                    settings_status_select = gr.Dropdown(
                        choices=initial_status_panel[1].get("choices", [])
                        if isinstance(initial_status_panel[1], dict)
                        else [],
                        value=None,
                        label="选择要删除的自定义状态",
                    )
                    with gr.Row():
                        settings_status_name = gr.Textbox(
                            label="新状态名称", placeholder="例如：笔试邀约"
                        )
                        settings_status_stage = gr.Dropdown(
                            choices=STAGE_CHOICES,
                            value="other",
                            label="所属漏斗阶段",
                        )
                    with gr.Row():
                        settings_status_create_btn = gr.Button(
                            "新增状态选项", variant="primary"
                        )
                        settings_status_delete_btn = gr.Button(
                            "删除所选自定义状态", variant="stop"
                        )
                    gr.Markdown("系统内置状态不能删除；自定义状态可新增或删除。")
                with gr.Accordion("能力簇与确认快照（版本化）", open=False):
                    with gr.Row():
                        settings_cluster_family = gr.Dropdown(
                            choices=initial_cluster_families,
                            value=initial_cluster_family,
                            label="选择岗位大类",
                            scale=4,
                        )
                        settings_cluster_refresh_btn = gr.Button(
                            "刷新能力簇", variant="secondary", scale=1
                        )
                    settings_clusters_table = data_table(
                        CLUSTER_EDITOR_HEADERS,
                        initial_cluster_panel[0],
                        max_height=320,
                    )
                    settings_cluster_select = gr.Dropdown(
                        choices=initial_cluster_panel[1].get("choices", [])
                        if isinstance(initial_cluster_panel[1], dict)
                        else [],
                        value=initial_cluster_panel[1].get("value")
                        if isinstance(initial_cluster_panel[1], dict)
                        else None,
                        label="选择已确认能力簇（用于保存新版本或编辑）",
                    )
                    settings_cluster_name = gr.Textbox(label="能力簇名称")
                    settings_cluster_desc = gr.Textbox(label="能力簇说明")
                    settings_cluster_members = json_box(
                        label="成员快照 JSON（[{\"member_key\":\"...\",\"keywords\":[\"...\"]}]）",
                        value=initial_cluster_panel[4].get("value", "")
                        if isinstance(initial_cluster_panel[4], dict)
                        else DEFAULT_CLUSTER_MEMBERS_TEMPLATE,
                        lines=10,
                        max_lines=24,
                    )
                    with gr.Row():
                        settings_cluster_create_btn = gr.Button(
                            "新建能力簇快照", variant="primary"
                        )
                        settings_cluster_update_btn = gr.Button(
                            "保存为新版本（更新所选）", variant="secondary"
                        )
                    gr.Markdown(
                        "保存已确认能力簇时会归档旧快照并生成 `version + 1` 的新快照；"
                        "统计只使用确认快照，历史计数可按当时版本复现。"
                    )

        # --------------------------------------------------------------
        # 组件输出契约
        # --------------------------------------------------------------
        CONFIRM_COMPONENTS = [
            confirm_header,
            confirm_summary,
            confirm_clauses,
            confirm_identities,
            confirm_skills,
            confirm_groups,
            confirm_signals,
            confirm_noise,
            confirm_raw_jd,
            confirm_json,
            confirm_family,
            confirm_family_checked,
        ]
        APP_OVERVIEW_COMPONENTS = [
            confirm_app,
            list_app,
            self_app,
            interview_app,
            list_table,
        ]
        LIST_COMPONENTS = [
            list_detail,
            delete_impact,
            list_family,
            list_family_checked,
            list_status,
            list_interruption,
            list_message,
            list_company,
            list_title,
            list_date,
            list_channel,
            list_resume,
            list_status_note,
            list_status_time,
            list_note,
        ]
        SELF_COMPONENTS = [
            self_message,
            self_overview,
            self_progress,
            self_groups_table,
            self_group,
            self_group_detail,
            self_signals_table,
            self_timeline_table,
            self_rating,
            self_note,
        ]
        ANALYTICS_COMPONENTS = [
            analytics_message,
            analytics_progress,
            analytics_clusters,
            analytics_repeated,
            analytics_unclustered,
            analytics_summary,
        ]
        ANALYTICS_OUTPUTS = ANALYTICS_COMPONENTS + [analytics_proposals_json]
        INTERVIEW_FORM_COMPONENTS = [
            interview_round,
            interview_round_no,
            interview_round_type,
            interview_round_date,
            interview_interviewer,
            interview_format,
            interview_notes,
            interview_result,
            interview_next_action,
            interview_structured_html,
            interview_structured_json,
        ]
        INTERVIEW_OUTPUTS = [interview_message] + INTERVIEW_FORM_COMPONENTS
        INTERVIEW_ROUND_LOAD_OUTPUTS = [interview_message] + INTERVIEW_FORM_COMPONENTS[1:]
        INTERVIEW_ANALYTICS_OUTPUTS = [
            interview_analytics_message,
            interview_stats,
            interview_topic_table,
            interview_weak_table,
            interview_coverage_table,
            interview_family_table,
            interview_disclaimer,
        ]
        REPORTS_OUTPUTS = [
            reports_message,
            version_overview_table,
            attribution_cells_table,
            funnel_stage_table,
            timing_html,
            status_dist_table,
            channel_table,
            disclaimer_html,
        ]
        VERSION_FIELD_OUTPUTS = [
            version_label,
            version_family,
            version_highlights,
            version_note,
        ]
        VERSION_ACTION_OUTPUTS = [
            version_message,
            version_select,
            version_table,
            add_resume,
            list_resume,
            *REPORTS_OUTPUTS,
        ]
        ALIAS_OUTPUTS = [
            settings_message,
            settings_aliases_table,
            settings_alias_select,
            settings_alias_input,
            settings_alias_normalized,
        ]
        ALIAS_DELETE_OUTPUTS = [
            settings_message,
            settings_aliases_table,
            settings_alias_select,
        ]
        FAMILY_OUTPUTS = [
            settings_message,
            settings_families_table,
            settings_family_select,
            add_family,
            confirm_family,
            list_family,
            analytics_family,
            settings_cluster_family,
            version_family,
        ]
        STATUS_OUTPUTS = [
            settings_message,
            settings_status_table,
            settings_status_select,
            add_status,
            list_status,
        ]
        CLUSTER_PANEL_COMPONENTS = [
            settings_clusters_table,
            settings_cluster_select,
            settings_cluster_name,
            settings_cluster_desc,
            settings_cluster_members,
        ]
        CLUSTER_ACTION_OUTPUTS = [settings_message, *CLUSTER_PANEL_COMPONENTS]

        # --------------------------------------------------------------
        # 事件绑定（回调只做输入中转，全部业务委托给 job_service）
        # --------------------------------------------------------------
        def refresh_app_overview():
            return _app_overview_tuple(current_service())

        def refresh_app_overview_clear_list():
            return _app_overview_tuple(current_service(), list_value=None)

        def refresh_interview_analytics_cb():
            return refresh_interview_analytics(current_service())

        def refresh_cluster_panel_cb(family_id: Any):
            return _cluster_panel(current_service(), family_id)

        def add_only_cb(
            company,
            title,
            raw_jd,
            applied_date,
            channel,
            current_hr_status,
            resume_version_id,
            job_family_id,
            family_confirmed,
        ):
            return submit_application_only(
                current_service(),
                company=company,
                job_title=title,
                raw_jd=raw_jd,
                applied_date=applied_date,
                channel=channel,
                current_hr_status=current_hr_status,
                resume_version_id=resume_version_id,
                job_family_id=job_family_id,
                family_confirmed=family_confirmed,
            )

        def add_analyze_cb(
            company,
            title,
            raw_jd,
            applied_date,
            channel,
            current_hr_status,
            resume_version_id,
            job_family_id,
            family_confirmed,
        ):
            yield from submit_application_and_analyze(
                current_service(),
                company=company,
                job_title=title,
                raw_jd=raw_jd,
                applied_date=applied_date,
                channel=channel,
                current_hr_status=current_hr_status,
                resume_version_id=resume_version_id,
                job_family_id=job_family_id,
                family_confirmed=family_confirmed,
            )

        def clear_add_form():
            return (
                gr.update(value=""),
                gr.update(value=""),
                gr.update(value=today_shanghai()),
                gr.update(value="BOSS直聘"),
                gr.update(value="已投递"),
                gr.update(value=""),
                gr.update(value=""),
                gr.update(value=False),
                gr.update(value=""),
                "",
            )

        def on_confirm_select(app_id):
            return _confirm_load(current_service(), _int_or_none(app_id))

        def confirm_save_cb(app_id, json_text, family_id, checked):
            return confirm_save_extraction(
                current_service(),
                _int_or_none(app_id),
                json_text,
                family_id,
                bool(checked),
            )

        def confirm_reanalyze_cb(app_id):
            yield from confirm_reanalyze_application(
                current_service(), _int_or_none(app_id)
            )

        def confirm_commit_cb(app_id, family_id, checked):
            return confirm_save_application(
                current_service(),
                _int_or_none(app_id),
                family_id,
                bool(checked),
            )

        def on_list_select(app_id):
            return list_load_application(current_service(), _int_or_none(app_id))

        def list_family_cb(app_id, family_id, checked):
            return list_save_family(
                current_service(),
                _int_or_none(app_id),
                family_id,
                bool(checked),
            )

        def list_status_cb(app_id, status, note, happened_at):
            return list_add_status_event(
                current_service(),
                _int_or_none(app_id),
                status,
                note,
                happened_at,
            )

        def list_note_cb(app_id, note):
            return list_add_note_event(
                current_service(), _int_or_none(app_id), note
            )

        def list_interruption_cb(app_id, reason):
            return list_save_interruption(
                current_service(), _int_or_none(app_id), reason
            )

        def list_meta_cb(app_id, company, title, date, channel, resume_id):
            return list_save_metadata(
                current_service(),
                _int_or_none(app_id),
                company,
                title,
                date,
                channel,
                resume_id,
            )

        def list_delete_cb(app_id, confirmed):
            state = list_delete_application(
                current_service(), _int_or_none(app_id), bool(confirmed)
            )
            return state + (gr.update(value=False),)

        def self_load_cb(app_id):
            return self_load(current_service(), _int_or_none(app_id))

        def self_group_cb(app_id, group_id):
            return self_select_group(
                current_service(), _int_or_none(app_id), _int_or_none(group_id)
            )

        def self_save_cb(app_id, group_id, rating, note):
            return self_save_assessment(
                current_service(),
                _int_or_none(app_id),
                _int_or_none(group_id),
                rating,
                note,
            )

        def self_quick_cb(rating_key: str):
            def handler(app_id, group_id, note):
                return self_save_assessment(
                    current_service(),
                    _int_or_none(app_id),
                    _int_or_none(group_id),
                    rating_key,
                    note,
                )

            return handler

        def analytics_load_cb(family_id):
            return load_analytics_state(
                current_service(), _int_or_none(family_id)
            )

        def analytics_summary_cb(family_id):
            yield from generate_analytics_summary(
                current_service(), _int_or_none(family_id)
            )

        def analytics_proposals_cb(family_id):
            yield from generate_analytics_proposals(
                current_service(), _int_or_none(family_id)
            )

        def analytics_apply_cb(family_id, proposals_json):
            return apply_analytics_proposals(
                current_service(),
                _int_or_none(family_id),
                proposals_json,
            )

        def interview_app_cb(app_id):
            return interview_load_app(
                current_service(), _int_or_none(app_id)
            )

        def interview_round_cb(round_id):
            return interview_load_round(
                current_service(), _int_or_none(round_id)
            )

        def interview_add_cb(
            app_id,
            round_no,
            round_type,
            round_date,
            interviewer_type,
            interview_format,
            notes,
            result,
            next_action,
        ):
            return interview_add_round(
                current_service(),
                _int_or_none(app_id),
                round_no,
                round_type,
                round_date,
                interviewer_type,
                interview_format,
                notes,
                result,
                next_action,
            )

        def interview_save_cb(
            app_id,
            round_id,
            round_no,
            round_type,
            round_date,
            interviewer_type,
            interview_format,
            notes,
            result,
            next_action,
        ):
            return interview_update_round(
                current_service(),
                _int_or_none(app_id),
                _int_or_none(round_id),
                round_no,
                round_type,
                round_date,
                interviewer_type,
                interview_format,
                notes,
                result,
                next_action,
            )

        def interview_delete_cb(app_id, round_id):
            return interview_delete_round(
                current_service(), _int_or_none(app_id), _int_or_none(round_id)
            )

        def interview_extract_cb(
            app_id,
            round_id,
            round_no,
            round_type,
            round_date,
            interviewer_type,
            interview_format,
            notes,
            result,
            next_action,
        ):
            yield from interview_extract_round(
                current_service(),
                _int_or_none(app_id),
                _int_or_none(round_id),
                round_no,
                round_type,
                round_date,
                interviewer_type,
                interview_format,
                notes,
                result,
                next_action,
            )

        def interview_save_structured_cb(app_id, round_id, structured_json):
            return interview_save_structured(
                current_service(),
                _int_or_none(app_id),
                _int_or_none(round_id),
                structured_json,
            )

        def version_select_cb(version_id):
            return version_select_load(
                current_service(), _int_or_none(version_id)
            )

        def version_create_cb(label, family_id, highlights, note):
            return version_create(
                current_service(), label, family_id, highlights, note
            )

        def version_update_cb(version_id, label, family_id, highlights, note):
            return version_update(
                current_service(),
                _int_or_none(version_id),
                label,
                family_id,
                highlights,
                note,
            )

        def version_delete_cb(version_id):
            return version_delete(current_service(), _int_or_none(version_id))

        def reports_refresh_cb():
            return load_reports_outputs(
                current_service(),
                _success_html("已刷新漏斗、环节耗时、渠道与版本归因统计。"),
            )

        def alias_save_cb(alias, normalized):
            return alias_save(current_service(), alias, normalized)

        def alias_delete_cb(alias_id):
            return alias_delete(current_service(), _int_or_none(alias_id))

        def family_create_cb(name, description):
            return family_create(current_service(), name, description)

        def family_update_cb(family_id, name, description):
            return family_update(
                current_service(), _int_or_none(family_id), name, description
            )

        def family_delete_cb(family_id):
            return family_delete(current_service(), _int_or_none(family_id))

        def family_select_cb(family_id):
            return family_select_load(
                current_service(), _int_or_none(family_id)
            )

        def status_create_cb(name, stage):
            return status_create(current_service(), name, stage)

        def status_delete_cb(option_id):
            return status_delete(current_service(), _int_or_none(option_id))

        def cluster_create_cb(family_id, name, description, members_json):
            return cluster_save(
                current_service(),
                _int_or_none(family_id),
                None,
                name,
                description,
                members_json,
            )

        def cluster_select_cb(family_id, cluster_id):
            return cluster_select_load(
                current_service(), _int_or_none(family_id), _int_or_none(cluster_id)
            )

        def cluster_family_cb(family_id):
            return _cluster_panel(current_service(), family_id)

        def cluster_refresh_cb(family_id):
            return _cluster_panel(current_service(), family_id)

        def cluster_update_cb(
            family_id, cluster_id, name, description, members_json
        ):
            if _int_or_none(cluster_id) is None:
                return (
                    _message(
                        "请先选择一个已确认能力簇，再保存为新版本；如需新建请使用“新建能力簇快照”。",
                        kind="warning",
                    ),
                ) + _update_count(5)
            return cluster_save(
                current_service(),
                _int_or_none(family_id),
                _int_or_none(cluster_id),
                name,
                description,
                members_json,
            )

        def threshold_cb(value):
            return threshold_save(current_service(), value)

        def model_refresh_cb():
            return _model_status_html(current_service())

        # 新增投递
        add_inputs = [
            add_company,
            add_title,
            add_raw_jd,
            add_date,
            add_channel,
            add_status,
            add_resume,
            add_family,
            add_family_checked,
        ]
        add_outputs = [add_message] + APP_OVERVIEW_COMPONENTS
        add_analyze_btn.click(
            add_analyze_cb,
            inputs=add_inputs,
            outputs=add_outputs,
            concurrency_limit=4,
        ).then(
            on_confirm_select,
            inputs=[confirm_app],
            outputs=CONFIRM_COMPONENTS,
        )
        add_only_btn.click(
            add_only_cb,
            inputs=add_inputs,
            outputs=add_outputs,
            concurrency_limit=4,
        ).then(
            on_confirm_select,
            inputs=[confirm_app],
            outputs=CONFIRM_COMPONENTS,
        )
        add_clear_btn.click(
            clear_add_form,
            inputs=None,
            outputs=[
                add_company,
                add_title,
                add_date,
                add_channel,
                add_status,
                add_resume,
                add_family,
                add_family_checked,
                add_raw_jd,
                add_message,
            ],
            queue=False,
        )

        # 抽取确认
        confirm_app.change(
            on_confirm_select,
            inputs=[confirm_app],
            outputs=CONFIRM_COMPONENTS,
            concurrency_limit=8,
        )
        confirm_save_btn.click(
            confirm_save_cb,
            inputs=[
                confirm_app,
                confirm_json,
                confirm_family,
                confirm_family_checked,
            ],
            outputs=CONFIRM_COMPONENTS,
            concurrency_limit=4,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        confirm_reanalyze_btn.click(
            confirm_reanalyze_cb,
            inputs=[confirm_app],
            outputs=CONFIRM_COMPONENTS,
            concurrency_limit=2,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        confirm_confirm_btn.click(
            confirm_commit_cb,
            inputs=[confirm_app, confirm_family, confirm_family_checked],
            outputs=CONFIRM_COMPONENTS,
            concurrency_limit=4,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        confirm_revert_btn.click(
            on_confirm_select,
            inputs=[confirm_app],
            outputs=CONFIRM_COMPONENTS,
            queue=False,
        )

        # 投递列表
        list_refresh_btn.click(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
            queue=False,
        )
        list_app.change(
            on_list_select,
            inputs=[list_app],
            outputs=LIST_COMPONENTS,
            concurrency_limit=8,
        )
        list_save_family_btn.click(
            list_family_cb,
            inputs=[list_app, list_family, list_family_checked],
            outputs=LIST_COMPONENTS,
            concurrency_limit=4,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        list_add_status_btn.click(
            list_status_cb,
            inputs=[list_app, list_status, list_status_note, list_status_time],
            outputs=LIST_COMPONENTS,
            concurrency_limit=4,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        list_add_note_btn.click(
            list_note_cb,
            inputs=[list_app, list_note],
            outputs=LIST_COMPONENTS,
            concurrency_limit=4,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        list_save_interruption_btn.click(
            list_interruption_cb,
            inputs=[list_app, list_interruption],
            outputs=LIST_COMPONENTS,
            concurrency_limit=4,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        list_save_meta_btn.click(
            list_meta_cb,
            inputs=[
                list_app,
                list_company,
                list_title,
                list_date,
                list_channel,
                list_resume,
            ],
            outputs=LIST_COMPONENTS,
            concurrency_limit=4,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        list_delete_btn.click(
            list_delete_cb,
            inputs=[list_app, list_delete_confirm],
            outputs=LIST_COMPONENTS + [list_delete_confirm],
            concurrency_limit=4,
        ).then(
            refresh_app_overview_clear_list,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )

        # 自评
        self_app.change(
            self_load_cb,
            inputs=[self_app],
            outputs=SELF_COMPONENTS,
            concurrency_limit=8,
        )
        self_refresh_btn.click(
            self_load_cb,
            inputs=[self_app],
            outputs=SELF_COMPONENTS,
            queue=False,
        )
        self_group.change(
            self_group_cb,
            inputs=[self_app, self_group],
            outputs=[
                self_message,
                self_group_detail,
                self_rating,
                self_note,
            ],
            queue=False,
        )
        self_save_btn.click(
            self_save_cb,
            inputs=[self_app, self_group, self_rating, self_note],
            outputs=SELF_COMPONENTS,
            concurrency_limit=4,
        ).then(
            refresh_app_overview,
            inputs=None,
            outputs=APP_OVERVIEW_COMPONENTS,
        )
        for quick_button, rating_key in (
            (self_have_btn, "have_evidence"),
            (self_uncertain_btn, "uncertain"),
            (self_missing_btn, "missing"),
            (self_unrated_btn, "unrated"),
        ):
            quick_button.click(
                self_quick_cb(rating_key),
                inputs=[self_app, self_group, self_note],
                outputs=SELF_COMPONENTS,
                concurrency_limit=4,
            ).then(
                refresh_app_overview,
                inputs=None,
                outputs=APP_OVERVIEW_COMPONENTS,
            )

        # 归类分析
        analytics_family.change(
            analytics_load_cb,
            inputs=[analytics_family],
            outputs=ANALYTICS_OUTPUTS,
            concurrency_limit=8,
        )
        analytics_refresh_btn.click(
            analytics_load_cb,
            inputs=[analytics_family],
            outputs=ANALYTICS_OUTPUTS,
            queue=False,
        )
        analytics_summary_btn.click(
            analytics_summary_cb,
            inputs=[analytics_family],
            outputs=ANALYTICS_COMPONENTS,
            concurrency_limit=2,
        )
        analytics_propose_btn.click(
            analytics_proposals_cb,
            inputs=[analytics_family],
            outputs=[analytics_message, analytics_proposals_json],
            concurrency_limit=2,
        )
        analytics_apply_proposals_btn.click(
            analytics_apply_cb,
            inputs=[analytics_family, analytics_proposals_json],
            outputs=ANALYTICS_OUTPUTS,
            concurrency_limit=2,
        ).then(
            refresh_cluster_panel_cb,
            inputs=[settings_cluster_family],
            outputs=CLUSTER_PANEL_COMPONENTS,
        )

        # 面试复盘
        interview_app.change(
            interview_app_cb,
            inputs=[interview_app],
            outputs=INTERVIEW_OUTPUTS,
            concurrency_limit=8,
        ).then(
            refresh_interview_analytics_cb,
            inputs=None,
            outputs=INTERVIEW_ANALYTICS_OUTPUTS,
        )
        interview_round.change(
            interview_round_cb,
            inputs=[interview_round],
            outputs=INTERVIEW_ROUND_LOAD_OUTPUTS,
            concurrency_limit=8,
        )
        interview_new_btn.click(
            interview_new_form,
            inputs=None,
            outputs=INTERVIEW_OUTPUTS,
            queue=False,
        )
        interview_form_inputs = [
            interview_app,
            interview_round_no,
            interview_round_type,
            interview_round_date,
            interview_interviewer,
            interview_format,
            interview_notes,
            interview_result,
            interview_next_action,
        ]
        interview_add_btn.click(
            interview_add_cb,
            inputs=interview_form_inputs,
            outputs=INTERVIEW_OUTPUTS,
            concurrency_limit=4,
        ).then(
            refresh_interview_analytics_cb,
            inputs=None,
            outputs=INTERVIEW_ANALYTICS_OUTPUTS,
        )
        interview_save_btn.click(
            interview_save_cb,
            inputs=[interview_app, interview_round, *interview_form_inputs[1:]],
            outputs=INTERVIEW_OUTPUTS,
            concurrency_limit=4,
        ).then(
            refresh_interview_analytics_cb,
            inputs=None,
            outputs=INTERVIEW_ANALYTICS_OUTPUTS,
        )
        interview_delete_btn.click(
            interview_delete_cb,
            inputs=[interview_app, interview_round],
            outputs=INTERVIEW_OUTPUTS,
            concurrency_limit=4,
        ).then(
            refresh_interview_analytics_cb,
            inputs=None,
            outputs=INTERVIEW_ANALYTICS_OUTPUTS,
        )
        interview_extract_btn.click(
            interview_extract_cb,
            inputs=[interview_app, interview_round, *interview_form_inputs[1:]],
            outputs=INTERVIEW_OUTPUTS,
            concurrency_limit=2,
        ).then(
            refresh_interview_analytics_cb,
            inputs=None,
            outputs=INTERVIEW_ANALYTICS_OUTPUTS,
        )
        interview_save_structured_btn.click(
            interview_save_structured_cb,
            inputs=[interview_app, interview_round, interview_structured_json],
            outputs=INTERVIEW_OUTPUTS,
            concurrency_limit=4,
        ).then(
            refresh_interview_analytics_cb,
            inputs=None,
            outputs=INTERVIEW_ANALYTICS_OUTPUTS,
        )
        interview_analytics_refresh_btn.click(
            refresh_interview_analytics_cb,
            inputs=None,
            outputs=INTERVIEW_ANALYTICS_OUTPUTS,
            queue=False,
        )

        # 简历版本与漏斗
        version_select.change(
            version_select_cb,
            inputs=[version_select],
            outputs=[version_message, *VERSION_FIELD_OUTPUTS],
            queue=False,
        )
        version_new_btn.click(
            version_new_form,
            inputs=None,
            outputs=[version_message, *VERSION_FIELD_OUTPUTS],
            queue=False,
        )
        version_create_btn.click(
            version_create_cb,
            inputs=VERSION_FIELD_OUTPUTS,
            outputs=VERSION_ACTION_OUTPUTS,
            concurrency_limit=4,
        )
        version_update_btn.click(
            version_update_cb,
            inputs=[version_select, *VERSION_FIELD_OUTPUTS],
            outputs=VERSION_ACTION_OUTPUTS,
            concurrency_limit=4,
        )
        version_delete_btn.click(
            version_delete_cb,
            inputs=[version_select],
            outputs=VERSION_ACTION_OUTPUTS + VERSION_FIELD_OUTPUTS,
            concurrency_limit=4,
        )
        reports_refresh_btn.click(
            reports_refresh_cb,
            inputs=None,
            outputs=REPORTS_OUTPUTS,
            queue=False,
        )

        # 设置
        settings_model_refresh_btn.click(
            model_refresh_cb,
            inputs=None,
            outputs=[settings_model_status],
            queue=False,
        )
        settings_threshold_btn.click(
            threshold_cb,
            inputs=[settings_threshold],
            outputs=[settings_message, settings_threshold],
            queue=False,
        )
        settings_alias_save_btn.click(
            alias_save_cb,
            inputs=[settings_alias_input, settings_alias_normalized],
            outputs=ALIAS_OUTPUTS,
            concurrency_limit=4,
        )
        settings_alias_delete_btn.click(
            alias_delete_cb,
            inputs=[settings_alias_select],
            outputs=ALIAS_DELETE_OUTPUTS,
            concurrency_limit=4,
        )
        settings_family_select.change(
            family_select_cb,
            inputs=[settings_family_select],
            outputs=[
                settings_message,
                settings_family_name,
                settings_family_desc,
            ],
            queue=False,
        )
        settings_family_create_btn.click(
            family_create_cb,
            inputs=[settings_family_name, settings_family_desc],
            outputs=FAMILY_OUTPUTS,
            concurrency_limit=4,
        ).then(
            cluster_refresh_cb,
            inputs=[settings_cluster_family],
            outputs=CLUSTER_PANEL_COMPONENTS,
        )
        settings_family_update_btn.click(
            family_update_cb,
            inputs=[
                settings_family_select,
                settings_family_name,
                settings_family_desc,
            ],
            outputs=FAMILY_OUTPUTS,
            concurrency_limit=4,
        ).then(
            cluster_refresh_cb,
            inputs=[settings_cluster_family],
            outputs=CLUSTER_PANEL_COMPONENTS,
        )
        settings_family_delete_btn.click(
            family_delete_cb,
            inputs=[settings_family_select],
            outputs=FAMILY_OUTPUTS,
            concurrency_limit=4,
        ).then(
            cluster_refresh_cb,
            inputs=[settings_cluster_family],
            outputs=CLUSTER_PANEL_COMPONENTS,
        )
        settings_status_create_btn.click(
            status_create_cb,
            inputs=[settings_status_name, settings_status_stage],
            outputs=STATUS_OUTPUTS,
            concurrency_limit=4,
        )
        settings_status_delete_btn.click(
            status_delete_cb,
            inputs=[settings_status_select],
            outputs=STATUS_OUTPUTS,
            concurrency_limit=4,
        )
        settings_cluster_family.change(
            cluster_family_cb,
            inputs=[settings_cluster_family],
            outputs=CLUSTER_PANEL_COMPONENTS,
            queue=False,
        )
        settings_cluster_refresh_btn.click(
            cluster_refresh_cb,
            inputs=[settings_cluster_family],
            outputs=CLUSTER_PANEL_COMPONENTS,
            queue=False,
        )
        settings_cluster_select.change(
            cluster_select_cb,
            inputs=[settings_cluster_family, settings_cluster_select],
            outputs=[
                settings_message,
                settings_cluster_name,
                settings_cluster_desc,
                settings_cluster_members,
            ],
            queue=False,
        )
        settings_cluster_create_btn.click(
            cluster_create_cb,
            inputs=[
                settings_cluster_family,
                settings_cluster_name,
                settings_cluster_desc,
                settings_cluster_members,
            ],
            outputs=CLUSTER_ACTION_OUTPUTS,
            concurrency_limit=4,
        )
        settings_cluster_update_btn.click(
            cluster_update_cb,
            inputs=[
                settings_cluster_family,
                settings_cluster_select,
                settings_cluster_name,
                settings_cluster_desc,
                settings_cluster_members,
            ],
            outputs=CLUSTER_ACTION_OUTPUTS,
            concurrency_limit=4,
        )
