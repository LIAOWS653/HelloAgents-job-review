"""求职复盘模块的确定性 Python 硬规则。"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from job_models import (
    CATEGORIES,
    DEFAULT_CLUSTERS,
    DISPOSITIONS,
    IDENTITY_FIELDS,
    ClauseSegment,
    PriorityDecision,
    ValidationError,
)

KNOWN_HEADINGS = {
    "岗位职责",
    "职位描述",
    "工作职责",
    "工作内容",
    "岗位描述",
    "任职要求",
    "岗位要求",
    "任职资格",
    "任职条件",
    "我们希望你",
    "希望你具备",
    "加分项",
    "优先条件",
    "优先考虑条件",
    "福利待遇",
    "薪资福利",
    "公司介绍",
    "关于我们",
    "团队介绍",
    "招聘流程",
    "其他要求",
    "其他说明",
    "公司福利",
    "公司简介",
    "联系方式",
}
BONUS_HEADING_PATTERN = re.compile(r"(加分项|优先条件|优先考虑条件)")
HEADING_HINT_PATTERN = re.compile(
    r"(职责|要求|资格|条件|加分|优先|福利|介绍|简介|流程|关于|说明|待遇|环境)"
)
NOISE_SECTION_PATTERN = re.compile(
    r"(福利|薪资福利|公司介绍|关于我们|团队介绍|招聘流程|办公环境|企业文化|联系方式|法律声明)"
)
WORK_ORDER_AFTER_YOUXIAN = re.compile(
    r"^(处理|保证|保障|响应|安排|上线|发布|解决|排查|修复|满足|支持|推进|交付|执行|跟进|关注|沟通|协调|提升|优化)"
)
BONUS_MARKERS = ("优先考虑", "加分项", "优先", "加分", "者佳")
ANY_WORDS_PATTERN = re.compile(r"(或者|或|任选|之一|其一|任一)")
BULLET_PATTERN = re.compile(
    r"^(?:(\d{1,3})(?:[、．)）]|\.(?!\d))|[（(](\d{1,3})[)）]|([a-zA-Z])[.)、]|([-*•·]))\s*"
)

SKILL_CANONICAL_ALIASES = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "csharp": "C#",
    "c#": "C#",
    ".net": ".NET",
    "cpp": "C++",
    "c++": "C++",
    "golang": "Go",
    "unity3d": "Unity",
    "u3d": "Unity",
    "unity": "Unity",
    "cocos": "Cocos",
    "cocos creator": "Cocos",
    "cocos2d-x": "Cocos",
    "cocos2d": "Cocos",
    "egret": "Egret",
    "白鹭引擎": "Egret",
    "白鹭": "Egret",
    "layaair": "Laya",
    "laya": "Laya",
    "unreal engine": "UE",
    "unreal": "UE",
    "ue4": "UE",
    "ue5": "UE",
    "虚幻引擎": "UE",
    "虚幻": "UE",
}

PLANNING_ALIAS_GROUPS = (
    ("系统策划", ("系统策划", "系统设计", "玩法系统")),
    ("数值策划", ("数值策划", "数值设计", "数值建模", "经济数值", "数值平衡")),
    ("关卡策划", ("关卡策划", "关卡设计", "关卡搭建")),
    ("战斗策划", ("战斗策划", "战斗设计", "战斗系统", "技能设计")),
    ("文案策划", ("文案策划", "剧情策划", "叙事策划", "文案写作", "剧情设计", "世界观")),
    ("活动策划", ("活动策划", "活动设计")),
)


def normalize_heading_text(value: str) -> str:
    return re.sub(r"\s+", "", value.strip().strip("【】[]"))


def trim_span(raw: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and raw[start].isspace():
        start += 1
    while end > start and raw[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def extract_bullet_prefix(value: str) -> tuple[str, int] | None:
    match = BULLET_PATTERN.match(value)
    if not match:
        return None
    consumed = len(match.group(0))
    if consumed >= len(value):
        return ("", consumed)
    item_no = next((group for group in match.groups() if group), "")
    return (item_no, consumed)


def segment_job_description(raw_jd: str) -> list[ClauseSegment]:
    """按标题、列表编号、分号和句号切分原文，并保存精确字符偏移。"""
    if not isinstance(raw_jd, str) or not raw_jd.strip():
        raise ValidationError("原始 JD 不能为空。")

    clauses: list[ClauseSegment] = []
    current_section = "岗位信息"
    current_bonus_section = False
    line_start = 0

    def emit_piece(
        piece_start: int,
        piece_end: int,
        item_no: str,
        section: str,
        bonus_section: bool,
        strip_bullet: bool = True,
    ) -> None:
        bounds = trim_span(raw_jd, piece_start, piece_end)
        if not bounds:
            return
        start, end = bounds
        if strip_bullet:
            bullet = extract_bullet_prefix(raw_jd[start:end])
            if bullet:
                bullet_no, consumed = bullet
                item_no = bullet_no or item_no
                start += consumed
                after = trim_span(raw_jd, start, end)
                if not after:
                    return
                start, end = after
        raw_text = raw_jd[start:end]
        if not raw_text:
            return
        clause_key = f"c{len(clauses) + 1:03d}"
        clauses.append(
            ClauseSegment(
                clause_key=clause_key,
                section=section,
                item_no=item_no,
                raw_text=raw_text,
                start_offset=start,
                end_offset=end,
                bonus_section=bonus_section,
            )
        )

    def emit_content(line_content_start: int, line_content_end: int) -> None:
        base = trim_span(raw_jd, line_content_start, line_content_end)
        if not base:
            return
        content_start, content_end = base
        item_no = ""
        bullet = extract_bullet_prefix(raw_jd[content_start:content_end])
        if bullet:
            bullet_no, consumed = bullet
            item_no = bullet_no
            content_start += consumed
            after = trim_span(raw_jd, content_start, content_end)
            if not after:
                return
            content_start, content_end = after

        piece_start = content_start
        cursor = content_start
        while cursor < content_end:
            char = raw_jd[cursor]
            is_boundary = char in "；;。"
            if char == "." and (
                cursor + 1 == content_end or raw_jd[cursor + 1].isspace()
            ):
                is_boundary = True
            if is_boundary:
                emit_piece(
                    piece_start,
                    cursor + 1,
                    item_no,
                    current_section,
                    current_bonus_section,
                )
                piece_start = cursor + 1
            cursor += 1
        if piece_start < content_end:
            emit_piece(
                piece_start,
                content_end,
                item_no,
                current_section,
                current_bonus_section,
            )

    while line_start <= len(raw_jd):
        line_end = raw_jd.find("\n", line_start)
        if line_end == -1:
            line_end = len(raw_jd)
        content_end = line_end
        if content_end > line_start and raw_jd[content_end - 1] == "\r":
            content_end -= 1
        bounds = trim_span(raw_jd, line_start, content_end)
        if bounds:
            line_content_start, line_content_end = bounds
            line_text = raw_jd[line_content_start:line_content_end]
            heading_name: str | None = None
            remainder_start = line_content_end
            colon_match = re.match(r"^([^：:]{1,30})[：:]\s*(.*)$", line_text)
            if colon_match:
                candidate = normalize_heading_text(colon_match.group(1))
                if KNOWN_HEADINGS.intersection({candidate}) or (
                    len(candidate) <= 20 and HEADING_HINT_PATTERN.search(candidate)
                ):
                    heading_name = candidate
                    remainder = colon_match.group(2)
                    if remainder:
                        remainder_start = line_content_end - len(remainder)
            else:
                candidate = normalize_heading_text(line_text)
                looks_like_bullet = extract_bullet_prefix(line_text) is not None
                looks_like_sentence = bool(re.search(r"[，,；;。.!?？]", candidate))
                if (
                    not looks_like_bullet
                    and not looks_like_sentence
                    and (
                        candidate in KNOWN_HEADINGS
                        or (
                            len(candidate) <= 16
                            and HEADING_HINT_PATTERN.search(candidate)
                        )
                    )
                ):
                    heading_name = candidate

            if heading_name:
                current_section = heading_name
                current_bonus_section = bool(
                    BONUS_HEADING_PATTERN.search(heading_name)
                )
                if remainder_start < line_content_end:
                    emit_content(remainder_start, line_content_end)
            else:
                emit_content(line_content_start, line_content_end)

        if line_end == len(raw_jd):
            break
        line_start = line_end + 1

    if not clauses:
        raise ValidationError("没有从原始 JD 中切分出可处理的内容片段。")
    return clauses


def _meaningful_before(text: str, marker_index: int) -> str:
    return re.sub(r"[者、，,：:\-—\s]", "", text[:marker_index])


def _clean_after(text: str, marker_end: int) -> str:
    return re.sub(r"^[：:\s]+", "", text[marker_end:]).strip()


def _marker_decision(
    text: str, marker: str, marker_index: int, bonus_section: bool
) -> tuple[bool, str]:
    if bonus_section:
        return True, "位于加分项/优先条件章节，判为加分"

    after = _clean_after(text, marker_index + len(marker))
    before = _meaningful_before(text, marker_index)

    if marker == "优先":
        if after.startswith(("级", "权")):
            return False, "「优先」属于优先级/优先权语义，不判为加分"
        if WORK_ORDER_AFTER_YOUXIAN.match(after):
            return False, "「优先」修饰工作次序或动作，不判为加分"
        near_before = text[:marker_index].rstrip()
        if re.search(r"(不|无需|不必|非)优先$", near_before):
            return False, "「优先」前存在否定词，按保守规则判为必选"

    if marker in ("加分", "加分项"):
        if len(before) >= 2 or len(after) >= 2:
            return True, f"命中加分表达「{marker}」且附着于要求内容"
        return False, "加分词缺少明确附着对象，按保守规则判为必选"

    if marker == "者佳":
        if before:
            return True, "命中「者佳」且附着于要求内容"
        return False, "「者佳」缺少明确对象，按保守规则判为必选"

    if marker == "优先考虑":
        if before or len(after) >= 2:
            return True, "命中「优先考虑」且附着于明确条件"
        return False, "「优先考虑」缺少附着对象，按保守规则判为必选"

    if before and len(after) <= 6:
        return True, "「优先」位于要求片段末尾并附着于具体条件"
    return False, "「优先」附着关系不明确，按保守规则判为必选"


def evaluate_priority(
    evidence_text: str, *, bonus_section: bool = False
) -> PriorityDecision:
    """按闭合词表与附着规则判定必选/加分，冲突或不确定时默认必选。"""
    text = (evidence_text or "").strip()
    if bonus_section:
        marker = next((item for item in BONUS_MARKERS if item in text), "")
        return PriorityDecision(
            priority="bonus",
            marker=marker,
            reason="位于加分项/优先条件章节，判为加分",
        )

    found: list[tuple[int, str]] = []
    covered: list[tuple[int, int]] = []
    for marker in BONUS_MARKERS:
        for match in re.finditer(re.escape(marker), text):
            start, end = match.span()
            if any(start < right and end > left for left, right in covered):
                continue
            covered.append((start, end))
            found.append((start, marker))
    found.sort(key=lambda item: (item[0], -len(item[1])))

    if not found:
        return PriorityDecision(
            priority="required",
            marker="",
            reason="未命中有效加分表达，按保守规则判为必选",
        )

    decisions = [
        (marker, *_marker_decision(text, marker, index, bonus_section))
        for index, marker in found
    ]
    bonus_decisions = [item for item in decisions if item[1]]
    if bonus_decisions and len(bonus_decisions) == len(decisions):
        marker, _, reason = bonus_decisions[0]
        return PriorityDecision("bonus", marker, reason)
    if bonus_decisions and len(bonus_decisions) != len(decisions):
        return PriorityDecision(
            "required",
            bonus_decisions[0][0],
            "片段内加分标记存在规则冲突，按保守规则判为必选",
        )
    marker, _, reason = decisions[0]
    return PriorityDecision("required", marker, reason)


def _engine_alias_pattern(alias: str) -> re.Pattern[str]:
    trimmed = alias.strip()
    escaped = re.escape(trimmed).replace(r"\ ", r"\s+")
    first = trimmed[0] if trimmed else ""
    last = trimmed[-1] if trimmed else ""
    prefix = r"(?<![A-Za-z0-9])" if re.match(r"[A-Za-z0-9]", first) else ""
    suffix = r"(?![A-Za-z0-9])" if re.match(r"[A-Za-z0-9]", last) else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def find_engine_mentions(
    text: str,
    aliases: Sequence[dict[str, str]],
    *,
    base_offset: int = 0,
) -> list[dict[str, Any]]:
    sorted_aliases = sorted(
        (item for item in aliases if str(item.get("alias", "")).strip()),
        key=lambda item: len(str(item.get("alias", ""))),
        reverse=True,
    )
    covered: list[tuple[int, int]] = []
    mentions: list[dict[str, Any]] = []
    for alias in sorted_aliases:
        pattern = _engine_alias_pattern(str(alias["alias"]))
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < right and end > left for left, right in covered):
                continue
            covered.append((start, end))
            mentions.append(
                {
                    "raw_value": match.group(0),
                    "normalized_value": str(alias["normalized"]).strip(),
                    "evidence_text": match.group(0),
                    "start_offset": base_offset + start,
                    "end_offset": base_offset + end,
                }
            )
    return sorted(mentions, key=lambda item: item["start_offset"])


def normalize_skill_name(raw_name: str, aliases: Sequence[dict[str, str]]) -> str:
    cleaned = re.sub(r"\s+", " ", (raw_name or "").strip())
    if not cleaned:
        return ""
    direct = SKILL_CANONICAL_ALIASES.get(cleaned.lower())
    if direct:
        return direct
    mentions = find_engine_mentions(cleaned, aliases)
    output = cleaned
    for mention in sorted(
        mentions, key=lambda item: item["start_offset"], reverse=True
    ):
        output = (
            output[: mention["start_offset"]]
            + mention["normalized_value"]
            + output[mention["end_offset"] :]
        )
    return re.sub(r"\s+", " ", output).strip()


def normalize_planning_subtype(raw_value: str) -> str:
    cleaned = (raw_value or "").strip()
    for canonical, aliases in PLANNING_ALIAS_GROUPS:
        if any(alias in cleaned for alias in aliases):
            return canonical
    return cleaned


def normalize_shipped_project(raw_value: str) -> str:
    return "已上线项目经验" if (raw_value or "").strip() else ""


def suggest_job_family(job_title: str, raw_jd: str = "") -> str:
    """按岗位名称与上下文给出保守的岗位大类建议。"""
    title = (job_title or "").strip()
    title_lower = title.lower()
    if re.search(r"(系统|数值|关卡|战斗|文案|剧情|叙事|活动).{0,4}策划|游戏策划|策划(经理|主管|专员)?", title):
        return "游戏策划"
    has_game_context = "游戏" in title or "游戏" in raw_jd[:2000]
    has_frontend_title = bool(
        re.search(r"(前端|客户端|开发|程序|工程师)", title)
    )
    engine_in_title = bool(
        re.search(r"(h5|unity3d|unity|u3d|cocos|egret|laya|ue4|ue5|unreal|白鹭)", title_lower)
    )
    if has_game_context and (has_frontend_title or engine_in_title):
        return "游戏前端开发"
    if has_game_context and re.search(r"(前端|客户端).{0,8}游戏|游戏.{0,8}(前端|客户端)", title):
        return "游戏前端开发"
    return "未分类"


def is_signal_eligible_section(section: str) -> bool:
    return not bool(NOISE_SECTION_PATTERN.search(section or ""))


SHIPPED_PATTERN = re.compile(
    r"(?:有|具备|参与过|负责过|拥有|至少[一二三四五六七八九十\d]+年)?"
    r"[^，。；;,\n]{0,12}?(?:已上线|上线|线上)(?:项目|产品|游戏)(?:经验)?"
)


def scan_jd_signals(
    *,
    job_title: str,
    clauses: Sequence[dict[str, Any]],
    aliases: Sequence[dict[str, str]],
    source_title: bool = True,
) -> list[dict[str, Any]]:
    """扫描引擎、上线项目与策划工种信号；范围由代码按章节控制。"""
    signals: list[dict[str, Any]] = []

    def add_signal(
        *,
        clause_key: str | None,
        clause_id: int | None,
        signal_type: str,
        raw_value: str,
        normalized_value: str,
        evidence_text: str,
        start_offset: int | None,
        end_offset: int | None,
        priority: str | None,
        marker: str,
        reason: str,
        section: str,
        item_no: str,
        source_field: str,
    ) -> None:
        signals.append(
            {
                "clause_key": clause_key,
                "clause_id": clause_id,
                "signal_type": signal_type,
                "raw_value": raw_value,
                "normalized_value": normalized_value,
                "evidence_text": evidence_text,
                "start_offset": start_offset,
                "end_offset": end_offset,
                "priority": priority,
                "preferred_marker": marker,
                "priority_reason": reason,
                "section": section,
                "item_no": item_no,
                "source_field": source_field,
            }
        )

    if source_title and job_title:
        for mention in find_engine_mentions(job_title, aliases):
            add_signal(
                clause_key=None,
                clause_id=None,
                signal_type="engine",
                raw_value=mention["raw_value"],
                normalized_value=mention["normalized_value"],
                evidence_text=mention["evidence_text"],
                start_offset=None,
                end_offset=None,
                priority=None,
                marker="",
                reason="",
                section="岗位名称",
                item_no="",
                source_field="job_title",
            )
        for canonical, subtype_aliases in PLANNING_ALIAS_GROUPS:
            for alias in subtype_aliases:
                if alias in job_title:
                    add_signal(
                        clause_key=None,
                        clause_id=None,
                        signal_type="planning_subtype",
                        raw_value=alias,
                        normalized_value=canonical,
                        evidence_text=alias,
                        start_offset=None,
                        end_offset=None,
                        priority=None,
                        marker="",
                        reason="",
                        section="岗位名称",
                        item_no="",
                        source_field="job_title",
                    )
                    break

    for clause in clauses:
        section = str(clause.get("section") or "")
        if not is_signal_eligible_section(section):
            continue
        disposition = clause.get("disposition")
        if disposition == "noise":
            continue
        raw_text = str(clause.get("raw_text") or "")
        base_offset = int(clause.get("start_offset") or 0)
        clause_id = clause.get("id")
        clause_key = clause.get("clause_key")
        bonus_section = bool(clause.get("bonus_section"))
        item_no = str(clause.get("item_no") or "")

        for mention in find_engine_mentions(raw_text, aliases, base_offset=base_offset):
            add_signal(
                clause_key=clause_key,
                clause_id=clause_id,
                signal_type="engine",
                raw_value=mention["raw_value"],
                normalized_value=mention["normalized_value"],
                evidence_text=mention["evidence_text"],
                start_offset=mention["start_offset"],
                end_offset=mention["end_offset"],
                priority=None,
                marker="",
                reason="",
                section=section,
                item_no=item_no,
                source_field="jd",
            )

        for match in SHIPPED_PATTERN.finditer(raw_text):
            evidence = match.group(0).strip("，。；; ")
            if not evidence or "项目" not in evidence and "产品" not in evidence and "游戏" not in evidence:
                continue
            local_start = raw_text.find(evidence, match.start())
            decision = evaluate_priority(raw_text, bonus_section=bonus_section)
            add_signal(
                clause_key=clause_key,
                clause_id=clause_id,
                signal_type="shipped_project",
                raw_value=evidence,
                normalized_value=normalize_shipped_project(evidence),
                evidence_text=evidence,
                start_offset=base_offset + local_start,
                end_offset=base_offset + local_start + len(evidence),
                priority=decision.priority,
                marker=decision.marker,
                reason=decision.reason,
                section=section,
                item_no=item_no,
                source_field="jd",
            )

        for canonical, subtype_aliases in PLANNING_ALIAS_GROUPS:
            for alias in subtype_aliases:
                local_start = raw_text.find(alias)
                if local_start < 0:
                    continue
                decision = evaluate_priority(raw_text, bonus_section=bonus_section)
                add_signal(
                    clause_key=clause_key,
                    clause_id=clause_id,
                    signal_type="planning_subtype",
                    raw_value=alias,
                    normalized_value=canonical,
                    evidence_text=alias,
                    start_offset=base_offset + local_start,
                    end_offset=base_offset + local_start + len(alias),
                    priority=decision.priority,
                    marker=decision.marker,
                    reason=decision.reason,
                    section=section,
                    item_no=item_no,
                    source_field="jd",
                )
                break

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for signal in signals:
        key = (
            signal["signal_type"],
            signal["normalized_value"],
            signal["source_field"],
            signal["clause_key"],
            signal["start_offset"],
            signal["end_offset"],
            signal["evidence_text"],
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(signal)
    return deduped


def effective_vague(
    raw_vague: bool, category: str, normalized_name: str, evidence_text: str
) -> bool:
    """对常见能力执行保守的 vague 复核，避免明显的软素质被标成非模糊。"""
    if category not in CATEGORIES:
        raise ValidationError(f"能力类别必须是四类之一：{'、'.join(CATEGORIES)}。")
    if not isinstance(raw_vague, bool):
        raise ValidationError("vague 必须是布尔值。")
    if category == "软素质沟通":
        return True
    if category in ("编程工程", "引擎工具") and normalized_name.strip():
        if re.search(r"(熟练掌握|精通|熟悉|掌握|使用|开发|编程|编写|调试|优化)", evidence_text):
            return False
    return raw_vague


def _escape_regex(value: str) -> str:
    return re.escape(value)


def _term_matches(text_lower: str, term: str) -> bool:
    normalized = re.sub(r"\s+", " ", (term or "").strip().lower())
    if not normalized:
        return False
    if re.fullmatch(r"[a-z0-9+#./-]+", normalized):
        pattern = re.escape(normalized)
        if re.match(r"[a-z0-9]", normalized):
            pattern = r"(?<![a-z0-9+#])" + pattern
        if re.search(r"[a-z0-9+#]$", normalized):
            pattern = pattern + r"(?![a-z0-9+#])"
        return bool(re.search(pattern, text_lower))
    return normalized in text_lower


def skill_matches_cluster(
    *,
    normalized_name: str,
    raw_name: str,
    members: Sequence[dict[str, Any]],
) -> bool:
    texts = [
        re.sub(r"\s+", " ", (normalized_name or "").strip().lower()),
        re.sub(r"\s+", " ", (raw_name or "").strip().lower()),
    ]
    texts = [item for item in texts if item]
    if not texts:
        return False
    for member in members:
        terms = [str(member.get("member_key") or "")]
        terms.extend(str(item) for item in member.get("keywords", []))
        for term in terms:
            if any(_term_matches(text, term) for text in texts):
                return True
    return False


def normalize_group_mode(mode: str, texts: Iterable[str], primary_count: int) -> str:
    if mode not in ("single", "any"):
        raise ValidationError("要求组 mode 只能是 single 或 any。")
    joined = " ".join(texts)
    if ANY_WORDS_PATTERN.search(joined):
        return "any"
    if mode == "any":
        if primary_count < 2:
            raise ValidationError("any 要求组至少需要两个可独立选择的能力项。")
        return "any"
    return "single"


def identity_field_allowed(field_name: str) -> bool:
    return field_name in IDENTITY_FIELDS


def disposition_allowed(disposition: str) -> bool:
    return disposition in DISPOSITIONS


def default_cluster_template(family_name: str) -> list[dict[str, Any]]:
    return [
        {
            "name": item["name"],
            "description": item["description"],
            "members": [dict(member) for member in item["members"]],
        }
        for item in DEFAULT_CLUSTERS
        if item["family"] == family_name
    ]
