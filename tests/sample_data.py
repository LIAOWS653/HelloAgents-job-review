from __future__ import annotations

from typing import Any

from job_rules import segment_job_description

H5_COCOS_RAW_JD = """岗位职责：
1、负责 H5 游戏客户端功能开发，使用 Cocos Creator 或 Egret 完成界面与交互实现；
2、负责游戏性能优化与内存分析，定位并解决线上问题；
3、与策划、美术、测试团队协作，保障版本交付。
任职要求：
1、大专及以上学历，计算机或相关专业者优先；
2、熟练掌握 C#，了解 TypeScript、JavaScript；
3、沟通能力强，具备良好的团队协作意识；
4、有已上线项目经验者优先；
5、能接受加班。
加分项：
1、熟悉 Cocos Creator 资源管理与热更新；
2、有 Unity3D 开发经验者优先。
公司福利：
五险一金、零食下午茶、团建活动。"""


def evidence_span(raw_jd: str, clause: dict[str, Any], evidence: str) -> dict[str, Any]:
    local = clause["raw_text"].find(evidence)
    if local < 0:
        raise AssertionError(f"片段中缺少原文依据：{evidence}")
    start = int(clause["start_offset"]) + local
    end = start + len(evidence)
    assert raw_jd[start:end] == evidence
    return {"evidence_text": evidence, "start_offset": start, "end_offset": end}


def find_clause(clauses: list[dict[str, Any]], anchor: str) -> dict[str, Any]:
    for clause in clauses:
        if anchor in clause["raw_text"]:
            return clause
    raise AssertionError(f"未找到包含锚点的片段：{anchor}")


def build_h5_cocos_extraction(raw_jd: str = H5_COCOS_RAW_JD) -> dict[str, Any]:
    clauses = [
        {
            "clause_key": item.clause_key,
            "section": item.section,
            "item_no": item.item_no,
            "raw_text": item.raw_text,
            "start_offset": item.start_offset,
            "end_offset": item.end_offset,
            "bonus_section": item.bonus_section,
        }
        for item in segment_job_description(raw_jd)
    ]

    def clause(anchor: str) -> dict[str, Any]:
        return find_clause(clauses, anchor)

    def skill(
        anchor: str,
        evidence: str,
        raw_name: str,
        normalized_name: str,
        category: str,
        *,
        vague: bool,
        group_key: str,
        check_rule: str | None = None,
        duplicate_of: str | None = None,
    ) -> dict[str, Any]:
        item = clause(anchor)
        return {
            "raw_name": raw_name,
            "normalized_name": normalized_name,
            "category": category,
            "vague": vague,
            "check_rule": check_rule,
            **evidence_span(raw_jd, item, evidence),
            "group_key": None if duplicate_of else group_key,
            "duplicate_of_group_key": duplicate_of,
        }

    def identity(
        anchor: str, evidence: str, field_name: str, raw_value: str, normalized: str
    ) -> dict[str, Any]:
        item = clause(anchor)
        return {
            "field_name": field_name,
            "raw_value": raw_value,
            "normalized_value": normalized,
            **evidence_span(raw_jd, item, evidence),
        }

    output_clauses: list[dict[str, Any]] = []
    handled: set[str] = set()

    def add(
        anchor: str,
        disposition: str,
        *,
        skill_spans: list[dict[str, Any]] | None = None,
        identity_spans: list[dict[str, Any]] | None = None,
        signal_spans: list[dict[str, Any]] | None = None,
    ) -> None:
        item = clause(anchor)
        handled.add(item["clause_key"])
        output_clauses.append(
            {
                "clause_id": item["clause_key"],
                "disposition": disposition,
                "skill_spans": skill_spans or [],
                "identity_spans": identity_spans or [],
                "signal_spans": signal_spans or [],
            }
        )

    add(
        "负责 H5 游戏客户端功能开发",
        "skill",
        skill_spans=[
            skill(
                "负责 H5 游戏客户端功能开发",
                "负责 H5 游戏客户端功能开发",
                "H5 游戏客户端功能开发",
                "H5 客户端功能开发",
                "编程工程",
                vague=False,
                group_key="g_h5",
            ),
            skill(
                "负责 H5 游戏客户端功能开发",
                "Cocos Creator",
                "Cocos Creator",
                "Cocos Creator",
                "引擎工具",
                vague=False,
                group_key="g_cocos_egret",
            ),
            skill(
                "负责 H5 游戏客户端功能开发",
                "Egret",
                "Egret",
                "Egret",
                "引擎工具",
                vague=False,
                group_key="g_cocos_egret",
            ),
        ],
    )
    add(
        "负责游戏性能优化与内存分析",
        "skill",
        skill_spans=[
            skill(
                "负责游戏性能优化与内存分析",
                "负责游戏性能优化与内存分析",
                "游戏性能优化与内存分析",
                "性能优化与内存分析",
                "编程工程",
                vague=False,
                group_key="g_perf",
            ),
            skill(
                "负责游戏性能优化与内存分析",
                "定位并解决线上问题",
                "定位并解决线上问题",
                "问题定位与排障",
                "编程工程",
                vague=False,
                group_key="g_debug",
            ),
        ],
    )
    add(
        "与策划、美术、测试团队协作",
        "skill",
        skill_spans=[
            skill(
                "与策划、美术、测试团队协作",
                "与策划、美术、测试团队协作，保障版本交付",
                "团队协作与版本交付",
                "团队协作与交付",
                "软素质沟通",
                vague=True,
                group_key="g_delivery",
                check_rule="能否举出一次与策划、美术、测试共同推进版本交付的具体经历？",
            )
        ],
    )
    add(
        "大专及以上学历",
        "identity",
        identity_spans=[
            identity(
                "大专及以上学历",
                "大专及以上学历",
                "学历门槛",
                "大专及以上",
                "大专及以上",
            ),
            identity(
                "大专及以上学历",
                "计算机或相关专业者优先",
                "专业要求",
                "计算机或相关专业者优先",
                "计算机或相关专业优先",
            ),
        ],
    )
    add(
        "熟练掌握 C#",
        "skill",
        skill_spans=[
            skill(
                "熟练掌握 C#",
                "熟练掌握 C#",
                "C#",
                "C#",
                "编程工程",
                vague=False,
                group_key="g_prog",
            ),
            skill(
                "熟练掌握 C#",
                "TypeScript、JavaScript",
                "TypeScript、JavaScript",
                "TypeScript / JavaScript",
                "编程工程",
                vague=False,
                group_key="g_prog",
            ),
        ],
    )
    add(
        "沟通能力强",
        "skill",
        skill_spans=[
            skill(
                "沟通能力强",
                "沟通能力强",
                "沟通能力强",
                "沟通能力",
                "软素质沟通",
                vague=True,
                group_key="g_soft",
                check_rule="能否举出一次主动对齐需求、推动跨角色达成一致的具体经历？",
            ),
            skill(
                "沟通能力强",
                "具备良好的团队协作意识",
                "团队协作意识",
                "团队协作",
                "软素质沟通",
                vague=True,
                group_key="g_soft",
                check_rule="能否举出一次与不同角色共同解决版本问题的具体经历？",
            ),
        ],
    )
    shipped_clause = clause("有已上线项目经验者优先")
    add(
        "有已上线项目经验者优先",
        "signal",
        signal_spans=[
            {
                "signal_type": "shipped_project",
                "raw_value": "有已上线项目经验",
                "normalized_value": "已上线项目经验",
                **evidence_span(raw_jd, shipped_clause, "有已上线项目经验者优先"),
            }
        ],
    )
    add(
        "能接受加班",
        "identity",
        identity_spans=[
            identity(
                "能接受加班",
                "能接受加班",
                "其他岗位条件",
                "能接受加班",
                "接受加班",
            )
        ],
    )
    add(
        "熟悉 Cocos Creator 资源管理",
        "skill",
        skill_spans=[
            skill(
                "熟悉 Cocos Creator 资源管理",
                "熟悉 Cocos Creator 资源管理与热更新",
                "Cocos Creator 资源管理与热更新",
                "Cocos Creator 资源管理与热更新",
                "引擎工具",
                vague=False,
                group_key="g_resource",
            )
        ],
    )
    add(
        "有 Unity3D 开发经验者优先",
        "skill",
        skill_spans=[
            skill(
                "有 Unity3D 开发经验者优先",
                "有 Unity3D 开发经验者优先",
                "Unity3D 开发经验",
                "Unity3D 开发经验",
                "引擎工具",
                vague=False,
                group_key="g_unity",
            )
        ],
    )
    add("五险一金", "noise")
    for item in clauses:
        if item["clause_key"] not in handled:
            add(item["raw_text"], "noise")

    return {
        "summary": "这份 JD 想要能使用 Cocos Creator 或 Egret 交付 H5 游戏客户端功能的前端开发，要求掌握 C#、TypeScript、JavaScript，能处理性能优化和线上排障，并与策划、美术、测试协作交付。学历门槛为大专及以上，计算机相关专业和已上线项目经验属于加分项。",
        "job_family_suggestion": "游戏前端开发",
        "clauses": output_clauses,
        "groups": [
            {"group_key": "g_h5", "mode": "single"},
            {"group_key": "g_cocos_egret", "mode": "any"},
            {"group_key": "g_perf", "mode": "single"},
            {"group_key": "g_debug", "mode": "single"},
            {"group_key": "g_delivery", "mode": "single"},
            {"group_key": "g_prog", "mode": "single"},
            {"group_key": "g_soft", "mode": "single"},
            {"group_key": "g_resource", "mode": "single"},
            {"group_key": "g_unity", "mode": "single"},
        ],
    }
