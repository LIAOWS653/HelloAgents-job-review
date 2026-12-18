from __future__ import annotations

import unittest

from job_rules import (
    evaluate_priority,
    normalize_skill_name,
    scan_jd_signals,
    segment_job_description,
)


class JobRulesTest(unittest.TestCase):
    def test_segmentation_keeps_exact_offsets_and_headings(self) -> None:
        raw = "任职要求：\n1、大专及以上学历，计算机或相关专业者优先。"
        clauses = segment_job_description(raw)
        self.assertEqual(len(clauses), 1)
        clause = clauses[0]
        self.assertEqual(clause.section, "任职要求")
        self.assertEqual(clause.item_no, "1")
        self.assertEqual(clause.raw_text, "大专及以上学历，计算机或相关专业者优先。")
        self.assertEqual(raw[clause.start_offset : clause.end_offset], clause.raw_text)

    def test_priority_rules_are_conservative(self) -> None:
        self.assertEqual(evaluate_priority("优先处理线上问题").priority, "required")
        self.assertEqual(evaluate_priority("优先保证进度").priority, "required")
        self.assertEqual(evaluate_priority("本要求优先级较高").priority, "required")
        self.assertEqual(evaluate_priority("优先").priority, "required")
        self.assertEqual(evaluate_priority("加分").priority, "required")
        self.assertEqual(evaluate_priority("计算机相关专业优先").priority, "bonus")
        self.assertEqual(evaluate_priority("有上线项目经验者佳").priority, "bonus")
        self.assertEqual(
            evaluate_priority("有上线项目经验", bonus_section=True).priority,
            "bonus",
        )
        self.assertEqual(
            evaluate_priority("优先处理线上问题，有Unity经验者优先").priority,
            "required",
        )

    def test_engine_aliases_and_signals(self) -> None:
        aliases = [
            {"alias": "Cocos Creator", "normalized": "Cocos"},
            {"alias": "白鹭", "normalized": "Egret"},
            {"alias": "Egret", "normalized": "Egret"},
            {"alias": "Unity3D", "normalized": "Unity"},
        ]
        self.assertEqual(normalize_skill_name("Cocos Creator", aliases), "Cocos")
        raw = "岗位职责：\n1、使用 Cocos Creator 或白鹭开发 H5 游戏，有上线项目经验者优先；"
        clauses = [
            {
                "clause_key": item.clause_key,
                "section": item.section,
                "item_no": item.item_no,
                "raw_text": item.raw_text,
                "start_offset": item.start_offset,
                "end_offset": item.end_offset,
                "bonus_section": item.bonus_section,
                "disposition": "skill",
            }
            for item in segment_job_description(raw)
        ]
        signals = scan_jd_signals(job_title="H5 游戏前端开发", clauses=clauses, aliases=aliases)
        engines = {item["normalized_value"] for item in signals if item["signal_type"] == "engine"}
        self.assertEqual(engines, {"Cocos", "Egret"})
        shipped = [item for item in signals if item["signal_type"] == "shipped_project"]
        self.assertEqual(len(shipped), 1)
        self.assertEqual(shipped[0]["priority"], "bonus")

    def test_engine_signal_not_taken_from_company_slogan_section(self) -> None:
        raw = "公司福利：\n使用 Unity 打造行业领先技术团队，提供零食。"
        clauses = [
            {
                "clause_key": item.clause_key,
                "section": item.section,
                "item_no": item.item_no,
                "raw_text": item.raw_text,
                "start_offset": item.start_offset,
                "end_offset": item.end_offset,
                "bonus_section": item.bonus_section,
                "disposition": "noise",
            }
            for item in segment_job_description(raw)
        ]
        signals = scan_jd_signals(
            job_title="H5 前端",
            clauses=clauses,
            aliases=[{"alias": "Unity", "normalized": "Unity"}],
        )
        self.assertEqual(
            [item for item in signals if item["signal_type"] == "engine"], []
        )


if __name__ == "__main__":
    unittest.main()
