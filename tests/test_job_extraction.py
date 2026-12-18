from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from job_extraction import (
    analyze_application,
    confirm_application,
    save_edited_extraction,
)
from job_models import ExtractionValidationError
from job_repository import JobRepository
from job_service import JobService
from model_adapter import ModelCallError, ModelNotConfiguredError
from tests.sample_data import H5_COCOS_RAW_JD, build_h5_cocos_extraction


class FakeJsonClient:
    def __init__(self, outputs, model: str = "mock-model") -> None:
        self.model = model
        self.outputs = list(outputs)
        self.calls = 0
        self.last_system = ""
        self.last_user = ""

    def generate_json(self, system: str, user: str):
        self.calls += 1
        self.last_system = system
        self.last_user = user
        output = self.outputs[min(self.calls - 1, len(self.outputs) - 1)]
        if isinstance(output, BaseException):
            raise output
        return copy.deepcopy(output)


def family_id(service: JobService, name: str) -> int:
    family = service.repo.get_job_family_by_name(name)
    assert family is not None
    return int(family["id"])


def create_sample(service: JobService, company: str = "星海互娱", confirmed: bool = True) -> int:
    family = family_id(service, "游戏前端开发")
    created = service.create_application(
        company=company,
        job_title="H5 游戏前端开发工程师（Cocos/Egret）",
        raw_jd=H5_COCOS_RAW_JD,
        applied_date="2026-12-18",
        channel="BOSS直聘",
        current_hr_status="已投递",
        job_family_id=family,
        job_family_confirmed=confirmed,
    )
    app_id = int(created["application_id"])
    service.save_edited_extraction_text(
        app_id, __import__("json").dumps(build_h5_cocos_extraction(), ensure_ascii=False)
    )
    return app_id


class JobExtractionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = JobService(JobRepository(":memory:"))

    def test_degree_required_major_bonus_and_not_skills(self) -> None:
        raw_jd = "任职要求：\n1、大专及以上学历，计算机或相关专业者优先。"
        created = self.service.create_application(
            company="测试公司",
            job_title="游戏前端开发工程师",
            raw_jd=raw_jd,
            applied_date="2026-12-18",
            job_family_id=family_id(self.service, "游戏前端开发"),
            job_family_confirmed=True,
        )
        app_id = created["application_id"]
        clauses = self.service.repo.list_clauses(app_id)
        clause = clauses[0]
        start = clause["start_offset"]
        degree_start = raw_jd.index("大专及以上学历", start)
        major_start = raw_jd.index("计算机或相关专业者优先", start)
        raw = {
            "summary": "学历门槛为大专及以上，计算机相关专业优先。",
            "job_family_suggestion": "游戏前端开发",
            "clauses": [
                {
                    "clause_id": clause["clause_key"],
                    "disposition": "identity",
                    "skill_spans": [],
                    "identity_spans": [
                        {
                            "field_name": "学历门槛",
                            "raw_value": "大专及以上",
                            "normalized_value": "大专及以上",
                            "evidence_text": "大专及以上学历",
                            "start_offset": degree_start,
                            "end_offset": degree_start + len("大专及以上学历"),
                        },
                        {
                            "field_name": "专业要求",
                            "raw_value": "计算机或相关专业者优先",
                            "normalized_value": "计算机或相关专业优先",
                            "evidence_text": "计算机或相关专业者优先",
                            "start_offset": major_start,
                            "end_offset": major_start + len("计算机或相关专业者优先"),
                        },
                    ],
                    "signal_spans": [],
                }
            ],
            "groups": [],
        }
        self.service.save_edited_extraction_text(
            app_id, __import__("json").dumps(raw, ensure_ascii=False)
        )
        detail = self.service.get_application_detail(app_id)
        self.assertEqual(len(detail["skills"]), 0)
        self.assertEqual(len(detail["identity"]), 2)
        priorities = {item["field_name"]: item["priority"] for item in detail["identity"]}
        self.assertEqual(priorities["学历门槛"], "required")
        self.assertEqual(priorities["专业要求"], "bonus")

    def test_cocos_or_egret_any_group_and_engine_signals(self) -> None:
        app_id = create_sample(self.service)
        detail = self.service.get_application_detail(app_id)
        any_groups = [group for group in detail["groups"] if group["mode"] == "any"]
        self.assertEqual(len(any_groups), 1)
        group = any_groups[0]
        self.assertEqual(group["weight"], 3)
        self.assertEqual(group["priority"], "required")
        names = {item["normalized_name"] for item in group["items"]}
        self.assertEqual(names, {"Cocos", "Egret"})
        engine_names = {
            signal["normalized_value"]
            for signal in detail["signals"]
            if signal["signal_type"] == "engine"
        }
        self.assertTrue({"Cocos", "Egret"}.issubset(engine_names))

    def test_vague_rules_and_check_rule(self) -> None:
        app_id = create_sample(self.service)
        detail = self.service.get_application_detail(app_id)
        by_evidence = {item["evidence_text"]: item for item in detail["skills"]}
        self.assertEqual(by_evidence["沟通能力强"]["vague"], 1)
        self.assertEqual(by_evidence["熟练掌握 C#"]["vague"], 0)
        self.assertTrue(by_evidence["沟通能力强"]["check_rule"])

    def test_fabricated_or_modified_evidence_is_rejected(self) -> None:
        app_id = create_sample(self.service)
        raw = build_h5_cocos_extraction()
        for raw_clause in raw["clauses"]:
            if raw_clause["skill_spans"]:
                span = raw_clause["skill_spans"][0]
                span["evidence_text"] = "模型改写后的原文…"
                span["start_offset"] = 0
                span["end_offset"] = len(span["evidence_text"])
                break
        with self.assertRaises(ExtractionValidationError) as ctx:
            save_edited_extraction(self.service.repo, app_id, raw)
        self.assertIn("原文依据", " ".join(ctx.exception.details))

    def test_omitted_clause_fails_and_names_the_clause(self) -> None:
        app_id = create_sample(self.service)
        raw = build_h5_cocos_extraction()
        omitted = raw["clauses"].pop()
        with self.assertRaises(ExtractionValidationError) as ctx:
            save_edited_extraction(self.service.repo, app_id, raw)
        self.assertTrue(any("遗漏原始片段" in item for item in ctx.exception.details))
        self.assertTrue(any(omitted["clause_id"] in item for item in ctx.exception.details))

    def test_unprocessed_clause_cannot_be_confirmed(self) -> None:
        created = self.service.create_application(
            company="未解析公司",
            job_title="游戏前端开发工程师",
            raw_jd=H5_COCOS_RAW_JD,
            applied_date="2026-12-18",
            job_family_id=family_id(self.service, "游戏前端开发"),
            job_family_confirmed=True,
        )
        with self.assertRaises(ExtractionValidationError) as ctx:
            confirm_application(
                self.service.repo,
                created["application_id"],
                job_family_id=family_id(self.service, "游戏前端开发"),
                family_confirmed=True,
            )
        self.assertTrue(any("尚未处理" in item for item in ctx.exception.details))

    def test_priority_and_weight_recomputed_on_confirm(self) -> None:
        app_id = create_sample(self.service)
        raw = build_h5_cocos_extraction()
        for clause in raw["clauses"]:
            for span in clause["skill_spans"]:
                if span["normalized_name"] == "C#":
                    span["priority"] = "bonus"
        # 手工输入模型伪造的权重不会入库；确认时仍由代码重算。
        with self.service.repo.transaction() as conn:
            conn.execute(
                "UPDATE skill_items SET priority = 'bonus' WHERE application_id = ? AND normalized_name = 'C#'",
                (app_id,),
            )
            conn.execute(
                "UPDATE requirement_groups SET priority = 'bonus', weight = 1 WHERE application_id = ? AND mode = 'any'",
                (app_id,),
            )
        self.service.confirm_application(
            app_id,
            job_family_id=family_id(self.service, "游戏前端开发"),
            family_confirmed=True,
        )
        detail = self.service.get_application_detail(app_id)
        csharp = next(item for item in detail["skills"] if item["normalized_name"] == "C#")
        self.assertEqual(csharp["priority"], "required")
        any_group = next(item for item in detail["groups"] if item["mode"] == "any")
        self.assertEqual(any_group["priority"], "required")
        self.assertEqual(any_group["weight"], 3)

    def test_duplicate_mentions_do_not_add_weight(self) -> None:
        raw_jd = "任职要求：\n1、熟练掌握 C#；\n2、具备扎实的 C# 编程能力。"
        created = self.service.create_application(
            company="重复提及公司",
            job_title="Unity 游戏前端开发工程师",
            raw_jd=raw_jd,
            applied_date="2026-12-18",
            job_family_id=family_id(self.service, "游戏前端开发"),
            job_family_confirmed=True,
        )
        app_id = created["application_id"]
        clauses = self.service.repo.list_clauses(app_id)
        first = next(item for item in clauses if "熟练掌握 C#" in item["raw_text"])
        second = next(item for item in clauses if "具备扎实的 C#" in item["raw_text"])

        def span(clause, evidence):
            local = clause["raw_text"].index(evidence)
            start = clause["start_offset"] + local
            return {
                "evidence_text": evidence,
                "start_offset": start,
                "end_offset": start + len(evidence),
            }

        raw = {
            "summary": "要求熟练掌握 C#，再次强调 C# 编程能力。",
            "job_family_suggestion": "游戏前端开发",
            "clauses": [
                {
                    "clause_id": first["clause_key"],
                    "disposition": "skill",
                    "skill_spans": [
                        {
                            "raw_name": "C#",
                            "normalized_name": "C#",
                            "category": "编程工程",
                            "vague": False,
                            "check_rule": None,
                            **span(first, "熟练掌握 C#"),
                            "group_key": "g_csharp",
                            "duplicate_of_group_key": None,
                        }
                    ],
                    "identity_spans": [],
                    "signal_spans": [],
                },
                {
                    "clause_id": second["clause_key"],
                    "disposition": "duplicate",
                    "skill_spans": [
                        {
                            "raw_name": "C# 编程能力",
                            "normalized_name": "C#",
                            "category": "编程工程",
                            "vague": False,
                            "check_rule": None,
                            **span(second, "具备扎实的 C# 编程能力"),
                            "group_key": None,
                            "duplicate_of_group_key": "g_csharp",
                        }
                    ],
                    "identity_spans": [],
                    "signal_spans": [],
                },
            ],
            "groups": [{"group_key": "g_csharp", "mode": "single"}],
        }
        self.service.save_edited_extraction_text(
            app_id, __import__("json").dumps(raw, ensure_ascii=False)
        )
        detail = self.service.get_application_detail(app_id)
        self.assertEqual(len(detail["groups"]), 1)
        self.assertEqual(detail["groups"][0]["weight"], 3)
        self.assertEqual(len(detail["skills"]), 2)
        self.assertEqual(
            sum(1 for item in detail["skills"] if item["is_duplicate_mention"]), 1
        )
        self.service.update_self_assessment(
            app_id, detail["groups"][0]["id"], "missing"
        )
        self.service.confirm_application(
            app_id,
            job_family_id=family_id(self.service, "游戏前端开发"),
            family_confirmed=True,
        )
        analytics = self.service.get_family_analytics(family_id(self.service, "游戏前端开发"))
        programming = next(
            item for item in analytics["clusters"] if item["name"] == "编程基础"
        )
        self.assertEqual(programming["demand_jd_count"], 1)
        self.assertEqual(programming["gap_weight"], 3)

    def test_model_cache_prevents_repeat_call(self) -> None:
        created = self.service.create_application(
            company="缓存公司",
            job_title="H5 游戏前端开发工程师（Cocos/Egret）",
            raw_jd=H5_COCOS_RAW_JD,
            applied_date="2026-12-18",
            job_family_id=family_id(self.service, "游戏前端开发"),
            job_family_confirmed=True,
        )
        client = FakeJsonClient([build_h5_cocos_extraction()])
        first = analyze_application(
            self.service.repo, created["application_id"], llm_client=client
        )
        self.assertFalse(first["from_cache"])
        self.assertEqual(client.calls, 1)
        second = analyze_application(
            self.service.repo, created["application_id"], llm_client=client
        )
        self.assertTrue(second["from_cache"])
        self.assertEqual(client.calls, 1)

    def test_model_retries_once_with_validation_feedback(self) -> None:
        created = self.service.create_application(
            company="重试公司",
            job_title="H5 游戏前端开发工程师（Cocos/Egret）",
            raw_jd=H5_COCOS_RAW_JD,
            applied_date="2026-12-18",
        )
        bad = build_h5_cocos_extraction()
        bad["clauses"] = bad["clauses"][:-1]
        client = FakeJsonClient([bad, build_h5_cocos_extraction()])
        result = analyze_application(
            self.service.repo, created["application_id"], llm_client=client
        )
        self.assertEqual(client.calls, 2)
        self.assertFalse(result["from_cache"])
        self.assertIn("未通过校验", client.last_user)

    def test_no_model_config_keeps_saved_data_and_manual_edit_works(self) -> None:
        created = self.service.create_application(
            company="离线公司",
            job_title="游戏前端开发工程师",
            raw_jd=H5_COCOS_RAW_JD,
            applied_date="2026-12-18",
            job_family_id=family_id(self.service, "游戏前端开发"),
            job_family_confirmed=True,
        )
        with patch(
            "job_extraction.get_model_status",
            return_value={"ok": False, "error": "未配置 LLM_API_KEY"},
        ):
            with self.assertRaises(ModelNotConfiguredError):
                analyze_application(self.service.repo, created["application_id"])
        detail = self.service.get_application_detail(created["application_id"])
        self.assertEqual(detail["application"]["company"], "离线公司")
        self.assertTrue(detail["clauses"])
        self.service.save_edited_extraction_text(
            created["application_id"],
            __import__("json").dumps(build_h5_cocos_extraction(), ensure_ascii=False),
        )
        self.assertEqual(
            self.service.get_application_detail(created["application_id"])["application"][
                "analysis_status"
            ],
            "review",
        )

    def test_model_timeout_preserves_notes_and_manual_editing(self) -> None:
        created = self.service.create_application(
            company="超时公司",
            job_title="游戏前端开发工程师",
            raw_jd=H5_COCOS_RAW_JD,
            applied_date="2026-12-18",
        )
        client = FakeJsonClient([ModelCallError("LLM调用失败: Request timed out.")])
        with self.assertRaises(ModelCallError):
            analyze_application(
                self.service.repo, created["application_id"], llm_client=client
            )
        detail = self.service.get_application_detail(created["application_id"])
        self.assertEqual(detail["application"]["analysis_status"], "failed")
        self.assertIn("timed out", detail["application"]["analysis_error"])
        self.assertTrue(detail["clauses"])
        self.service.save_edited_extraction_text(
            created["application_id"],
            __import__("json").dumps(build_h5_cocos_extraction(), ensure_ascii=False),
        )
        self.assertIsNotNone(
            self.service.get_application_detail(created["application_id"])["groups"]
        )


if __name__ == "__main__":
    unittest.main()
