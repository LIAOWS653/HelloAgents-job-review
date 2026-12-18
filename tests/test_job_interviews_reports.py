from __future__ import annotations

import unittest

from job_analytics import (
    get_interview_analytics,
    save_edited_interview_result,
    validate_interview_result,
)
from job_repository import JobRepository
from job_service import JobService
from tests.test_job_extraction import FakeJsonClient, create_sample, family_id


class InterviewAndReportsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = JobService(JobRepository(":memory:"))

    def test_interview_validation_clears_non_original_quote_and_unknown_cluster(self) -> None:
        notes = "面试官问了 Cocos 资源管理，我回答了 AssetBundle 热更新流程。"
        result, warnings = validate_interview_result(
            {
                "summary": "围绕资源管理提问。",
                "questions": [
                    {
                        "question": "Cocos 怎么管理资源？",
                        "topic": "资源管理",
                        "cluster_name": "不存在的簇",
                        "answer_summary": "回答了热更新。",
                        "feedback": "未知",
                        "self_weakness": "热更新流程不够熟",
                        "improvement": "复习 AssetBundle",
                        "source_quote": "我回答了 AssetBundle 热更新流程。",
                    },
                    {
                        "question": "是否做过性能优化？",
                        "topic": "性能优化",
                        "cluster_name": "性能优化",
                        "answer_summary": "未知",
                        "feedback": "未知",
                        "self_weakness": "",
                        "improvement": "",
                        "source_quote": "面试官说我的简历很棒",
                    },
                ],
                "strengths": [],
                "weaknesses": ["热更新流程不够熟"],
                "next_actions": ["复习 AssetBundle"],
            },
            notes,
            ["引擎与工具", "性能优化"],
        )
        self.assertIsNone(result["questions"][0]["cluster_name"])
        self.assertEqual(
            result["questions"][0]["source_quote"], "我回答了 AssetBundle 热更新流程。"
        )
        self.assertEqual(result["questions"][1]["source_quote"], "")
        self.assertGreaterEqual(len(warnings), 2)

    def test_interview_rounds_extract_cross_statistics_and_jd_coverage(self) -> None:
        app_id = create_sample(self.service)
        family = family_id(self.service, "游戏前端开发")
        self.service.confirm_application(
            app_id, job_family_id=family, family_confirmed=True
        )
        for index in range(2):
            round_id = self.service.add_interview_round(
                app_id,
                round_type=["技术面", "主管面"][index],
                round_date=f"2026-12-{18 + index}",
                interviewer_type="技术面试官",
                format="线上",
                raw_notes="面试官问了 Cocos 资源管理，我回答了热更新流程。",
                result=["通过", "待定"][index],
                next_action="继续准备",
            )
            mock = FakeJsonClient(
                [
                    {
                        "summary": "围绕资源管理提问。",
                        "questions": [
                            {
                                "question": "Cocos 资源怎么管理？",
                                "topic": "资源管理",
                                "cluster_name": "引擎与工具",
                                "answer_summary": "回答了热更新流程。",
                                "feedback": "回答基本完整。",
                                "self_weakness": "热更新细节不熟",
                                "improvement": "复习 AssetBundle",
                                "source_quote": "面试官问了 Cocos 资源管理，我回答了热更新流程。",
                            }
                        ],
                        "strengths": [],
                        "weaknesses": ["热更新细节不熟"],
                        "next_actions": ["复习 AssetBundle"],
                    }
                ]
            )
            self.service.extract_interview_round(round_id, llm_client=mock)
        analytics = get_interview_analytics(self.service.repo)
        self.assertEqual(analytics["total_rounds"], 2)
        self.assertEqual(analytics["analyzed_rounds"], 2)
        self.assertEqual(analytics["repeated_topics"][0]["topic"], "资源管理")
        self.assertEqual(analytics["repeated_topics"][0]["round_count"], 2)
        self.assertEqual(analytics["repeated_weaknesses"][0]["cluster_name"], "引擎与工具")
        self.assertEqual(len(analytics["jd_coverage"]), 1)
        self.assertIn("引擎与工具", analytics["jd_coverage"][0]["asked_clusters"])
        self.assertIn("编程基础", analytics["jd_coverage"][0]["unasked_clusters"])

    def test_manual_structured_interview_edit(self) -> None:
        app_id = create_sample(self.service)
        round_id = self.service.add_interview_round(
            app_id,
            round_type="HR 面",
            round_date="2026-12-18",
            raw_notes="HR 询问了到岗时间。",
        )
        checked = save_edited_interview_result(
            self.service.repo,
            round_id,
            {
                "summary": "HR 面",
                "questions": [
                    {
                        "question": "何时到岗？",
                        "topic": "到岗时间",
                        "cluster_name": None,
                        "answer_summary": "未知",
                        "feedback": "未知",
                        "self_weakness": "",
                        "improvement": "",
                        "source_quote": "HR 询问了到岗时间。",
                    }
                ],
                "strengths": [],
                "weaknesses": [],
                "next_actions": [],
            },
        )
        self.assertEqual(checked["result"]["model"], "manual-edit")
        view = self.service.get_interview_round_view(round_id)
        self.assertTrue(view["has_analysis"])

    def test_funnel_uses_counts_and_denominators_for_small_samples(self) -> None:
        app_id = create_sample(self.service)
        self.service.add_status_event(
            app_id, status="要简历", happened_at="2026-12-19T09:00:00+08:00"
        )
        self.service.add_status_event(
            app_id, status="约面", happened_at="2026-12-20T09:00:00+08:00"
        )
        self.service.add_interview_round(
            app_id,
            round_type="技术面",
            round_date="2026-12-20",
            result="通过",
            raw_notes="技术面笔记",
        )
        report = self.service.get_funnel_report()
        self.assertEqual(report["total_applications"], 1)
        self.assertFalse(report["rates_enabled"])
        applied = report["stages"][0]
        self.assertEqual((applied["count"], applied["denominator"]), (1, 1))
        self.assertIsNone(applied["rate"])
        self.assertEqual(report["timing"]["reply"]["sample_count"], 1)
        self.assertEqual(report["timing"]["reply"]["average_days"], 1.0)
        self.assertEqual(report["timing"]["interview"]["average_days"], 2.0)
        self.assertEqual(report["current_status_distribution"][0]["status"], "约面")

    def test_resume_attribution_groups_by_family_and_channel(self) -> None:
        family = family_id(self.service, "游戏前端开发")
        version_id = self.service.create_resume_version(
            label="v2-突出Cocos上线项目",
            target_job_family_id=family,
            highlights=["Cocos", "上线项目"],
        )
        app_id = create_sample(self.service)
        self.service.update_application_metadata(
            app_id,
            channel="内推",
            resume_version_id=version_id,
            update_resume_version=True,
        )
        self.service.add_status_event(app_id, status="要简历")
        report = self.service.get_resume_attribution_report()
        self.assertEqual(len(report["cells"]), 1)
        cell = report["cells"][0]
        self.assertEqual(cell["family_name"], "游戏前端开发")
        self.assertEqual(cell["channel"], "内推")
        self.assertEqual(cell["total_applications"], 1)
        self.assertEqual(cell["replied_count"], 1)
        self.assertFalse(cell["sample_sufficient"])
        self.assertIsNone(cell["response_rate"])
        self.assertIn("描述性关联", report["disclaimer"])

    def test_family_summary_requires_twenty_and_rejects_invented_numbers(self) -> None:
        family = family_id(self.service, "游戏前端开发")
        with self.assertRaises(Exception):
            self.service.generate_family_summary(family, llm_client=FakeJsonClient([]))
        # 构造 20 条有效记录。
        for index in range(20):
            app_id = create_sample(self.service, company=f"阈值公司{index}")
            detail = self.service.get_application_detail(app_id)
            for group in detail["groups"]:
                self.service.update_self_assessment(
                    app_id, int(group["id"]), "missing" if group["id"] % 2 == 0 else "have_evidence"
                )
            self.service.confirm_application(
                app_id, job_family_id=family, family_confirmed=True
            )
        analytics = self.service.get_family_analytics(family)
        self.assertTrue(analytics["threshold_met"])
        invented = FakeJsonClient(
            [
                {
                    "summary": "样本里有 999 份 JD 缺少引擎能力。",
                    "cluster_notes": [],
                }
            ]
        )
        with self.assertRaises(Exception) as ctx:
            self.service.generate_family_summary(family, llm_client=invented)
        self.assertIn("999", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
