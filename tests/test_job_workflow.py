from __future__ import annotations

import unittest

from job_repository import JobRepository
from job_service import JobService
from tests.sample_data import H5_COCOS_RAW_JD
from tests.test_job_extraction import create_sample, family_id


class JobWorkflowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = JobService(JobRepository(":memory:"))

    def test_status_history_is_appended_and_interruption_preserved(self) -> None:
        family = family_id(self.service, "游戏前端开发")
        created = self.service.create_application(
            company="时间线公司",
            job_title="游戏前端开发工程师",
            raw_jd=H5_COCOS_RAW_JD,
            applied_date="2026-12-18",
            current_hr_status="已投递",
            interruption_reason="等待流程推进",
            job_family_id=family,
            job_family_confirmed=True,
        )
        app_id = created["application_id"]
        self.service.add_status_event(
            app_id, status="约面", note="HR 电话沟通", happened_at="2026-12-18T10:30:00+08:00"
        )
        self.service.add_status_event(
            app_id, status="已拒绝", note="岗位暂停", happened_at="2026-12-19T09:00:00+08:00"
        )
        detail = self.service.get_application_detail(app_id)
        self.assertEqual(detail["application"]["current_hr_status"], "已拒绝")
        self.assertEqual(detail["application"]["interruption_reason"], "等待流程推进")
        status_events = [item for item in detail["events"] if item["event_type"] == "status"]
        self.assertEqual(
            [item["status"] for item in status_events], ["已投递", "约面", "已拒绝"]
        )
        self.assertTrue(any(item["event_type"] == "interruption" for item in detail["events"]))

    def test_resume_versions_forbid_body_and_attribution_uses_declarations(self) -> None:
        family = family_id(self.service, "游戏前端开发")
        columns = self.service.repo.connection()
        with columns as conn:
            names = {
                row["name"].lower()
                for row in conn.execute("PRAGMA table_info(resume_versions)").fetchall()
            }
        for forbidden in ("content", "body", "resume_text", "raw_text", "file", "attachment"):
            self.assertNotIn(forbidden, names)
        with self.assertRaises(Exception) as ctx:
            self.service.create_resume_version(label="非法版本", content="完整简历正文")
        self.assertEqual(getattr(ctx.exception, "code", ""), "RESUME_BODY_FORBIDDEN")
        version_id = self.service.create_resume_version(
            label="v1-游戏前端-通用",
            target_job_family_id=family,
            highlights=["Cocos", "性能优化"],
            note="突出上线项目",
        )
        app_id = create_sample(self.service)
        self.service.update_application_metadata(
            app_id,
            resume_version_id=version_id,
            update_resume_version=True,
        )
        report = self.service.get_resume_attribution_report()
        self.assertEqual(len(report["versions"]), 1)
        self.assertEqual(report["versions"][0]["highlights"], ["Cocos", "性能优化"])
        self.assertIn("未保存或分析简历正文", report["disclaimer"])
        diffusion = report["versions"][0]["overall"]
        self.assertEqual(diffusion["total_applications"], 1)
        self.assertFalse(diffusion["sample_sufficient"])
        self.assertIsNone(diffusion["response_rate"])

    def test_twenty_record_threshold_and_reproducible_ranking(self) -> None:
        family = family_id(self.service, "游戏前端开发")
        for index in range(19):
            self._create_valid_sample(index, family)
        before = self.service.get_family_analytics(family)
        self.assertEqual(before["valid_records"], 19)
        self.assertFalse(before["threshold_met"])
        self.assertEqual(before["repeated_missing"], [])
        self.assertIn("尚不能形成", before["threshold_message"])

        self._create_valid_sample(19, family)
        after = self.service.get_family_analytics(family)
        self.assertEqual(after["valid_records"], 20)
        self.assertTrue(after["threshold_met"])
        self.assertEqual(
            [item["name"] for item in after["clusters"][:4]],
            ["引擎与工具", "编程基础", "客户端功能实现", "性能优化"],
        )
        engine = next(item for item in after["clusters"] if item["name"] == "引擎与工具")
        self.assertEqual(engine["demand_jd_count"], 20)
        self.assertEqual(engine["missing_jd_count"], 20)
        self.assertEqual(engine["gap_weight"], 60)
        programming = next(
            item for item in after["clusters"] if item["name"] == "编程基础"
        )
        self.assertEqual(programming["missing_jd_count"], 15)
        self.assertEqual(programming["gap_weight"], 45)
        collaboration = next(
            item for item in after["clusters"] if item["name"] == "协作交付"
        )
        self.assertEqual(collaboration["missing_jd_count"], 2)
        self.assertFalse(collaboration["repeated_missing"])
        again = self.service.get_family_analytics(family)
        self.assertEqual(
            [
                (
                    item["name"],
                    item["demand_jd_count"],
                    item["required_jd_count"],
                    item["bonus_jd_count"],
                    item["missing_jd_count"],
                    item["gap_weight"],
                )
                for item in again["clusters"]
            ],
            [
                (
                    item["name"],
                    item["demand_jd_count"],
                    item["required_jd_count"],
                    item["bonus_jd_count"],
                    item["missing_jd_count"],
                    item["gap_weight"],
                )
                for item in after["clusters"]
            ],
        )

    def _create_valid_sample(self, index: int, family: int) -> int:
        app_id = create_sample(self.service, company=f"演示公司{index + 1}")
        detail = self.service.get_application_detail(app_id)
        groups = sorted(detail["groups"], key=lambda item: item["id"])
        self.assertEqual(len(groups), 9)

        def rating_for(group_index: int) -> str:
            if group_index in (1, 7, 8):
                return "missing"
            if group_index == 5:
                return "missing" if index < 15 else "have_evidence"
            if group_index == 0:
                return "missing" if index < 10 else "have_evidence"
            if group_index == 2:
                return "missing" if index < 5 else "have_evidence"
            if group_index in (4, 6):
                return "missing" if index < 2 else "have_evidence"
            return "have_evidence"

        for group_index, group in enumerate(groups):
            self.service.update_self_assessment(
                app_id, int(group["id"]), rating_for(group_index)
            )
        self.service.confirm_application(
            app_id, job_family_id=family, family_confirmed=True
        )
        return app_id

    def test_unclassified_records_never_enter_statistics(self) -> None:
        unclassified = family_id(self.service, "未分类")
        app_id = create_sample(self.service, confirmed=False)
        self.service.set_job_family(app_id, family_id=unclassified, confirmed=False)
        analytics = self.service.get_family_analytics(unclassified)
        self.assertEqual(analytics["valid_records"], 0)
        self.assertFalse(analytics["threshold_met"])
        self.assertEqual(analytics["repeated_missing"], [])

    def test_delete_impact_and_application_cascade(self) -> None:
        app_id = create_sample(self.service, company="待删除公司")
        self.service.add_note_event(app_id, "备注")
        text = self.service.delete_impact_text(app_id)
        self.assertIn("状态/备注事件", text)
        with self.assertRaises(Exception):
            self.service.delete_application(app_id, confirmed=False)
        message = self.service.delete_application(app_id, confirmed=True)
        self.assertIn("已删除", message)
        with self.assertRaises(Exception):
            self.service.get_application_detail(app_id)


if __name__ == "__main__":
    unittest.main()
