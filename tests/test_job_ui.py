from __future__ import annotations

import json
import os
import time
import unittest
from unittest.mock import patch

import gradio as gr

import agent_service
import app as web_app
import job_ui
from job_repository import JobRepository, _resolve_db_path
from job_service import JobService, safe_error_message
from model_adapter import ModelCallError, redact_secrets
from tests.sample_data import H5_COCOS_RAW_JD, build_h5_cocos_extraction
from tests.test_job_extraction import create_sample, family_id


class JobReviewUiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = JobService(JobRepository(":memory:"))
        self.frontend_family = family_id(self.service, "游戏前端开发")

    def _add_application_only(self) -> int:
        outputs = job_ui.submit_application_only(
            self.service,
            company="星海互娱",
            job_title="H5 游戏前端开发工程师（Cocos/Egret）",
            raw_jd=H5_COCOS_RAW_JD,
            applied_date="2026-12-18",
            channel="BOSS直聘",
            current_hr_status="已投递",
            resume_version_id="",
            job_family_id=self.frontend_family,
            family_confirmed=True,
        )
        self.assertEqual(len(outputs), 6)
        self.assertIn("已保存投递", outputs[0])
        return int(outputs[1]["value"])

    def test_pending_hint_explains_long_structured_call(self) -> None:
        early = job_ui._pending_html(5, "正在解析 JD")
        late = job_ui._pending_html(65, "正在解析 JD")
        self.assertIn("请勿重复提交", early)
        self.assertIn("1–3 分钟", late)
        self.assertIn("已等待 <strong>65</strong> 秒", late)

    def test_create_job_review_ui_constructs_all_tabs(self) -> None:
        demo = gr.Blocks()
        with demo:
            job_ui.create_job_review_ui(self.service)
        self.assertGreater(len(demo.blocks), 250)
        self.assertGreaterEqual(len(demo.fns), 65)
        tab_labels = [
            getattr(block, "label", "")
            for block in demo.blocks.values()
            if type(block).__name__ == "Tab"
        ]
        for expected in (
            "新增投递",
            "抽取确认",
            "投递列表",
            "需求解读与自评",
            "归类分析",
            "面试复盘",
            "简历版本与漏斗",
            "设置",
        ):
            self.assertIn(expected, tab_labels)

    def test_add_confirm_self_flow_and_output_contracts(self) -> None:
        app_id = self._add_application_only()
        editable = self.service.get_editable_extraction(app_id)
        saved = job_ui.confirm_save_extraction(
            self.service,
            app_id,
            json.dumps(build_h5_cocos_extraction(), ensure_ascii=False),
            self.frontend_family,
            True,
        )
        self.assertEqual(len(saved), 12)
        self.assertIn("已校验并保存手工修改", saved[0])
        self.assertIsInstance(saved[8], str)
        self.assertEqual(saved[8], H5_COCOS_RAW_JD)
        self.assertIsInstance(saved[9], str)
        self.assertIn('"clauses"', saved[9])
        self.assertEqual(saved[10]["value"], self.frontend_family)
        self.assertTrue(saved[11]["value"])
        categories = [row[0] for row in saved[4]]
        self.assertEqual(
            categories,
            sorted(categories, key=lambda item: job_ui.CATEGORIES.index(item)),
        )
        self.assertEqual(editable["application_id"], app_id)

        confirmed = job_ui.confirm_save_application(
            self.service, app_id, self.frontend_family, True
        )
        self.assertEqual(len(confirmed), 12)
        self.assertIn("已确认抽取结果", confirmed[0])
        detail = self.service.get_application_detail(app_id)
        self.assertEqual(detail["application"]["analysis_status"], "confirmed")
        self.assertTrue(detail["application"]["job_family_confirmed"])
        self.assertTrue(any(skill["vague"] for skill in detail["skills"]))
        self.assertTrue(any(not skill["vague"] for skill in detail["skills"]))

        loaded = job_ui.self_load(self.service, app_id)
        self.assertEqual(len(loaded), 10)
        self.assertGreater(len(loaded[4]["choices"]), 0)
        first_group_id = int(detail["groups"][0]["id"])
        assessed = job_ui.self_save_assessment(
            self.service, app_id, first_group_id, "missing", "缺少对应项目证据"
        )
        self.assertEqual(len(assessed), 10)
        self.assertIn("已保存本组自评", assessed[0])
        self.assertEqual(assessed[8]["value"], "missing")
        self.assertEqual(assessed[9]["value"], "缺少对应项目证据")
        group_view = job_ui.self_select_group(self.service, app_id, first_group_id)
        self.assertEqual(len(group_view), 4)
        self.assertEqual(group_view[2]["value"], "missing")
        self.assertIn("暂不具备", group_view[1])

    def test_add_and_analyze_emits_waiting_progress(self) -> None:
        def slow_analyze(**kwargs):
            time.sleep(0.35)
            created = self.service.create_application(**kwargs)
            return {
                **created,
                "analysis_ok": True,
                "analysis_error": "",
                "analysis": {
                    "suggested_family": created["job_family_name"],
                    "from_cache": True,
                },
            }

        with patch.object(
            self.service,
            "create_and_analyze_application",
            side_effect=slow_analyze,
        ):
            outputs = list(
                job_ui.submit_application_and_analyze(
                    self.service,
                    company="慢模型公司",
                    job_title="游戏前端开发工程师",
                    raw_jd="任职要求：\n1、熟练掌握 C#。",
                    applied_date="2026-12-18",
                    channel="内推",
                    current_hr_status="已投递",
                    resume_version_id="",
                    job_family_id=self.frontend_family,
                    family_confirmed=False,
                )
            )
        self.assertGreaterEqual(len(outputs), 2)
        self.assertTrue(any("已等待" in str(item[0]) for item in outputs[:-1]))
        self.assertEqual(len(outputs[-1]), 6)
        self.assertIn("已保存投递", outputs[-1][0])
        self.assertIn("完成 JD 解析", outputs[-1][0])
        self.assertIn("建议大类", outputs[-1][0])

    def test_tampered_evidence_and_unprocessed_clause_show_chinese_errors(self) -> None:
        app_id = self._add_application_only()
        raw = build_h5_cocos_extraction()
        tampered = json.loads(json.dumps(raw, ensure_ascii=False))
        for clause in tampered["clauses"]:
            spans = clause.get("skill_spans") or []
            if spans:
                spans[0]["evidence_text"] = "1. " + spans[0]["evidence_text"]
                break
        rejected = job_ui.confirm_save_extraction(
            self.service,
            app_id,
            json.dumps(tampered, ensure_ascii=False),
            self.frontend_family,
            True,
        )
        self.assertEqual(len(rejected), 12)
        self.assertIn("操作未完成", rejected[0])
        self.assertNotIn("Traceback", rejected[0])
        detail = self.service.get_application_detail(app_id)
        self.assertEqual(detail["application"]["raw_jd"], H5_COCOS_RAW_JD)
        self.assertNotEqual(detail["application"]["analysis_status"], "confirmed")

        saved = job_ui.confirm_save_extraction(
            self.service,
            app_id,
            json.dumps(raw, ensure_ascii=False),
            self.frontend_family,
            True,
        )
        self.assertIn("已校验并保存", saved[0])
        omitted = json.loads(json.dumps(raw, ensure_ascii=False))
        omitted["clauses"] = omitted["clauses"][:-1]
        saved_omitted = job_ui.confirm_save_extraction(
            self.service,
            app_id,
            json.dumps(omitted, ensure_ascii=False),
            self.frontend_family,
            True,
        )
        self.assertIn("操作未完成", saved_omitted[0])
        self.assertIn("遗漏原始片段", saved_omitted[0])

    def test_list_appends_events_and_deletes_with_confirmation(self) -> None:
        app_id = create_sample(self.service)
        loaded = job_ui.list_load_application(self.service, app_id)
        self.assertEqual(len(loaded), 15)
        self.assertIn(f"#{app_id}", loaded[6])
        self.assertIn("星海互娱", loaded[7]["value"])
        self.assertEqual(loaded[8]["value"], "H5 游戏前端开发工程师（Cocos/Egret）")

        updated = job_ui.list_add_status_event(
            self.service,
            app_id,
            "约面",
            "HR 电话沟通后约技术面",
            "2026-12-19 10:30:00",
        )
        self.assertEqual(len(updated), 15)
        self.assertIn("已追加 HR 反应变化", updated[6])
        self.assertEqual(updated[4]["value"], "约面")
        self.assertEqual(updated[12]["value"], "")
        self.assertEqual(updated[13]["value"], "")
        events = self.service.get_application_detail(app_id)["events"]
        statuses = [item["status"] for item in events if item["event_type"] == "status"]
        self.assertEqual(statuses, ["已投递", "约面"])

        noted = job_ui.list_add_note_event(self.service, app_id, "已发送作品集说明")
        self.assertEqual(len(noted), 15)
        self.assertEqual(noted[14]["value"], "")

        cancelled = job_ui.list_delete_application(self.service, app_id, False)
        self.assertEqual(len(cancelled), 15)
        self.assertIn("操作未完成", cancelled[6])
        self.assertIsNotNone(self.service.repo.get_application(app_id))

        deleted = job_ui.list_delete_application(self.service, app_id, True)
        self.assertEqual(len(deleted), 15)
        self.assertIn("已删除投递", deleted[6])
        self.assertIsNone(self.service.repo.get_application(app_id))
        self.assertEqual(job_ui._applications_table(self.service), [])

    def test_analytics_ui_enforces_twenty_record_threshold(self) -> None:
        app_id = create_sample(self.service)
        self.service.confirm_application(
            app_id,
            job_family_id=self.frontend_family,
            family_confirmed=True,
        )
        state = job_ui.load_analytics_state(self.service, self.frontend_family)
        self.assertEqual(len(state), 7)
        self.assertEqual(state[2], [])
        self.assertIn("尚未达到 20 条", state[3])
        self.assertEqual(state[6], "")

        summary_events = list(
            job_ui.generate_analytics_summary(self.service, self.frontend_family)
        )
        self.assertIn("操作未完成", summary_events[-1][0])
        self.assertNotIn("Traceback", summary_events[-1][0])
        self.assertEqual(
            self.service.get_family_analytics(self.frontend_family)["valid_records"], 1
        )

        with patch.object(
            self.service,
            "generate_cluster_proposals",
            side_effect=ModelCallError("model timeout"),
        ):
            proposal_events = list(
                job_ui.generate_analytics_proposals(
                    self.service, self.frontend_family
                )
            )
        self.assertEqual(len(proposal_events[-1]), 2)
        self.assertIn("操作未完成", proposal_events[-1][0])

    def test_interview_ui_add_manual_edit_analytics_and_timeout_preserves_notes(self) -> None:
        app_id = create_sample(self.service)
        loaded = job_ui.interview_load_app(self.service, app_id)
        self.assertEqual(len(loaded), 12)
        self.assertEqual(loaded[0], "")

        notes = "面试官问了 Cocos 资源管理，我回答了热更新流程。"
        added = job_ui.interview_add_round(
            self.service,
            app_id,
            0,
            "技术面",
            "2026-12-19",
            "技术负责人",
            "线上",
            notes,
            "待定",
            "补充热更新方案",
        )
        self.assertEqual(len(added), 12)
        self.assertIn("已新增面试轮次", added[0])
        round_id = int(added[1]["value"])
        structured = {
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
                    "source_quote": notes,
                }
            ],
            "strengths": [],
            "weaknesses": ["热更新细节不熟"],
            "next_actions": ["复习 AssetBundle"],
        }
        manual = job_ui.interview_save_structured(
            self.service,
            app_id,
            round_id,
            json.dumps(structured, ensure_ascii=False),
        )
        self.assertEqual(len(manual), 12)
        self.assertIn("已保存手工修改的结构化复盘", manual[0])
        self.assertIn("围绕资源管理提问", manual[10])
        self.assertIn("资源管理", manual[11])
        round_view = self.service.get_interview_round_view(round_id)
        self.assertTrue(round_view["has_analysis"])
        self.assertEqual(round_view["raw_notes"], notes)

        analytics = job_ui.refresh_interview_analytics(self.service)
        self.assertEqual(len(analytics), 7)
        self.assertIn("总轮次", analytics[1])
        self.assertIn("描述性对照", analytics[6])

        saved = job_ui.interview_update_round(
            self.service,
            app_id,
            round_id,
            1,
            "技术面",
            "2026-12-19",
            "技术负责人",
            "线上",
            notes + " 追问了版本差异。",
            "待定",
            "补充热更新方案与回滚方案",
        )
        self.assertEqual(len(saved), 12)
        self.assertIn("已保存面试轮次信息", saved[0])

        with patch.object(
            self.service,
            "extract_interview_round",
            side_effect=ModelCallError("timeout api_key=sk-ui-super-secret"),
        ):
            events = list(
                job_ui.interview_extract_round(
                    self.service,
                    app_id,
                    round_id,
                    1,
                    "技术面",
                    "2026-12-19",
                    "技术负责人",
                    "线上",
                    notes + " 追问了版本差异。",
                    "待定",
                    "补充热更新方案与回滚方案",
                )
            )
        self.assertEqual(len(events[-1]), 12)
        self.assertIn("操作未完成", events[-1][0])
        self.assertNotIn("sk-ui-super-secret", events[-1][0])
        self.assertNotIn("Traceback", events[-1][0])
        self.assertIn("原始文字笔记已保留", events[-1][0])
        self.assertEqual(
            self.service.get_interview_round_view(round_id)["raw_notes"],
            notes + " 追问了版本差异。",
        )

        new_form = job_ui.interview_new_form()
        self.assertEqual(len(new_form), 12)
        self.assertIn("新的面试轮次", new_form[0])
        loaded_round = job_ui.interview_load_round(self.service, round_id)
        self.assertEqual(len(loaded_round), 11)
        self.assertIn("已载入面试轮次", loaded_round[0])
        deleted = job_ui.interview_delete_round(self.service, app_id, round_id)
        self.assertEqual(len(deleted), 12)
        self.assertIn("已删除该轮面试记录", deleted[0])

    def test_resume_version_ui_contains_no_body_and_refreshes_reports(self) -> None:
        before = job_ui.load_reports_outputs(self.service)
        self.assertEqual(len(before), 8)
        created = job_ui.version_create(
            self.service,
            "v1-游戏前端-通用",
            self.frontend_family,
            "Cocos, 性能优化",
            "突出上线项目",
        )
        self.assertEqual(len(created), 13)
        self.assertIn("已创建匿名简历版本", created[0])
        version_id = int(created[1]["value"])
        self.assertIn("Cocos", created[2][0][3])
        self.assertNotIn("正文", created[2][0][4])
        self.assertTrue(created[3]["choices"])
        self.assertIn("描述性", created[12])

        loaded = job_ui.version_select_load(self.service, version_id)
        self.assertEqual(len(loaded), 5)
        self.assertEqual(loaded[1]["value"], "v1-游戏前端-通用")
        self.assertEqual(loaded[3]["value"], "Cocos，性能优化")

        updated = job_ui.version_update(
            self.service,
            version_id,
            "v2-游戏前端-突出Cocos上线项目",
            self.frontend_family,
            "Cocos Creator, 性能优化, 上线项目",
            "仅更新声明标签",
        )
        self.assertEqual(len(updated), 13)
        self.assertIn("已保存匿名简历版本", updated[0])
        self.assertEqual(updated[2][0][1], "v2-游戏前端-突出Cocos上线项目")

        app_id = create_sample(self.service)
        self.service.update_application_metadata(
            app_id,
            resume_version_id=version_id,
            update_resume_version=True,
        )
        reports = job_ui.load_reports_outputs(self.service, "")
        self.assertEqual(len(reports), 8)
        self.assertGreaterEqual(len(reports[1]), 1)
        self.assertIn("样本不足", str(reports[2]))

        deleted = job_ui.version_delete(self.service, version_id)
        self.assertEqual(len(deleted), 17)
        self.assertIn("已删除该匿名简历版本", deleted[0])
        self.assertIsNone(deleted[1]["value"])
        self.assertEqual(deleted[13]["value"], "")
        self.assertIsNone(
            self.service.get_application_detail(app_id)["application"][
                "resume_version_id"
            ]
        )

    def test_settings_panels_and_secret_redaction(self) -> None:
        alias = job_ui.alias_save(self.service, "幻引擎", "UE")
        self.assertEqual(len(alias), 5)
        self.assertIn("已保存引擎别名", alias[0])
        self.assertTrue(alias[3]["value"] == "" and alias[4]["value"] == "")
        alias_id = next(
            item["id"]
            for item in self.service.list_engine_aliases()
            if item["alias"] == "幻引擎"
        )
        alias_removed = job_ui.alias_delete(self.service, alias_id)
        self.assertEqual(len(alias_removed), 3)
        self.assertIn("已删除该引擎别名", alias_removed[0])

        family = job_ui.family_create(self.service, "测试大类", "用于验证设置页")
        self.assertEqual(len(family), 9)
        new_family_id = int(family[2]["value"])
        self.assertIn("已新增岗位大类", family[0])
        family_updated = job_ui.family_update(
            self.service, new_family_id, "测试大类2", "更新说明"
        )
        self.assertEqual(len(family_updated), 9)
        family_removed = job_ui.family_delete(self.service, new_family_id)
        self.assertEqual(len(family_removed), 9)
        self.assertIn("已删除岗位大类", family_removed[0])

        status = job_ui.status_create(self.service, "笔试邀约", "interview")
        self.assertEqual(len(status), 5)
        new_status_id = next(
            item["id"]
            for item in self.service.list_status_options()
            if item["name"] == "笔试邀约"
        )
        status_removed = job_ui.status_delete(self.service, new_status_id)
        self.assertEqual(len(status_removed), 5)
        self.assertIn("已删除该自定义状态", status_removed[0])

        cluster_created = job_ui.cluster_save(
            self.service,
            self.frontend_family,
            None,
            "测试能力簇界面",
            "说明",
            '[{"member_key": "TestSkill", "keywords": ["TestSkill"]}]',
        )
        self.assertEqual(len(cluster_created), 6)
        self.assertIn("v1", cluster_created[0])
        new_cluster_id = int(cluster_created[2]["value"])
        cluster_updated = job_ui.cluster_save(
            self.service,
            self.frontend_family,
            new_cluster_id,
            "测试能力簇界面",
            "更新说明",
            '[{"member_key": "TestSkill", "keywords": ["TestSkill", "TSkill"]}]',
        )
        self.assertEqual(len(cluster_updated), 6)
        self.assertIn("v2", cluster_updated[0])
        newest_cluster_id = int(cluster_updated[2]["value"])
        selected = job_ui.cluster_select_load(
            self.service, self.frontend_family, newest_cluster_id
        )
        self.assertEqual(len(selected), 4)
        self.assertIn("TSkill", selected[3]["value"])
        panel = job_ui._cluster_panel(self.service, self.frontend_family)
        self.assertEqual(len(panel), 5)

        threshold = job_ui.threshold_save(self.service, 4)
        self.assertEqual(len(threshold), 2)
        self.assertEqual(threshold[1]["value"], 4)
        invalid_threshold = job_ui.threshold_save(self.service, 0)
        self.assertIn("操作未完成", invalid_threshold[0])

        with patch.object(
            self.service,
            "get_model_status",
            return_value={
                "ok": False,
                "error": "AuthenticationError api_key=sk-ui-super-secret",
            },
        ):
            card = job_ui._model_status_html(self.service)
        self.assertIn("模型配置未就绪", card)
        self.assertNotIn("sk-ui-super-secret", card)
        self.assertTrue("仍可录入" in card or "model" in card.lower())

        with patch.object(
            self.service,
            "get_model_status",
            return_value={
                "ok": True,
                "provider": "mock-provider",
                "model": "mock-model",
                "base_url": "http://127.0.0.1:9",
            },
        ):
            ready = job_ui._model_status_html(self.service)
        self.assertIn("已配置", ready)
        self.assertIn("mock-model", ready)
        self.assertNotIn("sk-ui-super-secret", ready)

    def test_safe_error_redaction_and_default_db_path_override(self) -> None:
        secret = "sk-unit-test-secret-value"
        with patch.dict(os.environ, {"LLM_API_KEY": secret}, clear=False):
            message = safe_error_message(
                ModelCallError(f"Authentication failed for api_key={secret}")
            )
            self.assertNotIn(secret, message)
            self.assertIn("api_key=***", message)
            self.assertNotIn(secret, redact_secrets(f"Bearer {secret}"))
        with patch.dict(
            os.environ, {"HELLOAGENTS_JOBS_DB": "D:/tmp/custom_jobs.db"}, clear=False
        ):
            self.assertTrue(_resolve_db_path().endswith("custom_jobs.db"))
        with patch.dict(os.environ, {"HELLOAGENTS_JOBS_DB": ""}, clear=False):
            default_path = _resolve_db_path()
            self.assertTrue(default_path.endswith(os.path.join("data", "helloagents_jobs.db")))


class OriginalAgentRegressionTest(unittest.TestCase):
    def test_modes_new_chat_and_mode_switch_reset_session(self) -> None:
        self.assertEqual(len(agent_service.MODES), 5)
        self.assertIn(agent_service.DEFAULT_MODE, agent_service.MODES)
        self.assertIn("基础对话", agent_service.MODE_DESCRIPTIONS)
        with patch.object(web_app, "drop_session") as dropped:
            history, status = web_app.handle_mode_change(
                "session-1", agent_service.DEFAULT_MODE
            )
            self.assertEqual(history, [])
            self.assertIn("已切换到", status)
            dropped.assert_called_once_with("session-1")
        with patch.object(web_app, "drop_session") as dropped:
            message, history, status = web_app.clear_conversation("session-2")
            self.assertEqual((message, history), ("", []))
            self.assertIn("已开始新对话", status)
            dropped.assert_called_once_with("session-2")

    def test_chat_wait_timer_and_completion(self) -> None:
        def slow_turn(session_id, mode_label, prompt):
            time.sleep(0.3)
            return "resolved-session", f"收到：{prompt}"

        with patch.object(web_app, "run_turn", side_effect=slow_turn):
            events = list(
                web_app.chat_response(
                    "你好", [], agent_service.DEFAULT_MODE, None
                )
            )
        self.assertGreaterEqual(len(events), 2)
        self.assertTrue(any("已等待" in str(event[3]) for event in events[:-1]))
        last = events[-1]
        self.assertEqual(last[0], "")
        self.assertEqual(last[2], "resolved-session")
        self.assertIn("收到：你好", last[1][-1]["content"])
        self.assertIn("本次思考用时", last[1][-1]["content"])
        self.assertIn("回复完成", last[3])

    def test_chat_model_failure_is_handled_without_traceback(self) -> None:
        with patch.object(
            web_app, "run_turn", side_effect=RuntimeError("timeout contacting model")
        ):
            events = list(
                web_app.chat_response(
                    "测试失败", [], agent_service.DEFAULT_MODE, "sid"
                )
            )
        last = events[-1]
        self.assertIn("调用模型失败", last[1][-1]["content"])
        self.assertIn("调用失败", last[3])
        self.assertNotIn("Traceback", last[1][-1]["content"])

    def test_model_status_card_and_examples_still_present(self) -> None:
        card = web_app.model_status_html()
        self.assertNotIn("Traceback", card)
        self.assertTrue("模型连接" in card or "模型配置未就绪" in card)
        datasets = [
            block
            for block in web_app.demo.blocks.values()
            if type(block).__name__ == "Dataset"
            and getattr(block, "label", "") == "点击填入输入框"
        ]
        self.assertEqual(len(datasets), 1)
        self.assertEqual(len(datasets[0].samples), 3)
        self.assertEqual(
            datasets[0].samples[0][1], agent_service.DEFAULT_MODE
        )


if __name__ == "__main__":
    unittest.main()
