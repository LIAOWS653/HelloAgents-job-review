"""求职复盘模块的业务服务层；Gradio 前端只调用这里。"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from job_analytics import (
    apply_cluster_proposals as analytics_apply_cluster_proposals,
    extract_interview_result,
    generate_cluster_proposals as analytics_generate_cluster_proposals,
    generate_family_summary as analytics_generate_family_summary,
    get_cached_cluster_proposals as analytics_get_cached_cluster_proposals,
    get_cached_family_summary as analytics_get_cached_family_summary,
    get_family_analytics,
    get_funnel_report,
    get_interview_analytics,
    get_resume_attribution_report,
    save_edited_interview_result,
)
from job_extraction import (
    analyze_application as extraction_analyze_application,
    confirm_application as extraction_confirm_application,
    get_editable_extraction,
    save_edited_extraction,
)
from job_models import (
    CATEGORIES,
    DISPOSITION_LABELS,
    IDENTITY_FIELDS,
    INTERVIEW_RESULTS,
    PRIORITY_LABELS,
    SELF_RATING_LABELS,
    SELF_RATINGS,
    ResumeBodyForbiddenError,
    ValidationError,
    shanghai_day_start,
    sha256_text,
    today_shanghai,
    validate_date_string,
    validate_datetime_string,
)
from job_repository import JobRepository
from job_rules import (
    segment_job_description,
    suggest_job_family,
)
from model_adapter import (
    ModelCallError,
    ModelNotConfiguredError,
    ModelOutputError,
    get_model_status as adapter_model_status,
    redact_secrets,
)

FORBIDDEN_RESUME_KEYS = {
    "content",
    "body",
    "resume_text",
    "resume_body",
    "raw_text",
    "file",
    "files",
    "attachment",
    "attachments",
    "screenshot",
    "screenshots",
    "image",
    "images",
}


def _parse_highlights(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = re.split(r"[,，\n]", value)
    elif isinstance(value, (list, tuple)):
        raw_items = list(value)
    else:
        raise ValidationError("版本重点主题必须是逗号分隔文本或数组。")
    cleaned: list[str] = []
    for item in raw_items:
        text = str(item).strip()[:80]
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _requires_family_confirmation(
    family: dict[str, Any] | None,
) -> bool:
    return bool(family is not None and family["name"] != "未分类")


class JobService:
    def __init__(self, repository: JobRepository | None = None) -> None:
        self.repo = repository or JobRepository()

    # ------------------------------------------------------------------
    # 模型与字典
    # ------------------------------------------------------------------
    def get_model_status(self) -> dict[str, Any]:
        return adapter_model_status()

    def list_job_families(self) -> list[dict[str, Any]]:
        return self.repo.list_job_families()

    def list_status_options(self) -> list[dict[str, Any]]:
        return self.repo.list_status_options()

    def list_engine_aliases(self) -> list[dict[str, Any]]:
        return self.repo.list_engine_aliases()

    def list_resume_versions(self) -> list[dict[str, Any]]:
        return self.repo.list_resume_versions()

    def get_settings_view(self) -> dict[str, Any]:
        return {
            "model_status": self.get_model_status(),
            "repeat_missing_threshold": self.get_repeat_missing_threshold(),
            "job_families": self.repo.list_job_families(),
            "status_options": self.repo.list_status_options(),
            "engine_aliases": self.repo.list_engine_aliases(),
            "resume_versions": self.repo.list_resume_versions(),
        }

    def get_repeat_missing_threshold(self) -> int:
        raw = self.repo.get_setting("repeat_missing_threshold", "3")
        try:
            value = int(str(raw))
        except (TypeError, ValueError):
            return 3
        return value if value >= 1 else 3

    def set_repeat_missing_threshold(self, value: Any) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValidationError("“反复缺”阈值必须是正整数。") from exc
        if not 1 <= parsed <= 1000:
            raise ValidationError("“反复缺”阈值必须在 1–1000 之间。")
        self.repo.set_setting("repeat_missing_threshold", str(parsed))
        return parsed

    # ------------------------------------------------------------------
    # 新增投递与 JD 抽取
    # ------------------------------------------------------------------
    def create_application(
        self,
        *,
        company: str,
        job_title: str,
        raw_jd: str,
        applied_date: str | None = None,
        channel: str = "其他",
        current_hr_status: str = "已投递",
        interruption_reason: str = "",
        job_family_id: int | None = None,
        job_family_confirmed: bool = False,
        resume_version_id: int | None = None,
    ) -> dict[str, Any]:
        company_clean = (company or "").strip()
        title_clean = (job_title or "").strip()
        if not company_clean:
            raise ValidationError("公司名称不能为空。")
        if not title_clean:
            raise ValidationError("岗位名称不能为空。")
        if not isinstance(raw_jd, str) or not raw_jd.strip():
            raise ValidationError("请粘贴原始 JD 原文；原文保存后不可修改。")
        if len(raw_jd) > 200_000:
            raise ValidationError("JD 原文过长，请控制在 20 万字符以内。")
        if len(company_clean) > 160 or len(title_clean) > 200:
            raise ValidationError("公司名称或岗位名称过长。")
        date_value = validate_date_string(applied_date or today_shanghai())
        channel_clean = (channel or "").strip()[:80] or "其他"
        status_clean = (current_hr_status or "").strip()[:80] or "已投递"
        if self.repo.get_status_option(status_clean) is None:
            self.repo.create_status_option(status_clean, stage="other", sort_order=200)
        if resume_version_id is not None:
            if self.repo.get_resume_version(resume_version_id) is None:
                raise ValidationError("选择的简历版本不存在。")

        selected_family: dict[str, Any] | None = None
        if job_family_id is not None:
            selected_family = self.repo.get_job_family(job_family_id)
            if selected_family is None:
                raise ValidationError("选择的岗位大类不存在。")
        else:
            suggestion = suggest_job_family(title_clean, raw_jd)
            selected_family = self.repo.get_job_family_by_name(suggestion)
        resolved_family_id = (
            int(selected_family["id"]) if selected_family is not None else None
        )
        confirmed = bool(
            job_family_confirmed
            and resolved_family_id is not None
            and _requires_family_confirmation(selected_family)
        )

        segments = segment_job_description(raw_jd)
        application_id = self.repo.create_application(
            company=company_clean,
            job_title=title_clean,
            raw_jd=raw_jd,
            raw_jd_hash=sha256_text(raw_jd),
            applied_date=date_value,
            channel=channel_clean,
            current_hr_status=status_clean,
            interruption_reason=(interruption_reason or "").strip()[:1000],
            job_family_id=resolved_family_id,
            job_family_confirmed=confirmed,
            resume_version_id=resume_version_id,
            status_happened_at=shanghai_day_start(date_value),
        )
        try:
            self.repo.insert_clauses(
                application_id,
                [
                    {
                        "clause_key": item.clause_key,
                        "section": item.section,
                        "item_no": item.item_no,
                        "raw_text": item.raw_text,
                        "start_offset": item.start_offset,
                        "end_offset": item.end_offset,
                        "bonus_section": item.bonus_section,
                    }
                    for item in segments
                ],
            )
        except Exception:
            self.repo.delete_application(application_id)
            raise
        return {
            "application_id": application_id,
            "clause_count": len(segments),
            "job_family_id": resolved_family_id,
            "job_family_name": selected_family["name"] if selected_family else "未分类",
            "job_family_confirmed": confirmed,
        }

    def create_and_analyze_application(
        self,
        *,
        company: str,
        job_title: str,
        raw_jd: str,
        applied_date: str | None = None,
        channel: str = "其他",
        current_hr_status: str = "已投递",
        interruption_reason: str = "",
        job_family_id: int | None = None,
        job_family_confirmed: bool = False,
        resume_version_id: int | None = None,
        llm_client: Any | None = None,
    ) -> dict[str, Any]:
        created = self.create_application(
            company=company,
            job_title=job_title,
            raw_jd=raw_jd,
            applied_date=applied_date,
            channel=channel,
            current_hr_status=current_hr_status,
            interruption_reason=interruption_reason,
            job_family_id=job_family_id,
            job_family_confirmed=job_family_confirmed,
            resume_version_id=resume_version_id,
        )
        application_id = int(created["application_id"])
        try:
            analyzed = self.analyze_application(
                application_id, llm_client=llm_client
            )
            return {
                **created,
                "analysis_ok": True,
                "analysis_error": "",
                "analysis": analyzed,
            }
        except Exception as exc:
            # 原始 JD、片段、投递事件已先保存，失败不回滚这些数据。
            message = safe_error_message(exc)
            self.repo.update_application_analysis(
                application_id, analysis_error=message
            )
            return {
                **created,
                "analysis_ok": False,
                "analysis_error": message,
                "analysis": None,
            }

    def analyze_application(
        self, application_id: int, *, llm_client: Any | None = None
    ) -> dict[str, Any]:
        return extraction_analyze_application(
            self.repo, application_id, llm_client=llm_client
        )

    def get_editable_extraction(self, application_id: int) -> dict[str, Any]:
        return get_editable_extraction(self.repo, application_id)

    def save_edited_extraction_text(
        self,
        application_id: int,
        json_text: str,
        *,
        summary: str | None = None,
    ) -> dict[str, Any]:
        try:
            raw = json.loads(json_text or "")
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"编辑内容不是合法 JSON：第 {exc.lineno} 行第 {exc.colno} 列附近语法有误。"
            ) from exc
        return save_edited_extraction(
            self.repo, application_id, raw, summary=summary
        )

    def confirm_application(
        self,
        application_id: int,
        *,
        job_family_id: int | None,
        family_confirmed: bool,
        suggested_family_name: str | None = None,
    ) -> dict[str, Any]:
        return extraction_confirm_application(
            self.repo,
            application_id,
            job_family_id=job_family_id,
            family_confirmed=family_confirmed,
            suggested_family_name=suggested_family_name,
        )

    # ------------------------------------------------------------------
    # 投递列表、详情与事件
    # ------------------------------------------------------------------
    def list_applications_view(self) -> list[dict[str, Any]]:
        apps = self.repo.list_applications()
        rows: list[dict[str, Any]] = []
        for app in apps:
            group_count = int(app.get("group_count") or 0)
            unrated_count = int(app.get("unrated_count") or 0)
            rated_count = max(0, group_count - unrated_count)
            if group_count == 0:
                assessment = "无要求组"
            else:
                assessment = f"{rated_count}/{group_count}（{rated_count * 100 // group_count}%）"
            status_map = {
                "pending": "待解析",
                "review": "待确认",
                "confirmed": "已确认",
                "failed": "解析失败",
            }
            family_confirmed = bool(app.get("job_family_confirmed"))
            latest_change = (
                f"{app.get('latest_status') or app.get('current_hr_status')} @ "
                f"{app.get('latest_event_at') or app.get('updated_at')}"
            )
            rows.append(
                {
                    **app,
                    "family_confirmed_label": "已确认" if family_confirmed else "未确认",
                    "analysis_status_label": status_map.get(
                        app.get("analysis_status"), str(app.get("analysis_status"))
                    ),
                    "assessment_completion": assessment,
                    "unrated_count": unrated_count,
                    "rated_count": rated_count,
                    "latest_change": latest_change,
                }
            )
        return rows

    def get_delete_impact(self, application_id: int) -> dict[str, int]:
        return self.repo.get_delete_impact(application_id)

    def delete_impact_text(self, application_id: int) -> str:
        app = self.repo.get_application(application_id)
        if app is None:
            return "未选择有效投递。"
        impact = self.repo.get_delete_impact(application_id)
        return (
            f"删除「{app['company']} · {app['job_title']}」将永久删除："
            f"状态/备注事件 {impact['events']} 条、JD 片段 {impact['clauses']} 条、"
            f"要求组 {impact['groups']} 个、能力项 {impact['skills']} 条、"
            f"身份条件 {impact['identities']} 条、岗位信号 {impact['signals']} 条、"
            f"面试记录 {impact['interviews']} 条。"
            "关联的简历版本和能力簇字典不会被删除。此操作不可撤销。"
        )

    def delete_application(
        self, application_id: int, *, confirmed: bool = False
    ) -> str:
        if not confirmed:
            raise ValidationError("请先勾选确认删除，并核对删除影响。")
        app = self.repo.get_application(application_id)
        if app is None:
            raise ValidationError("投递记录不存在。")
        impact = self.repo.get_delete_impact(application_id)
        self.repo.delete_application(application_id)
        return (
            f"已删除投递「{app['company']} · {app['job_title']}」及其 "
            f"{impact['events']} 条事件、{impact['groups']} 个要求组、"
            f"{impact['skills']} 条能力项、{impact['interviews']} 条面试记录。"
        )

    def update_application_metadata(
        self,
        application_id: int,
        *,
        company: str | None = None,
        job_title: str | None = None,
        applied_date: str | None = None,
        channel: str | None = None,
        interruption_reason: str | None = None,
        job_family_id: int | None = None,
        job_family_confirmed: bool | None = None,
        resume_version_id: int | None = None,
        update_resume_version: bool = False,
    ) -> None:
        if applied_date is not None:
            applied_date = validate_date_string(applied_date)
        if company is not None and not company.strip():
            raise ValidationError("公司名称不能为空。")
        if job_title is not None and not job_title.strip():
            raise ValidationError("岗位名称不能为空。")
        if job_family_id is not None:
            family = self.repo.get_job_family(job_family_id)
            if family is None:
                raise ValidationError("岗位大类不存在。")
            if family["name"] == "未分类" and job_family_confirmed:
                raise ValidationError("未分类不能标记为已确认岗位大类。")
        self.repo.update_application_metadata(
            application_id,
            company=company,
            job_title=job_title,
            applied_date=applied_date,
            channel=channel,
            interruption_reason=interruption_reason,
            job_family_id=job_family_id,
            job_family_confirmed=job_family_confirmed,
            resume_version_id=resume_version_id,
            update_resume_version=update_resume_version,
        )

    def set_job_family(
        self, application_id: int, *, family_id: int | None, confirmed: bool
    ) -> None:
        if family_id is None:
            unclassified = self.repo.get_job_family_by_name("未分类")
            if unclassified is None:
                raise ValidationError("系统缺少“未分类”岗位大类。")
            family_id = int(unclassified["id"])
        family = self.repo.get_job_family(family_id)
        if family is None:
            raise ValidationError("岗位大类不存在。")
        if family["name"] == "未分类":
            confirmed = False
        self.repo.update_application_metadata(
            application_id,
            job_family_id=family_id,
            job_family_confirmed=confirmed,
        )

    def add_status_event(
        self,
        application_id: int,
        *,
        status: str,
        note: str = "",
        happened_at: str | None = None,
        allow_custom: bool = True,
    ) -> int:
        clean_status = (status or "").strip()
        if not clean_status:
            raise ValidationError("HR 反应/状态不能为空。")
        if self.repo.get_status_option(clean_status) is None:
            if not allow_custom:
                raise ValidationError("状态不在设置中，请先在设置页添加。")
            self.repo.create_status_option(clean_status[:80], stage="other", sort_order=200)
        event_time = None
        if happened_at and str(happened_at).strip():
            event_time = validate_datetime_string(str(happened_at))
        return self.repo.add_status_event(
            application_id,
            status=clean_status[:80],
            note=note,
            happened_at=event_time,
        )

    def add_note_event(self, application_id: int, note: str) -> int:
        return self.repo.add_note_event(application_id, note)

    def get_application_detail(self, application_id: int) -> dict[str, Any]:
        app = self.repo.get_application(application_id)
        if app is None:
            raise ValidationError("投递记录不存在。")
        events = self.repo.list_events(application_id)
        bundle = self.repo.get_extraction_raw(application_id)
        clauses = bundle["clauses"]
        groups_raw = bundle["groups"]
        skills = bundle["skills"]
        identities = bundle["identity_requirements"] if "identity_requirements" in bundle else bundle["identities"]
        signals = bundle["signals"]

        group_keys = {int(group["id"]): f"g{index + 1}" for index, group in enumerate(groups_raw)}
        skills_by_group: dict[int, list[dict[str, Any]]] = {}
        for skill in skills:
            enriched = {
                **skill,
                "group_key": group_keys.get(int(skill["requirement_group_id"]), ""),
                "priority_label": PRIORITY_LABELS.get(skill["priority"], skill["priority"]),
                "vague_label": "需具体核验" if skill["vague"] else "可具体核验",
            }
            skills_by_group.setdefault(int(skill["requirement_group_id"]), []).append(enriched)
        groups: list[dict[str, Any]] = []
        for group in groups_raw:
            group_id = int(group["id"])
            items = skills_by_group.get(group_id, [])
            primary = [item for item in items if not int(item["is_duplicate_mention"])]
            groups.append(
                {
                    **group,
                    "group_key": group_keys[group_id],
                    "priority_label": PRIORITY_LABELS.get(group["priority"], group["priority"]),
                    "self_rating_label": SELF_RATING_LABELS.get(
                        group["self_rating"], group["self_rating"]
                    ),
                    "mode_label": "任选其一" if group["mode"] == "any" else "单项/复合要求",
                    "primary_count": len(primary),
                    "duplicate_count": len(items) - len(primary),
                    "items": items,
                }
            )
        rated_groups = sum(1 for group in groups if group["self_rating"] != "unrated")
        unrated_groups = len(groups) - rated_groups
        coverage = (rated_groups / len(groups) * 100.0) if groups else 0.0

        identity_items = [
            {
                **item,
                "priority_label": PRIORITY_LABELS.get(item["priority"], item["priority"]),
            }
            for item in identities
        ]
        identity_by_field: dict[str, list[dict[str, Any]]] = {
            field: [] for field in IDENTITY_FIELDS
        }
        for item in identity_items:
            identity_by_field.setdefault(item["field_name"], []).append(item)
        identity_profile: list[dict[str, Any]] = []
        for field in IDENTITY_FIELDS:
            explicit = identity_by_field.get(field, [])
            if explicit:
                identity_profile.extend(explicit)
            else:
                identity_profile.append(
                    {
                        "field_name": field,
                        "raw_value": "未提及",
                        "normalized_value": "未提及",
                        "priority": "unknown",
                        "priority_label": "未知",
                        "preferred_marker": "",
                        "priority_reason": "JD 未明确提及，不由年限等其他条件推断。",
                        "evidence_text": "",
                        "start_offset": None,
                        "end_offset": None,
                    }
                )

        enriched_skills = [
            {
                **skill,
                "group_key": group_keys.get(int(skill["requirement_group_id"]), ""),
                "priority_label": PRIORITY_LABELS.get(skill["priority"], skill["priority"]),
                "vague_label": "需具体核验" if skill["vague"] else "可具体核验",
            }
            for skill in skills
        ]
        skills_by_category = {category: [] for category in CATEGORIES}
        for skill_view in enriched_skills:
            skills_by_category.setdefault(skill_view["category"], []).append(skill_view)

        noise_clauses = [
            {
                **clause,
                "disposition_label": DISPOSITION_LABELS.get(
                    clause.get("disposition") or "", "未处理"
                ),
            }
            for clause in clauses
            if clause.get("disposition") == "noise"
        ]
        unprocessed_clauses = [
            clause for clause in clauses if clause.get("disposition") is None
        ]
        clause_views = [
            {
                **clause,
                "disposition_label": DISPOSITION_LABELS.get(
                    clause.get("disposition") or "", "未处理"
                ),
            }
            for clause in clauses
        ]
        signal_views = [
            {
                **signal,
                "priority_label": PRIORITY_LABELS.get(
                    signal.get("priority") or "unknown", "未知"
                ),
            }
            for signal in signals
        ]
        status_map = {
            "pending": "待解析",
            "review": "待确认",
            "confirmed": "已确认",
            "failed": "解析失败",
        }
        return {
            "application": {
                **app,
                "analysis_status_label": status_map.get(
                    app["analysis_status"], app["analysis_status"]
                ),
                "family_confirmed_label": "已确认"
                if app["job_family_confirmed"]
                else "未确认",
            },
            "events": events,
            "clauses": clause_views,
            "groups": groups,
            "skills": enriched_skills,
            "skills_by_category": skills_by_category,
            "identity": identity_items,
            "identity_profile": identity_profile,
            "signals": signal_views,
            "noise_clauses": noise_clauses,
            "unprocessed_clauses": unprocessed_clauses,
            "assessment": {
                "group_count": len(groups),
                "rated_count": rated_groups,
                "unrated_count": unrated_groups,
                "coverage_percent": coverage,
            },
            "summary": app.get("ai_summary") or "",
        }

    def update_self_assessment(
        self,
        application_id: int,
        group_id: int,
        rating: str,
        note: str = "",
    ) -> dict[str, Any]:
        if rating not in SELF_RATINGS:
            raise ValidationError("自评状态必须是未检查、有证据、不确定或暂不具备。")
        self.repo.update_self_assessment(
            application_id, group_id, rating=rating, note=note
        )
        return self.get_application_detail(application_id)

    # ------------------------------------------------------------------
    # 归类分析
    # ------------------------------------------------------------------
    def get_family_analytics(self, family_id: int) -> dict[str, Any]:
        return get_family_analytics(self.repo, family_id)

    def get_cached_family_summary(self, family_id: int) -> dict[str, Any] | None:
        return analytics_get_cached_family_summary(self.repo, family_id)

    def generate_family_summary(
        self, family_id: int, *, llm_client: Any | None = None
    ) -> dict[str, Any]:
        return analytics_generate_family_summary(
            self.repo, family_id, llm_client=llm_client
        )

    def get_cached_cluster_proposals(self, family_id: int) -> dict[str, Any] | None:
        return analytics_get_cached_cluster_proposals(self.repo, family_id)

    def generate_cluster_proposals(
        self, family_id: int, *, llm_client: Any | None = None
    ) -> dict[str, Any]:
        return analytics_generate_cluster_proposals(
            self.repo, family_id, llm_client=llm_client
        )

    def apply_cluster_proposals(
        self, family_id: int, proposals: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return analytics_apply_cluster_proposals(self.repo, family_id, proposals)

    # ------------------------------------------------------------------
    # 简历版本、漏斗与归因
    # ------------------------------------------------------------------
    def _reject_resume_body_fields(self, extra: dict[str, Any]) -> None:
        if any(
            key.lower() in FORBIDDEN_RESUME_KEYS and value not in (None, "", [])
            for key, value in extra.items()
        ):
            raise ResumeBodyForbiddenError()

    def create_resume_version(
        self,
        *,
        label: str,
        target_job_family_id: int | None = None,
        highlights: Any = None,
        note: str = "",
        **extra: Any,
    ) -> int:
        self._reject_resume_body_fields(extra)
        if target_job_family_id is not None and self.repo.get_job_family(target_job_family_id) is None:
            raise ValidationError("目标岗位大类不存在。")
        return self.repo.create_resume_version(
            label,
            target_job_family_id=target_job_family_id,
            highlights=_parse_highlights(highlights),
            note=note,
        )

    def update_resume_version(
        self,
        version_id: int,
        *,
        label: str,
        target_job_family_id: int | None = None,
        highlights: Any = None,
        note: str = "",
        **extra: Any,
    ) -> None:
        self._reject_resume_body_fields(extra)
        if target_job_family_id is not None and self.repo.get_job_family(target_job_family_id) is None:
            raise ValidationError("目标岗位大类不存在。")
        self.repo.update_resume_version(
            version_id,
            label=label,
            target_job_family_id=target_job_family_id,
            highlights=_parse_highlights(highlights),
            note=note,
        )

    def delete_resume_version(self, version_id: int) -> str:
        self.repo.delete_resume_version(version_id)
        return "已删除该匿名简历版本；原有投递记录保留，但不再关联此版本。"

    def get_resume_version(self, version_id: int) -> dict[str, Any] | None:
        return self.repo.get_resume_version(version_id)

    def get_funnel_report(self) -> dict[str, Any]:
        return get_funnel_report(self.repo)

    def get_resume_attribution_report(self) -> dict[str, Any]:
        return get_resume_attribution_report(self.repo)

    # ------------------------------------------------------------------
    # 面试复盘
    # ------------------------------------------------------------------
    def add_interview_round(
        self,
        application_id: int,
        *,
        round_type: str = "面试",
        round_date: str | None = None,
        interviewer_type: str = "",
        format: str = "",
        raw_notes: str = "",
        result: str = "未知",
        next_action: str = "",
        round_no: int | None = None,
    ) -> int:
        date_value = validate_date_string(round_date or today_shanghai())
        if result not in INTERVIEW_RESULTS:
            raise ValidationError("面试结果必须是未知、待定、通过、未通过或无反馈。")
        if len(raw_notes or "") > 100_000:
            raise ValidationError("复盘笔记过长，请控制在 10 万字符以内。")
        return self.repo.create_interview_round(
            application_id,
            round_no=round_no,
            round_type=(round_type or "").strip()[:80] or "面试",
            round_date=date_value,
            interviewer_type=(interviewer_type or "").strip()[:80],
            format=(format or "").strip()[:80],
            raw_notes=raw_notes or "",
            result=result,
            next_action=(next_action or "").strip()[:1000],
        )

    def update_interview_round(
        self,
        round_id: int,
        *,
        round_no: int | None = None,
        round_type: str | None = None,
        round_date: str | None = None,
        interviewer_type: str | None = None,
        format: str | None = None,
        raw_notes: str | None = None,
        result: str | None = None,
        next_action: str | None = None,
        structured_result_json: str | None = None,
    ) -> dict[str, Any]:
        current = self.repo.get_interview_round(round_id)
        if current is None:
            raise ValidationError("面试记录不存在。")
        fields: dict[str, Any] = {}
        if round_no is not None:
            try:
                fields["round_no"] = int(round_no)
            except (TypeError, ValueError) as exc:
                raise ValidationError("面试轮次必须是整数。") from exc
        if round_type is not None:
            fields["round_type"] = round_type.strip()[:80] or "面试"
        if round_date is not None:
            fields["round_date"] = validate_date_string(round_date)
        if interviewer_type is not None:
            fields["interviewer_type"] = interviewer_type.strip()[:80]
        if format is not None:
            fields["format"] = format.strip()[:80]
        if raw_notes is not None:
            if len(raw_notes) > 100_000:
                raise ValidationError("复盘笔记过长，请控制在 10 万字符以内。")
            fields["raw_notes"] = raw_notes
        if result is not None:
            if result not in INTERVIEW_RESULTS:
                raise ValidationError("面试结果必须是未知、待定、通过、未通过或无反馈。")
            fields["result"] = result
        if next_action is not None:
            fields["next_action"] = next_action.strip()[:1000]
        if structured_result_json is not None:
            try:
                parsed = json.loads(structured_result_json or "null")
            except json.JSONDecodeError as exc:
                raise ValidationError("结构化复盘内容不是合法 JSON。") from exc
            checked = save_edited_interview_result(self.repo, round_id, parsed)
            fields["structured_result_json"] = json.dumps(
                checked["result"], ensure_ascii=False
            )
        self.repo.update_interview_round(round_id, fields)
        return self.get_interview_round_view(round_id)

    def delete_interview_round(self, round_id: int) -> str:
        self.repo.delete_interview_round(round_id)
        return "已删除该轮面试记录。"

    def extract_interview_round(
        self, round_id: int, *, llm_client: Any | None = None
    ) -> dict[str, Any]:
        return extract_interview_result(self.repo, round_id, llm_client=llm_client)

    def get_interview_round_view(self, round_id: int) -> dict[str, Any]:
        row = self.repo.get_interview_round(round_id)
        if row is None:
            raise ValidationError("面试记录不存在。")
        try:
            structured = (
                json.loads(row["structured_result_json"])
                if row.get("structured_result_json")
                else None
            )
        except (TypeError, json.JSONDecodeError):
            structured = None
        return {
            **row,
            "structured_result": structured if isinstance(structured, dict) else None,
            "structured_json": (
                json.dumps(structured, ensure_ascii=False, indent=2)
                if structured is not None
                else ""
            ),
            "has_analysis": isinstance(structured, dict),
        }

    def list_interview_rounds_view(self, application_id: int) -> list[dict[str, Any]]:
        return [
            self.get_interview_round_view(int(row["id"]))
            for row in self.repo.list_interview_rounds(application_id)
        ]

    def get_interview_analytics(self) -> dict[str, Any]:
        return get_interview_analytics(self.repo)

    # ------------------------------------------------------------------
    # 设置：大类、状态、别名、能力簇
    # ------------------------------------------------------------------
    def create_job_family(self, name: str, description: str = "") -> int:
        return self.repo.create_job_family(name, description)

    def update_job_family(
        self, family_id: int, *, name: str, description: str = ""
    ) -> None:
        self.repo.update_job_family(family_id, name=name, description=description)

    def delete_job_family(self, family_id: int) -> str:
        family = self.repo.get_job_family(family_id)
        if family is None:
            raise ValidationError("岗位大类不存在。")
        self.repo.delete_job_family(family_id)
        return (
            f"已删除岗位大类「{family['name']}」；原记录已转回未分类且取消大类确认，"
            "相关能力簇已随大类删除。"
        )

    def create_status_option(self, name: str, stage: str = "other") -> int:
        return self.repo.create_status_option(name, stage, sort_order=200)

    def delete_status_option(self, option_id: int) -> str:
        self.repo.delete_status_option(option_id)
        return "已删除该自定义状态。"

    def upsert_engine_alias(self, alias: str, normalized: str) -> None:
        self.repo.upsert_engine_alias(alias, normalized)

    def delete_engine_alias(self, alias_id: int) -> str:
        self.repo.delete_engine_alias(alias_id)
        return "已删除该引擎别名。后续抽取会按剩余别名表处理。"

    def get_cluster_editor_data(self, family_id: int) -> list[dict[str, Any]]:
        clusters = self.repo.list_confirmed_clusters(family_id)
        for cluster in clusters:
            cluster["members_json"] = json.dumps(
                cluster["members"], ensure_ascii=False, indent=2
            )
        return clusters

    def save_cluster_snapshot(
        self,
        family_id: int,
        *,
        name: str,
        description: str = "",
        members_json: str,
        existing_cluster_id: int | None = None,
    ) -> dict[str, Any]:
        try:
            parsed = json.loads(members_json or "[]")
        except json.JSONDecodeError as exc:
            raise ValidationError("成员快照必须是合法 JSON 数组。") from exc
        if isinstance(parsed, dict) and isinstance(parsed.get("members"), list):
            parsed = parsed["members"]
        if not isinstance(parsed, list):
            raise ValidationError(
                "成员快照应为列表，例如 [{\"member_key\":\"Cocos\",\"keywords\":[\"Cocos\"]}]。"
            )
        return self.repo.save_cluster_snapshot(
            family_id,
            name=name,
            description=description,
            members=parsed,
            existing_cluster_id=existing_cluster_id,
            created_by="user",
        )

    def apply_cluster_proposals_json(
        self, family_id: int, proposals_json: str
    ) -> list[dict[str, Any]]:
        try:
            parsed = json.loads(proposals_json or "")
        except json.JSONDecodeError as exc:
            raise ValidationError("聚类建议不是合法 JSON。") from exc
        if isinstance(parsed, dict):
            parsed = parsed.get("proposals")
        if not isinstance(parsed, list):
            raise ValidationError("聚类建议必须是 proposals 数组。")
        return self.apply_cluster_proposals(family_id, parsed)


_default_service: JobService | None = None
_default_lock = __import__("threading").RLock()


def get_job_service() -> JobService:
    global _default_service
    with _default_lock:
        if _default_service is None:
            _default_service = JobService()
        return _default_service


def safe_error_message(exc: BaseException) -> str:
    """把后台异常转为不含认证信息、无 traceback 的中文提示。"""
    if isinstance(exc, (ValidationError, ModelNotConfiguredError, ModelCallError, ModelOutputError)):
        return redact_secrets(getattr(exc, "message", None) or str(exc))
    if hasattr(exc, "message"):
        return redact_secrets(str(getattr(exc, "message")))
    message = redact_secrets(str(exc))
    if "api_key" in message.lower() or "authentication" in message.lower():
        return "模型认证或配置失败，请检查项目根目录 .env；已保存的数据仍可手工编辑。"
    if "timeout" in message.lower() or "timed out" in message.lower():
        return "模型调用超时，已保留现有数据；请稍后重试或手工填写。"
    return f"操作失败：{message or '未知错误'}。已保存的数据不会被清除。"
