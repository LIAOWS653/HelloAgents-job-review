"""求职复盘模块的领域常量、数据结构和异常类型。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from hashlib import sha256
from typing import Any
from zoneinfo import ZoneInfo

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

CATEGORIES = ("编程工程", "引擎工具", "设计策划", "软素质沟通")
PRIORITIES = ("required", "bonus")
IDENTITY_PRIORITIES = ("required", "bonus", "unknown")
SELF_RATINGS = ("unrated", "have_evidence", "uncertain", "missing")
SELF_RATING_LABELS = {
    "unrated": "未检查",
    "have_evidence": "有证据",
    "uncertain": "不确定",
    "missing": "暂不具备",
}
PRIORITY_LABELS = {"required": "必选", "bonus": "加分", "unknown": "未知"}
DISPOSITIONS = ("skill", "identity", "signal", "noise", "duplicate")
DISPOSITION_LABELS = {
    "skill": "能力项",
    "identity": "身份/岗位条件",
    "signal": "岗位信号",
    "noise": "噪音",
    "duplicate": "重复提及",
}
GROUP_MODES = ("single", "any")
HR_STAGES = (
    "applied",
    "no_response",
    "reply",
    "interview",
    "rejected",
    "ended",
    "other",
)
HR_STAGE_LABELS = {
    "applied": "已投递",
    "no_response": "无回复",
    "reply": "有回复",
    "interview": "约面/面试",
    "rejected": "已拒绝",
    "ended": "已结束",
    "other": "其他",
}
INTERVIEW_RESULTS = ("未知", "待定", "通过", "未通过", "无反馈")
SIGNAL_TYPES = ("engine", "shipped_project", "planning_subtype")

IDENTITY_FIELDS = (
    "岗位名",
    "薪资带宽",
    "工作地点",
    "年限",
    "职级",
    "学历门槛",
    "专业要求",
    "是否接受应届",
    "是否接受实习转正",
    "招聘类型",
    "工作制",
    "到岗时间",
    "其他岗位条件",
)

MIN_FAMILY_RECORDS = 20
DEFAULT_REPEAT_MISSING_THRESHOLD = 3
SAMPLE_SUFFICIENT_THRESHOLD = 5

RULE_VERSIONS = {
    "segmentation": "segment-v1",
    "priority": "priority-v1",
    "analytics": "analytics-v1",
    "jd_prompt": "jd-extract-v1",
    "family_summary_prompt": "family-summary-v1",
    "interview_prompt": "interview-review-v1",
    "cluster_proposal_prompt": "cluster-proposal-v1",
}

DEFAULT_FAMILIES = (
    {
        "name": "未分类",
        "description": "尚未确认岗位大类的记录，不参与跨 JD 统计。",
        "is_system": True,
    },
    {
        "name": "游戏前端开发",
        "description": "H5、Unity、Cocos、Egret 等游戏客户端/前端开发岗位。",
        "is_system": False,
    },
    {
        "name": "游戏策划",
        "description": "系统、数值、关卡、战斗、文案等策划岗位。",
        "is_system": False,
    },
)

DEFAULT_STATUS_OPTIONS = (
    {"name": "已投递", "stage": "applied", "sort_order": 10, "is_system": True},
    {"name": "无回复", "stage": "no_response", "sort_order": 20, "is_system": True},
    {"name": "已读不回", "stage": "no_response", "sort_order": 30, "is_system": True},
    {"name": "要简历", "stage": "reply", "sort_order": 40, "is_system": True},
    {"name": "约面", "stage": "interview", "sort_order": 50, "is_system": True},
    {"name": "面试中", "stage": "interview", "sort_order": 60, "is_system": True},
    {"name": "已拒绝", "stage": "rejected", "sort_order": 70, "is_system": True},
    {"name": "已结束", "stage": "ended", "sort_order": 80, "is_system": True},
)

DEFAULT_ENGINE_ALIASES = (
    ("Unity3D", "Unity"),
    ("U3D", "Unity"),
    ("Unity", "Unity"),
    ("Unreal Engine", "UE"),
    ("Unreal", "UE"),
    ("虚幻引擎", "UE"),
    ("虚幻", "UE"),
    ("UE5", "UE"),
    ("UE4", "UE"),
    ("UE", "UE"),
    ("Cocos Creator", "Cocos"),
    ("Cocos2d-x", "Cocos"),
    ("Cocos2d", "Cocos"),
    ("Cocos", "Cocos"),
    ("LayaAir", "Laya"),
    ("Laya", "Laya"),
    ("白鹭引擎", "Egret"),
    ("白鹭", "Egret"),
    ("Egret", "Egret"),
)

DEFAULT_CLUSTERS = (
    {
        "family": "游戏前端开发",
        "name": "引擎与工具",
        "description": "具体游戏引擎、编辑器与资源/热更新工具链。",
        "members": [
            {"member_key": "Unity", "keywords": ["Unity", "U3D"]},
            {"member_key": "Cocos", "keywords": ["Cocos", "Cocos Creator", "Cocos2d"]},
            {"member_key": "Egret", "keywords": ["Egret", "白鹭"]},
            {"member_key": "Laya", "keywords": ["Laya", "LayaAir"]},
            {"member_key": "UE", "keywords": ["UE", "Unreal", "虚幻"]},
            {
                "member_key": "引擎与工具",
                "keywords": ["引擎", "编辑器", "资源管理", "热更新", "AssetBundle", "打包工具"],
            },
        ],
    },
    {
        "family": "游戏前端开发",
        "name": "编程基础",
        "description": "语言、算法、数据结构与通用编程能力。",
        "members": [
            {"member_key": "C#", "keywords": ["C#", "CSharp", ".NET"]},
            {"member_key": "TypeScript", "keywords": ["TypeScript", "TS"]},
            {"member_key": "JavaScript", "keywords": ["JavaScript", "JS", "ECMAScript"]},
            {"member_key": "Lua", "keywords": ["Lua"]},
            {"member_key": "C++", "keywords": ["C++", "CPP"]},
            {"member_key": "数据结构与算法", "keywords": ["数据结构", "算法", "复杂度"]},
            {"member_key": "面向对象", "keywords": ["面向对象", "OOP", "设计模式"]},
        ],
    },
    {
        "family": "游戏前端开发",
        "name": "客户端功能实现",
        "description": "客户端业务、UI、交互、网络与功能交付能力。",
        "members": [
            {
                "member_key": "客户端功能实现",
                "keywords": [
                    "客户端开发",
                    "客户端功能",
                    "功能开发",
                    "UI开发",
                    "界面开发",
                    "交互开发",
                    "网络同步",
                    "网络通信",
                    "协议",
                    "SDK接入",
                    "支付",
                ],
            },
        ],
    },
    {
        "family": "游戏前端开发",
        "name": "性能优化",
        "description": "帧率、内存、渲染、包体与性能分析。",
        "members": [
            {
                "member_key": "性能优化",
                "keywords": [
                    "性能优化",
                    "性能分析",
                    "渲染优化",
                    "内存优化",
                    "包体优化",
                    "DrawCall",
                    "帧率",
                    "GC",
                    "Profiler",
                ],
            },
        ],
    },
    {
        "family": "游戏前端开发",
        "name": "工程架构与调试",
        "description": "架构设计、工程化、版本管理与排障能力。",
        "members": [
            {
                "member_key": "工程架构与调试",
                "keywords": [
                    "软件架构",
                    "工程架构",
                    "架构设计",
                    "模块化",
                    "组件化",
                    "调试",
                    "排障",
                    "问题定位",
                    "版本管理",
                    "Git",
                    "工程化",
                    "CI/CD",
                ],
            },
        ],
    },
    {
        "family": "游戏前端开发",
        "name": "协作交付",
        "description": "沟通、协作、文档、学习与抗压等软素质。",
        "members": [
            {
                "member_key": "协作交付",
                "keywords": [
                    "沟通",
                    "协作",
                    "团队合作",
                    "跨部门",
                    "需求理解",
                    "项目管理",
                    "交付",
                    "文档",
                    "学习能力",
                    "抗压能力",
                ],
            },
        ],
    },
    {
        "family": "游戏策划",
        "name": "系统设计",
        "description": "系统玩法、规则与经济/成长系统设计。",
        "members": [
            {
                "member_key": "系统设计",
                "keywords": [
                    "系统策划",
                    "系统设计",
                    "玩法设计",
                    "核心玩法",
                    "经济系统",
                    "成长系统",
                    "活动策划",
                ],
            },
        ],
    },
    {
        "family": "游戏策划",
        "name": "数值设计",
        "description": "数值模型、平衡、概率与经济模型。",
        "members": [
            {
                "member_key": "数值设计",
                "keywords": ["数值策划", "数值设计", "数值建模", "数值平衡", "概率设计", "经济模型"],
            },
        ],
    },
    {
        "family": "游戏策划",
        "name": "关卡设计",
        "description": "关卡搭建、节奏与体验设计。",
        "members": [
            {
                "member_key": "关卡设计",
                "keywords": ["关卡策划", "关卡设计", "白盒", "关卡搭建", "关卡节奏"],
            },
        ],
    },
    {
        "family": "游戏策划",
        "name": "战斗设计",
        "description": "战斗系统、技能、职业与打击感。",
        "members": [
            {
                "member_key": "战斗设计",
                "keywords": ["战斗策划", "战斗设计", "战斗系统", "技能设计", "打击感", "职业平衡"],
            },
        ],
    },
    {
        "family": "游戏策划",
        "name": "叙事文案",
        "description": "剧情、文案、世界观与角色塑造。",
        "members": [
            {
                "member_key": "叙事文案",
                "keywords": ["文案策划", "剧情策划", "文案写作", "剧情设计", "世界观", "叙事设计", "角色塑造"],
            },
        ],
    },
    {
        "family": "游戏策划",
        "name": "工具与配置",
        "description": "配置表、脚本、原型与数据工具。",
        "members": [
            {
                "member_key": "工具与配置",
                "keywords": ["配置表", "Excel", "编辑器", "脚本", "数据处理", "原型工具"],
            },
        ],
    },
    {
        "family": "游戏策划",
        "name": "协作表达",
        "description": "沟通、文档、玩家洞察与协作能力。",
        "members": [
            {
                "member_key": "协作表达",
                "keywords": [
                    "沟通",
                    "协作",
                    "表达能力",
                    "需求文档",
                    "文档撰写",
                    "跨团队",
                    "玩家洞察",
                    "学习能力",
                    "抗压能力",
                ],
            },
        ],
    },
)


class JobError(Exception):
    """求职复盘模块可向界面直接展示的业务异常。"""

    def __init__(
        self,
        message: str,
        code: str = "JOB_ERROR",
        details: list[str] | None = None,
        status: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = list(details or [])
        self.status = status


class ValidationError(JobError):
    """输入或派生抽取结果不符合规则。"""

    def __init__(self, message: str, details: list[str] | None = None) -> None:
        super().__init__(message, code="VALIDATION_ERROR", details=details, status=422)


class NotFoundError(JobError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="NOT_FOUND", status=404)


class ExtractionValidationError(ValidationError):
    def __init__(self, details: list[str]) -> None:
        title = details[0] if details else "JD 抽取结果未通过校验。"
        message = title
        if len(details) > 1:
            message = f"{title}（共 {len(details)} 项问题）"
        super().__init__(message, details=details)
        self.code = "EXTRACTION_VALIDATION_FAILED"


class ResumeBodyForbiddenError(JobError):
    def __init__(self) -> None:
        super().__init__(
            "系统不保存简历正文、附件、截图或可还原简历的详细描述；请只填写匿名版本标签、重点主题和备注。",
            code="RESUME_BODY_FORBIDDEN",
            status=400,
        )


@dataclass(frozen=True)
class ClauseSegment:
    clause_key: str
    section: str
    item_no: str
    raw_text: str
    start_offset: int
    end_offset: int
    bonus_section: bool


@dataclass(frozen=True)
class PriorityDecision:
    priority: str
    marker: str
    reason: str


def now_shanghai() -> str:
    """返回带上海时区偏移的 ISO 8601 时间。"""
    return datetime.now(SHANGHAI_TZ).isoformat(timespec="seconds")


def today_shanghai() -> str:
    return datetime.now(SHANGHAI_TZ).date().isoformat()


def validate_date_string(value: str) -> str:
    text = (value or "").strip()
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise ValidationError("日期格式必须为 YYYY-MM-DD。") from exc
    return text


def validate_datetime_string(value: str) -> str:
    text = (value or "").strip()
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=SHANGHAI_TZ)
    return parsed.astimezone(SHANGHAI_TZ).isoformat(timespec="seconds")


def shanghai_day_start(value: str) -> str:
    parsed = date.fromisoformat(validate_date_string(value))
    return datetime.combine(parsed, time(hour=9), tzinfo=SHANGHAI_TZ).isoformat(
        timespec="seconds"
    )


def parse_shanghai_datetime(value: str) -> datetime | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        if len(text) == 10:
            parsed = datetime.combine(date.fromisoformat(text), time(hour=9))
        else:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=SHANGHAI_TZ)
    return parsed.astimezone(SHANGHAI_TZ)


def days_between(start: str, end: str | None) -> float | None:
    if not end:
        return None
    start_dt = parse_shanghai_datetime(start)
    end_dt = parse_shanghai_datetime(end)
    if start_dt is None or end_dt is None or end_dt < start_dt:
        return None
    return (end_dt - start_dt).total_seconds() / 86400


def sha256_text(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def compact_json_value(value: Any) -> Any:
    """移除空字符串和空值，用于生成稳定缓存指纹。"""
    if isinstance(value, dict):
        return {
            str(key): compact_json_value(item)
            for key, item in value.items()
            if item is not None and item != ""
        }
    if isinstance(value, (list, tuple)):
        return [compact_json_value(item) for item in value]
    return value
