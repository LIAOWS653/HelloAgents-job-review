"""SQLite 持久化层：自动迁移、种子字典、独立连接与事务。"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from dotenv import load_dotenv

from job_models import (
    DEFAULT_CLUSTERS,
    DEFAULT_ENGINE_ALIASES,
    DEFAULT_FAMILIES,
    DEFAULT_REPEAT_MISSING_THRESHOLD,
    DEFAULT_STATUS_OPTIONS,
    HR_STAGES,
    NotFoundError,
    ValidationError,
    now_shanghai,
)

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=False)

INITIAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_migrations (
  version INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_families (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,
  description TEXT NOT NULL DEFAULT '',
  is_system INTEGER NOT NULL DEFAULT 0 CHECK (is_system IN (0, 1)),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS status_options (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,
  stage TEXT NOT NULL CHECK (stage IN ('applied', 'no_response', 'reply', 'interview', 'rejected', 'ended', 'other')),
  sort_order INTEGER NOT NULL DEFAULT 0,
  is_system INTEGER NOT NULL DEFAULT 0 CHECK (is_system IN (0, 1)),
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS engine_aliases (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  alias TEXT NOT NULL UNIQUE,
  normalized TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resume_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  label TEXT NOT NULL UNIQUE,
  target_job_family_id INTEGER REFERENCES job_families(id) ON DELETE SET NULL,
  highlight_skills_json TEXT NOT NULL DEFAULT '[]',
  note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS applications (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  company TEXT NOT NULL,
  job_title TEXT NOT NULL,
  raw_jd TEXT NOT NULL,
  raw_jd_hash TEXT NOT NULL,
  applied_date TEXT NOT NULL,
  channel TEXT NOT NULL DEFAULT '其他',
  current_hr_status TEXT NOT NULL DEFAULT '已投递',
  interruption_reason TEXT NOT NULL DEFAULT '',
  job_family_id INTEGER REFERENCES job_families(id) ON DELETE SET NULL,
  job_family_confirmed INTEGER NOT NULL DEFAULT 0 CHECK (job_family_confirmed IN (0, 1)),
  resume_version_id INTEGER REFERENCES resume_versions(id) ON DELETE SET NULL,
  analysis_status TEXT NOT NULL DEFAULT 'pending' CHECK (analysis_status IN ('pending', 'review', 'confirmed', 'failed')),
  analysis_error TEXT NOT NULL DEFAULT '',
  ai_summary TEXT NOT NULL DEFAULT '',
  ai_summary_model TEXT NOT NULL DEFAULT '',
  data_version INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS application_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
  event_type TEXT NOT NULL CHECK (event_type IN ('status', 'note', 'interruption')),
  status TEXT NOT NULL DEFAULT '',
  note TEXT NOT NULL DEFAULT '',
  happened_at TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jd_clauses (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
  clause_key TEXT NOT NULL,
  section TEXT NOT NULL DEFAULT '',
  item_no TEXT NOT NULL DEFAULT '',
  raw_text TEXT NOT NULL,
  start_offset INTEGER NOT NULL,
  end_offset INTEGER NOT NULL,
  bonus_section INTEGER NOT NULL DEFAULT 0 CHECK (bonus_section IN (0, 1)),
  disposition TEXT CHECK (disposition IS NULL OR disposition IN ('skill', 'identity', 'signal', 'noise', 'duplicate')),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (application_id, clause_key)
);

CREATE TABLE IF NOT EXISTS requirement_groups (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
  mode TEXT NOT NULL CHECK (mode IN ('single', 'any')),
  priority TEXT NOT NULL CHECK (priority IN ('required', 'bonus')),
  weight INTEGER NOT NULL CHECK (weight IN (1, 3)),
  self_rating TEXT NOT NULL DEFAULT 'unrated' CHECK (self_rating IN ('unrated', 'have_evidence', 'uncertain', 'missing')),
  self_note TEXT NOT NULL DEFAULT '',
  preferred_marker TEXT NOT NULL DEFAULT '',
  priority_reason TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS skill_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
  requirement_group_id INTEGER NOT NULL REFERENCES requirement_groups(id) ON DELETE CASCADE,
  clause_id INTEGER NOT NULL REFERENCES jd_clauses(id) ON DELETE CASCADE,
  raw_name TEXT NOT NULL,
  normalized_name TEXT NOT NULL,
  evidence_text TEXT NOT NULL,
  section TEXT NOT NULL DEFAULT '',
  item_no TEXT NOT NULL DEFAULT '',
  start_offset INTEGER NOT NULL,
  end_offset INTEGER NOT NULL,
  category TEXT NOT NULL CHECK (category IN ('编程工程', '引擎工具', '设计策划', '软素质沟通')),
  priority TEXT NOT NULL CHECK (priority IN ('required', 'bonus')),
  preferred_marker TEXT NOT NULL DEFAULT '',
  priority_reason TEXT NOT NULL DEFAULT '',
  vague INTEGER NOT NULL DEFAULT 0 CHECK (vague IN (0, 1)),
  check_rule TEXT,
  is_duplicate_mention INTEGER NOT NULL DEFAULT 0 CHECK (is_duplicate_mention IN (0, 1)),
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS identity_requirements (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
  clause_id INTEGER NOT NULL REFERENCES jd_clauses(id) ON DELETE CASCADE,
  field_name TEXT NOT NULL,
  raw_value TEXT NOT NULL,
  normalized_value TEXT NOT NULL,
  priority TEXT NOT NULL CHECK (priority IN ('required', 'bonus', 'unknown')),
  preferred_marker TEXT NOT NULL DEFAULT '',
  priority_reason TEXT NOT NULL DEFAULT '',
  evidence_text TEXT NOT NULL,
  section TEXT NOT NULL DEFAULT '',
  item_no TEXT NOT NULL DEFAULT '',
  start_offset INTEGER NOT NULL,
  end_offset INTEGER NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
  clause_id INTEGER REFERENCES jd_clauses(id) ON DELETE CASCADE,
  signal_type TEXT NOT NULL CHECK (signal_type IN ('engine', 'shipped_project', 'planning_subtype')),
  raw_value TEXT NOT NULL,
  normalized_value TEXT NOT NULL,
  priority TEXT CHECK (priority IS NULL OR priority IN ('required', 'bonus', 'unknown')),
  preferred_marker TEXT NOT NULL DEFAULT '',
  priority_reason TEXT NOT NULL DEFAULT '',
  evidence_text TEXT NOT NULL,
  section TEXT NOT NULL DEFAULT '',
  item_no TEXT NOT NULL DEFAULT '',
  start_offset INTEGER,
  end_offset INTEGER,
  source_field TEXT NOT NULL DEFAULT 'jd' CHECK (source_field IN ('jd', 'job_title')),
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS skill_clusters (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_family_id INTEGER NOT NULL REFERENCES job_families(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  version INTEGER NOT NULL DEFAULT 1,
  status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'confirmed', 'archived')),
  created_by TEXT NOT NULL DEFAULT 'user' CHECK (created_by IN ('seed', 'ai', 'user')),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (job_family_id, name, version)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_confirmed_cluster_name
  ON skill_clusters(job_family_id, name) WHERE status = 'confirmed';

CREATE TABLE IF NOT EXISTS skill_cluster_members (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  cluster_id INTEGER NOT NULL REFERENCES skill_clusters(id) ON DELETE CASCADE,
  member_key TEXT NOT NULL,
  keywords_json TEXT NOT NULL DEFAULT '[]',
  UNIQUE (cluster_id, member_key)
);

CREATE TABLE IF NOT EXISTS interview_rounds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
  round_no INTEGER NOT NULL,
  round_type TEXT NOT NULL,
  round_date TEXT NOT NULL,
  interviewer_type TEXT NOT NULL DEFAULT '',
  format TEXT NOT NULL DEFAULT '',
  raw_notes TEXT NOT NULL DEFAULT '',
  structured_result_json TEXT,
  result TEXT NOT NULL DEFAULT '未知' CHECK (result IN ('未知', '待定', '通过', '未通过', '无反馈')),
  next_action TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (application_id, round_no)
);

CREATE TABLE IF NOT EXISTS analysis_cache (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  cache_type TEXT NOT NULL,
  scope_id TEXT NOT NULL,
  input_version TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  output_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (cache_type, scope_id, input_version, model, prompt_version)
);

CREATE INDEX IF NOT EXISTS idx_applications_family ON applications(job_family_id);
CREATE INDEX IF NOT EXISTS idx_events_application ON application_events(application_id, happened_at);
CREATE INDEX IF NOT EXISTS idx_clauses_application ON jd_clauses(application_id);
CREATE INDEX IF NOT EXISTS idx_groups_application ON requirement_groups(application_id);
CREATE INDEX IF NOT EXISTS idx_skills_application ON skill_items(application_id);
CREATE INDEX IF NOT EXISTS idx_skills_group ON skill_items(requirement_group_id);
CREATE INDEX IF NOT EXISTS idx_identity_application ON identity_requirements(application_id);
CREATE INDEX IF NOT EXISTS idx_signals_application ON signals(application_id);
CREATE INDEX IF NOT EXISTS idx_interviews_application ON interview_rounds(application_id);
CREATE INDEX IF NOT EXISTS idx_cache_lookup ON analysis_cache(cache_type, scope_id);

CREATE TRIGGER IF NOT EXISTS trg_applications_raw_jd_immutable
BEFORE UPDATE OF raw_jd ON applications
WHEN NEW.raw_jd <> OLD.raw_jd
BEGIN
  SELECT RAISE(ABORT, 'raw_jd is immutable');
END;
"""

MIGRATIONS = [(1, "initial_job_review_schema", INITIAL_SCHEMA)]

_init_lock = threading.Lock()
_initialized_paths: set[str] = set()


def _resolve_db_path(db_path: str | os.PathLike[str] | None = None) -> str:
    if db_path is not None:
        value = os.fspath(db_path)
        if value == ":memory:":
            return value
        return str(Path(value).expanduser().resolve())
    configured = os.getenv("HELLOAGENTS_JOBS_DB", "").strip()
    if configured:
        return str(Path(configured).expanduser().resolve())
    return str((ROOT / "data" / "helloagents_jobs.db").resolve())


def _configure_connection(conn: sqlite3.Connection, *, memory: bool = False) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    if not memory:
        conn.execute("PRAGMA journal_mode = WAL")


class JobRepository:
    """每次文件数据库操作使用独立连接；内存数据库使用受锁保护的共享连接。"""

    def __init__(self, db_path: str | os.PathLike[str] | None = None) -> None:
        self.db_path = _resolve_db_path(db_path)
        self._memory = self.db_path == ":memory:"
        self._lock = threading.RLock()
        self._shared_conn: sqlite3.Connection | None = None
        if self._memory:
            self._shared_conn = sqlite3.connect(
                ":memory:", check_same_thread=False, isolation_level=None, timeout=5.0
            )
            _configure_connection(self._shared_conn, memory=True)
        self.initialize()

    def initialize(self) -> None:
        key = self.db_path
        if self._memory:
            self._migrate_and_seed(self._shared_conn)
            return
        if key in _initialized_paths:
            return
        with _init_lock:
            if key in _initialized_paths:
                return
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                self.db_path, isolation_level=None, timeout=5.0, check_same_thread=False
            )
            try:
                _configure_connection(conn)
                self._migrate_and_seed(conn)
            finally:
                conn.close()
            _initialized_paths.add(key)

    def _migrate_and_seed(self, conn: sqlite3.Connection) -> None:
        assert conn is not None
        conn.executescript(INITIAL_SCHEMA)
        applied = {
            int(row["version"])
            for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
        }
        now = now_shanghai()
        for version, name, script in MIGRATIONS:
            if version in applied:
                continue
            conn.executescript(script)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, now),
            )
        self._seed_dictionaries(conn)

    def _seed_dictionaries(self, conn: sqlite3.Connection) -> None:
        now = now_shanghai()
        conn.execute("BEGIN IMMEDIATE")
        try:
            for family in DEFAULT_FAMILIES:
                conn.execute(
                    """INSERT OR IGNORE INTO job_families
                       (name, description, is_system, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        family["name"],
                        family["description"],
                        1 if family["is_system"] else 0,
                        now,
                        now,
                    ),
                )
            for item in DEFAULT_STATUS_OPTIONS:
                conn.execute(
                    """INSERT OR IGNORE INTO status_options
                       (name, stage, sort_order, is_system, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        item["name"],
                        item["stage"],
                        item["sort_order"],
                        1 if item["is_system"] else 0,
                        now,
                    ),
                )
            for alias, normalized in DEFAULT_ENGINE_ALIASES:
                conn.execute(
                    """INSERT OR IGNORE INTO engine_aliases
                       (alias, normalized, created_at, updated_at)
                       VALUES (?, ?, ?, ?)""",
                    (alias, normalized, now, now),
                )
            conn.execute(
                """INSERT OR IGNORE INTO app_settings(key, value, updated_at)
                   VALUES ('repeat_missing_threshold', ?, ?)""",
                (str(DEFAULT_REPEAT_MISSING_THRESHOLD), now),
            )
            for seed in DEFAULT_CLUSTERS:
                family_row = conn.execute(
                    "SELECT id FROM job_families WHERE name = ?", (seed["family"],)
                ).fetchone()
                if family_row is None:
                    continue
                existing = conn.execute(
                    """SELECT id FROM skill_clusters
                       WHERE job_family_id = ? AND name = ? AND status = 'confirmed'""",
                    (family_row["id"], seed["name"]),
                ).fetchone()
                if existing is not None:
                    continue
                cursor = conn.execute(
                    """INSERT INTO skill_clusters
                       (job_family_id, name, description, version, status, created_by, created_at, updated_at)
                       VALUES (?, ?, ?, 1, 'confirmed', 'seed', ?, ?)""",
                    (
                        family_row["id"],
                        seed["name"],
                        seed["description"],
                        now,
                        now,
                    ),
                )
                cluster_id = int(cursor.lastrowid)
                for member in seed["members"]:
                    conn.execute(
                        """INSERT INTO skill_cluster_members(cluster_id, member_key, keywords_json)
                           VALUES (?, ?, ?)""",
                        (
                            cluster_id,
                            member["member_key"],
                            json.dumps(member["keywords"], ensure_ascii=False),
                        ),
                    )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        if self._memory:
            with self._lock:
                assert self._shared_conn is not None
                yield self._shared_conn
            return
        conn = sqlite3.connect(
            self.db_path, isolation_level=None, timeout=5.0, check_same_thread=False
        )
        try:
            _configure_connection(conn)
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        if self._memory:
            with self._lock:
                assert self._shared_conn is not None
                conn = self._shared_conn
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            return
        conn = sqlite3.connect(
            self.db_path, isolation_level=None, timeout=5.0, check_same_thread=False
        )
        try:
            _configure_connection(conn)
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    @staticmethod
    def _rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # 字典与设置
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = ?", (key,)
            ).fetchone()
        return str(row["value"]) if row is not None else default

    def set_setting(self, key: str, value: str) -> None:
        now = now_shanghai()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO app_settings(key, value, updated_at) VALUES (?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at""",
                (key, str(value), now),
            )

    def list_job_families(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return self._rows(
                conn.execute(
                    "SELECT * FROM job_families ORDER BY is_system ASC, id ASC"
                )
            )

    def get_job_family(self, family_id: int | None) -> dict[str, Any] | None:
        if family_id is None:
            return None
        with self.connection() as conn:
            return self._row(
                conn.execute(
                    "SELECT * FROM job_families WHERE id = ?", (family_id,)
                ).fetchone()
            )

    def get_job_family_by_name(self, name: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            return self._row(
                conn.execute(
                    "SELECT * FROM job_families WHERE name = ?", (name,)
                ).fetchone()
            )

    def create_job_family(self, name: str, description: str = "") -> int:
        clean = (name or "").strip()
        if not clean:
            raise ValidationError("岗位大类名称不能为空。")
        now = now_shanghai()
        try:
            with self.transaction() as conn:
                cursor = conn.execute(
                    """INSERT INTO job_families(name, description, is_system, created_at, updated_at)
                       VALUES (?, ?, 0, ?, ?)""",
                    (clean, (description or "").strip()[:500], now, now),
                )
                return int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise ValidationError(f"岗位大类「{clean}」已存在。") from exc

    def update_job_family(
        self, family_id: int, *, name: str | None = None, description: str | None = None
    ) -> None:
        family = self.get_job_family(family_id)
        if family is None:
            raise NotFoundError("岗位大类不存在。")
        next_name = (family["name"] if name is None else name).strip()
        if not next_name:
            raise ValidationError("岗位大类名称不能为空。")
        if family["is_system"] and next_name != family["name"]:
            raise ValidationError("系统岗位大类「未分类」不能重命名。")
        next_description = (
            family["description"] if description is None else description
        ).strip()[:500]
        try:
            with self.transaction() as conn:
                conn.execute(
                    """UPDATE job_families SET name = ?, description = ?, updated_at = ?
                       WHERE id = ?""",
                    (next_name, next_description, now_shanghai(), family_id),
                )
        except sqlite3.IntegrityError as exc:
            raise ValidationError(f"岗位大类「{next_name}」已存在。") from exc

    def delete_job_family(self, family_id: int) -> None:
        family = self.get_job_family(family_id)
        if family is None:
            raise NotFoundError("岗位大类不存在。")
        if family["is_system"] or family["name"] == "未分类":
            raise ValidationError("系统岗位大类「未分类」不能删除。")
        unclassified = self.get_job_family_by_name("未分类")
        with self.transaction() as conn:
            if unclassified is not None:
                conn.execute(
                    """UPDATE applications
                       SET job_family_id = ?, job_family_confirmed = 0, data_version = data_version + 1,
                           updated_at = ?
                       WHERE job_family_id = ?""",
                    (unclassified["id"], now_shanghai(), family_id),
                )
            else:
                conn.execute(
                    """UPDATE applications
                       SET job_family_id = NULL, job_family_confirmed = 0, data_version = data_version + 1,
                           updated_at = ?
                       WHERE job_family_id = ?""",
                    (now_shanghai(), family_id),
                )
            conn.execute(
                "UPDATE resume_versions SET target_job_family_id = NULL WHERE target_job_family_id = ?",
                (family_id,),
            )
            conn.execute("DELETE FROM job_families WHERE id = ?", (family_id,))

    def list_status_options(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return self._rows(
                conn.execute(
                    "SELECT * FROM status_options ORDER BY sort_order ASC, id ASC"
                )
            )

    def get_status_option(self, name: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            return self._row(
                conn.execute(
                    "SELECT * FROM status_options WHERE name = ?", (name,)
                ).fetchone()
            )

    def create_status_option(
        self, name: str, stage: str = "other", sort_order: int = 100
    ) -> int:
        clean = (name or "").strip()
        if not clean:
            raise ValidationError("状态名称不能为空。")
        if stage not in HR_STAGES:
            raise ValidationError(f"状态阶段必须是：{'、'.join(HR_STAGES)}。")
        now = now_shanghai()
        try:
            with self.transaction() as conn:
                cursor = conn.execute(
                    """INSERT INTO status_options(name, stage, sort_order, is_system, created_at)
                       VALUES (?, ?, ?, 0, ?)""",
                    (clean, stage, int(sort_order), now),
                )
                return int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise ValidationError(f"状态「{clean}」已存在。") from exc

    def update_status_option(
        self, option_id: int, *, stage: str | None = None, sort_order: int | None = None
    ) -> None:
        with self.connection() as conn:
            row = self._row(
                conn.execute(
                    "SELECT * FROM status_options WHERE id = ?", (option_id,)
                ).fetchone()
            )
        if row is None:
            raise NotFoundError("状态选项不存在。")
        next_stage = row["stage"] if stage is None else stage
        if next_stage not in HR_STAGES:
            raise ValidationError(f"状态阶段必须是：{'、'.join(HR_STAGES)}。")
        next_order = row["sort_order"] if sort_order is None else int(sort_order)
        with self.transaction() as conn:
            conn.execute(
                "UPDATE status_options SET stage = ?, sort_order = ? WHERE id = ?",
                (next_stage, next_order, option_id),
            )

    def delete_status_option(self, option_id: int) -> None:
        with self.connection() as conn:
            row = self._row(
                conn.execute(
                    "SELECT * FROM status_options WHERE id = ?", (option_id,)
                ).fetchone()
            )
        if row is None:
            raise NotFoundError("状态选项不存在。")
        if row["is_system"]:
            raise ValidationError("系统默认状态不能删除，但可以新增自定义状态。")
        with self.transaction() as conn:
            conn.execute("DELETE FROM status_options WHERE id = ?", (option_id,))

    def list_engine_aliases(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return self._rows(
                conn.execute(
                    "SELECT * FROM engine_aliases ORDER BY normalized ASC, length(alias) DESC, id ASC"
                )
            )

    def upsert_engine_alias(self, alias: str, normalized: str) -> None:
        alias_clean = (alias or "").strip()
        normalized_clean = (normalized or "").strip()
        if not alias_clean or not normalized_clean:
            raise ValidationError("引擎别名和标准名都不能为空。")
        now = now_shanghai()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO engine_aliases(alias, normalized, created_at, updated_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(alias) DO UPDATE SET normalized = excluded.normalized, updated_at = excluded.updated_at""",
                (alias_clean, normalized_clean, now, now),
            )

    def delete_engine_alias(self, alias_id: int) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM engine_aliases WHERE id = ?", (alias_id,))

    # ------------------------------------------------------------------
    # 匿名简历版本
    # ------------------------------------------------------------------
    def create_resume_version(
        self,
        label: str,
        *,
        target_job_family_id: int | None = None,
        highlights: Sequence[str] | None = None,
        note: str = "",
    ) -> int:
        clean_label = (label or "").strip()
        if not clean_label:
            raise ValidationError("简历版本编号/标签不能为空。")
        if len(clean_label) > 120:
            raise ValidationError("简历版本标签不能超过 120 个字符。")
        highlight_list = [
            str(item).strip()[:80]
            for item in (highlights or [])
            if str(item).strip()
        ]
        now = now_shanghai()
        try:
            with self.transaction() as conn:
                cursor = conn.execute(
                    """INSERT INTO resume_versions
                       (label, target_job_family_id, highlight_skills_json, note, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        clean_label,
                        target_job_family_id,
                        json.dumps(highlight_list, ensure_ascii=False),
                        (note or "").strip()[:500],
                        now,
                        now,
                    ),
                )
                return int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise ValidationError(f"简历版本标签「{clean_label}」已存在。") from exc

    def update_resume_version(
        self,
        version_id: int,
        *,
        label: str,
        target_job_family_id: int | None,
        highlights: Sequence[str] | None,
        note: str = "",
    ) -> None:
        if self.get_resume_version(version_id) is None:
            raise NotFoundError("简历版本不存在。")
        clean_label = (label or "").strip()
        if not clean_label:
            raise ValidationError("简历版本编号/标签不能为空。")
        highlight_list = [
            str(item).strip()[:80]
            for item in (highlights or [])
            if str(item).strip()
        ]
        try:
            with self.transaction() as conn:
                conn.execute(
                    """UPDATE resume_versions
                       SET label = ?, target_job_family_id = ?, highlight_skills_json = ?,
                           note = ?, updated_at = ?
                       WHERE id = ?""",
                    (
                        clean_label,
                        target_job_family_id,
                        json.dumps(highlight_list, ensure_ascii=False),
                        (note or "").strip()[:500],
                        now_shanghai(),
                        version_id,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValidationError(f"简历版本标签「{clean_label}」已存在。") from exc

    def delete_resume_version(self, version_id: int) -> None:
        if self.get_resume_version(version_id) is None:
            raise NotFoundError("简历版本不存在。")
        with self.transaction() as conn:
            conn.execute(
                "UPDATE applications SET resume_version_id = NULL, updated_at = ? WHERE resume_version_id = ?",
                (now_shanghai(), version_id),
            )
            conn.execute("DELETE FROM resume_versions WHERE id = ?", (version_id,))

    def get_resume_version(self, version_id: int | None) -> dict[str, Any] | None:
        if version_id is None:
            return None
        with self.connection() as conn:
            row = self._row(
                conn.execute(
                    """SELECT r.*, f.name AS target_job_family_name
                       FROM resume_versions r
                       LEFT JOIN job_families f ON f.id = r.target_job_family_id
                       WHERE r.id = ?""",
                    (version_id,),
                ).fetchone()
            )
        if row is None:
            return None
        try:
            highlights = json.loads(row.get("highlight_skills_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            highlights = []
        row["highlights"] = [str(item) for item in highlights if str(item).strip()]
        return row

    def list_resume_versions(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = self._rows(
                conn.execute(
                    """SELECT r.*, f.name AS target_job_family_name
                       FROM resume_versions r
                       LEFT JOIN job_families f ON f.id = r.target_job_family_id
                       ORDER BY r.id DESC"""
                )
            )
        for row in rows:
            try:
                highlights = json.loads(row["highlight_skills_json"])
            except (TypeError, json.JSONDecodeError):
                highlights = []
            row["highlights"] = [str(item) for item in highlights if str(item).strip()]
        return rows

    # ------------------------------------------------------------------
    # 投递与事件
    # ------------------------------------------------------------------
    def create_application(
        self,
        *,
        company: str,
        job_title: str,
        raw_jd: str,
        raw_jd_hash: str,
        applied_date: str,
        channel: str = "其他",
        current_hr_status: str = "已投递",
        interruption_reason: str = "",
        job_family_id: int | None = None,
        job_family_confirmed: bool = False,
        resume_version_id: int | None = None,
        status_happened_at: str | None = None,
    ) -> int:
        now = now_shanghai()
        happened_at = status_happened_at or now
        with self.transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO applications
                   (company, job_title, raw_jd, raw_jd_hash, applied_date, channel,
                    current_hr_status, interruption_reason, job_family_id, job_family_confirmed,
                    resume_version_id, analysis_status, analysis_error, ai_summary, ai_summary_model,
                    data_version, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', '', '', '', 1, ?, ?)""",
                (
                    company,
                    job_title,
                    raw_jd,
                    raw_jd_hash,
                    applied_date,
                    channel,
                    current_hr_status,
                    interruption_reason,
                    job_family_id,
                    1 if job_family_confirmed else 0,
                    resume_version_id,
                    now,
                    now,
                ),
            )
            application_id = int(cursor.lastrowid)
            conn.execute(
                """INSERT INTO application_events
                   (application_id, event_type, status, note, happened_at, created_at)
                   VALUES (?, 'status', ?, ?, ?, ?)""",
                (
                    application_id,
                    current_hr_status,
                    "建立投递记录",
                    happened_at,
                    now,
                ),
            )
            if interruption_reason:
                conn.execute(
                    """INSERT INTO application_events
                       (application_id, event_type, status, note, happened_at, created_at)
                       VALUES (?, 'interruption', '', ?, ?, ?)""",
                    (application_id, interruption_reason, happened_at, now),
                )
            return application_id

    def get_application(self, application_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            return self._row(
                conn.execute(
                    """SELECT a.*, f.name AS job_family_name, r.label AS resume_label
                       FROM applications a
                       LEFT JOIN job_families f ON f.id = a.job_family_id
                       LEFT JOIN resume_versions r ON r.id = a.resume_version_id
                       WHERE a.id = ?""",
                    (application_id,),
                ).fetchone()
            )

    def list_applications(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = self._rows(
                conn.execute(
                    """SELECT a.*, f.name AS job_family_name, r.label AS resume_label,
                              (SELECT e.status FROM application_events e
                               WHERE e.application_id = a.id AND e.event_type = 'status'
                               ORDER BY e.happened_at DESC, e.id DESC LIMIT 1) AS latest_status,
                              (SELECT e.happened_at FROM application_events e
                               WHERE e.application_id = a.id
                               ORDER BY e.happened_at DESC, e.id DESC LIMIT 1) AS latest_event_at,
                              (SELECT COUNT(*) FROM requirement_groups g
                               WHERE g.application_id = a.id) AS group_count,
                              (SELECT COUNT(*) FROM requirement_groups g
                               WHERE g.application_id = a.id AND g.self_rating = 'unrated') AS unrated_count
                       FROM applications a
                       LEFT JOIN job_families f ON f.id = a.job_family_id
                       LEFT JOIN resume_versions r ON r.id = a.resume_version_id
                       ORDER BY a.applied_date DESC, a.id DESC"""
                )
            )
        return rows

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
        current = self.get_application(application_id)
        if current is None:
            raise NotFoundError("投递记录不存在。")
        now = now_shanghai()
        next_company = current["company"] if company is None else company.strip()
        next_title = current["job_title"] if job_title is None else job_title.strip()
        if not next_company or not next_title:
            raise ValidationError("公司和岗位名称不能为空。")
        next_date = current["applied_date"] if applied_date is None else applied_date
        next_channel = current["channel"] if channel is None else (channel.strip() or "其他")
        next_interruption = (
            current["interruption_reason"]
            if interruption_reason is None
            else interruption_reason.strip()
        )
        next_family_id = (
            current["job_family_id"] if job_family_id is None else job_family_id
        )
        if next_family_id is not None:
            family = self.get_job_family(next_family_id)
            if family is None:
                raise ValidationError("岗位大类不存在。")
            if family["name"] == "未分类":
                next_family_id = family["id"]
        next_confirmed = (
            current["job_family_confirmed"]
            if job_family_confirmed is None
            else (1 if job_family_confirmed else 0)
        )
        next_resume_id = (
            resume_version_id
            if update_resume_version
            else current["resume_version_id"]
        )
        if update_resume_version and next_resume_id is not None:
            if self.get_resume_version(next_resume_id) is None:
                raise ValidationError("简历版本不存在。")
        analytics_changed = (
            next_family_id != current["job_family_id"]
            or next_confirmed != current["job_family_confirmed"]
        )
        with self.transaction() as conn:
            conn.execute(
                """UPDATE applications
                   SET company = ?, job_title = ?, applied_date = ?, channel = ?,
                       interruption_reason = ?, job_family_id = ?, job_family_confirmed = ?,
                       resume_version_id = ?, updated_at = ?,
                       data_version = data_version + ?
                   WHERE id = ?""",
                (
                    next_company,
                    next_title,
                    next_date,
                    next_channel,
                    next_interruption,
                    next_family_id,
                    next_confirmed,
                    next_resume_id,
                    now,
                    1 if analytics_changed else 0,
                    application_id,
                ),
            )
            if next_interruption != current["interruption_reason"] and next_interruption:
                conn.execute(
                    """INSERT INTO application_events
                       (application_id, event_type, status, note, happened_at, created_at)
                       VALUES (?, 'interruption', '', ?, ?, ?)""",
                    (application_id, next_interruption, now, now),
                )

    def update_application_analysis(
        self,
        application_id: int,
        *,
        analysis_status: str | None = None,
        analysis_error: str | None = None,
        ai_summary: str | None = None,
        ai_summary_model: str | None = None,
        job_family_id: int | None = None,
        update_job_family: bool = False,
        bump_version: bool = False,
    ) -> None:
        current = self.get_application(application_id)
        if current is None:
            raise NotFoundError("投递记录不存在。")
        if analysis_status is not None and analysis_status not in (
            "pending",
            "review",
            "confirmed",
            "failed",
        ):
            raise ValidationError("分析状态无效。")
        next_family = current["job_family_id"] if not update_job_family else job_family_id
        with self.transaction() as conn:
            conn.execute(
                """UPDATE applications
                   SET analysis_status = ?, analysis_error = ?, ai_summary = ?, ai_summary_model = ?,
                       job_family_id = ?, data_version = data_version + ?, updated_at = ?
                   WHERE id = ?""",
                (
                    current["analysis_status"] if analysis_status is None else analysis_status,
                    current["analysis_error"] if analysis_error is None else analysis_error,
                    current["ai_summary"] if ai_summary is None else ai_summary,
                    current["ai_summary_model"] if ai_summary_model is None else ai_summary_model,
                    next_family,
                    1 if bump_version else 0,
                    now_shanghai(),
                    application_id,
                ),
            )

    def delete_application(self, application_id: int) -> None:
        if self.get_application(application_id) is None:
            raise NotFoundError("投递记录不存在。")
        with self.transaction() as conn:
            conn.execute("DELETE FROM applications WHERE id = ?", (application_id,))

    def get_delete_impact(self, application_id: int) -> dict[str, int]:
        if self.get_application(application_id) is None:
            raise NotFoundError("投递记录不存在。")
        tables = {
            "events": ("application_events", "application_id"),
            "clauses": ("jd_clauses", "application_id"),
            "groups": ("requirement_groups", "application_id"),
            "skills": ("skill_items", "application_id"),
            "identities": ("identity_requirements", "application_id"),
            "signals": ("signals", "application_id"),
            "interviews": ("interview_rounds", "application_id"),
        }
        result: dict[str, int] = {}
        with self.connection() as conn:
            for key, (table, column) in tables.items():
                row = conn.execute(
                    f"SELECT COUNT(*) AS count FROM {table} WHERE {column} = ?",
                    (application_id,),
                ).fetchone()
                result[key] = int(row["count"])
        return result

    def add_status_event(
        self,
        application_id: int,
        *,
        status: str,
        note: str = "",
        happened_at: str | None = None,
    ) -> int:
        current = self.get_application(application_id)
        if current is None:
            raise NotFoundError("投递记录不存在。")
        clean_status = (status or "").strip()
        if not clean_status:
            raise ValidationError("HR 反应/状态不能为空。")
        now = now_shanghai()
        event_time = happened_at or now
        with self.transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO application_events
                   (application_id, event_type, status, note, happened_at, created_at)
                   VALUES (?, 'status', ?, ?, ?, ?)""",
                (application_id, clean_status, (note or "").strip()[:1000], event_time, now),
            )
            conn.execute(
                """UPDATE applications SET current_hr_status = ?, updated_at = ?
                   WHERE id = ?""",
                (clean_status, now, application_id),
            )
            return int(cursor.lastrowid)

    def add_note_event(self, application_id: int, note: str) -> int:
        if self.get_application(application_id) is None:
            raise NotFoundError("投递记录不存在。")
        clean = (note or "").strip()
        if not clean:
            raise ValidationError("备注不能为空。")
        now = now_shanghai()
        with self.transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO application_events
                   (application_id, event_type, status, note, happened_at, created_at)
                   VALUES (?, 'note', '', ?, ?, ?)""",
                (application_id, clean[:2000], now, now),
            )
            conn.execute(
                "UPDATE applications SET updated_at = ? WHERE id = ?",
                (now, application_id),
            )
            return int(cursor.lastrowid)

    def list_events(self, application_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return self._rows(
                conn.execute(
                    """SELECT e.*, s.stage
                       FROM application_events e
                       LEFT JOIN status_options s ON s.name = e.status
                       WHERE e.application_id = ?
                       ORDER BY e.happened_at ASC, e.id ASC""",
                    (application_id,),
                )
            )
    # ------------------------------------------------------------------
    # JD 片段与抽取结果
    # ------------------------------------------------------------------
    def insert_clauses(
        self, application_id: int, segments: Sequence[dict[str, Any]]
    ) -> None:
        now = now_shanghai()
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT COUNT(*) AS count FROM jd_clauses WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            if existing is not None and int(existing["count"]) > 0:
                return
            for segment in segments:
                conn.execute(
                    """INSERT INTO jd_clauses
                       (application_id, clause_key, section, item_no, raw_text, start_offset,
                        end_offset, bonus_section, disposition, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
                    (
                        application_id,
                        segment["clause_key"],
                        segment["section"],
                        segment["item_no"],
                        segment["raw_text"],
                        int(segment["start_offset"]),
                        int(segment["end_offset"]),
                        1 if segment["bonus_section"] else 0,
                        now,
                        now,
                    ),
                )

    def list_clauses(self, application_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return self._rows(
                conn.execute(
                    """SELECT * FROM jd_clauses WHERE application_id = ?
                       ORDER BY id ASC""",
                    (application_id,),
                )
            )

    def get_extraction_raw(self, application_id: int) -> dict[str, Any]:
        with self.connection() as conn:
            groups = self._rows(
                conn.execute(
                    """SELECT * FROM requirement_groups WHERE application_id = ?
                       ORDER BY id ASC""",
                    (application_id,),
                )
            )
            skills = self._rows(
                conn.execute(
                    """SELECT s.*, c.clause_key
                       FROM skill_items s
                       JOIN jd_clauses c ON c.id = s.clause_id
                       WHERE s.application_id = ?
                       ORDER BY s.id ASC""",
                    (application_id,),
                )
            )
            identities = self._rows(
                conn.execute(
                    """SELECT i.*, c.clause_key
                       FROM identity_requirements i
                       JOIN jd_clauses c ON c.id = i.clause_id
                       WHERE i.application_id = ?
                       ORDER BY i.id ASC""",
                    (application_id,),
                )
            )
            signals = self._rows(
                conn.execute(
                    """SELECT s.*, c.clause_key
                       FROM signals s
                       LEFT JOIN jd_clauses c ON c.id = s.clause_id
                       WHERE s.application_id = ?
                       ORDER BY s.id ASC""",
                    (application_id,),
                )
            )
        return {
            "clauses": self.list_clauses(application_id),
            "groups": groups,
            "skills": skills,
            "identities": identities,
            "signals": signals,
        }

    def replace_extraction(
        self,
        application_id: int,
        normalized: dict[str, Any],
        *,
        summary: str,
        model: str,
        suggested_family_id: int | None = None,
    ) -> None:
        """原子替换派生数据；原始 JD 与 clauses 的原文、偏移永不改动。"""
        current = self.get_application(application_id)
        if current is None:
            raise NotFoundError("投递记录不存在。")
        now = now_shanghai()
        with self.transaction() as conn:
            clause_rows = {
                row["clause_key"]: dict(row)
                for row in conn.execute(
                    "SELECT * FROM jd_clauses WHERE application_id = ?",
                    (application_id,),
                ).fetchall()
            }
            for clause_key, disposition in normalized["clause_dispositions"].items():
                if clause_key not in clause_rows:
                    raise ValidationError(f"未知的原文片段：{clause_key}")
                conn.execute(
                    """UPDATE jd_clauses SET disposition = ?, updated_at = ?
                       WHERE application_id = ? AND clause_key = ?""",
                    (disposition, now, application_id, clause_key),
                )
            conn.execute(
                "DELETE FROM signals WHERE application_id = ?", (application_id,)
            )
            conn.execute(
                "DELETE FROM identity_requirements WHERE application_id = ?",
                (application_id,),
            )
            conn.execute(
                "DELETE FROM skill_items WHERE application_id = ?", (application_id,)
            )
            conn.execute(
                "DELETE FROM requirement_groups WHERE application_id = ?",
                (application_id,),
            )

            for group in normalized["groups"]:
                cursor = conn.execute(
                    """INSERT INTO requirement_groups
                       (application_id, mode, priority, weight, self_rating, self_note,
                        preferred_marker, priority_reason, created_at, updated_at)
                       VALUES (?, ?, ?, ?, 'unrated', '', ?, ?, ?, ?)""",
                    (
                        application_id,
                        group["mode"],
                        group["priority"],
                        int(group["weight"]),
                        group.get("preferred_marker", ""),
                        group.get("priority_reason", ""),
                        now,
                        now,
                    ),
                )
                group_id = int(cursor.lastrowid)
                for item in group["items"]:
                    clause_key = item["clause_key"]
                    if clause_key not in clause_rows:
                        raise ValidationError(f"能力项引用了未知片段：{clause_key}")
                    clause = clause_rows[clause_key]
                    conn.execute(
                        """INSERT INTO skill_items
                           (application_id, requirement_group_id, clause_id, raw_name, normalized_name,
                            evidence_text, section, item_no, start_offset, end_offset, category,
                            priority, preferred_marker, priority_reason, vague, check_rule,
                            is_duplicate_mention, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            application_id,
                            group_id,
                            clause["id"],
                            item["raw_name"],
                            item["normalized_name"],
                            item["evidence_text"],
                            clause["section"],
                            clause["item_no"],
                            int(item["start_offset"]),
                            int(item["end_offset"]),
                            item["category"],
                            item["priority"],
                            item.get("preferred_marker", ""),
                            item.get("priority_reason", ""),
                            1 if item.get("vague") else 0,
                            item.get("check_rule"),
                            1 if item.get("is_duplicate_mention") else 0,
                            now,
                        ),
                    )

            for identity in normalized["identities"]:
                clause_key = identity["clause_key"]
                if clause_key not in clause_rows:
                    raise ValidationError(f"身份条件引用了未知片段：{clause_key}")
                clause = clause_rows[clause_key]
                conn.execute(
                    """INSERT INTO identity_requirements
                       (application_id, clause_id, field_name, raw_value, normalized_value,
                        priority, preferred_marker, priority_reason, evidence_text, section,
                        item_no, start_offset, end_offset, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        application_id,
                        clause["id"],
                        identity["field_name"],
                        identity["raw_value"],
                        identity["normalized_value"],
                        identity["priority"],
                        identity.get("preferred_marker", ""),
                        identity.get("priority_reason", ""),
                        identity["evidence_text"],
                        clause["section"],
                        clause["item_no"],
                        int(identity["start_offset"]),
                        int(identity["end_offset"]),
                        now,
                    ),
                )

            for signal in normalized["signals"]:
                clause_id = None
                clause_key = signal.get("clause_key")
                if signal.get("source_field", "jd") == "jd":
                    if clause_key not in clause_rows:
                        raise ValidationError(f"岗位信号引用了未知片段：{clause_key}")
                    clause_id = clause_rows[clause_key]["id"]
                conn.execute(
                    """INSERT INTO signals
                       (application_id, clause_id, signal_type, raw_value, normalized_value,
                        priority, preferred_marker, priority_reason, evidence_text, section,
                        item_no, start_offset, end_offset, source_field, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        application_id,
                        clause_id,
                        signal["signal_type"],
                        signal["raw_value"],
                        signal["normalized_value"],
                        signal.get("priority"),
                        signal.get("preferred_marker", ""),
                        signal.get("priority_reason", ""),
                        signal["evidence_text"],
                        signal.get("section", ""),
                        signal.get("item_no", ""),
                        signal.get("start_offset"),
                        signal.get("end_offset"),
                        signal.get("source_field", "jd"),
                        now,
                    ),
                )

            next_family_id = current["job_family_id"]
            if suggested_family_id is not None and (
                next_family_id is None
                or (current.get("job_family_name") == "未分类")
            ):
                next_family_id = suggested_family_id
            conn.execute(
                """UPDATE applications
                   SET analysis_status = 'review', analysis_error = '', ai_summary = ?,
                       ai_summary_model = ?, job_family_id = ?, data_version = data_version + 1,
                       updated_at = ?
                   WHERE id = ?""",
                (summary, model, next_family_id, now, application_id),
            )

    def confirm_application(
        self,
        application_id: int,
        *,
        job_family_id: int | None,
        job_family_confirmed: bool,
        group_updates: Sequence[dict[str, Any]],
        skill_updates: Sequence[dict[str, Any]],
    ) -> None:
        if self.get_application(application_id) is None:
            raise NotFoundError("投递记录不存在。")
        now = now_shanghai()
        with self.transaction() as conn:
            for item in group_updates:
                conn.execute(
                    """UPDATE requirement_groups
                       SET mode = ?, priority = ?, weight = ?, preferred_marker = ?,
                           priority_reason = ?, updated_at = ?
                       WHERE id = ? AND application_id = ?""",
                    (
                        item.get("mode", "single"),
                        item["priority"],
                        int(item["weight"]),
                        item.get("preferred_marker", ""),
                        item.get("priority_reason", ""),
                        now,
                        int(item["id"]),
                        application_id,
                    ),
                )
            for item in skill_updates:
                conn.execute(
                    """UPDATE skill_items
                       SET priority = ?, preferred_marker = ?, priority_reason = ?
                       WHERE id = ? AND application_id = ?""",
                    (
                        item["priority"],
                        item.get("preferred_marker", ""),
                        item.get("priority_reason", ""),
                        int(item["id"]),
                        application_id,
                    ),
                )
            conn.execute(
                """UPDATE applications
                   SET analysis_status = 'confirmed', analysis_error = '',
                       job_family_id = ?, job_family_confirmed = ?,
                       data_version = data_version + 1, updated_at = ?
                   WHERE id = ?""",
                (
                    job_family_id,
                    1 if job_family_confirmed else 0,
                    now,
                    application_id,
                ),
            )

    def update_self_assessment(
        self,
        application_id: int,
        group_id: int,
        *,
        rating: str,
        note: str = "",
    ) -> None:
        if rating not in ("unrated", "have_evidence", "uncertain", "missing"):
            raise ValidationError("自评状态无效。")
        with self.transaction() as conn:
            row = conn.execute(
                """SELECT id FROM requirement_groups
                   WHERE id = ? AND application_id = ?""",
                (group_id, application_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("要求组不存在或不属于该投递。")
            conn.execute(
                """UPDATE requirement_groups
                   SET self_rating = ?, self_note = ?, updated_at = ?
                   WHERE id = ?""",
                (rating, (note or "").strip()[:1000], now_shanghai(), group_id),
            )
            conn.execute(
                """UPDATE applications SET data_version = data_version + 1, updated_at = ?
                   WHERE id = ?""",
                (now_shanghai(), application_id),
            )

    # ------------------------------------------------------------------
    # 能力簇版本
    # ------------------------------------------------------------------
    def _load_cluster_members(
        self, conn: sqlite3.Connection, cluster_ids: Sequence[int]
    ) -> dict[int, list[dict[str, Any]]]:
        if not cluster_ids:
            return {}
        placeholders = ",".join("?" for _ in cluster_ids)
        rows = conn.execute(
            f"""SELECT cluster_id, member_key, keywords_json
                FROM skill_cluster_members
                WHERE cluster_id IN ({placeholders})
                ORDER BY id ASC""",
            tuple(cluster_ids),
        ).fetchall()
        result: dict[int, list[dict[str, Any]]] = {cid: [] for cid in cluster_ids}
        for row in rows:
            try:
                keywords = json.loads(row["keywords_json"])
            except (TypeError, json.JSONDecodeError):
                keywords = []
            result[int(row["cluster_id"])].append(
                {
                    "member_key": row["member_key"],
                    "keywords": [str(item) for item in keywords if str(item).strip()],
                }
            )
        return result

    def list_confirmed_clusters(self, family_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = self._rows(
                conn.execute(
                    """SELECT * FROM skill_clusters
                       WHERE job_family_id = ? AND status = 'confirmed'
                       ORDER BY id ASC""",
                    (family_id,),
                )
            )
            members = self._load_cluster_members(conn, [row["id"] for row in rows])
        for row in rows:
            row["members"] = members.get(row["id"], [])
        return rows

    def list_clusters(self, family_id: int, *, include_archived: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM skill_clusters WHERE job_family_id = ?"
        params: list[Any] = [family_id]
        if not include_archived:
            sql += " AND status IN ('confirmed', 'draft')"
        sql += " ORDER BY status ASC, id ASC"
        with self.connection() as conn:
            rows = self._rows(conn.execute(sql, tuple(params)))
            members = self._load_cluster_members(conn, [row["id"] for row in rows])
        for row in rows:
            row["members"] = members.get(row["id"], [])
        return rows

    def get_cluster(self, cluster_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = self._row(
                conn.execute(
                    "SELECT * FROM skill_clusters WHERE id = ?", (cluster_id,)
                ).fetchone()
            )
            if row is None:
                return None
            row["members"] = self._load_cluster_members(conn, [cluster_id]).get(
                cluster_id, []
            )
            return row

    @staticmethod
    def _sanitize_cluster_members(members: Any) -> list[dict[str, Any]]:
        if not isinstance(members, list) or not members:
            raise ValidationError("能力簇至少需要一个成员。")
        output: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in members:
            if not isinstance(raw, dict):
                raise ValidationError("能力簇成员格式必须为对象。")
            member_key = str(
                raw.get("member_key", raw.get("memberKey", ""))
            ).strip()[:80]
            if not member_key or member_key in seen:
                continue
            seen.add(member_key)
            keywords_raw = raw.get("keywords", [])
            if isinstance(keywords_raw, str):
                keywords_raw = keywords_raw.replace("，", ",").split(",")
            if not isinstance(keywords_raw, list):
                keywords_raw = []
            keywords = list(
                dict.fromkeys(
                    str(item).strip()[:80]
                    for item in keywords_raw
                    if str(item).strip()
                )
            )
            output.append({"member_key": member_key, "keywords": keywords})
        if not output:
            raise ValidationError("能力簇至少需要一个有效成员。")
        return output

    def _insert_cluster_snapshot(
        self,
        conn: sqlite3.Connection,
        *,
        family_id: int,
        name: str,
        description: str,
        members: list[dict[str, Any]],
        version: int,
        created_by: str,
        now: str,
    ) -> int:
        cursor = conn.execute(
            """INSERT INTO skill_clusters
               (job_family_id, name, description, version, status, created_by, created_at, updated_at)
               VALUES (?, ?, ?, ?, 'confirmed', ?, ?, ?)""",
            (family_id, name, description, version, created_by, now, now),
        )
        cluster_id = int(cursor.lastrowid)
        for member in members:
            conn.execute(
                """INSERT INTO skill_cluster_members(cluster_id, member_key, keywords_json)
                   VALUES (?, ?, ?)""",
                (
                    cluster_id,
                    member["member_key"],
                    json.dumps(member["keywords"], ensure_ascii=False),
                ),
            )
        return cluster_id

    def save_cluster_snapshot(
        self,
        family_id: int,
        *,
        name: str,
        description: str = "",
        members: list[dict[str, Any]],
        existing_cluster_id: int | None = None,
        created_by: str = "user",
    ) -> dict[str, Any]:
        if self.get_job_family(family_id) is None:
            raise NotFoundError("岗位大类不存在。")
        clean_name = (name or "").strip()[:80]
        if not clean_name:
            raise ValidationError("能力簇名称不能为空。")
        sanitized_members = self._sanitize_cluster_members(members)
        now = now_shanghai()
        with self.transaction() as conn:
            version = 1
            if existing_cluster_id is not None:
                existing = conn.execute(
                    """SELECT * FROM skill_clusters
                       WHERE id = ? AND job_family_id = ? AND status = 'confirmed'""",
                    (existing_cluster_id, family_id),
                ).fetchone()
                if existing is None:
                    raise NotFoundError("要更新的已确认能力簇不存在。")
                if clean_name != existing["name"]:
                    conflict = conn.execute(
                        """SELECT id FROM skill_clusters
                           WHERE job_family_id = ? AND name = ? AND status = 'confirmed'""",
                        (family_id, clean_name),
                    ).fetchone()
                    if conflict is not None:
                        raise ValidationError(f"已存在同名能力簇：{clean_name}")
                version = int(existing["version"]) + 1
                conn.execute(
                    "UPDATE skill_clusters SET status = 'archived', updated_at = ? WHERE id = ?",
                    (now, existing_cluster_id),
                )
            else:
                duplicate = conn.execute(
                    """SELECT id FROM skill_clusters
                       WHERE job_family_id = ? AND name = ? AND status = 'confirmed'""",
                    (family_id, clean_name),
                ).fetchone()
                if duplicate is not None:
                    raise ValidationError(f"已存在同名能力簇：{clean_name}")
            cluster_id = self._insert_cluster_snapshot(
                conn,
                family_id=family_id,
                name=clean_name,
                description=(description or "").strip()[:500],
                members=sanitized_members,
                version=version,
                created_by=created_by,
                now=now,
            )
        return {
            "id": cluster_id,
            "family_id": family_id,
            "name": clean_name,
            "version": version,
        }

    def apply_cluster_proposals(
        self, family_id: int, proposals: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if self.get_job_family(family_id) is None:
            raise NotFoundError("岗位大类不存在。")
        if not proposals:
            raise ValidationError("请至少选择一条聚类建议。")
        if len(proposals) > 20:
            raise ValidationError("一次最多应用 20 条聚类建议。")
        now = now_shanghai()
        applied: list[dict[str, Any]] = []
        with self.transaction() as conn:
            for proposal in proposals:
                action = proposal.get("action")
                if action not in ("new", "update"):
                    raise ValidationError("聚类建议 action 只能是 new 或 update。")
                name = str(proposal.get("name", "")).strip()[:80]
                if not name:
                    raise ValidationError("能力簇名称不能为空。")
                description = str(proposal.get("description", "")).strip()[:500]
                members = self._sanitize_cluster_members(proposal.get("members"))
                version = 1
                if action == "update":
                    existing_name = str(
                        proposal.get("existing_cluster_name", "")
                    ).strip()
                    existing = conn.execute(
                        """SELECT * FROM skill_clusters
                           WHERE job_family_id = ? AND name = ? AND status = 'confirmed'""",
                        (family_id, existing_name),
                    ).fetchone()
                    if existing is None:
                        raise ValidationError(
                            f"要更新的已确认能力簇不存在：{existing_name}"
                        )
                    if name != existing_name:
                        conflict = conn.execute(
                            """SELECT id FROM skill_clusters
                               WHERE job_family_id = ? AND name = ? AND status = 'confirmed'""",
                            (family_id, name),
                        ).fetchone()
                        if conflict is not None:
                            raise ValidationError(f"目标能力簇名称已存在：{name}")
                    version = int(existing["version"]) + 1
                    conn.execute(
                        "UPDATE skill_clusters SET status = 'archived', updated_at = ? WHERE id = ?",
                        (now, existing["id"]),
                    )
                else:
                    duplicate = conn.execute(
                        """SELECT id FROM skill_clusters
                           WHERE job_family_id = ? AND name = ? AND status = 'confirmed'""",
                        (family_id, name),
                    ).fetchone()
                    if duplicate is not None:
                        raise ValidationError(f"已存在同名能力簇：{name}")
                cluster_id = self._insert_cluster_snapshot(
                    conn,
                    family_id=family_id,
                    name=name,
                    description=description,
                    members=members,
                    version=version,
                    created_by="ai",
                    now=now,
                )
                applied.append(
                    {
                        "action": action,
                        "name": name,
                        "id": cluster_id,
                        "version": version,
                    }
                )
        return applied

    # ------------------------------------------------------------------
    # 面试轮次
    # ------------------------------------------------------------------
    def next_interview_round_no(self, application_id: int) -> int:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(round_no), 0) AS max_no FROM interview_rounds WHERE application_id = ?",
                (application_id,),
            ).fetchone()
        return int(row["max_no"]) + 1

    def create_interview_round(
        self,
        application_id: int,
        *,
        round_no: int | None = None,
        round_type: str,
        round_date: str,
        interviewer_type: str = "",
        format: str = "",
        raw_notes: str = "",
        result: str = "未知",
        next_action: str = "",
    ) -> int:
        if self.get_application(application_id) is None:
            raise NotFoundError("投递记录不存在。")
        resolved_no = (
            self.next_interview_round_no(application_id)
            if round_no is None
            else int(round_no)
        )
        if resolved_no < 1 or resolved_no > 999:
            raise ValidationError("面试轮次必须是 1–999 的整数。")
        if result not in ("未知", "待定", "通过", "未通过", "无反馈"):
            raise ValidationError("面试结果必须是未知、待定、通过、未通过或无反馈。")
        now = now_shanghai()
        try:
            with self.transaction() as conn:
                cursor = conn.execute(
                    """INSERT INTO interview_rounds
                       (application_id, round_no, round_type, round_date, interviewer_type,
                        format, raw_notes, structured_result_json, result, next_action,
                        created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
                    (
                        application_id,
                        resolved_no,
                        (round_type or "").strip()[:80] or "面试",
                        round_date,
                        (interviewer_type or "").strip()[:80],
                        (format or "").strip()[:80],
                        raw_notes or "",
                        result,
                        (next_action or "").strip()[:1000],
                        now,
                        now,
                    ),
                )
                return int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise ValidationError("该投递已存在相同轮次的面试记录。") from exc

    def get_interview_round(self, round_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            return self._row(
                conn.execute(
                    "SELECT * FROM interview_rounds WHERE id = ?", (round_id,)
                ).fetchone()
            )

    def list_interview_rounds(
        self, application_id: int | None = None
    ) -> list[dict[str, Any]]:
        sql = """SELECT r.*, a.company, a.job_title, a.job_family_id, f.name AS job_family_name
                 FROM interview_rounds r
                 JOIN applications a ON a.id = r.application_id
                 LEFT JOIN job_families f ON f.id = a.job_family_id"""
        params: tuple[Any, ...] = ()
        if application_id is not None:
            sql += " WHERE r.application_id = ?"
            params = (application_id,)
        sql += " ORDER BY r.round_date DESC, r.id DESC"
        with self.connection() as conn:
            return self._rows(conn.execute(sql, params))

    def update_interview_round(
        self, round_id: int, fields: dict[str, Any]
    ) -> None:
        current = self.get_interview_round(round_id)
        if current is None:
            raise NotFoundError("面试记录不存在。")
        round_no = int(fields.get("round_no", current["round_no"]))
        if round_no < 1 or round_no > 999:
            raise ValidationError("面试轮次必须是 1–999 的整数。")
        result = fields.get("result", current["result"])
        if result not in ("未知", "待定", "通过", "未通过", "无反馈"):
            raise ValidationError("面试结果必须是未知、待定、通过、未通过或无反馈。")
        raw_notes = fields.get("raw_notes", current["raw_notes"])
        structured_json = current["structured_result_json"]
        if "structured_result_json" in fields:
            structured_json = fields["structured_result_json"]
        elif raw_notes != current["raw_notes"]:
            structured_json = None
        try:
            with self.transaction() as conn:
                conn.execute(
                    """UPDATE interview_rounds
                       SET round_no = ?, round_type = ?, round_date = ?, interviewer_type = ?,
                           format = ?, raw_notes = ?, structured_result_json = ?, result = ?,
                           next_action = ?, updated_at = ?
                       WHERE id = ?""",
                    (
                        round_no,
                        fields.get("round_type", current["round_type"]),
                        fields.get("round_date", current["round_date"]),
                        fields.get("interviewer_type", current["interviewer_type"]),
                        fields.get("format", current["format"]),
                        raw_notes,
                        structured_json,
                        result,
                        fields.get("next_action", current["next_action"]),
                        now_shanghai(),
                        round_id,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValidationError("该投递已存在相同轮次的面试记录。") from exc

    def delete_interview_round(self, round_id: int) -> None:
        if self.get_interview_round(round_id) is None:
            raise NotFoundError("面试记录不存在。")
        with self.transaction() as conn:
            conn.execute("DELETE FROM interview_rounds WHERE id = ?", (round_id,))

    # ------------------------------------------------------------------
    # 分析缓存
    # ------------------------------------------------------------------
    def get_cache(
        self,
        *,
        cache_type: str,
        scope_id: str,
        input_version: str,
        model: str | None,
        prompt_version: str,
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            if model is None:
                row = conn.execute(
                    """SELECT * FROM analysis_cache
                       WHERE cache_type = ? AND scope_id = ? AND input_version = ?
                         AND prompt_version = ?
                       ORDER BY created_at DESC, id DESC LIMIT 1""",
                    (cache_type, scope_id, input_version, prompt_version),
                ).fetchone()
            else:
                row = conn.execute(
                    """SELECT * FROM analysis_cache
                       WHERE cache_type = ? AND scope_id = ? AND input_version = ?
                         AND model = ? AND prompt_version = ?""",
                    (cache_type, scope_id, input_version, model, prompt_version),
                ).fetchone()
        if row is None:
            return None
        item = dict(row)
        try:
            item["output"] = json.loads(item["output_json"])
        except (TypeError, json.JSONDecodeError):
            return None
        return item

    def set_cache(
        self,
        *,
        cache_type: str,
        scope_id: str,
        input_version: str,
        model: str,
        prompt_version: str,
        output: Any,
    ) -> None:
        now = now_shanghai()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO analysis_cache
                   (cache_type, scope_id, input_version, model, prompt_version, output_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(cache_type, scope_id, input_version, model, prompt_version)
                   DO UPDATE SET output_json = excluded.output_json, created_at = excluded.created_at""",
                (
                    cache_type,
                    scope_id,
                    input_version,
                    model,
                    prompt_version,
                    json.dumps(output, ensure_ascii=False),
                    now,
                ),
            )

    def delete_cache(
        self,
        *,
        cache_type: str,
        scope_id: str,
        input_version: str,
        model: str,
        prompt_version: str,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                """DELETE FROM analysis_cache
                   WHERE cache_type = ? AND scope_id = ? AND input_version = ?
                     AND model = ? AND prompt_version = ?""",
                (cache_type, scope_id, input_version, model, prompt_version),
            )

    # ------------------------------------------------------------------
    # 统计与报表原始查询
    # ------------------------------------------------------------------
    def load_family_analytics_bundle(self, family_id: int) -> dict[str, Any]:
        with self.connection() as conn:
            family = self._row(
                conn.execute(
                    "SELECT * FROM job_families WHERE id = ?", (family_id,)
                ).fetchone()
            )
            if family is None:
                raise NotFoundError("岗位大类不存在。")
            total_apps = conn.execute(
                "SELECT COUNT(*) AS count FROM applications WHERE job_family_id = ?",
                (family_id,),
            ).fetchone()["count"]
            if family["name"] == "未分类":
                valid_apps: list[dict[str, Any]] = []
            else:
                valid_apps = self._rows(
                    conn.execute(
                        """SELECT id, data_version
                           FROM applications
                           WHERE job_family_id = ? AND job_family_confirmed = 1
                             AND analysis_status = 'confirmed'
                           ORDER BY id ASC""",
                        (family_id,),
                    )
                )
            cluster_rows = self._rows(
                conn.execute(
                    """SELECT * FROM skill_clusters
                       WHERE job_family_id = ? AND status = 'confirmed'
                       ORDER BY id ASC""",
                    (family_id,),
                )
            )
            members = self._load_cluster_members(
                conn, [int(row["id"]) for row in cluster_rows]
            )
            group_skill_rows: list[dict[str, Any]] = []
            if valid_apps:
                placeholders = ",".join("?" for _ in valid_apps)
                group_skill_rows = self._rows(
                    conn.execute(
                        f"""SELECT g.id AS group_id, g.application_id, g.mode, g.priority,
                                   g.weight, g.self_rating, g.self_note,
                                   s.id AS skill_id, s.normalized_name, s.raw_name,
                                   s.category, s.is_duplicate_mention
                            FROM requirement_groups g
                            JOIN skill_items s ON s.requirement_group_id = g.id
                            WHERE g.application_id IN ({placeholders})
                            ORDER BY g.id ASC, s.id ASC""",
                        tuple(row["id"] for row in valid_apps),
                    )
                )
        for row in cluster_rows:
            row["members"] = members.get(int(row["id"]), [])
        return {
            "family": family,
            "total_applications": int(total_apps),
            "valid_apps": valid_apps,
            "clusters": cluster_rows,
            "group_skill_rows": group_skill_rows,
        }

    def load_application_outcomes_bundle(self) -> dict[str, Any]:
        with self.connection() as conn:
            applications = self._rows(
                conn.execute(
                    """SELECT a.id, a.company, a.job_title, a.applied_date, a.channel,
                              a.current_hr_status, a.job_family_id, f.name AS job_family_name,
                              a.resume_version_id, r.label AS resume_label
                       FROM applications a
                       LEFT JOIN job_families f ON f.id = a.job_family_id
                       LEFT JOIN resume_versions r ON r.id = a.resume_version_id
                       ORDER BY a.applied_date ASC, a.id ASC"""
                )
            )
            events = self._rows(
                conn.execute(
                    """SELECT e.id, e.application_id, e.event_type, e.status, e.happened_at,
                              e.note, s.stage
                       FROM application_events e
                       LEFT JOIN status_options s ON s.name = e.status
                       ORDER BY e.application_id ASC, e.happened_at ASC, e.id ASC"""
                )
            )
            rounds = self._rows(
                conn.execute(
                    """SELECT id, application_id, round_no, round_date, result
                       FROM interview_rounds
                       ORDER BY application_id ASC, round_date ASC, round_no ASC"""
                )
            )
            status_options = self._rows(
                conn.execute(
                    "SELECT name, stage FROM status_options ORDER BY sort_order ASC, id ASC"
                )
            )
            interview_results = self._rows(
                conn.execute(
                    """SELECT result, COUNT(*) AS count
                       FROM interview_rounds GROUP BY result ORDER BY count DESC, result ASC"""
                )
            )
        return {
            "applications": applications,
            "events": events,
            "rounds": rounds,
            "status_options": status_options,
            "interview_results": interview_results,
        }

    def load_application_primary_skills(self, application_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return self._rows(
                conn.execute(
                    """SELECT s.normalized_name, s.raw_name, s.category
                       FROM skill_items s
                       JOIN jd_clauses c ON c.id = s.clause_id
                       WHERE s.application_id = ? AND s.is_duplicate_mention = 0
                         AND (c.disposition IS NULL OR c.disposition <> 'noise')
                       ORDER BY s.id ASC""",
                    (application_id,),
                )
            )
