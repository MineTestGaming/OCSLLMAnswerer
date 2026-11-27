"""PostgreSQL answer cache for repeated questions.

缓存插入点位于 /search：查缓存 → 命中直接返回 → 未命中走现有 LLM 路由 →
成功后写缓存。数据库不可用时记录日志并跳过缓存，答题流程不受影响。

缓存键归一化规则（normalize_text）：
1. Unicode NFKC：统一全角/半角标点与空白（例如 ，→, 、＃→#、全角空格→空格）。
2. casefold：统一英文大小写。
3. 所有连续空白（含换行、制表符）折叠为单个空格，再去掉首尾空白。

键材料为 归一化题干 + \x1f + 归一化选项 + \x1f + 题型，再取 SHA-256。
选项与题型参与键：同一题干在不同选项或题型下答案与格式可能不同。
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import unicodedata
from datetime import datetime, timedelta, timezone

logger = logging.getLogger("answer_cache")

# 归一化后题干+选项超过该长度不入缓存：超长题通常是材料题，缓存价值低，
# 且可避免异常超大 payload 写入数据库；答题流程仍照常执行。
MAX_CACHED_QUESTION_CHARS = 2000
DEFAULT_TTL_HOURS = 720  # 30 天
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5

# 启动时（首次成功连接）自动建表；无需手动迁移。
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS answer_cache (
    cache_key TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    options TEXT NOT NULL DEFAULT '',
    question_type TEXT NOT NULL DEFAULT '',
    answer TEXT NOT NULL,
    analysis TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0
)
"""
CREATE_EXPIRES_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_answer_cache_expires_at ON answer_cache (expires_at)"
)


def normalize_text(text):
    """归一化题目文本，保证同一题目映射到同一缓存键（规则见模块 docstring）。"""
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"\s+", " ", value).strip()


def make_cache_key(title, options="", question_type=""):
    material = "\x1f".join((
        normalize_text(title),
        normalize_text(options),
        normalize_text(question_type),
    ))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class AnswerCache:
    """Lazy, synchronous PostgreSQL cache; every public call fails safe."""

    def __init__(self, dsn, ttl_hours=DEFAULT_TTL_HOURS, enabled=True,
                 connect_timeout=DEFAULT_CONNECT_TIMEOUT_SECONDS,
                 conn_factory=None, now_fn=None, log_error=None,
                 table="answer_cache"):
        self.dsn = dsn
        self.ttl = timedelta(hours=ttl_hours)
        self.enabled = bool(enabled) and bool(dsn)
        self.connect_timeout = int(connect_timeout)
        self.table = table
        self._conn_factory = conn_factory
        self._conn = None
        self._ready = False
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        # 只记录异常类型，不记录异常文本：连接错误文本可能包含主机、用户名等配置信息。
        self._log_error = log_error or (
            lambda msg: logger.warning("%s", msg)
        )

    @classmethod
    def from_env(cls, env=None, **kwargs):
        env = os.environ if env is None else env
        switch = env.get("ANSWER_CACHE_ENABLED", "true").strip().lower()
        enabled = switch not in ("", "0", "false", "no", "off")
        dsn = env.get("ANSWER_CACHE_DSN", "").strip()
        if enabled and not dsn:
            # 未配置 DSN 视为未启用，不视为错误（保持旧行为可用）。
            enabled = False
        ttl_hours = DEFAULT_TTL_HOURS
        try:
            ttl_hours = float(env.get("ANSWER_CACHE_TTL_HOURS") or ttl_hours)
        except (TypeError, ValueError):
            pass
        if not ttl_hours or ttl_hours <= 0:
            ttl_hours = DEFAULT_TTL_HOURS
        connect_timeout = DEFAULT_CONNECT_TIMEOUT_SECONDS
        try:
            connect_timeout = float(
                env.get("ANSWER_CACHE_CONNECT_TIMEOUT") or connect_timeout
            )
        except (TypeError, ValueError):
            pass
        if not connect_timeout or connect_timeout <= 0:
            connect_timeout = DEFAULT_CONNECT_TIMEOUT_SECONDS
        return cls(dsn=dsn, ttl_hours=ttl_hours, enabled=enabled,
                   connect_timeout=connect_timeout, **kwargs)

    # -- connection management ------------------------------------------------

    def _connect(self):
        if self._conn_factory is not None:
            return self._conn_factory()
        try:
            import psycopg
        except ImportError as exc:  # 保持答题可用的依赖降级
            raise RuntimeError("psycopg 未安装，无法连接 PostgreSQL 缓存") from exc
        conn = psycopg.connect(self.dsn, connect_timeout=self.connect_timeout)
        conn.autocommit = True
        return conn

    def _connection(self):
        if self._conn is None or getattr(self._conn, "closed", False):
            self._conn = self._connect()
            self._ready = False
        if not self._ready:
            with self._conn.cursor() as cur:
                cur.execute(CREATE_TABLE_SQL)
                cur.execute(CREATE_EXPIRES_INDEX_SQL)
            self._ready = True
        return self._conn

    def _drop_connection(self):
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        self._conn = None
        self._ready = False

    def _fail(self, exc):
        self._log_error(f"PostgreSQL 缓存不可用，跳过缓存: {type(exc).__name__}")
        self._drop_connection()

    # -- cache operations -----------------------------------------------------

    def get(self, key):
        """命中返回 dict（answer/analysis/model/question），否则 None。

        使用 UPDATE ... RETURNING 原子地过滤过期行并累计命中次数。
        """
        if not self.enabled:
            return None
        try:
            conn = self._connection()
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {self.table} SET hit_count = hit_count + 1 "
                    f"WHERE cache_key = %s AND expires_at > %s "
                    f"RETURNING question, answer, analysis, model",
                    (key, self._now()),
                )
                row = cur.fetchone()
        except Exception as exc:
            self._fail(exc)
            return None
        if row is None:
            return None
        return {"question": row[0], "answer": row[1],
                "analysis": row[2], "model": row[3]}

    def put(self, key, question, options, question_type, answer, analysis, model):
        """写入或覆盖缓存。并发未命中由 ON CONFLICT (cache_key) 保证只保留一行。"""
        if not self.enabled:
            return False
        if len(normalize_text(question)) + len(normalize_text(options)) \
                > MAX_CACHED_QUESTION_CHARS:
            return False
        try:
            conn = self._connection()
            now = self._now()
            expires_at = now + self.ttl
            with conn.cursor() as cur:
                # 顺手清理过期行，避免表无限增长。
                cur.execute(
                    f"DELETE FROM {self.table} WHERE expires_at <= %s", (now,),
                )
                cur.execute(
                    f"INSERT INTO {self.table} "
                    f"(cache_key, question, options, question_type, answer, "
                    f"analysis, model, created_at, expires_at) "
                    f"VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                    f"ON CONFLICT (cache_key) DO UPDATE SET "
                    f"question = EXCLUDED.question, options = EXCLUDED.options, "
                    f"question_type = EXCLUDED.question_type, "
                    f"answer = EXCLUDED.answer, analysis = EXCLUDED.analysis, "
                    f"model = EXCLUDED.model, created_at = EXCLUDED.created_at, "
                    f"expires_at = EXCLUDED.expires_at",
                    (key, question, options, question_type, answer,
                     analysis, model, now, expires_at),
                )
        except Exception as exc:
            self._fail(exc)
            return False
        return True

    def invalidate(self, key=None):
        """主动失效：key 为 None 时清空全部缓存。返回删除行数，失败返回 -1。"""
        if not self.enabled:
            return 0
        try:
            conn = self._connection()
            with conn.cursor() as cur:
                if key is None:
                    cur.execute(f"DELETE FROM {self.table}")
                else:
                    cur.execute(
                        f"DELETE FROM {self.table} WHERE cache_key = %s", (key,),
                    )
                return cur.rowcount
        except Exception as exc:
            self._fail(exc)
            return -1

    def purge_expired(self):
        if not self.enabled:
            return 0
        try:
            conn = self._connection()
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self.table} WHERE expires_at <= %s",
                    (self._now(),),
                )
                return cur.rowcount
        except Exception as exc:
            self._fail(exc)
            return -1
