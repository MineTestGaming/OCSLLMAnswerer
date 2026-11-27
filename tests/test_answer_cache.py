"""PostgreSQL 答案缓存的单元测试：命中、未命中写入、TTL、降级、并发去重、键归一化。

使用模拟的 psycopg 连接（不依赖真实 PostgreSQL），SQL 语义由 FakeCursor 按
answer_cache.py 生成的语句实现，用于验证参数顺序与行为。
"""

import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from answer_cache import (
    MAX_CACHED_QUESTION_CHARS,
    AnswerCache,
    make_cache_key,
    normalize_text,
)

from test_routing import A, B, FakeClient

# Prevent loading the developer's .env or using a real API key in tests.
with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), \
        patch("dotenv.load_dotenv"), patch("openai.OpenAI", return_value=FakeClient()):
    import main


T0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


class FakeCursor:
    """按真实 SQL 语义模拟 answer_cache 用到的四种语句。"""

    def __init__(self, store, executed):
        self.store = store
        self.executed = executed
        self.sql = ""
        self.params = None
        self._row = None
        self.rowcount = 0

    def execute(self, sql, params=None):
        self.sql = " ".join(sql.split())
        self.params = params
        self.executed.append({"sql": self.sql, "params": params})
        if "RETURNING question, answer, analysis, model" in self.sql:
            key, now = params
            row = self.store.get(key)
            if row is not None and row["expires_at"] > now:
                row["hit_count"] += 1
                self._row = (row["question"], row["answer"],
                             row["analysis"], row["model"])
            else:
                self._row = None
        elif "ON CONFLICT" in self.sql:
            key = params[0]
            self.store[key] = {
                "question": params[1], "options": params[2],
                "question_type": params[3], "answer": params[4],
                "analysis": params[5], "model": params[6],
                "created_at": params[7], "expires_at": params[8],
                "hit_count": self.store.get(key, {}).get("hit_count", 0),
            }
        elif self.sql.startswith("DELETE FROM"):
            if "cache_key = %s" in self.sql:
                key = params[0]
                self.rowcount = 1 if self.store.pop(key, None) is not None else 0
            elif "expires_at <= %s" in self.sql:
                now = params[0]
                expired = [k for k, v in self.store.items() if v["expires_at"] <= now]
                for k in expired:
                    del self.store[k]
                self.rowcount = len(expired)
            else:
                self.rowcount = len(self.store)
                self.store.clear()

    def fetchone(self):
        return self._row

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeConnection:
    closed = False

    def __init__(self, store=None):
        self.store = {} if store is None else store
        self.executed = []
        self.autocommit = False

    def cursor(self):
        return FakeCursor(self.store, self.executed)

    def close(self):
        self.closed = True


def make_cache(store=None, now=T0, ttl_hours=720):
    store = {} if store is None else store
    cache = AnswerCache(
        dsn="postgresql://cache-test", ttl_hours=ttl_hours, enabled=True,
        conn_factory=lambda: FakeConnection(store), now_fn=lambda: now,
    )
    return cache, store


class KeyNormalizationTests(unittest.TestCase):
    def test_equivalent_questions_map_to_same_key(self):
        # 首尾空白、换行、制表符、全角空格、大小写变体 → 同一键
        chinese = "什么是光合作用?"
        no_space = {
            make_cache_key(f"  {chinese}  ", "A. 甲\nB. 乙", "single"),
            make_cache_key(chinese, "A. 甲\nB. 乙", "single"),
        }
        self.assertEqual(len(no_space), 1, f"变体映射到不同键: {no_space}")

        english_keys = {
            make_cache_key("What Is Photosynthesis"),
            make_cache_key("WHAT IS PHOTOSYNTHESIS"),
            make_cache_key("  what is photosynthesis "),
        }
        self.assertEqual(len(english_keys), 1)

    def test_internal_whitespace_runs_collapse_to_single_space(self):
        # 归一化只折叠连续空白为单个空格，保留语义空格；
        # 因此“什么是 光合作用”与“什么是光合作用”是不同题目、不同键。
        self.assertEqual(normalize_text("什么是\u3000\r\n光合作用？"), "什么是 光合作用?")
        self.assertNotEqual(
            make_cache_key("什么是 光合作用"), make_cache_key("什么是光合作用"))
        self.assertEqual(
            make_cache_key("什么是\r\n光合作用"), make_cache_key("什么是 光合作用"))

    def test_full_width_punctuation_is_unified(self):
        # NFKC：？→? ，→, ＃→# １２３→123
        self.assertEqual(normalize_text("１２３＃，？"), normalize_text("123#,?"))

    def test_different_question_options_or_type_map_to_different_keys(self):
        base = make_cache_key("题目", "A. 甲\nB. 乙", "single")
        for title, options, q_type in (
            ("不同的题目", "A. 甲\nB. 乙", "single"),
            ("题目", "A. 丙\nB. 乙", "single"),
            ("题目", "", "single"),
            ("题目", "A. 甲\nB. 乙", "judgement"),
        ):
            self.assertNotEqual(base, make_cache_key(title, options, q_type))

    def test_key_is_stable_sha256_hex(self):
        key = make_cache_key("题目", "", "single")
        self.assertRegex(key, r"^[0-9a-f]{64}$")


class AnswerCacheTests(unittest.TestCase):
    def test_disabled_cache_without_dsn_never_connects(self):
        factory_calls = []

        def factory():
            factory_calls.append(1)
            return FakeConnection()

        cache = AnswerCache(dsn="", enabled=True, conn_factory=factory)
        self.assertFalse(cache.enabled)
        self.assertIsNone(cache.get(make_cache_key("题目")))
        self.assertFalse(cache.put(make_cache_key("题目"), "题目", "", "single", "A", "", "m"))
        self.assertEqual(cache.invalidate(), 0)
        self.assertEqual(factory_calls, [])

    def test_get_hit_returns_answer_and_counts_hit(self):
        cache, store = make_cache()
        key = make_cache_key("题目")
        self.assertTrue(cache.put(key, "题目", "A. 甲", "single", "答案", "解析", "m1"))
        row = store[key]
        self.assertEqual(row["hit_count"], 0)
        hit = cache.get(key)
        self.assertEqual(hit, {"question": "题目", "answer": "答案",
                               "analysis": "解析", "model": "m1"})
        self.assertEqual(store[key]["hit_count"], 1)
        self.assertEqual(cache.get(key)["answer"], "答案")
        self.assertEqual(store[key]["hit_count"], 2)

    def test_get_miss_returns_none(self):
        cache, _ = make_cache()
        self.assertIsNone(cache.get(make_cache_key("不存在的题目")))

    def test_ttl_expiry(self):
        cache, store = make_cache(now=T0, ttl_hours=1)
        key = make_cache_key("题目")
        cache.put(key, "题目", "", "single", "答案", "解析", "m1")
        self.assertEqual(store[key]["expires_at"], T0 + timedelta(hours=1))
        # TTL 内命中
        self.assertIsNotNone(cache.get(key))
        # 超过 TTL 后过期：既不返回，也会被过期清理删除
        cache._now = lambda: T0 + timedelta(hours=2)
        self.assertIsNone(cache.get(key))
        self.assertEqual(cache.purge_expired(), 1)
        self.assertNotIn(key, store)

    def test_put_upsert_keeps_single_row_for_same_key(self):
        cache, store = make_cache()
        key = make_cache_key("题目")
        cache.put(key, "题目", "", "single", "旧答案", "旧解析", "m1")
        cache.put(key, "题目", "", "single", "新答案", "新解析", "m2")
        self.assertEqual(len(store), 1)
        self.assertEqual(store[key]["answer"], "新答案")
        self.assertEqual(store[key]["model"], "m2")
        upserts = [c for c in cache._conn.executed if "ON CONFLICT" in c["sql"]]
        self.assertEqual(len(upserts), 2)
        for cursor in upserts:
            self.assertIn("ON CONFLICT (cache_key) DO UPDATE", cursor["sql"])

    def test_concurrent_puts_keep_one_row(self):
        # 模拟两个并发未命中各自写入同一键：upsert 保证最终只有一行。
        store = {}
        cache_a, _ = make_cache(store=store)
        cache_b, _ = make_cache(store=store)
        key = make_cache_key("题目")
        cache_a.put(key, "题目", "", "single", "答案A", "", "m1")
        cache_b.put(key, "题目", "", "single", "答案B", "", "m2")
        self.assertEqual(len(store), 1)
        self.assertIn(store[key]["answer"], ("答案A", "答案B"))

    def test_overlong_question_is_not_cached(self):
        cache, store = make_cache()
        long_title = "题" * (MAX_CACHED_QUESTION_CHARS + 1)
        key = make_cache_key(long_title)
        self.assertFalse(cache.put(key, long_title, "", "single", "答案", "", "m1"))
        self.assertEqual(store, {})
        # 长度按归一化后的题干+选项合计计算
        half = "题" * (MAX_CACHED_QUESTION_CHARS // 2 + 10)
        self.assertFalse(cache.put(
            make_cache_key(half), half, half, "single", "答案", "", "m1"))

    def test_db_unavailable_degrades_gracefully(self):
        errors = []

        def broken_factory():
            raise ConnectionError("connection refused")

        cache = AnswerCache(
            dsn="postgresql://cache-test", enabled=True,
            conn_factory=broken_factory, now_fn=lambda: T0,
            log_error=errors.append,
        )
        key = make_cache_key("题目")
        self.assertIsNone(cache.get(key))
        self.assertFalse(cache.put(key, "题目", "", "single", "答案", "", "m1"))
        self.assertEqual(cache.invalidate(), -1)
        self.assertEqual(cache.purge_expired(), -1)
        self.assertEqual(len(errors), 4)
        for message in errors:
            self.assertIn("ConnectionError", message)
            self.assertNotIn("connection refused", message)  # 不记录底层异常文本
            self.assertNotIn("postgresql://", message)       # 不记录 DSN

    def test_db_unavailable_then_reconnects_when_recovered(self):
        failures = iter([ConnectionError("down")])

        def factory():
            try:
                raise next(failures)
            except StopIteration:
                return FakeConnection()

        cache = AnswerCache(
            dsn="postgresql://cache-test", enabled=True,
            conn_factory=factory, now_fn=lambda: T0,
        )
        key = make_cache_key("题目")
        self.assertIsNone(cache.get(key))  # 第一次失败
        cache.put(key, "题目", "", "single", "答案", "", "m1")  # 恢复后重连成功
        self.assertEqual(cache.get(key)["answer"], "答案")

    def test_psql_import_failure_degrades(self):
        errors = []
        cache = AnswerCache(
            dsn="postgresql://cache-test", enabled=True,
            conn_factory=lambda: (_ for _ in ()).throw(RuntimeError("psycopg 未安装")),
            now_fn=lambda: T0, log_error=errors.append,
        )
        self.assertIsNone(cache.get(make_cache_key("题目")))
        self.assertEqual(len(errors), 1)
        self.assertIn("RuntimeError", errors[0])


class ServerCacheTests(unittest.TestCase):
    """通过 /search 验证缓存命中、未命中写入与数据库不可用降级。"""

    def setUp(self):
        self.env = patch.dict(os.environ, {
            "OPENAI_MODEL_L1": "cheap", "OPENAI_MODEL_L2": "strong"
        }, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def post_search(self):
        return main.app.test_client().post("/search", json={
            "title": "测试题目", "options": "A. 甲\nB. 乙", "type": "single",
        })

    def test_search_cache_hit_skips_llm(self):
        client = FakeClient(A, B, B)
        cache, store = make_cache()
        key = make_cache_key("测试题目", "A. 甲\nB. 乙", "single")
        cache.put(key, "测试题目", "A. 甲\nB. 乙", "single", "缓存答案", "缓存解析", "cached-model")
        with patch.object(main, "answer_cache", cache), \
                patch.object(main, "client", client):
            response = self.post_search()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {
            "code": 1, "question": "测试题目",
            "answer": "缓存答案", "analysis": "缓存解析",
        })
        self.assertEqual(client.calls, [])  # 未调用 LLM

    def test_search_miss_then_writes_cache_and_hit_next_time(self):
        client = FakeClient(A, A)
        cache, store = make_cache()
        self.assertEqual(store, {})
        with patch.object(main, "answer_cache", cache), \
                patch.object(main, "client", client):
            first = self.post_search()
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.json["answer"], A["answer"])
            self.assertEqual(len(client.calls), 2)  # L1 两次一致，直接返回
            # 第二次同一题命中缓存，不再调用模型
            second = self.post_search()
        self.assertEqual(second.json, {
            "code": 1, "question": "测试题目",
            "answer": A["answer"], "analysis": A["analysis"],
        })
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(len(store), 1)
        cached_row = next(iter(store.values()))
        self.assertEqual(cached_row["question_type"], "single")
        self.assertEqual(cached_row["model"], "cheap")

    def test_search_still_answers_when_cache_db_is_down(self):
        errors = []
        client = FakeClient(A, A)
        cache = AnswerCache(
            dsn="postgresql://cache-test", enabled=True,
            conn_factory=lambda: (_ for _ in ()).throw(ConnectionError()),
            now_fn=lambda: T0, log_error=errors.append,
        )
        with patch.object(main, "answer_cache", cache), \
                patch.object(main, "client", client):
            response = self.post_search()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["code"], 1)
        self.assertEqual(response.json["answer"], A["answer"])
        self.assertEqual(len(client.calls), 2)  # 降级后照常调用 LLM
        self.assertEqual(len(errors), 2)  # get + put 各记一次
        self.assertNotIn("ConnectionError: ", " ".join(errors))

    def test_failed_model_result_is_not_cached(self):
        client = FakeClient(TimeoutError(), TimeoutError())
        cache, store = make_cache()
        with patch.object(main, "answer_cache", cache), \
                patch.object(main, "client", client):
            response = self.post_search()
        self.assertEqual(response.status_code, 502)
        self.assertEqual(store, {})

    def test_empty_title_rejected_before_cache(self):
        cache, store = make_cache()
        client = FakeClient()
        with patch.object(main, "answer_cache", cache), \
                patch.object(main, "client", client):
            response = main.app.test_client().post("/search", json={
                "title": "   ", "type": "single",
            })
        self.assertEqual(response.status_code, 400)
        self.assertEqual(store, {})
        self.assertEqual(client.calls, [])

    def test_invalidate_endpoint_clears_cache(self):
        cache, store = make_cache()
        key = make_cache_key("测试题目", "A. 甲\nB. 乙", "single")
        cache.put(key, "测试题目", "A. 甲\nB. 乙", "single", "答案", "解析", "m1")
        cache.put(make_cache_key("另一题"), "另一题", "", "single", "答案2", "", "m1")
        with patch.object(main, "answer_cache", cache):
            response = main.app.test_client().post("/cache/invalidate", json={})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"code": 1, "removed": 2})
        self.assertEqual(store, {})

    def test_invalidate_endpoint_removes_single_key(self):
        cache, store = make_cache()
        key = make_cache_key("测试题目", "A. 甲\nB. 乙", "single")
        cache.put(key, "测试题目", "A. 甲\nB. 乙", "single", "答案", "解析", "m1")
        cache.put(make_cache_key("另一题"), "另一题", "", "single", "答案2", "", "m1")
        with patch.object(main, "answer_cache", cache):
            response = main.app.test_client().post("/cache/invalidate", json={"key": key})
        self.assertEqual(response.json, {"code": 1, "removed": 1})
        self.assertEqual(set(store), {make_cache_key("另一题")})

    def test_invalidate_endpoint_rejects_bad_input_and_disabled_cache(self):
        with patch.object(main, "answer_cache", make_cache()[0]):
            for payload, status in (
                ({"key": 1}, 400),                      # key 类型错误
            ):
                with self.subTest(payload=payload):
                    response = main.app.test_client().post("/cache/invalidate", json=payload)
                    self.assertEqual(response.status_code, status)
        disabled = AnswerCache(dsn="", enabled=False, conn_factory=lambda: FakeConnection())
        with patch.object(main, "answer_cache", disabled):
            response = main.app.test_client().post("/cache/invalidate", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json["code"], 0)

    def test_invalidate_endpoint_returns_503_when_db_down(self):
        cache = AnswerCache(
            dsn="postgresql://cache-test", enabled=True,
            conn_factory=lambda: (_ for _ in ()).throw(ConnectionError()),
            now_fn=lambda: T0,
        )
        with patch.object(main, "answer_cache", cache):
            response = main.app.test_client().post("/cache/invalidate", json={})
        self.assertEqual(response.status_code, 503)

    def test_from_env_reads_settings(self):
        with patch.dict(os.environ, {
            "ANSWER_CACHE_ENABLED": "true",
            "ANSWER_CACHE_DSN": "postgresql://u:p@h:5432/db",
            "ANSWER_CACHE_TTL_HOURS": "48",
            "ANSWER_CACHE_CONNECT_TIMEOUT": "3",
        }, clear=True):
            cache = AnswerCache.from_env()
        self.assertTrue(cache.enabled)
        self.assertEqual(cache.dsn, "postgresql://u:p@h:5432/db")
        self.assertEqual(cache.ttl, timedelta(hours=48))
        self.assertEqual(cache.connect_timeout, 3)

    def test_from_env_disabled_states(self):
        for env in (
            {"ANSWER_CACHE_ENABLED": "false", "ANSWER_CACHE_DSN": "postgresql://x"},
            {"ANSWER_CACHE_ENABLED": "true"},  # 未配置 DSN
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                cache = AnswerCache.from_env()
            self.assertFalse(cache.enabled)
            self.assertEqual(cache.dsn, env.get("ANSWER_CACHE_DSN", ""))


if __name__ == "__main__":
    unittest.main()
