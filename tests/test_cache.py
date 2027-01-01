"""W7 Day39：TTL + LRU 缓存层、索引失效与 trace 命中记录的离线回归测试。

不读取真实 .env、不发起外部 API 调用；时间用注入 clock 模拟。
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src import cache, rag, tools
from src.agent import Agent, MultiStepMockLLM
from src.retry import ApiError


class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, sec):
        self.now += sec


class TTLLRUTest(unittest.TestCase):
    def test_ttl_expiry_prunes_and_updates_stats(self):
        clock = FakeClock()
        c = cache.TTLLRUCache(max_size=8, ttl_sec=10, clock=clock)
        c.set("k", {"answer": "ok"})
        hit, value, info = c.lookup("k")
        self.assertTrue(hit)
        self.assertEqual(value, {"answer": "ok"})
        self.assertEqual(info["hits"], 1)
        self.assertEqual(info["ttl_remaining_sec"], 10)
        clock.advance(10)
        hit, _, _ = c.lookup("k")
        self.assertFalse(hit)
        stats = c.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)
        self.assertEqual(stats["expirations"], 1)
        self.assertEqual(stats["hit_rate"], 0.5)

    def test_lru_eviction_keeps_recently_used(self):
        clock = FakeClock()
        c = cache.TTLLRUCache(max_size=2, ttl_sec=60, clock=clock)
        c.set("a", 1)
        c.set("b", 2)
        self.assertTrue(c.lookup("a")[0])
        c.set("c", 3)
        self.assertTrue(c.lookup("a")[0])
        self.assertTrue(c.lookup("c")[0])
        self.assertFalse(c.lookup("b")[0])
        self.assertEqual(c.stats()["evictions"], 1)

    def test_zero_ttl_or_size_disables_storage(self):
        c = cache.TTLLRUCache(max_size=3, ttl_sec=0)
        self.assertFalse(c.set("k", 1))
        self.assertFalse(c.lookup("k")[0])
        c2 = cache.TTLLRUCache(max_size=0, ttl_sec=30)
        self.assertFalse(c2.set("k", 1))

    def test_cache_key_varies_with_model_params_and_index(self):
        with mock.patch.multiple(config, MODEL="m1", TOP_K=4, EVIDENCE_GATE_THRESHOLD=0.10):
            k1 = rag.rag_cache_key("RAG 是什么")
            k2 = rag.rag_cache_key("RAG 是什么")
            self.assertEqual(k1, k2)
            self.assertNotEqual(k1, rag.rag_cache_key("别的题"))
            self.assertNotEqual(k1, rag.rag_cache_key("RAG 是什么", top_k=3))
        with mock.patch.multiple(config, MODEL="m2", TOP_K=4, EVIDENCE_GATE_THRESHOLD=0.10):
            self.assertNotEqual(k1, rag.rag_cache_key("RAG 是什么"))
        with mock.patch.multiple(config, MODEL="m1", TOP_K=4, EVIDENCE_GATE_THRESHOLD=0.30):
            self.assertNotEqual(k1, rag.rag_cache_key("RAG 是什么"))

    def test_index_fingerprint_changes_after_rebuild(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "index.json"
            path.write_text(json.dumps({"embed_mode": "bigram", "items": [1]}), encoding="utf-8")
            fp1 = cache.index_fingerprint(path)
            self.assertEqual(fp1, cache.index_fingerprint(path))
            path.write_text(json.dumps({"embed_mode": "bigram", "items": [1, 2, 3]}), encoding="utf-8")
            fp2 = cache.index_fingerprint(path)
            self.assertNotEqual(fp1, fp2)
            self.assertTrue(fp2.endswith(":bigram"))


class RagCacheIntegrationTest(unittest.TestCase):
    def setUp(self):
        cache.get_default_cache().clear()

    def test_rag_caches_answer_and_refusal_and_invalidates_on_index_rebuild(self):
        with tempfile.TemporaryDirectory() as d:
            index_path = Path(d) / "index.json"
            index_path.write_text(json.dumps({
                "backend": "python", "embed_mode": "bigram",
                "items": [{"id": "1", "text": "RAG 资料", "meta": {"source": "doc"}, "vector": [0.1, 0.2]}],
            }), encoding="utf-8")
            calls = {"embed": 0, "generate": 0}

            def fake_embed(text):
                calls["embed"] += 1
                return [0.1, 0.2]

            def fake_generate(question, contexts):
                calls["generate"] += 1
                return "拒答" if not contexts else "资料答案"

            with mock.patch.multiple(
                config, CACHE_ENABLED=True, API_KEY="", LOCAL_EMBED_MODE="bigram",
                EMBED_MODEL="", EMBED_KEY="", TOP_K=4,
            ), mock.patch.object(config, "active_index_path", return_value=index_path), \
                    mock.patch.object(rag.embeddings, "embed_query", side_effect=fake_embed), \
                    mock.patch.object(rag.llm, "generate", side_effect=fake_generate), \
                    mock.patch.object(rag, "evidence_gate",
                                      side_effect=lambda q, ctx: [] if "库外" in q else ctx):
                first = rag.ask("同一题")
                second = rag.ask("同一题")
                self.assertFalse(first["cache"]["hit"])
                self.assertTrue(second["cache"]["hit"])
                self.assertEqual(first["answer"], second["answer"])
                self.assertEqual(calls, {"embed": 1, "generate": 1})

                # 拒答结果同样缓存，不重复触发生成层
                refusal1 = rag.ask("库外问题")
                refusal2 = rag.ask("库外问题")
                self.assertEqual(refusal1["answer"], "拒答")
                self.assertEqual(refusal2["answer"], "拒答")
                self.assertTrue(refusal2["cache"]["hit"])
                self.assertEqual(calls["generate"], 2)

                # 索引重建后指纹变化，key 自动失效
                index_path.write_text(json.dumps({
                    "backend": "python", "embed_mode": "bigram",
                    "items": [
                        {"id": "1", "text": "RAG 资料", "meta": {"source": "doc"}, "vector": [0.1, 0.2]},
                        {"id": "2", "text": "新增资料", "meta": {"source": "doc2"}, "vector": [0.2, 0.1]},
                    ],
                }), encoding="utf-8")
                third = rag.ask("同一题")
                self.assertFalse(third["cache"]["hit"])
                self.assertEqual(calls["generate"], 3)

                # 显式 cache=False 绕过缓存
                rag.ask("同一题", cache=False)
                self.assertEqual(calls["generate"], 4)


class ToolAndAgentCacheTest(unittest.TestCase):
    def test_registry_caches_cacheable_tool_and_never_caches_errors(self):
        c = cache.TTLLRUCache(max_size=4, ttl_sec=60)
        reg = tools.ToolRegistry(cache=c)
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise ApiError("HTTP 429", "retryable", attempts=3, status_code=429)
            return [{"source": "doc", "text": "命中"}]

        reg.register("kb", "注入", {"type": "object", "properties": {}}, flaky, cacheable=True)
        with mock.patch.object(config, "CACHE_ENABLED", True):
            err = reg.call("kb", {})
            self.assertEqual(err["error_class"], "retryable")
            self.assertEqual(c.stats()["size"], 0)  # 错误不缓存
            first = reg.call("kb", {})
            second = reg.call("kb", {})
        self.assertEqual(first, second)
        self.assertEqual(calls["n"], 2)
        self.assertTrue(reg.last_cache_status["hit"])
        self.assertEqual(reg.last_cache_status["tool"], "kb")

    def test_agent_trace_records_cache_hit_and_done_count(self):
        c = cache.TTLLRUCache(max_size=4, ttl_sec=60)
        reg = tools.ToolRegistry(cache=c)
        calls = {"n": 0}

        def kb(query):
            calls["n"] += 1
            return [{"source": "doc", "text": "命中"}]

        reg.register("knowledge_search", "检索", {"type": "object", "properties": {}}, kb, cacheable=True)
        script = [{"call": "knowledge_search", "args": {"query": "同一题"}}, {"final": "回答"}]
        with mock.patch.object(config, "CACHE_ENABLED", True):
            first = Agent(tools=reg, llm_client=MultiStepMockLLM(script)).run("同一题")
            second = Agent(tools=reg, llm_client=MultiStepMockLLM(script)).run("同一题")
            events = list(Agent(tools=reg, llm_client=MultiStepMockLLM(script)).run_stream("同一题"))
        self.assertEqual(first["cache_hits"], 0)
        self.assertEqual(second["cache_hits"], 1)
        self.assertTrue(second["trace"][0]["cache_hit"])
        self.assertEqual(second["trace"][0]["cache"]["hits"], 1)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(events[-1]["data"]["cache_hits"], 1)
        self.assertTrue(events[-1]["data"]["trace"][0]["cache_hit"])
        stable = lambda t: [{k: v for k, v in item.items() if k != "cache"} for item in t]
        self.assertEqual(stable(events[-1]["data"]["trace"]), stable(second["trace"]))


class ConfigCacheParamsTest(unittest.TestCase):
    def test_parse_and_validate_cache_params(self):
        values, warnings = config.parse_env({
            "CACHE_ENABLED": "false", "CACHE_MAX_SIZE": "64", "CACHE_TTL_SEC": "120",
        })
        self.assertFalse(values["CACHE_ENABLED"])
        self.assertEqual(values["CACHE_MAX_SIZE"], 64)
        self.assertEqual(values["CACHE_TTL_SEC"], 120)
        self.assertEqual(warnings, [])

        values, warnings = config.parse_env({
            "CACHE_ENABLED": "maybe", "CACHE_MAX_SIZE": "bad", "CACHE_TTL_SEC": "999999",
        })
        self.assertTrue(values["CACHE_ENABLED"])
        self.assertEqual(values["CACHE_MAX_SIZE"], 256)
        self.assertEqual(values["CACHE_TTL_SEC"], 300)
        self.assertEqual(len(warnings), 3)

        with mock.patch.multiple(config, CACHE_ENABLED=True, CACHE_MAX_SIZE=64, CACHE_TTL_SEC=120):
            self.assertEqual(config.validate()["mode"], "live")
        with mock.patch.multiple(config, CACHE_ENABLED="yes", CACHE_MAX_SIZE=64, CACHE_TTL_SEC=120):
            self.assertEqual(config.validate()["mode"], "degraded")


class ColdHotMetricsTest(unittest.TestCase):
    def test_compare_passes_quantifies_savings_and_answer_stability(self):
        from scripts.evaluate_cache_live import compare_passes, summarize_pass
        cold = [
            {"id": "a", "group": "kb_simple", "answer": "同", "answer_hit": 1, "refused": 0,
             "cache_hit": 0, "cache_hits": 0, "latency_sec": 2.0, "chat_calls": 1,
             "embed_calls": 1, "total_api_calls": 2, "api_wait_sec": 1.8,
             "chat_prompt_tokens": 100, "chat_completion_tokens": 20, "embed_prompt_tokens": 30},
            {"id": "b", "group": "tool_only", "answer": "旧措辞", "answer_hit": 1, "refused": 0,
             "cache_hit": 0, "cache_hits": 0, "latency_sec": 4.0, "chat_calls": 1,
             "embed_calls": 0, "total_api_calls": 1, "api_wait_sec": 3.8,
             "chat_prompt_tokens": 200, "chat_completion_tokens": 40, "embed_prompt_tokens": 0},
        ]
        hot = [
            {"id": "a", "group": "kb_simple", "answer": "同", "answer_hit": 1, "refused": 0,
             "cache_hit": 1, "cache_hits": 1, "latency_sec": 0.01, "chat_calls": 0,
             "embed_calls": 0, "total_api_calls": 0, "api_wait_sec": 0.0,
             "chat_prompt_tokens": 0, "chat_completion_tokens": 0, "embed_prompt_tokens": 0},
            {"id": "b", "group": "tool_only", "answer": "新措辞", "answer_hit": 1, "refused": 0,
             "cache_hit": 0, "cache_hits": 0, "latency_sec": 4.0, "chat_calls": 1,
             "embed_calls": 0, "total_api_calls": 1, "api_wait_sec": 3.8,
             "chat_prompt_tokens": 200, "chat_completion_tokens": 40, "embed_prompt_tokens": 0},
        ]
        cs = summarize_pass(cold)
        self.assertEqual(cs["total_api_calls"], 3)
        self.assertEqual(cs["cache_hit_rate"], 0.0)
        comp = compare_passes(cold, hot)
        self.assertEqual(comp["exact_answer_match"], 1)
        self.assertEqual(comp["exact_answer_match_rate"], 0.5)
        self.assertEqual(comp["answer_hit_stability_rate"], 1.0)
        self.assertEqual(comp["api_calls_saved"], 2)
        self.assertEqual(comp["chat_prompt_tokens_saved"], 100)
        self.assertEqual(comp["cold"]["cache_hit_rate"], 0.0)
        self.assertEqual(comp["hot"]["cache_hit_rate"], 0.5)
        self.assertEqual(len(comp["divergent_examples"]), 1)
        self.assertEqual(comp["divergent_examples"][0]["id"], "b")


if __name__ == "__main__":
    unittest.main()
