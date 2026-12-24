"""W6 Day32：成本/质量对照评测与轻量调用观测的离线回归测试。

不调用外部 API：验证观测钩子、指标聚合、拒答口径与路由分析的计算逻辑。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from scripts import evaluate_cost_quality_live as eq
from src import embeddings, llm
from src.observability import observe, set_listener


class ObservabilityTest(unittest.TestCase):
    def tearDown(self):
        set_listener(None)

    def test_observe_records_fields_and_latency(self):
        events = []
        set_listener(events.append)
        with observe("chat", stream=False, tools=True) as ev:
            ev["usage"] = {"prompt_tokens": 10}
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["kind"], "chat")
        self.assertTrue(events[0]["tools"])
        self.assertEqual(events[0]["usage"], {"prompt_tokens": 10})
        self.assertGreaterEqual(events[0]["latency_ms"], 0)

    def test_observe_swallows_listener_errors(self):
        set_listener(lambda e: 1 / 0)
        with observe("embed"):
            pass  # 观测失败不能影响主流程

    def test_observe_notifies_even_on_exception(self):
        events = []
        set_listener(events.append)
        with self.assertRaises(ValueError):
            with observe("chat"):
                raise ValueError("boom")
        self.assertEqual(events[0]["kind"], "chat")

    def test_collect_events_restores_listener(self):
        with eq.collect_events() as events:
            with observe("chat_stream"):
                pass
            with observe("embed", count=1):
                pass
        self.assertEqual([e["kind"] for e in events], ["chat_stream", "embed"])
        with observe("chat") as ev:
            pass
        self.assertEqual(ev["kind"], "chat")  # 无异常即 listener 已恢复


class CostQualityMetricsTest(unittest.TestCase):
    def setUp(self):
        self.patcher = patch.object(config, "API_KEY", "")
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()

    def test_event_costs_splits_chat_and_embed(self):
        events = [
            {"kind": "embed", "latency_ms": 100.0, "usage": {"prompt_tokens": 20}},
            {"kind": "chat_stream", "latency_ms": 400.0},
            {"kind": "chat", "latency_ms": 300.0,
             "usage": {"prompt_tokens": 50, "completion_tokens": 30}},
        ]
        costs = eq.event_costs(events)
        self.assertEqual(costs["chat_calls"], 2)
        self.assertEqual(costs["embed_calls"], 1)
        self.assertEqual(costs["total_api_calls"], 3)
        self.assertEqual(costs["api_wait_sec"], 0.8)
        self.assertEqual(costs["usage_reported"], 2)
        self.assertFalse(costs["chat_usage_complete"])
        self.assertEqual(costs["chat_prompt_tokens"], 50)
        self.assertEqual(costs["chat_completion_tokens"], 30)
        self.assertEqual(costs["embed_prompt_tokens"], 20)

    def test_summarize_separates_negative_refusal_and_false_refusal(self):
        records = [
            {"answer_type": "fact", "answer_hit": 1, "refused": 0, "latency_sec": 1.0,
             "chat_calls": 1, "embed_calls": 1, "total_api_calls": 2, "tool_calls": 1,
             "api_wait_sec": 0.5, "fallbacks": 0, "usage_reported": 2, "chat_usage_complete": True,
             "chat_prompt_tokens": 100, "chat_completion_tokens": 20, "embed_prompt_tokens": 10},
            {"answer_type": "fact", "answer_hit": 0, "refused": 1, "latency_sec": 3.0,
             "chat_calls": 2, "embed_calls": 1, "total_api_calls": 3, "tool_calls": 2,
             "api_wait_sec": 1.5, "fallbacks": 0, "usage_reported": 3, "chat_usage_complete": True,
             "chat_prompt_tokens": 300, "chat_completion_tokens": 40, "embed_prompt_tokens": 10},
            {"answer_type": "refusal", "answer_hit": 1, "refused": 1, "latency_sec": 2.0,
             "chat_calls": 0, "embed_calls": 1, "total_api_calls": 1, "tool_calls": 1,
             "api_wait_sec": 0.4, "fallbacks": 0, "usage_reported": 1, "chat_usage_complete": True,
             "chat_prompt_tokens": 0, "chat_completion_tokens": 0, "embed_prompt_tokens": 10},
        ]
        s = eq.summarize(records)
        self.assertEqual(s["answer_hit"], 0.667)
        self.assertEqual(s["negative_refusal_rate"], 1.0)
        self.assertEqual(s["false_refusal_rate"], 0.5)
        self.assertEqual(s["avg_chat_calls"], 1.0)
        self.assertEqual(s["p95_latency_sec"], 3.0)
        self.assertEqual(s["usage_complete_cases"], 3)
        self.assertEqual(s["avg_chat_prompt_tokens"], 133.333)
        self.assertEqual(s["avg_embed_prompt_tokens"], 10.0)

    def test_is_refusal_and_judge_answer(self):
        self.assertEqual(eq.is_refusal("资料中没有相关信息。"), 1)
        self.assertEqual(eq.is_refusal("根据资料，RAG 是检索增强生成。"), 0)
        case = {"question": "RAG 是什么", "answer_type": "fact",
                "answer_keywords": ["检索增强生成"]}
        self.assertEqual(eq.judge_answer(case, "RAG 是检索增强生成"), 1)
        self.assertEqual(eq.judge_answer(case, "资料中没有相关信息。"), 0)
        self.assertEqual(eq.judge_answer({"answer_type": "refusal"}, "资料中没有相关信息。"), 1)

    def test_route_by_rule_sends_tool_tasks_to_agent(self):
        self.assertEqual(eq.route_by_rule("计算 12*(3+4)"), "agent")
        self.assertEqual(eq.route_by_rule("先算 6*7，把结果记下来"), "agent")
        self.assertEqual(eq.route_by_rule("RAG 是什么"), "fixed_rag")
        self.assertEqual(eq.route_by_rule("这个项目的数据库连接串是什么"), "fixed_rag")

    def test_route_metrics_aggregates_selected_records(self):
        cases = [
            {"id": "a", "group": "tool_only", "question": "计算 1+1"},
            {"id": "b", "group": "kb_simple", "question": "RAG 是什么"},
        ]
        fixed = {
            "a": {"answer_hit": 0, "chat_calls": 1, "total_api_calls": 2, "latency_sec": 1.0},
            "b": {"answer_hit": 1, "chat_calls": 1, "total_api_calls": 2, "latency_sec": 1.0},
        }
        agent = {
            "a": {"answer_hit": 1, "chat_calls": 3, "total_api_calls": 4, "latency_sec": 4.0},
            "b": {"answer_hit": 1, "chat_calls": 2, "total_api_calls": 3, "latency_sec": 2.0},
        }
        routed = eq.route_metrics(cases, fixed, agent, lambda c: "agent" if c["group"] == "tool_only" else "fixed_rag")
        self.assertEqual(routed["agent_cases"], 1)
        self.assertEqual(routed["answer_hit"], 1.0)
        self.assertEqual(routed["total_chat_calls"], 4)
        self.assertEqual(routed["avg_latency_sec"], 2.5)

    def test_cases_cover_all_groups_and_answer_types(self):
        cases = eq.json.loads(eq.CASES.read_text(encoding="utf-8"))["cases"]
        groups = {c["group"] for c in cases}
        self.assertEqual(groups, {"kb_simple", "kb_reasoning", "negative", "tool_only", "chitchat"})
        self.assertTrue(any(c["answer_type"] == "refusal" for c in cases))
        self.assertTrue(any(c["answer_type"] == "fact" for c in cases))
        self.assertTrue(any(c["answer_type"] == "free" for c in cases))

    def test_llm_post_chat_emits_observability_event(self):
        events = []
        set_listener(events.append)
        fake_resp = {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }
        with patch.object(config, "API_KEY", "test-key"), \
             patch.object(llm.urllib.request, "urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = (
                __import__("json").dumps(fake_resp).encode("utf-8")
            )
            msg = llm._post_chat({"model": "x", "messages": []})
        self.assertEqual(msg["content"], "ok")
        self.assertEqual(events[0]["kind"], "chat")
        self.assertEqual(events[0]["usage"]["prompt_tokens"], 7)

    def test_embed_api_emits_observability_event(self):
        events = []
        set_listener(events.append)
        fake_resp = {"data": [{"index": 0, "embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 4}}
        with patch.object(config, "LOCAL_EMBED_MODE", "api"), \
             patch.object(config, "EMBED_MODEL", "test-embed"), \
             patch.object(config, "EMBED_KEY", "test-key"), \
             patch.object(embeddings.urllib.request, "urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = (
                __import__("json").dumps(fake_resp).encode("utf-8")
            )
            vec = embeddings.embed_query("hello")
        self.assertEqual(vec, [0.1, 0.2])
        self.assertEqual(events[0]["kind"], "embed")
        self.assertEqual(events[0]["count"], 1)


    def test_review_judge_includes_group_context(self):
        seen = {}

        def fake_chat(messages, temperature=0):
            seen["prompt"] = messages[0]["content"]
            return {"content": '{"hit": false, "reason": "工具题必须给出当前时间"}'}

        with patch.object(eq, "from_src_chat", fake_chat):
            verdict = eq.review_judge({"group": "tool_only", "answer_type": "fact",
                                       "question": "现在几点", "answer_keywords": ["2026-", ":"]},
                                      "资料中没有相关信息。")
        self.assertIn("tool_only", seen["prompt"])
        self.assertIn("时间查询", seen["prompt"])
        self.assertIn('"hit": false', verdict)

    def test_run_semantic_review_aggregates_overrides(self):
        cases = [{"id": "a", "group": "kb_simple", "answer_type": "fact", "question": "Q"}]
        fixed = [{"id": "a", "group": "kb_simple", "question": "Q", "answer_hit": 0,
                  "answer": "资料中没有直接解释…但同义"}]
        agent = [{"id": "a", "group": "kb_simple", "question": "Q", "answer_hit": 1, "answer": "同义"}]
        with patch.object(eq, "review_judge", return_value='{"hit": true, "reason": "实质答对"}'), \
             patch.object(eq, "JUDGE_OUT", ROOT / "data/eval/_tmp_judge_test.json"):
            review = eq.run_semantic_review(cases, fixed, agent)
        (ROOT / "data/eval/_tmp_judge_test.json").unlink(missing_ok=True)
        self.assertEqual(review["reviewed"], 1)
        self.assertEqual(len(review["overrides"]), 1)
        self.assertEqual(review["adjusted"]["fixed_rag"]["answer_hit"], 1.0)
        self.assertEqual(review["adjusted"]["agent"]["answer_hit"], 1.0)


if __name__ == "__main__":
    unittest.main()
