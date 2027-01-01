"""W7 Day38 下半段：错误分类透传进工具结果、Agent trace 与 SSE/HTTP 的离线回归测试。

全部使用故障注入，不读取真实 .env、不发起外部 API 调用。
"""
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from scripts.api_server import build_server
from src import llm, tools
from src.agent import Agent, MultiStepMockLLM
from src.retry import ApiError, error_metadata


class ErrorTraceTest(unittest.TestCase):
    def test_error_metadata_from_api_error_and_plain_exception(self):
        self.assertEqual(
            error_metadata(ApiError("服务不可用", "retryable", attempts=3, status_code=503)),
            {"error_class": "retryable", "attempts": 3, "status_code": 503},
        )
        self.assertEqual(
            error_metadata(ApiError("额度耗尽", "budget", attempts=1, status_code=402)),
            {"error_class": "budget", "attempts": 1, "status_code": 402},
        )
        self.assertEqual(error_metadata(RuntimeError("普通错误")),
                         {"error_class": "fatal", "attempts": 1})
        self.assertEqual(error_metadata(RuntimeError("[retryable] 超时")),
                         {"error_class": "retryable", "attempts": 1})
        self.assertEqual(error_metadata(None), {"error_class": "fatal", "attempts": 1})

    def test_registry_attaches_classification_to_all_error_paths(self):
        reg = tools.ToolRegistry()
        reg.register("flaky", "注入故障", {"type": "object", "properties": {}},
                     lambda: (_ for _ in ()).throw(
                         ApiError("HTTP 503", "retryable", attempts=3, status_code=503)))
        reg.register("raw", "返回裸错误字典", {"type": "object", "properties": {}},
                     lambda: {"error": "手工失败"})
        reg.register("boom", "普通异常", {"type": "object", "properties": {}},
                     lambda: (_ for _ in ()).throw(ValueError("坏参数")))

        cases = [
            (reg.call("missing", {}), "fatal", 1),
            (reg.call("flaky", ["bad"]), "fatal", 1),
            (reg.call("boom", {}), "fatal", 1),
            (reg.call("raw", {}), "fatal", 1),
            (reg.call("flaky", {}), "retryable", 3),
        ]
        for result, cls, attempts in cases:
            self.assertIn("error", result)
            self.assertEqual(result["error_class"], cls)
            self.assertEqual(result["attempts"], attempts)
        self.assertEqual(reg.call("flaky", {})["status_code"], 503)

    def test_knowledge_search_preserves_api_error_metadata(self):
        with mock.patch.object(tools.VectorStore, "load",
                               side_effect=ApiError("向量 API 429", "retryable", attempts=3, status_code=429)):
            result = tools.knowledge_search("RAG 是什么")
        self.assertIn("知识库检索失败", result["error"])
        self.assertEqual(result["error_class"], "retryable")
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["status_code"], 429)

    def test_agent_trace_records_error_class_and_attempts_on_tool_failure(self):
        reg = tools.ToolRegistry()
        reg.register("flaky", "注入故障", {"type": "object", "properties": {}},
                     lambda: (_ for _ in ()).throw(
                         ApiError("HTTP 402", "budget", attempts=1, status_code=402)))
        llm_client = MultiStepMockLLM([
            {"call": "flaky", "args": {}},
            {"final": "工具返回额度不足，无法继续。"},
        ])
        agent = Agent(tools=reg, llm_client=llm_client)
        out = agent.run("测试预算超限")
        entry = out["trace"][0]
        self.assertIn("error", entry["result"])
        self.assertEqual(entry["error_class"], "budget")
        self.assertEqual(entry["attempts"], 1)
        self.assertEqual(entry["status_code"], 402)
        self.assertEqual(out["errors"], [])
        self.assertEqual(out["fallbacks"], 0)

    def test_native_tool_call_trace_and_stream_done_match(self):
        reg = tools.ToolRegistry()
        reg.register("flaky", "注入故障", {"type": "object", "properties": {}},
                     lambda: {"error": "服务暂时不可用", "error_class": "retryable",
                              "attempts": 3, "status_code": 503})
        native_calls = [
            {"id": "call_1", "function": {"name": "flaky", "arguments": "{}"}},
        ]

        def fake_stream(messages, tools=None, temperature=0):
            if any(m.get("role") == "tool" for m in messages):
                yield ("delta", "工具暂时不可用，请稍后重试。")
            else:
                yield ("tool_calls", native_calls)

        with mock.patch.object(config, "API_KEY", "test-key"), \
                mock.patch.object(llm, "chat_stream", side_effect=fake_stream):
            agent = Agent(tools=reg)
            events = list(agent.run_stream("测试原生工具错误"))
            done = events[-1]["data"]
            sync = agent.run("测试原生工具错误")
        self.assertEqual(done["trace"], sync["trace"])
        self.assertEqual(done["trace"][0]["error_class"], "retryable")
        self.assertEqual(done["trace"][0]["attempts"], 3)
        self.assertEqual(done["trace"][0]["status_code"], 503)
        self.assertTrue(any(e["event"] == "tool_result" and "error_class" in e["data"]["result"]
                            for e in events))

    def test_llm_api_failure_records_classification_in_errors_and_sse_event(self):
        with mock.patch.object(config, "API_KEY", "test-key"), \
                mock.patch.object(llm, "chat_stream",
                                  side_effect=ApiError("HTTP 429", "retryable", attempts=3, status_code=429)):
            agent = Agent()
            events = list(agent.run_stream("测试 LLM 失败"))
        err_events = [e["data"] for e in events if e["event"] == "error"]
        self.assertEqual(len(err_events), 1)
        self.assertEqual(err_events[0]["error_class"], "retryable")
        self.assertEqual(err_events[0]["attempts"], 3)
        self.assertEqual(err_events[0]["status_code"], 429)
        self.assertTrue(err_events[0]["fallback"])
        done = events[-1]["data"]
        self.assertEqual(done["fallbacks"], 1)
        self.assertEqual(len(done["errors"]), 1)
        self.assertEqual(done["errors"][0]["step"], 1)
        self.assertEqual(done["errors"][0]["source"], "llm")
        self.assertEqual(done["errors"][0]["error_class"], "retryable")
        self.assertEqual(agent.run("另一次请求")["errors"], [])

    def test_api_server_exposes_errors_and_truncation_summary(self):
        server = build_server(host="127.0.0.1", port=0, mock=True, stream_delay=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            import urllib.request
            body = json.dumps({"question": "你好"}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{server.server_address[1]}/agent",
                data=body, headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertIn("errors", data)
            self.assertEqual(data["errors"], [])
        finally:
            server.shutdown()
            server.server_close()

        reg = tools.ToolRegistry()
        reg.register("flaky", "注入故障", {"type": "object", "properties": {}},
                     lambda: {"error": "暂时失败", "error_class": "retryable", "attempts": 3})
        llm_client = MultiStepMockLLM([{"call": "flaky", "args": {}}])
        agent = Agent(tools=reg, llm_client=llm_client, max_steps=1)
        out = agent.run("截断时仍可见失败分类")
        self.assertIn("达到最大步数", out["answer"])
        self.assertIn("retryable x1", out["answer"])


if __name__ == "__main__":
    unittest.main()
