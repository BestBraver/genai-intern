"""W6 Day31：真实流式 Agent 与 SSE 事件循环的离线回归测试。

不调用外部 API：用 patch 模拟 llm.chat_stream 的分片事件，验证事件顺序、
轨迹配对、截断摘要推送以及 run()/run_stream() 终态一致。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import api_server
import config
from src import llm
from src.agent import Agent, RuleBasedMockLLM, chunk_text


class StreamLiveTest(unittest.TestCase):
    def test_accumulate_stream_merges_tool_call_fragments(self):
        deltas = [
            {"content": ""},
            {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                             "function": {"name": "cal", "arguments": "{\"ex"}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": "pression\": \"1+1\"}"}}]},
            {"content": ""},
        ]
        events = list(llm._accumulate_stream(deltas))
        self.assertEqual(events[0], ("tool_calls", [{
            "id": "call_1", "type": "function",
            "function": {"name": "cal", "arguments": "{\"expression\": \"1+1\"}"},
        }]))

    def test_accumulate_stream_keeps_delta_text(self):
        events = list(llm._accumulate_stream([{"content": "你好"}, {"content": "，世界"}]))
        self.assertEqual(events, [("delta", "你好"), ("delta", "，世界")])

    def test_mock_stream_only_delta_then_done(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        events = list(agent.run_stream("计算 12*(3+4)", stream_chunk=2))
        self.assertEqual(events[-1]["event"], "done")
        self.assertTrue(all(e["event"] == "delta" for e in events[:-1]))
        self.assertEqual("".join(e["data"]["delta"] for e in events[:-1]), events[-1]["data"]["answer"])
        self.assertEqual(events[-1]["data"]["trace"][0]["tool"], "calculator")

    def test_native_stream_emits_live_tool_events(self):
        turns = iter([
            [("tool_calls", [{"id": "c1", "type": "function",
                              "function": {"name": "calculator", "arguments": "{\"expression\": \"12*(3+4)\"}"}}])],
            [("delta", "结果是 "), ("delta", "84。")],
        ])

        def fake_stream(messages, tools=None, temperature=0):
            yield from next(turns)

        agent = Agent(max_steps=5)
        with patch.object(config, "API_KEY", "test-key-not-used"), \
             patch.object(llm, "chat_stream", fake_stream):
            events = list(agent.run_stream("算一下 12*(3+4)"))

        names = [e["event"] for e in events]
        self.assertEqual(names, ["tool_call", "tool_result", "delta", "delta", "done"])
        self.assertEqual(events[0]["data"]["arguments"], {"expression": "12*(3+4)"})
        self.assertEqual(events[1]["data"]["result"]["result"], 84)
        self.assertEqual("".join(e["data"]["delta"] for e in events if e["event"] == "delta"), "结果是 84。")
        done = events[-1]["data"]
        self.assertEqual(len(done["trace"]), 1)
        self.assertEqual(done["trace"][0]["tool"], "calculator")
        self.assertEqual(done["fallbacks"], 0)

    def test_run_and_run_stream_share_terminal_state(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        events = list(agent.run_stream("计算 12*(3+4)", stream_chunk=4))
        done = events[-1]["data"]
        sync = agent.run("计算 12*(3+4)")
        self.assertEqual(sync["answer"], done["answer"])
        self.assertEqual(sync["trace"], done["trace"])
        self.assertEqual(sync["steps"], done["steps"])

    def test_truncation_answer_is_streamed_as_delta(self):
        from scripts.agent_multistep import chain_script
        from src.agent import MultiStepMockLLM

        agent = Agent(llm_client=MultiStepMockLLM(chain_script()), max_steps=2)
        events = list(agent.run_stream("计算 12*(3+4)", stream_chunk=5))
        streamed = "".join(e["data"]["delta"] for e in events if e["event"] == "delta")
        done = events[-1]["data"]
        self.assertIn("达到最大步数", streamed)
        self.assertEqual(streamed, done["answer"])
        self.assertIn("已写入短期记忆", streamed)

    def test_chunk_answer_alias(self):
        self.assertEqual("".join(api_server.chunk_answer("abcdef", 2)), "abcdef")
        self.assertEqual("".join(chunk_text("abcdef", 4)), "abcdef")


if __name__ == "__main__":
    unittest.main()
