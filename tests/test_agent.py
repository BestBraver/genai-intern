import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import Agent, MultiStepMockLLM, RuleBasedMockLLM
from src.tools import build_default_registry, calculator


class AgentTest(unittest.TestCase):
    def test_calculator_tool(self):
        self.assertEqual(calculator("12*(3+4)")["result"], 84)

    def test_registry_rejects_unsafe_expression(self):
        registry = build_default_registry()
        result = registry.call("calculator", {"expression": "__import__('os')"})
        self.assertIn("error", result)

    def test_agent_tool_loop_with_mock(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        result = agent.run("计算 12*(3+4)")
        self.assertIn("84", str(result["answer"]))
        self.assertEqual(result["trace"][0]["tool"], "calculator")
        self.assertEqual(result["trace"][0]["result"]["result"], 84)

    def test_memory_tools(self):
        registry = build_default_registry()
        registry.call("remember", {"key": "方向", "value": "GenAI"})
        self.assertEqual(registry.call("recall", {"key": "方向"})["value"], "GenAI")

    def test_history_accumulates(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        agent.run("计算 1+1")
        agent.run("现在几点")
        self.assertEqual(len(agent.history), 4)

    def test_two_turn_memory(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        first = agent.run("记住方向是GenAI")
        self.assertEqual(first["trace"][0]["tool"], "remember")
        self.assertIn("GenAI", str(first["answer"]))

        second = agent.run("方向是什么")
        self.assertIn("GenAI", str(second["answer"]))
        self.assertEqual(agent.tools.memory["方向"], "GenAI")

    def test_history_limit_keeps_recent_turns(self):
        agent = Agent(llm_client=RuleBasedMockLLM(), history_limit=1)
        agent.run("计算 1+1")
        agent.run("现在几点")
        agent.run("计算 2+2")
        self.assertEqual(len(agent.history), 2)
        self.assertIn("2+2", agent.history[-2]["content"])

    def test_memory_injected_into_system_prompt(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        agent.tools.memory["城市"] = "上海"
        self.assertIn("上海", agent._system_message()["content"])

    def test_clear_state(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        agent.run("记住方向是GenAI")
        agent.clear()
        self.assertEqual(agent.history, [])
        self.assertEqual(agent.tools.memory, {})
        self.assertEqual(agent.trace, [])

    def test_agent_searches_when_question_needs_kb(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        result = agent.run("RAG 是什么")
        tools = [item["tool"] for item in result["trace"]]
        self.assertIn("knowledge_search", tools)

    def test_agent_skips_search_for_smalltalk(self):
        agent = Agent(llm_client=RuleBasedMockLLM())
        result = agent.run("你好")
        tools = [item["tool"] for item in result["trace"]]
        self.assertNotIn("knowledge_search", tools)
        self.assertEqual(tools, [])

    def test_keyword_expansion_fixes_false_negative(self):
        """Day 15：扩展知识关键词后，无显性关键词的知识题也应检索。"""
        agent = Agent(llm_client=RuleBasedMockLLM())
        result = agent.run("function calling 是什么")
        tools = [item["tool"] for item in result["trace"]]
        self.assertIn("knowledge_search", tools)

    def test_eval_cases_have_required_labels(self):
        cases_path = ROOT / "data" / "eval" / "agent_cases.json"
        payload = json.loads(cases_path.read_text(encoding="utf-8"))
        cases = payload["cases"]
        self.assertEqual(len(cases), 10)
        for case in cases:
            self.assertIn("need_search", case)
            self.assertIn("expected_tools", case)
            self.assertIn("answer_expect", case)

    def test_false_positive_is_recorded_as_a_known_limit(self):
        """关键词规则无法识别观点题，保留为已知缺陷，不假装全对。"""
        agent = Agent(llm_client=RuleBasedMockLLM())
        result = agent.run("RAG 的全称是 Retrieval-Augmented Generation，你觉得这个名字取得好吗？")
        tools = [item["tool"] for item in result["trace"]]
        self.assertIn("knowledge_search", tools)

    # ---------- Day 19：多步工具调用 ----------
    def test_multi_step_chain_order(self):
        """连续调用 3 个工具，顺序必须是 calculator → remember → recall。"""
        script = [
            {"call": "calculator", "args": {"expression": "12*(3+4)"}},
            {
                "call": "remember",
                "args": lambda r: {"key": "k", "value": str(r[0]["result"])},
            },
            {"call": "recall", "args": lambda r: {"key": r[1]["key"]}},
            {"final": "done"},
        ]
        agent = Agent(llm_client=MultiStepMockLLM(script))
        result = agent.run("先算再记再读")
        self.assertEqual(
            [item["tool"] for item in result["trace"]],
            ["calculator", "remember", "recall"],
        )
        self.assertEqual(len(result["trace"]), 3)
        self.assertEqual(result["answer"], "done")

    def test_multi_step_data_dependency(self):
        """第 2 步参数必须来自第 1 步结果，不能写死。"""
        script = [
            {"call": "calculator", "args": {"expression": "6*7"}},
            {
                "call": "remember",
                "args": lambda r: {"key": "prod", "value": str(r[0]["result"])},
            },
            {"final": "done"},
        ]
        agent = Agent(llm_client=MultiStepMockLLM(script))
        result = agent.run("算一下再记下来")
        self.assertEqual(result["trace"][0]["result"]["result"], 42)
        self.assertEqual(result["trace"][1]["arguments"]["value"], "42")
        self.assertEqual(agent.tools.memory["prod"], "42")

    def test_multi_step_stops_at_max_steps(self):
        """达到最大步数就停，不会无限调用工具。"""
        script = [
            {"call": "calculator", "args": {"expression": "1+1"}},
            {"call": "calculator", "args": {"expression": "2+2"}},
            {"final": "不该走到这里"},
        ]
        agent = Agent(llm_client=MultiStepMockLLM(script), max_steps=2)
        result = agent.run("连算两步")
        self.assertEqual(len(result["trace"]), 2)
        self.assertIn("最大步数", result["answer"])

    def test_tool_error_propagates_to_next_step(self):
        """工具失败要能被下一步看到，不能静默吞掉。"""
        script = [
            {"call": "calculator", "args": {"expression": "1+1"}},
            {"call": "remember", "args": {"wrong_key": "x"}},
            {"final": lambda r: f"失败：{r[1].get('error', '')}"},
        ]
        agent = Agent(llm_client=MultiStepMockLLM(script))
        result = agent.run("算完记下来")
        self.assertIn("error", result["trace"][1]["result"])
        self.assertIn("失败", str(result["answer"]))

    def test_native_multiple_tool_calls_no_duplicate_assistant_message(self):
        """一次响应带多个 tool_calls 时，assistant 消息只能追加一次。"""
        class TwoToolCallLLM:
            def __init__(self):
                self.snapshots = []

            def __call__(self, messages, tools=None, temperature=0):
                self.snapshots.append(list(messages))
                if any(m.get("role") == "tool" for m in messages):
                    return {"role": "assistant", "content": '{"final": "done"}'}
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression": "1+1"}',
                            },
                        },
                        {
                            "id": "c2",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression": "2+2"}',
                            },
                        },
                    ],
                }

        llm_client = TwoToolCallLLM()
        agent = Agent(llm_client=llm_client)
        result = agent.run("一次调用两个工具")
        self.assertEqual(len(result["trace"]), 2)
        # 第 2 轮看到的 messages 里，带 tool_calls 的 assistant 消息应只有 1 条
        second_round = llm_client.snapshots[1]
        calls = [m for m in second_round if m.get("role") == "assistant" and m.get("tool_calls")]
        self.assertEqual(len(calls), 1)
        tool_msgs = [m for m in second_round if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 2)


if __name__ == "__main__":
    unittest.main()
