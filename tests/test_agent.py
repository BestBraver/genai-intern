import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import Agent, RuleBasedMockLLM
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


if __name__ == "__main__":
    unittest.main()
