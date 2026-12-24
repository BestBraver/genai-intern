"""W6 Day30：真实 LLM 多步数据依赖链评测器的离线回归测试。

不调用外部 API，全部用注入的 mock llm_client 或构造 trace。
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_multistep_live import check_dependencies, evaluate_case
from src.agent import MultiStepMockLLM
from scripts.agent_multistep import chain_script

CASES = ROOT / "data" / "eval" / "agent_multistep_live_cases.json"


def load_case(case_id):
    payload = json.loads(CASES.read_text(encoding="utf-8"))
    return next(c for c in payload["cases"] if c["id"] == case_id)


def sample_trace():
    return [
        {"step": 1, "tool": "calculator", "arguments": {"expression": "12*(3+4)"}, "result": {"expression": "12*(3+4)", "result": 84}},
        {"step": 2, "tool": "remember", "arguments": {"key": "last_result", "value": "84"}, "result": {"status": "ok", "key": "last_result", "value": "84"}},
        {"step": 3, "tool": "recall", "arguments": {"key": "last_result"}, "result": {"key": "last_result", "value": "84"}},
    ]


class MultistepLiveEvalTest(unittest.TestCase):
    def test_check_dependencies_three_kinds(self):
        deps = [
            {"kind": "equals", "step": 1, "field": "value", "from_step": 0, "from_path": "result"},
            {"kind": "equals", "step": 2, "field": "key", "from_step": 1, "from_path": "key"},
            {"kind": "result_equals", "step": 2, "result_field": "value", "from_step": 1, "from_path": "value"},
            {"kind": "contains", "step": 0, "field": "expression", "from_step": 0, "from_path": "expression"},
        ]
        results = check_dependencies(sample_trace(), deps)
        self.assertTrue(all(r["ok"] for r in results))

    def test_check_dependencies_detects_broken_chain(self):
        trace = sample_trace()
        trace[1]["arguments"]["value"] = "42"  # 与 calculator 结果不一致
        deps = [{"kind": "equals", "step": 1, "field": "value", "from_step": 0, "from_path": "result"}]
        results = check_dependencies(trace, deps)
        self.assertFalse(results[0]["ok"])
        self.assertEqual(results[0]["actual"], "42")
        self.assertEqual(results[0]["expected"], "84")

    def test_check_dependencies_missing_field_is_safe(self):
        deps = [{"kind": "equals", "step": 2, "field": "value", "from_step": 1, "from_path": "value"}]
        results = check_dependencies(sample_trace(), deps)
        self.assertFalse(results[0]["ok"])
        self.assertIn("字段缺失", results[0]["reason"])

    def test_evaluate_case_with_mock_client(self):
        case = load_case("chain_strict_contract")
        rec, trace = evaluate_case(case, llm_client=MultiStepMockLLM(chain_script()))
        self.assertTrue(rec["all_pass"])
        self.assertEqual(rec["agent_tools"], ["calculator", "remember", "recall"])
        self.assertEqual(rec["memory"]["actual"], {"last_result": "84"})
        self.assertEqual(rec["fallbacks"], 0)

    def test_answer_expect_synonym_group(self):
        class FixedLLM:
            def __call__(self, messages, tools=None, temperature=0):
                return {"role": "assistant", "content": '{"final": "结果是 84，读回确认一致。"}'}

        case = load_case("chain_free_key")
        rec, _ = evaluate_case(case, llm_client=FixedLLM())
        self.assertTrue(rec["answer_ok"])


if __name__ == "__main__":
    unittest.main()
