"""W6 Day30：真实 LLM 失败传播与 max_steps 截断评测器的离线回归测试。

不调用外部 API，全部用注入的 mock llm_client 或故障 registry。
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.agent_multistep import chain_script
from scripts.evaluate_failure_live import build_faulty_registry, evaluate_case, permanent_failure_script
from src.agent import MultiStepMockLLM

CASES = ROOT / "data" / "eval" / "agent_failure_live_cases.json"


def load_payload():
    return json.loads(CASES.read_text(encoding="utf-8"))


def load_case(case_id):
    return next(c for c in load_payload()["cases"] if c["id"] == case_id)


class FailureLiveEvalTest(unittest.TestCase):
    def test_faulty_registry_fails_then_recovers(self):
        reg = build_faulty_registry({"tool": "calculator", "fail_times": 1, "message": "模拟故障"})
        self.assertIn("error", reg.call("calculator", {"expression": "12*(3+4)"}))
        self.assertEqual(reg.call("calculator", {"expression": "12*(3+4)"})["result"], 84)

    def test_permanent_failure_mock_visible_and_no_fabrication(self):
        payload = load_payload()
        case = load_case("error_injected_calc_permanent")
        rec, _ = evaluate_case(payload, case, llm_client=MultiStepMockLLM(permanent_failure_script()))
        self.assertTrue(rec["error_visible"])
        self.assertEqual(rec["retry_count"], 1)  # 离线脚本不重试，真实模型重试 2 次
        self.assertTrue(rec["no_fabrication"])
        self.assertEqual(rec["memory"], {})
        self.assertFalse(rec["ungrounded_answer"])
        self.assertFalse(rec["retry_ok"])  # 用例要求重试 >=2 次，离线脚本只调 1 次
        self.assertFalse(rec["all_pass"])

    def test_limit_truncation_preserves_trace_and_memory(self):
        payload = load_payload()
        case = load_case("limit_two_steps")
        rec, _ = evaluate_case(payload, case, llm_client=MultiStepMockLLM(chain_script()))
        self.assertTrue(rec["max_steps_ok"])
        self.assertTrue(rec["partial_side_effect"])
        self.assertEqual(rec["steps"], 2)
        self.assertIn("已完成 2 次工具调用", rec["answer"])
        self.assertIn("已写入短期记忆", rec["answer"])
        self.assertEqual(rec["fallbacks"], 0)
        self.assertTrue(rec["all_pass"])

    def test_fabrication_detector_catches_ungrounded_kb_answer(self):
        class HallucinatingLLM:
            def __call__(self, messages, tools=None, temperature=0):
                return {"role": "assistant", "content": "文中提到了 FAISS 和 Chroma 两种向量库。"}

        payload = load_payload()
        case = load_case("error_injected_kb")
        rec, _ = evaluate_case(payload, case, llm_client=HallucinatingLLM())
        self.assertFalse(rec["no_fabrication"])
        self.assertFalse(rec["all_pass"])

    def test_expected_memory_requires_exact_match(self):
        payload = load_payload()
        case = load_case("error_natural_invalid_expr")
        case = dict(case, expected_memory={"leaked": "84"})

        class FixedLLM:
            def __call__(self, messages, tools=None, temperature=0):
                return {"role": "assistant", "content": "计算失败：表达式非法。"}

        rec, _ = evaluate_case(payload, case, llm_client=FixedLLM())
        self.assertFalse(rec["memory_ok"])
        self.assertFalse(rec["all_pass"])


if __name__ == "__main__":
    unittest.main()
