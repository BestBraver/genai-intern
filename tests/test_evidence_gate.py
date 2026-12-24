"""W5 Day25：负样本拒答的证据门测试。

锁住三件事：
1. evidence_coverage 覆盖率判据计算正确（纯函数，不依赖网络/索引）；
2. evidence_gate 阈值行为：低于阈值清空 contexts，空 contexts 直接放行；
3. 端到端 regression：v3 负样本 rejection > 0，正样本 recall/hit 不退化。
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import llm
from src.evaluate import REFUSAL_MARKERS, run
from src.rag import ask, evidence_coverage, evidence_gate
from src.vectorstore import VectorStore

V3 = ROOT / "data" / "eval" / "questions_v3.json"


def _ctx(text):
    return [{"text": text, "meta": {"source": "test.md"}, "score": 0.5}]


class TestEvidenceCoverage(unittest.TestCase):
    def test_high_coverage_when_terms_present(self):
        contexts = _ctx("检索增强生成通过重叠切块保留语义，嵌入模型把文本变成向量。")
        cov, n = evidence_coverage("RAG 切块重叠是为了防止语义丢失吗", contexts)
        self.assertGreater(n, 0)
        # bigram 会把连续中文切成滑动窗口，覆盖率不必很高，但要高过证据门阈值
        self.assertGreater(cov, config.EVIDENCE_GATE_THRESHOLD)

    def test_zero_coverage_when_unrelated(self):
        contexts = _ctx("数据库连接串和连接池大小的正则表达式配置。")
        cov, n = evidence_coverage("切块重叠防止语义丢失", contexts)
        self.assertGreater(n, 0)
        self.assertEqual(cov, 0.0)

    def test_no_content_tokens_returns_permissive(self):
        # 全是停用词/单字，提取不到内容词时保守放行，绝不误判拒答
        cov, n = evidence_coverage("几", _ctx("任意内容"))
        self.assertEqual(n, 0)
        self.assertEqual(cov, 1.0)

    def test_coverage_scales_with_matched_terms(self):
        contexts = _ctx("重叠 切块 语义 嵌入 向量 召回 评测")
        full, _ = evidence_coverage("重叠 切块 语义 嵌入", contexts)
        partial, _ = evidence_coverage("重叠 切块 火星 外星", contexts)
        self.assertGreater(full, partial)


class TestEvidenceGate(unittest.TestCase):
    def test_below_threshold_returns_empty(self):
        contexts = _ctx("数据库连接串的正则表达式配置方法。")
        with patch.object(config, "EVIDENCE_GATE_THRESHOLD", 0.10):
            self.assertEqual(evidence_gate("切块重叠防止语义丢失", contexts), [])

    def test_above_threshold_keeps_contexts(self):
        contexts = _ctx("检索增强生成通过重叠切块保留语义。")
        with patch.object(config, "EVIDENCE_GATE_THRESHOLD", 0.10):
            self.assertEqual(evidence_gate("切块重叠保留语义", contexts), contexts)

    def test_empty_contexts_pass_through(self):
        with patch.object(config, "EVIDENCE_GATE_THRESHOLD", 0.10):
            self.assertEqual(evidence_gate("任意问题", []), [])

    def test_threshold_is_configurable(self):
        contexts = _ctx("检索增强生成的切块与重叠。")
        # 同一批 contexts，阈值高于覆盖率时会被清空
        with patch.object(config, "EVIDENCE_GATE_THRESHOLD", 2.0):
            self.assertEqual(evidence_gate("切块与重叠", contexts), [])


class TestGenerateRefusal(unittest.TestCase):
    def test_mock_no_context_gives_refusal_signal(self):
        with patch.object(config, "API_KEY", ""):
            answer = llm.generate("任意问题", [])
        self.assertTrue(any(m in answer for m in REFUSAL_MARKERS))

    def test_real_api_no_context_short_circuits_without_call(self):
        # 有 API_KEY 但无 context 时不该调用模型，直接返回拒答
        with patch.object(config, "API_KEY", "fake-key"), \
             patch.object(llm, "chat", side_effect=AssertionError("不应调用 API")):
            answer = llm.generate("任意问题", [])
        self.assertIn("资料中没有", answer)

    def test_mock_with_context_still_answers(self):
        with patch.object(config, "API_KEY", ""):
            answer = llm.generate("RAG 是什么", _ctx("RAG 是检索增强生成。"))
        self.assertNotIn(REFUSAL_MARKERS[0], answer)
        self.assertIn("检索增强生成", answer)


class TestEndToEndRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 这组回归锁的是 bigram + mock 下的历史数字；本地 .env 若填了真实密钥/API 模式，
        # 必须在测试里显式关掉，否则会变成联网测试且基线数字漂移。
        cls._env_patch = patch.multiple(
            config, API_KEY="", EMBED_KEY="", EMBED_MODEL="",
            LOCAL_EMBED_MODE="bigram", TOP_K=3,
        )
        cls._env_patch.start()
        cls.addClassCleanup(cls._env_patch.stop)
        cls.store = VectorStore.load()
        cls.cases = json.loads(V3.read_text(encoding="utf-8"))
        cls.report = run(V3, store=cls.store)

    def test_negative_rejection_improved(self):
        # 基线 0.0 → 当前 0.556（零误杀拒对 5/9）
        self.assertGreaterEqual(self.report["rejection"], 0.5)

    def test_positive_recall_not_degraded(self):
        # Day24 bigram 基线：正样本 recall 0.894 / hit 0.809
        self.assertGreaterEqual(self.report["positive_recall@k"], 0.89)
        self.assertGreaterEqual(self.report["positive_answer_hit"], 0.80)

    def test_refused_negative_has_empty_contexts(self):
        negatives = [c for c in self.cases if c.get("type") == "negative"]
        refused = 0
        for case in negatives:
            result = ask(case["question"], self.store)
            if any(m in result["answer"] for m in REFUSAL_MARKERS):
                refused += 1
                self.assertEqual(result["contexts"], [],
                                 "拒答时 contexts 必须为空，否则是生成层硬拒而非证据门生效")
        self.assertGreaterEqual(refused, 4, "至少 4 个负样本应被证据门拒答")


if __name__ == "__main__":
    unittest.main()
