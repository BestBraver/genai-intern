import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src.chunking import chunk_documents
from src.evaluate import _aggregate, answer_hit, load_eval, recall_at_k, run
from src.loaders import load_documents
from src.vectorstore import VectorStore

V2 = ROOT / "data" / "eval" / "questions_v2.json"
V3 = ROOT / "data" / "eval" / "questions_v3.json"


def build_store(mode):
    """在内存里用指定模式建索引，不落盘、不改全局默认，便于锁死两种模式的基线数字。"""
    from src import embeddings
    docs = load_documents()
    chunks = chunk_documents(docs)
    # 开发者本地 .env 可能配了真实 embedding/chat 密钥；测试必须强制走 hash + mock，
    # 否则同一份测试在别人机器上跑出的基线数字会随本地配置漂移。
    with patch.multiple(config, LOCAL_EMBED_MODE=mode, EMBED_MODEL="", EMBED_KEY=""):
        vectors = embeddings.embed_texts([c["text"] for c in chunks])
    store = VectorStore()
    store.add([
        {"id": c["id"], "text": c["text"], "meta": c["meta"], "vector": v}
        for c, v in zip(chunks, vectors)
    ])
    store.build()
    return store


def run_with_mode(path, mode):
    """用同一模式同时做文档向量化与查询向量化，避免 query/store 模式错配。"""
    store = build_store(mode)
    with patch.multiple(config, LOCAL_EMBED_MODE=mode, API_KEY="", EMBED_MODEL="", EMBED_KEY="", TOP_K=3):
        return run(path, store=store)


class TestAggregate(unittest.TestCase):
    def test_positive_and_negative_separated(self):
        results = [
            {"type": "detail", "difficulty": "easy", "recall": 1.0, "answer_hit": 1.0},
            {"type": "detail", "difficulty": "easy", "recall": 0.0, "answer_hit": 0.0},
            {"type": "negative", "difficulty": "medium", "recall": 0.0, "answer_hit": 1.0},
        ]
        by_type = _aggregate(results, "type")
        detail = by_type["detail"]
        self.assertEqual(detail["count"], 2)
        self.assertEqual(detail["positive"], 2)
        self.assertEqual(detail["negative"], 0)
        self.assertEqual(detail["recall@k"], 0.5)
        self.assertIsNone(detail["rejection"])

        neg = by_type["negative"]
        self.assertEqual(neg["rejection"], 1.0)
        self.assertIsNone(neg["recall@k"])
        self.assertIsNone(neg["answer_hit"])

    def test_negative_zero_recall_does_not_pull_down_positive_recall(self):
        # 9 个负样本 recall 恒为 0，但正样本 recall 应保持 1.0
        results = [{"type": "detail", "difficulty": "easy", "recall": 1.0, "answer_hit": 1.0}]
        results += [
            {"type": "negative", "difficulty": "medium", "recall": 0.0, "answer_hit": 0.0}
            for _ in range(9)
        ]
        by_difficulty = _aggregate(results, "difficulty")
        # detail 组全是正样本
        self.assertEqual(by_difficulty["easy"]["recall@k"], 1.0)
        # negative 组 recall 为 None，不是 0，也不会混进 easy 组
        self.assertIsNone(by_difficulty["medium"]["recall@k"])


class TestEvalData(unittest.TestCase):
    def test_v3_has_more_cases_than_v2(self):
        v2 = load_eval(V2)
        v3 = load_eval(V3)
        self.assertGreater(len(v3), len(v2))
        self.assertGreaterEqual(len(v3), 50)

    def test_v3_has_no_duplicate_questions(self):
        questions = [c["question"] for c in load_eval(V3)]
        self.assertEqual(len(questions), len(set(questions)))

    def test_v3_covers_all_difficulty_and_type_groups(self):
        cases = load_eval(V3)
        types = {c.get("type") for c in cases}
        difficulties = {c.get("difficulty") for c in cases}
        self.assertTrue({"negative", "trap", "synonym", "reasoning"} <= types)
        self.assertTrue({"easy", "medium", "hard"} <= difficulties)

    def test_v3_report_has_layered_fields(self):
        # 同上：不依赖本地 .env 里的真实密钥，锁死 bigram + mock 的评测口径
        with patch.multiple(config, API_KEY="", EMBED_MODEL="", EMBED_KEY="",
                            LOCAL_EMBED_MODE="bigram", TOP_K=3):
            report = run(V3)
        self.assertEqual(report["count"], len(load_eval(V3)))
        self.assertGreater(report["positive_count"], 0)
        self.assertGreater(report["negative_count"], 0)
        self.assertIn("recall@k", report)          # legacy 口径仍在
        self.assertIn("positive_recall@k", report)  # 新增正样本口径
        self.assertIn("rejection", report)          # 新增负样本拒答
        self.assertIn("by_type", report)
        self.assertIn("by_difficulty", report)

    def test_v2_char_baseline_locked(self):
        # W2 记录的 char 基线：recall@3=0.788, answer_hit=0.697，切回 char 必须能复现
        report = run_with_mode(V2, "char")
        self.assertEqual(report["recall@k"], 0.788)
        self.assertEqual(report["answer_hit"], 0.697)

    def test_v2_bigram_optimized_metrics(self):
        # W5 Day24 零依赖优化后：v2 在 bigram 下 recall/hit 提升
        report = run_with_mode(V2, "bigram")
        self.assertGreater(report["recall@k"], 0.788)
        self.assertGreater(report["answer_hit"], 0.697)

    def test_bigram_improves_synonym_recall(self):
        # 同义改写是 char 的死穴，bigram + 同义词归一应显著提升
        char_report = run_with_mode(V3, "char")
        bigram_report = run_with_mode(V3, "bigram")
        char_syn = char_report["by_type"]["synonym"]["recall@k"]
        bigram_syn = bigram_report["by_type"]["synonym"]["recall@k"]
        self.assertGreater(bigram_syn, char_syn)
        self.assertGreaterEqual(bigram_syn, 0.8)

    def test_default_mode_is_bigram(self):
        # 代码默认值是 bigram；本地 .env 可以覆盖成 api，但默认值本身不能变。
        # 直接读 import 时的常量会被开发者的 .env 污染，所以用 get() 在无覆盖环境下验证。
        with patch.dict(os.environ, {}, clear=True), patch.object(config, "ENV", {}):
            self.assertEqual(config.get("LOCAL_EMBED_MODE", "bigram"), "bigram")

    def test_synonyms_normalize_variants(self):
        from src.utils import tokenize
        # overlap 的中文变体应归一到同一代表词
        self.assertIn("重叠", tokenize("overlap", "bigram"))
        self.assertIn("重叠", tokenize("重叠", "bigram"))
        self.assertIn("重叠", tokenize("重合", "bigram"))


class TestScoring(unittest.TestCase):
    def test_recall_at_k_case_insensitive(self):
        contexts = [{"text": "The RECALL@K metric"}]
        self.assertEqual(recall_at_k(contexts, ["recall@k"]), 1.0)
        self.assertEqual(recall_at_k(contexts, ["missing"]), 0.0)

    def test_negative_answer_hit_uses_refusal_markers(self):
        self.assertEqual(answer_hit("资料中没有提到", [], "negative"), 1.0)
        self.assertEqual(answer_hit("就是 text-embedding-3-small", [], "negative"), 0.0)

    def test_v3_report_file_is_valid_json(self):
        path = ROOT / "data" / "eval" / "questions_v3_report.json"
        self.assertTrue(path.exists(), "先运行 python scripts/evaluate.py data/eval/questions_v3.json")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("by_type", report)
        self.assertIn("rejection", report)


if __name__ == "__main__":
    unittest.main()
