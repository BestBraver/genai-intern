import json
import unittest
from pathlib import Path

from src.evaluate import _aggregate, answer_hit, load_eval, recall_at_k, run

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "eval" / "questions_v2.json"
V3 = ROOT / "data" / "eval" / "questions_v3.json"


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
        report = run(V3)
        self.assertEqual(report["count"], len(load_eval(V3)))
        self.assertGreater(report["positive_count"], 0)
        self.assertGreater(report["negative_count"], 0)
        self.assertIn("recall@k", report)          # legacy 口径仍在
        self.assertIn("positive_recall@k", report)  # 新增正样本口径
        self.assertIn("rejection", report)          # 新增负样本拒答
        self.assertIn("by_type", report)
        self.assertIn("by_difficulty", report)

    def test_v2_legacy_metrics_unchanged(self):
        # W2 记录的基线：recall@3=0.788, answer_hit=0.697
        report = run(V2)
        self.assertEqual(report["recall@k"], 0.788)
        self.assertEqual(report["answer_hit"], 0.697)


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
