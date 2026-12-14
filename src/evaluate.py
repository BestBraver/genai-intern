import json

import config
from .rag import ask
from .vectorstore import VectorStore


def load_eval(path=None):
    path = path or config.DATA_DIR / "eval" / "questions.json"
    return json.loads(path.read_text(encoding="utf-8"))


def recall_at_k(contexts, keywords):
    text = " ".join(c["text"] for c in contexts).lower()
    return 1.0 if any(k.lower() in text for k in keywords) else 0.0


REFUSAL_MARKERS = ("资料中没有", "资料未", "没有提到", "未涉及", "未说明", "没有说明", "无相关信息")


def answer_hit(answer, keywords, case_type=None):
    text = answer.lower()
    if case_type == "negative":
        # 负样本的正确行为是拒答：明确说资料里没有，就算生成层通过
        return 1.0 if any(m in text for m in REFUSAL_MARKERS) else 0.0
    return 1.0 if any(k.lower() in text for k in keywords) else 0.0


def _aggregate(results, key):
    """按 key（type / difficulty）分组。

    正样本看 recall 与 answer_hit；负样本单独看正确拒答率 rejection。
    三者分开算，避免负样本（本就不该检索到答案）用 recall=0 拉低检索指标。
    """
    buckets = {}
    for r in results:
        bucket = buckets.setdefault(r.get(key, "unknown"), {
            "count": 0, "positive": 0, "negative": 0,
            "recall_sum": 0.0, "hit_sum": 0.0, "rejection_sum": 0.0,
        })
        bucket["count"] += 1
        if r["type"] == "negative":
            bucket["negative"] += 1
            bucket["rejection_sum"] += r["answer_hit"]
        else:
            bucket["positive"] += 1
            bucket["recall_sum"] += r["recall"]
            bucket["hit_sum"] += r["answer_hit"]

    summary = {}
    for name, b in buckets.items():
        summary[name] = {
            "count": b["count"],
            "positive": b["positive"],
            "negative": b["negative"],
            "recall@k": round(b["recall_sum"] / b["positive"], 3) if b["positive"] else None,
            "answer_hit": round(b["hit_sum"] / b["positive"], 3) if b["positive"] else None,
            "rejection": round(b["rejection_sum"] / b["negative"], 3) if b["negative"] else None,
        }
    return summary


def run(path=None, store=None):
    cases = load_eval(path)
    store = store or VectorStore.load()
    results = []
    for case in cases:
        case_type = case.get("type", "detail")
        result = ask(case["question"], store)
        keywords = case.get("answer_keywords", [])
        results.append({
            "question": case["question"],
            "type": case_type,
            "difficulty": case.get("difficulty", "unknown"),
            "recall": recall_at_k(result["contexts"], keywords),
            "answer_hit": answer_hit(result["answer"], keywords, case_type),
            "answer": result["answer"],
        })

    positives = [r for r in results if r["type"] != "negative"]
    negatives = [r for r in results if r["type"] == "negative"]
    count = len(results)

    # legacy 口径：全样本一起算，保留 W1/W2 记录的历史指标可比性
    legacy_recall = sum(r["recall"] for r in results) / count if count else 0.0
    legacy_hit = sum(r["answer_hit"] for r in results) / count if count else 0.0

    return {
        "count": count,
        "recall@k": round(legacy_recall, 3),
        "answer_hit": round(legacy_hit, 3),
        # W5 新增：正负样本分开，并列展示，互不污染
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "positive_recall@k": round(sum(r["recall"] for r in positives) / len(positives), 3) if positives else 0.0,
        "positive_answer_hit": round(sum(r["answer_hit"] for r in positives) / len(positives), 3) if positives else 0.0,
        "rejection": round(sum(r["answer_hit"] for r in negatives) / len(negatives), 3) if negatives else 0.0,
        "by_type": _aggregate(results, "type"),
        "by_difficulty": _aggregate(results, "difficulty"),
        "details": results,
    }
