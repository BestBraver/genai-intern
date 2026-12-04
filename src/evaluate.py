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


def run(path=None, store=None):
    cases = load_eval(path)
    store = store or VectorStore.load()
    results = []
    for case in cases:
        result = ask(case["question"], store)
        keywords = case.get("answer_keywords", [])
        results.append({
            "question": case["question"],
            "recall": recall_at_k(result["contexts"], keywords),
            "answer_hit": answer_hit(result["answer"], keywords, case.get("type")),
            "answer": result["answer"],
        })
    count = len(results)
    recall = sum(r["recall"] for r in results) / count if count else 0.0
    accuracy = sum(r["answer_hit"] for r in results) / count if count else 0.0
    return {
        "count": count,
        "recall@k": round(recall, 3),
        "answer_hit": round(accuracy, 3),
        "details": results,
    }
