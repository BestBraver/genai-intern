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


def answer_hit(answer, keywords):
    text = answer.lower()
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
            "answer_hit": answer_hit(result["answer"], keywords),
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
