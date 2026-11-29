import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import ask


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用 RAG 管线回答问题")
    parser.add_argument("question", nargs="+", help="问题")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    result = ask(" ".join(args.question), top_k=args.top_k)
    print("回答：", result["answer"])
    print("\n来源：")
    for i, ctx in enumerate(result["contexts"], 1):
        print(f"[{i}] {ctx['meta']['source']} score={ctx['score']:.3f}")
        print("   ", ctx["text"][:160])
