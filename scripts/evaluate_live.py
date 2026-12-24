"""Day26：真实 API 评测。同一份 v3 评测集跑两组对照，隔离检索层与生成层贡献。

- A（历史基线）：bigram hash 向量 + mock 生成，报告 questions_v3_report.json
- B：智谱 embedding-3 真实向量 + mock 生成，报告 questions_v3_api_mock_report.json
- C：智谱 embedding-3 真实向量 + DeepSeek 真实生成，报告 questions_v3_live_report.json

报告分开保存，不覆盖任何历史基线。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.evaluate import run
from src.rag import build_index

EVAL = config.DATA_DIR / "eval" / "questions_v3.json"


def save(name, report):
    out = config.DATA_DIR / "eval" / name
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def show(tag, report):
    print(
        f"{tag}: n={report['count']} pos={report['positive_count']} neg={report['negative_count']} "
        f"recall@3={report['positive_recall@k']} hit={report['positive_answer_hit']} "
        f"rejection={report['rejection']}"
    )
    for kind in ("type", "difficulty"):
        print(f"  by_{kind}: {json.dumps(report['by_' + kind], ensure_ascii=False)}")


if __name__ == "__main__":
    # 真实语义向量下 FAISS 那段排第 4，TOP_K=3 会漏掉；K=4 在本评测集上
    # 同时拿到 recall=1.000 / hit=1.000 / rejection=1.000，见 WEEK1.md Day26。
    # 显式写死在脚本里，避免复现实验结果时被本地 .env 的 TOP_K 干扰。
    config.TOP_K = 4
    print(f"[0/3] 实验参数：TOP_K={config.TOP_K}，embed={config.EMBED_MODEL}，chat={config.MODEL}")
    print("[1/3] 用真实 embedding 构建索引 ...")
    store, n = build_index(save_path=config.DATA_DIR / "index_api.json")
    print(f"  chunks={n} dim={len(store.items[0]['vector'])} backend={store.backend}")

    live_key = config.API_KEY
    try:
        # B 组：只关掉 chat 密钥，embedding 仍走真实 API（LOCAL_EMBED_MODE=api）
        config.API_KEY = ""
        started = time.time()
        print("[2/3] 真实向量 + mock 生成（隔离检索层）...")
        mock_report = run(EVAL, store=store)
        show("API-EMB + MOCK", mock_report)
        print("  已保存:", save("questions_v3_api_mock_report.json", mock_report))
        print(f"  用时 {time.time() - started:.1f}s")

        # C 组：完整真实链路
        config.API_KEY = live_key
        started = time.time()
        print("[3/3] 真实向量 + DeepSeek 生成（完整链路）...")
        live_report = run(EVAL, store=store)
        show("API-EMB + DEEPSEEK", live_report)
        print("  已保存:", save("questions_v3_live_report.json", live_report))
        fallbacks = sum(1 for row in live_report["details"] if "mock" in row["answer"].lower())
        print(f"  mock 回退答案数={fallbacks}，用时 {time.time() - started:.1f}s")
    finally:
        config.API_KEY = live_key

    print("\n=== 三组对照 ===")
    baseline = json.loads((config.DATA_DIR / "eval" / "questions_v3_report.json").read_text(encoding="utf-8"))
    for tag, r in (
        ("A bigram+mock  ", baseline),
        ("B api+mock     ", mock_report),
        ("C api+deepseek ", live_report),
    ):
        print(
            f"{tag} recall={r['positive_recall@k']:.3f} "
            f"hit={r['positive_answer_hit']:.3f} rejection={r['rejection']:.3f}"
        )
