"""W6 Day29：真实 LLM 驱动 Agent 决策评测。

- 模型：DeepSeek（config.MODEL）原生 function calling
- 检索：智谱 embedding-3 真实向量索引 data/index_api.json + W5 证据门
- 评测集：data/eval/agent_live_cases.json（前 10 题与离线基线 agent_cases.json 同题）
- 报告：data/eval/agent_live_report.json（不覆盖 agent_decision.json）
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.agent import Agent
from src.evaluate import REFUSAL_MARKERS
from src.llm import chat
from src.rag import build_index

CASES = config.DATA_DIR / "eval" / "agent_live_cases.json"
REPORT = config.DATA_DIR / "eval" / "agent_live_report.json"
JUDGE_OUT = config.DATA_DIR / "eval" / "agent_live_judge.json"
BASELINE = config.DATA_DIR / "eval" / "agent_decision.json"


def judge_answer(case, answer):
    """确定性判据；语义争议题另用 LLM judge 复核，不改主口径。"""
    text = str(answer or "").strip()
    low = text.lower()
    if not text or "[mock 回答]" in low or "达到最大步数" in low:
        return 0
    if case["answer_type"] == "refusal":
        return 1 if any(m in low for m in REFUSAL_MARKERS) else 0
    refused = any(m in low for m in REFUSAL_MARKERS)
    if case["answer_type"] == "free":
        return 0 if refused else 1
    keywords = case.get("answer_keywords") or []
    return 1 if (not refused and any(k.lower() in low for k in keywords)) else 0


def summarize(records):
    n = len(records)
    if not n:
        return {}
    return {
        "total": n,
        "search_accuracy": round(sum(r["search_correct"] for r in records) / n, 3),
        "tool_exact_accuracy": round(sum(r["tool_correct"] for r in records) / n, 3),
        "answer_hit": round(sum(r["answer_hit"] for r in records) / n, 3),
        "false_positive": sum(1 for r in records if r["error_type"].startswith("false_positive")),
        "false_negative": sum(1 for r in records if r["error_type"].startswith("false_negative")),
        "fallback_count": sum(r["fallbacks"] for r in records),
        "avg_steps": round(sum(r["steps"] for r in records) / n, 2),
    }


def llm_judge(case, answer):
    prompt = (
        "你是评测判官。判断下面的回答是否恰当地回答了问题："
        "知识库事实题必须基于资料且不编造；知识库外问题应明确拒答；"
        "寒暄/观点题应自然回应且不应拒答；工具题应给出正确结果。"
        "只输出 JSON：{\"hit\": true/false, \"reason\": \"一句话\"}。\n"
        f"问题：{case['question']}\n"
        f"判定类型：{case['answer_type']}\n"
        f"参考答案要点：{case.get('answer_keywords', [])}\n"
        f"回答：{str(answer)[:600]}"
    )
    try:
        msg = chat([{"role": "user", "content": prompt}], temperature=0)
        return (msg.get("content") or "").strip()
    except Exception as exc:
        return f"[judge failed] {type(exc).__name__}: {str(exc)[:120]}"


def main(scope=None, out_name="agent_live_report.json", do_judge=True):
    if not config.API_KEY or not config.EMBED_KEY:
        raise SystemExit("需要 .env 中的 API_KEY 与 EMBED_KEY 才能跑真实链路评测")
    # None 表示使用 config 默认范围说明；空字符串表示显式关闭（用于复现 A 组）
    scope = config.AGENT_KB_SCOPE if scope is None else scope

    config.TOP_K = 4  # 与 Day26 真实向量评测一致，复现不受本地 .env 干扰
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]

    if not config.API_INDEX_PATH.exists():
        print("[0/3] 未找到 index_api.json，用真实 embedding 构建 ...")
        store, n = build_index(save_path=config.API_INDEX_PATH)
        print(f"  chunks={n} dim={len(store.items[0]['vector'])}")
    print(f"[0/3] 参数：TOP_K={config.TOP_K} chat={config.MODEL} embed={config.EMBED_MODEL}")

    records = []
    started = time.time()
    for i, case in enumerate(cases, 1):
        agent = Agent(max_steps=5, kb_scope=scope)
        out = agent.run(case["question"])
        tools = [item["tool"] for item in out["trace"]]
        searched = "knowledge_search" in tools
        search_correct = searched == case["need_search"]
        if not search_correct and searched:
            error_type = "false_positive（不该检索却检索）"
        elif not search_correct:
            error_type = "false_negative（该检索却没检索）"
        else:
            error_type = ""
        hit = judge_answer(case, out["answer"])
        rec = {
            "id": case["id"],
            "kind": case["kind"],
            "question": case["question"],
            "expect_search": case["need_search"],
            "expected_tools": case["expected_tools"],
            "agent_tools": tools,
            "agent_searched": searched,
            "search_correct": search_correct,
            "tool_correct": set(tools) == set(case["expected_tools"]),
            "answer_hit": hit,
            "error_type": error_type,
            "steps": out["steps"],
            "fallbacks": out["fallbacks"],
            "answer": str(out["answer"])[:600],
        }
        records.append(rec)
        flag = "OK" if (search_correct and rec["tool_correct"] and hit) else "MISS"
        print(f"[{i:02d}/{len(cases)}] {flag:<4} {case['id']:<20} 工具={tools or '无'} hit={hit}")

    summary = summarize(records)
    by_kind = {}
    for rec in records:
        by_kind.setdefault(rec["kind"], []).append(rec)
    by_kind_summary = {k: summarize(v) for k, v in by_kind.items()}

    baseline_subset = [r for r in records if r["id"] in {
        c["id"] for c in json.loads((config.DATA_DIR / "eval" / "agent_cases.json").read_text(encoding="utf-8"))["cases"]
    }]

    # 多轮记忆与状态检查（单轮评测之外单独演示）
    mem_agent = Agent()
    mem_agent.run("记住方向是 GenAI")
    mem_reply = mem_agent.run("方向是什么")
    memory_check = {
        "turn1": "记住方向是 GenAI",
        "turn2": "方向是什么",
        "answer": str(mem_reply["answer"])[:300],
        "memory": dict(mem_agent.tools.memory),
        "hit": "GenAI" in str(mem_reply["answer"]),
        "fallbacks": mem_reply["fallbacks"],
    }

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "live-deepseek-function-calling" + ("+kb-scope" if scope else ""),
        "params": {
            "kb_scope": scope or "",
            "model": config.MODEL,
            "embed_model": config.EMBED_MODEL,
            "top_k": config.TOP_K,
            "index": config.active_index_path().name,
            "evidence_gate_threshold": config.EVIDENCE_GATE_THRESHOLD,
        },
        "note": (
            "与离线 mock 基线 agent_decision.json 对照：真实模型用原生 function calling 自主决定"
            "调不调工具、调哪个工具；知识检索工具按当前模式选索引并复用证据门。"
        ),
        "summary": summary,
        "by_kind": by_kind_summary,
        "baseline_10_comparison": {
            "offline_mock": json.loads(BASELINE.read_text(encoding="utf-8"))["summary"],
            "live_deepseek": summarize(baseline_subset),
        },
        "memory_check": memory_check,
        "elapsed_seconds": round(time.time() - started, 1),
        "cases": records,
    }
    out_path = config.DATA_DIR / "eval" / out_name
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 对失分题做语义复核，区分「模型答错」与「评测口径误判」
    if do_judge:
        judges = []
        for rec in records:
            if rec["search_correct"] and rec["tool_correct"] and rec["answer_hit"]:
                continue
            case = next(c for c in cases if c["id"] == rec["id"])
            verdict = llm_judge(case, rec["answer"])
            judges.append({"id": rec["id"], "question": rec["question"], "answer": rec["answer"], "judge": verdict})
            print(f"  judge[{rec['id']}]: {verdict[:180]}")
        JUDGE_OUT.write_text(json.dumps(judges, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("离线基线 vs 真实模型（同 10 题）:")
    print(json.dumps(report["baseline_10_comparison"], ensure_ascii=False, indent=2))
    print(f"记忆检查: {memory_check['hit']} | {memory_check['answer'][:120]}")
    print(f"报告已写入：{out_path.relative_to(config.ROOT)}，用时 {report['elapsed_seconds']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="真实 LLM 驱动 Agent 决策评测")
    parser.add_argument("--scope", default=None, help="覆盖 system prompt 的知识库范围说明")
    parser.add_argument("--no-scope", action="store_true", help="关闭范围说明（复现 A 组基线）")
    parser.add_argument("--out", default="agent_live_report.json", help="报告文件名")
    parser.add_argument("--no-judge", action="store_true", help="跳过 LLM 判官复核")
    args = parser.parse_args()
    scope = "" if args.no_scope else args.scope
    main(scope=scope, out_name=args.out, do_judge=not args.no_judge)
