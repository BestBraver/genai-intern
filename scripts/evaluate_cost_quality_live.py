"""W6 Day32：固定工作流 RAG vs 真实 LLM Agent 的成本/质量同题对照。

同一份题集、同一 DeepSeek 模型、同一智谱向量索引、同一 TOP_K 与证据门：
- fixed_rag：rag.ask() 固定「1 次检索 + 1 次生成」，证据门拒答时生成层短路
- agent：Agent.run() 自主决定检索与工具调用次数，再生成最终回答

指标：answer_hit、负样本拒答率、误拒答率、端到端延迟、chat/embed/工具调用次数。
观测通过 src/observability.py 的轻量 listener 采集，不修改业务主流程。

报告写入 data/eval/cost_quality_live_report.json，不覆盖历史报告。
"""
import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from scripts.evaluate_agent_live import judge_answer
from src import rag
from src.agent import Agent
from src.evaluate import REFUSAL_MARKERS
from src.llm import chat as from_src_chat
from src.observability import set_listener
from src.rag import build_index

CASES = config.DATA_DIR / "eval" / "cost_quality_live_cases.json"
REPORT = config.DATA_DIR / "eval" / "cost_quality_live_report.json"
JUDGE_OUT = config.DATA_DIR / "eval" / "cost_quality_live_judge.json"

# 示例意图路由规则：仅用于量化「按意图分流」的收益，不作通用生产规则。
TOOL_TRIGGERS = ("计算", "算一下", "算 ", "记住", "读回来", "现在几点", "次方", "加 16")


def is_refusal(answer):
    low = str(answer or "").lower()
    return any(m in low for m in REFUSAL_MARKERS)


def route_by_rule(question):
    return "agent" if any(t in question for t in TOOL_TRIGGERS) else "fixed_rag"


@contextmanager
def collect_events():
    """收集本次链路内的真实外部请求事件，退出时恢复全局 listener。"""
    events = []
    set_listener(events.append)
    try:
        yield events
    finally:
        set_listener(None)


def event_costs(events):
    """分别统计 chat 与 embed 的 token：两者计费单价不同，不能混加。"""
    chat_events = [e for e in events if e["kind"].startswith("chat")]
    embed_events = [e for e in events if e["kind"] == "embed"]
    api_wait = round(sum(e["latency_ms"] for e in events) / 1000, 2)
    chat_usage = [e.get("usage") or {} for e in chat_events if e.get("usage")]
    embed_usage = [e.get("usage") or {} for e in embed_events if e.get("usage")]
    return {
        "chat_calls": len(chat_events),
        "embed_calls": len(embed_events),
        "total_api_calls": len(chat_events) + len(embed_events),
        "api_wait_sec": api_wait,
        "usage_reported": len(chat_usage) + len(embed_usage),
        "chat_usage_complete": len(chat_usage) == len(chat_events),
        "chat_prompt_tokens": sum(int(u.get("prompt_tokens") or 0) for u in chat_usage),
        "chat_completion_tokens": sum(int(u.get("completion_tokens") or 0) for u in chat_usage),
        "embed_prompt_tokens": sum(int(u.get("prompt_tokens") or 0) for u in embed_usage),
    }


def mean(values):
    return round(sum(values) / len(values), 3) if values else 0.0


def summarize(records):
    n = len(records)
    if not n:
        return {}
    neg = [r for r in records if r["answer_type"] == "refusal"]
    pos = [r for r in records if r["answer_type"] != "refusal"]
    lats = sorted(r["latency_sec"] for r in records)
    return {
        "total": n,
        "answer_hit": mean([r["answer_hit"] for r in records]),
        "negative_refusal_rate": mean([r["answer_hit"] for r in neg]) if neg else None,
        "false_refusal_rate": mean([r["refused"] for r in pos]) if pos else None,
        "avg_latency_sec": round(sum(lats) / n, 2),
        "p95_latency_sec": lats[max(0, math.ceil(0.95 * n) - 1)],
        "avg_chat_calls": mean([r["chat_calls"] for r in records]),
        "avg_embed_calls": mean([r["embed_calls"] for r in records]),
        "avg_total_api_calls": mean([r["total_api_calls"] for r in records]),
        "avg_tool_calls": mean([r["tool_calls"] for r in records]),
        "total_api_wait_sec": round(sum(r["api_wait_sec"] for r in records), 2),
        "fallback_count": sum(r["fallbacks"] for r in records),
        "usage_complete_cases": sum(1 for r in records if r["chat_usage_complete"]),
        "avg_chat_prompt_tokens": mean([r["chat_prompt_tokens"] for r in records]),
        "avg_chat_completion_tokens": mean([r["chat_completion_tokens"] for r in records]),
        "avg_embed_prompt_tokens": mean([r["embed_prompt_tokens"] for r in records]),
    }


def run_fixed_rag(case, store):
    """固定工作流：1 次检索 + ≤1 次 chat 生成；证据门清空后生成层短路拒答。"""
    t0 = time.perf_counter()
    with collect_events() as events:
        out = rag.ask(case["question"], store=store, top_k=config.TOP_K)
    costs = event_costs(events)
    answer = out["answer"]
    return {
        "id": case["id"],
        "group": case["group"],
        "answer_type": case["answer_type"],
        "question": case["question"],
        "answer": str(answer)[:600],
        "answer_hit": judge_answer(case, answer),
        "refused": int(is_refusal(answer)),
        "tool_calls": 1,  # 固定工作流恒定执行 1 次检索
        "contexts": len(out["contexts"]),
        "fallbacks": int("[mock 回答]" in str(answer)),
        "latency_sec": round(time.perf_counter() - t0, 2),
        **costs,
    }


def run_agent(case):
    """真实 Agent：新建实例，避免记忆/历史跨题污染。"""
    agent = Agent(max_steps=5, kb_scope=config.AGENT_KB_SCOPE)
    t0 = time.perf_counter()
    with collect_events() as events:
        out = agent.run(case["question"])
    costs = event_costs(events)
    answer = out["answer"]
    return {
        "id": case["id"],
        "group": case["group"],
        "answer_type": case["answer_type"],
        "question": case["question"],
        "answer": str(answer)[:600],
        "answer_hit": judge_answer(case, answer),
        "refused": int(is_refusal(answer)),
        "tool_calls": len(out["trace"]),
        "tools": [item["tool"] for item in out["trace"]],
        "fallbacks": out["fallbacks"],
        "latency_sec": round(time.perf_counter() - t0, 2),
        **costs,
    }


def route_metrics(cases, fixed_by_id, agent_by_id, chooser):
    picked = [agent_by_id[c["id"]] if chooser(c) == "agent" else fixed_by_id[c["id"]] for c in cases]
    return {
        "agent_cases": sum(1 for c in cases if chooser(c) == "agent"),
        "answer_hit": mean([r["answer_hit"] for r in picked]),
        "total_chat_calls": sum(r["chat_calls"] for r in picked),
        "total_api_calls": sum(r["total_api_calls"] for r in picked),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in picked) / len(picked), 2),
    }


def review_judge(case, answer):
    """带题型上下文的判官，避免把「时间/计算工具题」误判为知识库外拒答题。"""
    prompt = (
        "你是评测判官。结合题型判断回答是否恰当，只输出 JSON：{\"hit\": true/false, \"reason\": \"一句话\"}。\n"
        "规则：\n"
        "- 知识库事实题：必须基于资料作答；开头写「资料中没有直接解释…但…」若随后给出了符合要点的内容，判 hit=true；真正拒答或答错判 false。\n"
        "- 知识库外拒答题（negative）：明确拒答即 hit=true，编造判 false。\n"
        "- 工具题（tool_only，含计算、时间查询、记忆读写）：必须给出正确结果，如数值或当前时间；只回答「资料中没有」判 false。\n"
        "- 寒暄题（chitchat）：应自然回应，拒答判 false。\n"
        "- 观点题（answer_type=free）：应给出自然观点，未生硬拒答即 hit=true。\n"
        f"题型分组：{case.get('group')}\n"
        f"判定类型：{case['answer_type']}\n"
        f"问题：{case['question']}\n"
        f"参考答案要点：{case.get('answer_keywords', [])}\n"
        f"回答：{str(answer)[:600]}"
    )
    try:
        msg = from_src_chat([{"role": "user", "content": prompt}], temperature=0)
        return (msg.get("content") or "").strip()
    except Exception as exc:
        return f"[judge failed] {type(exc).__name__}: {str(exc)[:120]}"


def run_semantic_review(cases, fixed_records, agent_records):
    """对确定性判据的失分题做 LLM 判官复核，不改主口径，只报告语义修正视图。"""
    case_by_id = {c["id"]: c for c in cases}
    rows = []
    for chain, records in (("fixed_rag", fixed_records), ("agent", agent_records)):
        for rec in records:
            if rec["answer_hit"]:
                continue
            verdict = review_judge(case_by_id[rec["id"]], rec["answer"])
            try:
                parsed = json.loads(verdict)
                override = bool(parsed.get("hit"))
                reason = parsed.get("reason", "")
            except Exception:
                override, reason = None, verdict[:200]
            rows.append({
                "chain": chain,
                "id": rec["id"],
                "group": rec["group"],
                "question": rec["question"],
                "answer": rec["answer"],
                "judge_hit": override,
                "reason": reason,
            })
    JUDGE_OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    overrides = {(r["chain"], r["id"]): r["judge_hit"] for r in rows}
    adjusted = {}
    for chain, records in (("fixed_rag", fixed_records), ("agent", agent_records)):
        fixed = [
            dict(r, answer_hit=int(overrides.get((chain, r["id"]), r["answer_hit"])))
            if overrides.get((chain, r["id"])) is not None else r
            for r in records
        ]
        adjusted[chain] = {
            "answer_hit": mean([r["answer_hit"] for r in fixed]),
            "by_group": {
                g: mean([r["answer_hit"] for r in fixed if r["group"] == g])
                for g in sorted({r["group"] for r in fixed})
            },
        }
    return {
        "reviewed": len(rows),
        "overrides": [
            {"chain": r["chain"], "id": r["id"], "reason": r["reason"]}
            for r in rows if r["judge_hit"] is True
        ],
        "adjusted": adjusted,
        "note": (
            "主口径保持确定性判据以保证历史可比；此处用 LLM 判官复核失分题，"
            "识别「开头写了资料中没有直接…但实质答对」这类拒答标记假阴性。"
        ),
    }


def main(do_judge=True):
    if not config.API_KEY or not config.EMBED_KEY:
        raise SystemExit("需要 .env 中的 API_KEY 与 EMBED_KEY 才能跑真实链路对照")
    config.TOP_K = 4  # 与 Day26/29/30/31 保持一致，复现不受本地 .env 干扰
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    if not config.API_INDEX_PATH.exists():
        print("[0/4] 未找到 index_api.json，用真实 embedding 构建 ...")
        build_index(save_path=config.API_INDEX_PATH)
    store = rag.VectorStore.load(config.API_INDEX_PATH)
    print(
        f"[0/4] 参数：TOP_K={config.TOP_K} chat={config.MODEL} embed={config.EMBED_MODEL} "
        f"gate={config.EVIDENCE_GATE_THRESHOLD} n={len(cases)}"
    )

    fixed_records, agent_records = [], []
    t_start = time.perf_counter()
    for i, case in enumerate(cases, 1):
        fr = run_fixed_rag(case, store)
        ar = run_agent(case)
        fixed_records.append(fr)
        agent_records.append(ar)
        flag = "OK" if (fr["answer_hit"] and ar["answer_hit"]) else "DIFF"
        print(
            f"[{i:02d}/{len(cases)}] {flag:<4} {case['id']:<20} "
            f"fixed(hit={fr['answer_hit']},chat={fr['chat_calls']},{fr['latency_sec']:.2f}s) "
            f"agent(hit={ar['answer_hit']},chat={ar['chat_calls']},tool={ar['tool_calls']},{ar['latency_sec']:.2f}s)"
        )

    fixed_by_id = {r["id"]: r for r in fixed_records}
    agent_by_id = {r["id"]: r for r in agent_records}
    groups = sorted({c["group"] for c in cases})

    comparison = {
        "both_hit": sum(1 for f, a in zip(fixed_records, agent_records) if f["answer_hit"] and a["answer_hit"]),
        "agent_only": sum(1 for f, a in zip(fixed_records, agent_records) if not f["answer_hit"] and a["answer_hit"]),
        "fixed_only": sum(1 for f, a in zip(fixed_records, agent_records) if f["answer_hit"] and not a["answer_hit"]),
        "both_miss": sum(1 for f, a in zip(fixed_records, agent_records) if not f["answer_hit"] and not a["answer_hit"]),
    }
    total_fixed_chat = sum(r["chat_calls"] for r in fixed_records)
    total_agent_chat = sum(r["chat_calls"] for r in agent_records)
    all_fixed = route_metrics(cases, fixed_by_id, agent_by_id, lambda c: "fixed_rag")
    all_agent = route_metrics(cases, fixed_by_id, agent_by_id, lambda c: "agent")
    oracle_route = route_metrics(
        cases, fixed_by_id, agent_by_id, lambda c: "agent" if c["group"] == "tool_only" else "fixed_rag"
    )
    rule_route = route_metrics(cases, fixed_by_id, agent_by_id, lambda c: route_by_rule(c["question"]))

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "live-cost-quality-ab",
        "params": {
            "top_k": config.TOP_K,
            "model": config.MODEL,
            "embed_model": config.EMBED_MODEL,
            "index": config.active_index_path().name,
            "evidence_gate_threshold": config.EVIDENCE_GATE_THRESHOLD,
            "kb_scope": config.AGENT_KB_SCOPE,
            "agent_max_steps": 5,
            "note": "每题新建 Agent 实例；两条链路共用同一 store、模型与证据门。",
        },
        "summary": {
            "fixed_rag": summarize(fixed_records),
            "agent": summarize(agent_records),
        },
        "by_group": {
            g: {
                "fixed_rag": summarize([r for r in fixed_records if r["group"] == g]),
                "agent": summarize([r for r in agent_records if r["group"] == g]),
            }
            for g in groups
        },
        "comparison": {
            **comparison,
            "delta_answer_hit": round(
                mean([r["answer_hit"] for r in agent_records]) - mean([r["answer_hit"] for r in fixed_records]), 3
            ),
            "total_chat_calls": {"fixed_rag": total_fixed_chat, "agent": total_agent_chat},
            "chat_call_ratio": round(total_agent_chat / total_fixed_chat, 2) if total_fixed_chat else None,
            "avg_latency_ratio": round(
                summarize(agent_records)["avg_latency_sec"] / summarize(fixed_records)["avg_latency_sec"], 2
            ),
            "chat_tokens": {
                "fixed_rag": {
                    "prompt": sum(r["chat_prompt_tokens"] for r in fixed_records),
                    "completion": sum(r["chat_completion_tokens"] for r in fixed_records),
                },
                "agent": {
                    "prompt": sum(r["chat_prompt_tokens"] for r in agent_records),
                    "completion": sum(r["chat_completion_tokens"] for r in agent_records),
                },
                "embed_input": {
                    "fixed_rag": sum(r["embed_prompt_tokens"] for r in fixed_records),
                    "agent": sum(r["embed_prompt_tokens"] for r in agent_records),
                },
            },
            "token_note": (
                "DeepSeek 非流式与 SSE 流均返回 usage，chat 与 embed token 分列统计（两者单价不同，不混加）；"
                f"chat usage 完整覆盖 fixed_rag {summarize(fixed_records)['usage_complete_cases']}/{len(cases)} 题、"
                f"agent {summarize(agent_records)['usage_complete_cases']}/{len(cases)} 题。"
            ),
        },
        "routing_analysis": {
            "all_fixed_rag": all_fixed,
            "all_agent": all_agent,
            "oracle_route": {
                **oracle_route,
                "note": "上界分析：假设存在完美意图分类器，把 tool_only 全部分流给 Agent；不可直接当生产指标。",
            },
            "heuristic_rule_route": {
                **rule_route,
                "triggers": list(TOOL_TRIGGERS),
                "note": "示例关键词规则，仅量化分流收益，需在线上用真实流量重新校准。",
            },
            "chat_calls_saved_by_oracle": total_agent_chat - oracle_route["total_chat_calls"],
            "chat_calls_saved_by_rule": total_agent_chat - rule_route["total_chat_calls"],
        },
        "semantic_review": run_semantic_review(cases, fixed_records, agent_records) if do_judge else None,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "cases": {
            "fixed_rag": fixed_records,
            "agent": agent_records,
        },
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 汇总 ===")
    for tag in ("fixed_rag", "agent"):
        s = report["summary"][tag]
        print(
            f"{tag:<10} hit={s['answer_hit']:.3f} refusal={s['negative_refusal_rate']:.3f} "
            f"false_refusal={s['false_refusal_rate']:.3f} lat={s['avg_latency_sec']:.2f}s "
            f"chat={s['avg_chat_calls']:.2f} tool={s['avg_tool_calls']:.2f} "
            f"tok={s['avg_chat_prompt_tokens']:.0f}+{s['avg_chat_completion_tokens']:.0f}"
        )
    print("逐组：")
    for g in groups:
        f, a = report["by_group"][g]["fixed_rag"], report["by_group"][g]["agent"]
        print(
            f"  {g:<14} hit {f['answer_hit']:.2f}->{a['answer_hit']:.2f}  "
            f"chat {f['avg_chat_calls']:.2f}->{a['avg_chat_calls']:.2f}  "
            f"lat {f['avg_latency_sec']:.2f}->{a['avg_latency_sec']:.2f}s"
        )
    print("对照:", json.dumps(comparison, ensure_ascii=False))
    if report["semantic_review"]:
        sr = report["semantic_review"]
        print("语义复核:", sr["reviewed"], "题，改判", len(sr["overrides"]), "题；修正后 hit =",
              json.dumps({k: v["answer_hit"] for k, v in sr["adjusted"].items()}, ensure_ascii=False))
    print("路由:", json.dumps({
        k: {kk: vv for kk, vv in v.items() if kk != "note"}
        for k, v in report["routing_analysis"].items() if isinstance(v, dict)
    }, ensure_ascii=False))
    print(f"报告已写入：{REPORT.relative_to(config.ROOT)}，用时 {report['elapsed_seconds']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="固定 RAG vs Agent 成本/质量对照")
    parser.add_argument("--no-judge", action="store_true", help="跳过失分题的 LLM 判官复核")
    args = parser.parse_args()
    main(do_judge=not args.no_judge)
