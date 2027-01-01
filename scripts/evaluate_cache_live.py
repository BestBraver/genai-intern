"""W7 Day39 下半段：复用 Day32 的 21 题集做冷/热链路对照。

同一份题集、同一 DeepSeek 模型、同一智谱向量索引、同一 TOP_K 与证据门：
- cold：清空 TTL+LRU 缓存后按序跑一遍，全部 cache miss
- hot ：不清空缓存立即再按序跑一遍，量化命中率、延迟收益、API 调用节省与答案一致性

两条链路分别统计：
- fixed_rag：rag.ask() 答案级缓存（含拒答结果），期望热刷答案逐字一致且 0 外部请求
- agent    ：Agent.run() 工具级缓存（knowledge_search），模型最终措辞仍可能非确定性，
             因此同时报告「答案逐字一致率」「语义 hit 一致率」与「trace 缓存命中率」

最后在临时索引副本上验证索引内容变更 → index_fingerprint 变化 → 缓存 key 自动失效，
全程不修改真实 index_api.json。报告写入 data/eval/cache_live_report.json。
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from scripts.evaluate_agent_live import judge_answer
from scripts.evaluate_cost_quality_live import (
    collect_events,
    event_costs,
    is_refusal,
    mean,
)
from src import cache, rag
from src.agent import Agent

CASES = config.DATA_DIR / "eval" / "cost_quality_live_cases.json"
REPORT = config.DATA_DIR / "eval" / "cache_live_report.json"


def run_fixed_rag(case):
    """固定工作流默认走答案级缓存；不传 store 才能命中缓存。"""
    t0 = time.perf_counter()
    with collect_events() as events:
        out = rag.ask(case["question"], top_k=config.TOP_K)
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
        "cache_hit": int(bool(out.get("cache", {}).get("hit"))),
        "cache_hits": int(bool(out.get("cache", {}).get("hit"))),
        "contexts": len(out["contexts"]),
        "tool_calls": 1,
        "latency_sec": round(time.perf_counter() - t0, 4),
        **costs,
    }


def run_agent(case):
    """每题新建 Agent 避免记忆/历史跨题污染；共用进程内默认工具缓存。"""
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
        "cache_hits": int(out["cache_hits"]),
        "cache_hit": int(out["cache_hits"] > 0),
        "tool_calls": len(out["trace"]),
        "tools": [item["tool"] for item in out["trace"]],
        "trace_cache_hits": sum(1 for item in out["trace"] if item.get("cache_hit")),
        "fallbacks": out["fallbacks"],
        "latency_sec": round(time.perf_counter() - t0, 4),
        **costs,
    }


def summarize_pass(records):
    n = len(records)
    if not n:
        return {}
    lats = sorted(r["latency_sec"] for r in records)
    return {
        "total": n,
        "answer_hit": mean([r["answer_hit"] for r in records]),
        "cache_hit_cases": sum(r["cache_hit"] for r in records),
        "cache_hit_rate": round(sum(r["cache_hit"] for r in records) / n, 3),
        "total_cache_hits": sum(r["cache_hits"] for r in records),
        "total_latency_sec": round(sum(lats), 2),
        "avg_latency_sec": round(sum(lats) / n, 3),
        "p95_latency_sec": round(lats[max(0, math.ceil(0.95 * n) - 1)], 3),
        "total_chat_calls": sum(r["chat_calls"] for r in records),
        "total_embed_calls": sum(r["embed_calls"] for r in records),
        "total_api_calls": sum(r["total_api_calls"] for r in records),
        "total_api_wait_sec": round(sum(r["api_wait_sec"] for r in records), 2),
        "chat_prompt_tokens": sum(r["chat_prompt_tokens"] for r in records),
        "chat_completion_tokens": sum(r["chat_completion_tokens"] for r in records),
        "embed_prompt_tokens": sum(r["embed_prompt_tokens"] for r in records),
    }


def compare_passes(cold, hot):
    """冷/热对照：一致性与收益同报，不把模型措辞波动掩盖成缓存失效。"""
    n = len(cold)
    hot_by_id = {r["id"]: r for r in hot}
    pairs = [(c, hot_by_id[c["id"]]) for c in cold]
    exact = sum(1 for c, h in pairs if c["answer"] == h["answer"])
    hit_equal = sum(1 for c, h in pairs if c["answer_hit"] == h["answer_hit"])
    refusal_equal = sum(1 for c, h in pairs if c["refused"] == h["refused"])
    cs, hs = summarize_pass(cold), summarize_pass(hot)
    api_saved = cs["total_api_calls"] - hs["total_api_calls"]
    return {
        "exact_answer_match": exact,
        "exact_answer_match_rate": round(exact / n, 3) if n else 0.0,
        "answer_hit_stability": hit_equal,
        "answer_hit_stability_rate": round(hit_equal / n, 3) if n else 0.0,
        "refusal_stability": refusal_equal,
        "latency_saved_sec": round(cs["total_latency_sec"] - hs["total_latency_sec"], 2),
        "latency_speedup": round(cs["avg_latency_sec"] / hs["avg_latency_sec"], 2)
        if hs["avg_latency_sec"] > 0 else None,
        "api_calls_saved": api_saved,
        "api_call_reduction_rate": round(api_saved / cs["total_api_calls"], 3)
        if cs["total_api_calls"] else 0.0,
        "chat_calls_saved": cs["total_chat_calls"] - hs["total_chat_calls"],
        "embed_calls_saved": cs["total_embed_calls"] - hs["total_embed_calls"],
        "chat_prompt_tokens_saved": cs["chat_prompt_tokens"] - hs["chat_prompt_tokens"],
        "cold": cs,
        "hot": hs,
        "divergent_examples": [
            {"id": c["id"], "group": c["group"], "cold_hit": c["answer_hit"],
             "hot_hit": h["answer_hit"], "exact": c["answer"] == h["answer"]}
            for c, h in pairs if c["answer"] != h["answer"]
        ][:10],
    }


def verify_index_invalidation(sample_question):
    """在临时索引副本上模拟索引重建，确认 RAG 与工具缓存 key 同步失效。"""
    if not config.API_INDEX_PATH.exists():
        return {"skipped": True, "reason": "index_api.json 不存在"}
    default_cache = cache.get_default_cache()
    default_cache.clear()
    with tempfile.TemporaryDirectory() as d:
        tmp_index = Path(d) / "index_api.json"
        shutil.copy2(config.API_INDEX_PATH, tmp_index)
        with mock.patch.object(config, "active_index_path", return_value=tmp_index):
            key_before = cache.rag_cache_key(sample_question)
            tool_key_before = cache.tool_cache_key("knowledge_search", {"query": sample_question})
            first = rag.ask(sample_question)
            from src import tools
            registry = tools.build_default_registry()
            tool_first = registry.call("knowledge_search", {"query": sample_question})
            first_tool_hit = bool(registry.last_cache_status and registry.last_cache_status.get("hit"))

            data = json.loads(tmp_index.read_text(encoding="utf-8"))
            extra = dict(data["items"][0])
            extra["id"] = "cache_invalidation_probe"
            extra["text"] = extra["text"] + " [重建探针]"
            data["items"].append(extra)
            tmp_index.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

            key_after = cache.rag_cache_key(sample_question)
            tool_key_after = cache.tool_cache_key("knowledge_search", {"query": sample_question})
            second = rag.ask(sample_question)
            tool_second = registry.call("knowledge_search", {"query": sample_question})
            second_tool_hit = bool(registry.last_cache_status and registry.last_cache_status.get("hit"))

        result = {
            "skipped": False,
            "question": sample_question,
            "rag_key_changed": key_before != key_after,
            "tool_key_changed": tool_key_before != tool_key_after,
            "first_rag_cache_hit": bool(first.get("cache", {}).get("hit")),
            "second_rag_cache_hit": bool(second.get("cache", {}).get("hit")),
            "first_tool_cache_hit": first_tool_hit,
            "second_tool_cache_hit": second_tool_hit,
            "tool_first_error": bool(isinstance(tool_first, dict) and "error" in tool_first),
            "tool_second_error": bool(isinstance(tool_second, dict) and "error" in tool_second),
            "index_fingerprint_before": key_before.split(":")[1],
            "real_index_untouched": True,
        }
        result["passed"] = (
            result["rag_key_changed"] and result["tool_key_changed"]
            and not result["first_rag_cache_hit"] and not result["second_rag_cache_hit"]
            and not result["first_tool_cache_hit"] and not result["second_tool_cache_hit"]
            and not result["tool_first_error"] and not result["tool_second_error"]
        )
    default_cache.clear()
    return result


def main():
    parser = argparse.ArgumentParser(description="Day39 21 题冷/热缓存链路对照")
    parser.add_argument("--skip-invalidation", action="store_true",
                        help="跳过真实索引副本的失效验证（仅跑冷热对照）")
    args = parser.parse_args()

    if not config.API_KEY or not config.EMBED_KEY:
        raise SystemExit("需要 .env 中的 API_KEY 与 EMBED_KEY 才能跑真实链路对照")
    config.TOP_K = 4  # 与 Day26/29/30/31/32 保持一致
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    default_cache = cache.get_default_cache()
    print(
        f"[0/3] 参数：TOP_K={config.TOP_K} chat={config.MODEL} embed={config.EMBED_MODEL} "
        f"gate={config.EVIDENCE_GATE_THRESHOLD} n={len(cases)} "
        f"cache(enabled={config.CACHE_ENABLED}, size={config.CACHE_MAX_SIZE}, ttl={config.CACHE_TTL_SEC}s)"
    )
    print(f"[0/3] index={config.active_index_path().name} fingerprint={cache.index_fingerprint()}")

    t_start = time.perf_counter()
    results = {}
    for tag, runner in (("fixed_rag", run_fixed_rag), ("agent", run_agent)):
        default_cache.clear()
        cold = []
        for i, case in enumerate(cases, 1):
            rec = runner(case)
            cold.append(rec)
            if tag == "fixed_rag" and rec["cache_hit"]:
                print(f"[warn] cold pass cache hit: {case['id']}")
        hot = [runner(case) for case in cases]
        results[tag] = {
            "cold": cold,
            "hot": hot,
            "comparison": compare_passes(cold, hot),
            "cache_stats_after_hot": default_cache.stats(),
        }
        comp = results[tag]["comparison"]
        print(
            f"[{tag}] cold {comp['cold']['avg_latency_sec']:.3f}s / "
            f"{comp['cold']['total_api_calls']} API → hot {comp['hot']['avg_latency_sec']:.3f}s / "
            f"{comp['hot']['total_api_calls']} API | speedup={comp['latency_speedup']}x "
            f"hit={comp['exact_answer_match_rate']:.3f} exact, "
            f"{comp['answer_hit_stability_rate']:.3f} judge-stable"
        )

    groups = sorted({c["group"] for c in cases})
    by_group = {}
    for g in groups:
        by_group[g] = {}
        for tag in ("fixed_rag", "agent"):
            cold = [r for r in results[tag]["cold"] if r["group"] == g]
            hot = [r for r in results[tag]["hot"] if r["group"] == g]
            by_group[g][tag] = compare_passes(cold, hot)

    invalidation = (
        {"skipped": True, "reason": "命令行指定 --skip-invalidation"}
        if args.skip_invalidation
        else verify_index_invalidation(next(c["question"] for c in cases if c["group"] == "kb_simple"))
    )
    print("[3/3] 索引失效验证:", json.dumps(invalidation, ensure_ascii=False))

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "live-cache-cold-hot-ab",
        "params": {
            "cases": str(CASES.relative_to(config.ROOT)),
            "top_k": config.TOP_K,
            "model": config.MODEL,
            "embed_model": config.EMBED_MODEL,
            "index": config.active_index_path().name,
            "index_fingerprint": cache.index_fingerprint(),
            "evidence_gate_threshold": config.EVIDENCE_GATE_THRESHOLD,
            "kb_scope": config.AGENT_KB_SCOPE,
            "agent_max_steps": 5,
            "cache_enabled": config.CACHE_ENABLED,
            "cache_max_size": config.CACHE_MAX_SIZE,
            "cache_ttl_sec": config.CACHE_TTL_SEC,
            "note": "每题冷/热各一次；Agent 每题新建实例，共用进程内默认缓存。",
        },
        "comparison": {tag: results[tag]["comparison"] for tag in ("fixed_rag", "agent")},
        "by_group": by_group,
        "cache_stats_after_hot": {
            tag: results[tag]["cache_stats_after_hot"] for tag in ("fixed_rag", "agent")
        },
        "cache_stats_final": default_cache.stats(),
        "index_invalidation": invalidation,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "cases": {tag: results[tag] for tag in ("fixed_rag", "agent")},
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已写入：{REPORT.relative_to(config.ROOT)}，用时 {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
