"""W6 Day30：真实 LLM「算→记→读」数据依赖链评测。

与 Day22 离线评测的关键区别：
  - 工具顺序与数据依赖由真实模型在 function calling 中自主生成，不经脚本注入；
  - 校验器只读 trace 独立核对依赖，不信任模型在最终回答里的自述；
  - 支持自由 key 与严格契约两种口径，量化真实模型「语义化参数」的行为。

报告：data/eval/agent_multistep_live_report.json（不覆盖 multistep_decision.json）
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.agent import Agent, MultiStepMockLLM
from scripts.agent_multistep import chain_script

CASES = config.DATA_DIR / "eval" / "agent_multistep_live_cases.json"
REPORT = config.DATA_DIR / "eval" / "agent_multistep_live_report.json"


def _get_path(obj, path):
    for part in path.split("."):
        obj = obj[part]
    return obj


def check_dependencies(trace, deps):
    """从真实 trace 独立核对每一步参数是否来自前一步结果。"""
    results = []
    for dep in deps:
        step, src = dep["step"], dep["from_step"]
        if step >= len(trace) or src >= len(trace):
            results.append({"ok": False, "dep": dep, "reason": "trace 步数不足"})
            continue
        try:
            if dep["kind"] == "result_equals":
                actual = str(_get_path(trace[step]["result"], dep["result_field"]))
            else:
                actual = str(_get_path(trace[step]["arguments"], dep["field"]))
            expected = str(_get_path(trace[src]["result"], dep["from_path"]))
        except (KeyError, IndexError, TypeError) as exc:
            results.append({
                "ok": False,
                "dep": dep,
                "reason": f"字段缺失：{type(exc).__name__}: {exc}",
            })
            continue
        ok = (expected in actual) if dep["kind"] == "contains" else (actual == expected)
        results.append({
            "ok": ok,
            "dep": dep,
            "actual": actual,
            "expected": expected,
        })
    return results


def evaluate_case(case, llm_client=None):
    agent = Agent(max_steps=case["max_steps"], llm_client=llm_client)
    out = agent.run(case["question"])
    trace = out["trace"]
    tools = [item["tool"] for item in trace]
    deps = check_dependencies(trace, case.get("dependencies", []))

    answer = str(out["answer"]).lower()
    # 字符串=必须命中；字符串数组=同义组，任一命中即可（避免「回读/读回」这类假阴性）
    answer_ok = all(
        any(alt.lower() in answer for alt in k) if isinstance(k, list) else k.lower() in answer
        for k in case.get("answer_expect", [])
    )
    memory_ok = True
    mem_detail = {}
    if "expected_memory" in case:
        memory_ok = all(
            str(agent.tools.memory.get(k)) == str(v)
            for k, v in case["expected_memory"].items()
        )
        mem_detail = {"expected": case["expected_memory"], "actual": dict(agent.tools.memory)}
    result_seen = any(
        str(case["expected_result"]) in str(_get_path(item["result"], "result"))
        for item in trace if item["tool"] == "calculator"
    ) if "expected_result" in case else True

    tool_ok = tools == case["expected_tools"]
    dep_ok = all(d["ok"] for d in deps)
    all_pass = tool_ok and dep_ok and answer_ok and memory_ok and result_seen and out["fallbacks"] == 0
    return {
        "id": case["id"],
        "kind": case["kind"],
        "question": case["question"],
        "expected_tools": case["expected_tools"],
        "agent_tools": tools,
        "tool_order_exact": tool_ok,
        "dependencies": deps,
        "data_dependency_ok": dep_ok,
        "result_seen": result_seen,
        "memory_ok": memory_ok,
        "memory": mem_detail or dict(agent.tools.memory),
        "answer_expect": case.get("answer_expect", []),
        "answer_ok": answer_ok,
        "answer": answer[:500],
        "steps": out["steps"],
        "fallbacks": out["fallbacks"],
        "all_pass": all_pass,
    }, trace


def summarize(records):
    n = len(records)
    if not n:
        return {}
    return {
        "total": n,
        "passed": sum(1 for r in records if r["all_pass"]),
        "tool_order_exact": round(sum(r["tool_order_exact"] for r in records) / n, 3),
        "data_dependency_ok": round(sum(r["data_dependency_ok"] for r in records) / n, 3),
        "answer_ok": round(sum(r["answer_ok"] for r in records) / n, 3),
        "fallback_count": sum(r["fallbacks"] for r in records),
        "avg_steps": round(sum(r["steps"] for r in records) / n, 2),
    }


def main(do_mock_compare=True):
    if not config.API_KEY:
        raise SystemExit("需要 .env 中的 API_KEY 才能跑真实链路评测")
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    records, traces = [], []
    started = time.time()
    for i, case in enumerate(cases, 1):
        rec, trace = evaluate_case(case)
        records.append(rec)
        traces.append(trace)
        print(
            f"[{i:02d}/{len(cases)}] {'OK  ' if rec['all_pass'] else 'MISS'} {case['id']:<22} "
            f"工具={rec['agent_tools']} 依赖={sum(d['ok'] for d in rec['dependencies'])}/{len(rec['dependencies'])} "
            f"fallbacks={rec['fallbacks']}"
        )
        if not rec["all_pass"]:
            for d in rec["dependencies"]:
                if not d["ok"]:
                    print(f"  依赖失败: {d['dep']} actual={d.get('actual')!r} expected={d.get('expected')!r}")

    # 同一条裸提示下，规则 mock 链与真实 LLM 的参数契约对照
    mock_comparison = None
    if do_mock_compare:
        base = cases[0]
        rec, trace = evaluate_case(base, llm_client=MultiStepMockLLM(chain_script()))
        mock_comparison = {
            "question": base["question"],
            "mock": {
                "tools": rec["agent_tools"],
                "remember_arguments": trace[1]["arguments"],
                "memory": rec["memory"],
                "all_pass": rec["all_pass"],
            },
            "live": {
                "tools": records[0]["agent_tools"],
                "remember_arguments": traces[0][1]["arguments"] if len(traces[0]) > 1 else {},
                "memory": records[0]["memory"],
                "all_pass": records[0]["all_pass"],
            },
        }

    summary = summarize(records)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "live-deepseek-function-calling",
        "params": {"model": config.MODEL, "max_steps": "按 case 设定"},
        "note": (
            "Day30 算→记→读数据依赖链。校验器只读 trace 独立核对数据依赖，"
            "不信任最终回答里的自述；自由 key 与严格契约分别评测。"
        ),
        "summary": summary,
        "mock_comparison": mock_comparison,
        "elapsed_seconds": round(time.time() - started, 1),
        "cases": records,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if mock_comparison:
        print("mock vs live 写入参数对照:")
        print("  mock:", mock_comparison["mock"]["remember_arguments"], "->", mock_comparison["mock"]["memory"])
        print("  live:", mock_comparison["live"]["remember_arguments"], "->", mock_comparison["live"]["memory"])
    print(f"报告已写入：{REPORT.relative_to(config.ROOT)}，用时 {report['elapsed_seconds']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="真实 LLM 多步数据依赖链评测")
    parser.add_argument("--no-mock-compare", action="store_true", help="跳过 mock 契约对照")
    args = parser.parse_args()
    main(do_mock_compare=not args.no_mock_compare)
