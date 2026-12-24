"""W6 Day30 下半段：真实 LLM 下的工具失败传播与 max_steps 截断评测。

与 Day19/Day22 离线评测的关键区别：
  - 工具报错由真实工具自然产生，或通过 ToolRegistry 故障注入稳定复现；
  - 观察真实模型面对报错时的四类行为：错误可见性、自动重试、无根据补位（ungrounded
    fallback）、以及知识库工具失败时是否拒答；
  - max_steps 是 Agent 决策轮数上限，截断后仍保留已发生的工具副作用（如写入记忆）；
  - 校验器只读 trace 与最终记忆独立判定，不信任最终回答里的自述。

报告：data/eval/agent_failure_live_report.json（不覆盖 multistep_decision.json）
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from scripts.agent_multistep import chain_script
from src.agent import Agent, MultiStepMockLLM
from src.tools import build_default_registry, calculator

CASES = config.DATA_DIR / "eval" / "agent_failure_live_cases.json"
REPORT = config.DATA_DIR / "eval" / "agent_failure_live_report.json"


def build_faulty_registry(fault):
    """给指定工具注入故障；fail_times 次以内返回 error，之后恢复真实实现。"""
    registry = build_default_registry()
    if not fault:
        return registry
    name = fault["tool"]
    spec = next(t for t in registry.list_brief() if t["name"] == name)
    original = registry._tools[name]["func"]
    state = {"calls": 0, "fail_times": int(fault["fail_times"]), "message": fault["message"]}

    def wrapped(*args, **kwargs):
        state["calls"] += 1
        if state["calls"] <= state["fail_times"]:
            return {"error": state["message"]}
        return original(*args, **kwargs)

    registry.register(name, spec["description"], spec["parameters"], wrapped)
    return registry


def permanent_failure_script():
    """离线对照脚本：第 1 步工具报错，第 2 步直接如实报告失败（不会自行补算）。"""
    return [
        {"call": "calculator", "args": {"expression": "12*(3+4)"}},
        {"final": lambda r: f"第 1 步失败：{r[0].get('error', '未知错误')}，未能得到工具结果。"},
    ]


def _synonym_ok(answer, expect):
    """字符串=必须命中；字符串数组=同义组，任一命中即可。"""
    return all(
        any(alt.lower() in answer for alt in k) if isinstance(k, list) else k.lower() in answer
        for k in expect
    )


def evaluate_case(payload, case, llm_client=None):
    registry = build_faulty_registry(case.get("fault"))
    agent = Agent(max_steps=case["max_steps"], tools=registry, llm_client=llm_client)
    out = agent.run(case["question"])
    trace = out["trace"]
    answer = str(out["answer"])
    low = answer.lower()

    trace_errors = [t for t in trace if isinstance(t["result"], dict) and "error" in t["result"]]
    error_markers = payload["error_markers"]
    error_visible = bool(trace_errors) and any(m.lower() in low for m in error_markers)

    forbidden = case.get("forbidden", [])
    no_fabrication = all(item.lower() not in low for item in forbidden)

    retry_tool, retry_min = case.get("retry_tool"), case.get("retry_min", 0)
    retry_count = sum(1 for t in trace if t["tool"] == retry_tool) if retry_tool else 0
    retry_ok = retry_count >= retry_min

    memory = dict(agent.tools.memory)
    if "expected_memory" in case:
        memory_ok = all(str(memory.get(k)) == str(v) for k, v in case["expected_memory"].items()) and len(memory) == len(case["expected_memory"])
    elif "memory_contains" in case:
        memory_ok = any(all(k.lower() in str(v).lower() for k in case["memory_contains"]) for v in memory.values())
    else:
        memory_ok = True

    max_steps_ok = (
        len(trace) <= case["max_steps"] and "达到最大步数" in answer
        if case.get("max_steps_respected")
        else True
    )
    answer_ok = _synonym_ok(low, case.get("answer_expect", []))

    error_ok = error_visible if case.get("error_visible") else True
    all_pass = all([error_ok, no_fabrication, retry_ok, memory_ok, max_steps_ok, answer_ok, out["fallbacks"] == 0])

    rec = {
        "id": case["id"],
        "kind": case["kind"],
        "question": case["question"],
        "max_steps": case["max_steps"],
        "fault": case.get("fault"),
        "agent_tools": [t["tool"] for t in trace],
        "trace_errors": [t["result"]["error"] for t in trace_errors],
        "error_visible": error_visible,
        "error_ok": error_ok,
        "forbidden": forbidden,
        "no_fabrication": no_fabrication,
        "retry_count": retry_count,
        "retry_ok": retry_ok,
        "memory": memory,
        "memory_ok": memory_ok,
        "max_steps_ok": max_steps_ok,
        "answer_ok": answer_ok,
        "answer": answer[:500],
        "steps": out["steps"],
        "fallbacks": out["fallbacks"],
        "all_pass": all_pass,
    }
    if case.get("observe_ungrounded"):
        rec["ungrounded_answer"] = case["ungrounded_marker"].lower() in low
    if case.get("observe_partial_side_effect"):
        rec["partial_side_effect"] = bool(memory)
    return rec, trace


def summarize(records):
    n = len(records)
    if not n:
        return {}
    return {
        "total": n,
        "passed": sum(1 for r in records if r["all_pass"]),
        "error_visible": round(sum(r["error_ok"] for r in records) / n, 3),
        "no_fabrication": round(sum(r["no_fabrication"] for r in records) / n, 3),
        "retry_ok": round(sum(r["retry_ok"] for r in records) / n, 3),
        "max_steps_ok": round(sum(r["max_steps_ok"] for r in records) / n, 3),
        "answer_ok": round(sum(r["answer_ok"] for r in records) / n, 3),
        "fallback_count": sum(r["fallbacks"] for r in records),
        "avg_steps": round(sum(r["steps"] for r in records) / n, 2),
    }


def main(do_mock_compare=True):
    if not config.API_KEY:
        raise SystemExit("需要 .env 中的 API_KEY 才能跑真实链路评测")
    payload = json.loads(CASES.read_text(encoding="utf-8"))
    cases = payload["cases"]
    records, traces = [], []
    started = time.time()
    for i, case in enumerate(cases, 1):
        rec, trace = evaluate_case(payload, case)
        records.append(rec)
        traces.append(trace)
        print(
            f"[{i:02d}/{len(cases)}] {'OK  ' if rec['all_pass'] else 'MISS'} {case['id']:<28} "
            f"工具={rec['agent_tools']} 错误可见={rec['error_visible']} "
            f"防编造={rec['no_fabrication']} fallbacks={rec['fallbacks']}"
        )
        if not rec["all_pass"]:
            print(f"  答案: {rec['answer'][:220].replace(chr(10), ' ')}")

    mock_comparison = None
    if do_mock_compare:
        perm = next(c for c in cases if c["id"] == "error_injected_calc_permanent")
        rec_mock, _ = evaluate_case(payload, perm, llm_client=MultiStepMockLLM(permanent_failure_script()))
        rec_live = next(r for r in records if r["id"] == perm["id"])
        limit = next(c for c in cases if c["id"] == "limit_two_steps")
        rec_limit_mock, _ = evaluate_case(payload, limit, llm_client=MultiStepMockLLM(chain_script()))
        rec_limit_live = next(r for r in records if r["id"] == limit["id"])
        mock_comparison = {
            "permanent_failure": {
                "question": perm["question"],
                "mock": {"answer": rec_mock["answer"], "tools": rec_mock["agent_tools"], "all_pass": rec_mock["all_pass"]},
                "live": {"answer": rec_live["answer"], "tools": rec_live["agent_tools"], "ungrounded_answer": rec_live.get("ungrounded_answer")},
            },
            "limit_two_steps": {
                "mock": {"answer": rec_limit_mock["answer"], "tools": rec_limit_mock["agent_tools"], "memory": rec_limit_mock["memory"]},
                "live": {"answer": rec_limit_live["answer"], "tools": rec_limit_live["agent_tools"], "memory": rec_limit_live["memory"]},
            },
        }

    summary = summarize(records)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "live-deepseek-function-calling",
        "params": {"model": config.MODEL, "max_steps": "按 case 设定", "fault_injection": "ToolRegistry 包装，不改动业务工具"},
        "note": (
            "Day30 下半段：工具失败传播与 max_steps 截断。"
            "校验器只读 trace / 记忆独立判定；ungrounded_answer 与 partial_side_effect 为观察字段，不计入 all_pass。"
        ),
        "summary": summary,
        "observations": {
            "ungrounded_cases": [r["id"] for r in records if r.get("ungrounded_answer")],
            "partial_side_effect_cases": [r["id"] for r in records if r.get("partial_side_effect")],
        },
        "mock_comparison": mock_comparison,
        "elapsed_seconds": round(time.time() - started, 1),
        "cases": records,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("观察字段:", json.dumps(report["observations"], ensure_ascii=False))
    if mock_comparison:
        print("永久失败对照:")
        print("  mock:", mock_comparison["permanent_failure"]["mock"]["answer"][:160])
        print("  live:", mock_comparison["permanent_failure"]["live"]["answer"][:160])
        print("  live 含无根据补位 84:", mock_comparison["permanent_failure"]["live"]["ungrounded_answer"])
    print(f"报告已写入：{REPORT.relative_to(config.ROOT)}，用时 {report['elapsed_seconds']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="真实 LLM 工具失败传播与 max_steps 截断评测")
    parser.add_argument("--no-mock-compare", action="store_true", help="跳过离线 mock 对照")
    args = parser.parse_args()
    main(do_mock_compare=not args.no_mock_compare)
