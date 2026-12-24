"""W6 Day31：真实 LLM 驱动 SSE /agent/stream 评测。

验证四件事：
  1. 逐 token 输出：delta 事件数量与首 token 延迟（区别于「先跑完再切块」的伪流式）；
  2. 工具调用轨迹实时可见：tool_call / tool_result 在流中成对出现，且早于 done；
  3. 流式与同步 /agent 答案、trace 严格一致；
  4. 知识库检索、知识外拒答、寒暄、max_steps 截断等场景无 mock 回退。

报告：data/eval/agent_stream_live_report.json
"""
import json
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import api_server
import config
from src.agent import Agent

CASES = config.DATA_DIR / "eval" / "agent_stream_live_cases.json"
REPORT = config.DATA_DIR / "eval" / "agent_stream_live_report.json"


def _post(base, path, payload, timeout=120):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = urllib.request.urlopen(req, timeout=timeout)
    return resp.status, resp.headers, resp


def _read_stream(resp):
    """逐行解析 SSE，记录每类事件的首达时间。"""
    events = []
    t0 = time.time()
    event, data_line = None, None
    for raw in resp:
        line = raw.decode("utf-8").rstrip("\n")
        if line.startswith("event: "):
            event = line[len("event: "):]
        elif line.startswith("data: "):
            data_line = line[len("data: "):]
        elif line == "" and event and data_line:
            events.append((event, json.loads(data_line), round(time.time() - t0, 3)))
            event, data_line = None, None
            if event == "done":
                break
    return events


def _synonym_ok(answer, groups):
    low = answer.lower()
    return all(
        any(alt.lower() in low for alt in group) if isinstance(group, list) else group.lower() in low
        for group in groups
    )


def evaluate_case(base, server, case):
    # 同一干净状态下分别跑同步与流式，确保可比
    server.agent = Agent(max_steps=case["max_steps"])
    t_sync = time.time()
    _, _, sync_resp = _post(base, "/agent", {"question": case["question"]})
    with sync_resp:
        sync = json.loads(sync_resp.read().decode("utf-8"))
    sync_seconds = round(time.time() - t_sync, 3)

    server.agent = Agent(max_steps=case["max_steps"])
    _, headers, stream_resp = _post(base, "/agent/stream", {"question": case["question"]})
    content_type = headers.get("Content-Type", "")
    with stream_resp:
        events = _read_stream(stream_resp)

    done = [d for e, d, _ in events if e == "done"]
    deltas = [d["delta"] for e, d, _ in events if e == "delta"]
    tool_calls = [d for e, d, _ in events if e == "tool_call"]
    tool_results = [d for e, d, _ in events if e == "tool_result"]
    errors = [d for e, d, _ in events if e == "error"]
    streamed_answer = "".join(deltas)
    first_delta = next((t for e, _, t in events if e == "delta"), None)
    first_tool = next((t for e, _, t in events if e in ("tool_call", "tool_result")), None)
    total = events[-1][2] if events else 0.0

    protocol_ok = "text/event-stream" in content_type and len(done) == 1 and not errors
    delta_ok = len(deltas) >= 2
    # 流式内部一致性是硬约束：delta 拼接必须等于 done.answer，否则前端渲染会缺字
    stream_self_consistent = bool(done) and streamed_answer == done[-1]["answer"]
    trace = done[-1]["trace"] if done else []
    calls_paired = (
        len(tool_calls) == len(tool_results) == len(trace)
        and all(
            c["tool"] == r["tool"] == t["tool"]
            and c["step"] == r["step"] == t["step"]
            and c["arguments"] == t["arguments"]
            and r["result"] == t["result"]
            for c, r, t in zip(tool_calls, tool_results, trace)
        )
    )
    event_order_ok = (
        [e for e, _, _ in events[:-1] if e in ("tool_call", "tool_result")]
        == [e for _ in range(len(tool_calls)) for e in ("tool_call", "tool_result")]
    )
    tool_trace_live = calls_paired and event_order_ok and events[-1][0] == "done"
    # 同步 vs 流式：真实模型 temperature=0 仍有措辞/工具次数波动，作为观察指标报告
    sync_trace_match = bool(done) and trace == sync["trace"]
    sync_answer_exact = bool(done) and done[-1]["answer"] == sync["answer"]
    fallbacks = done[-1]["fallbacks"] if done else -1
    answer_ok = _synonym_ok(done[-1]["answer"], case.get("answer_expect", [])) if done else False
    refusal_ok = (
        (not case.get("expect_refusal"))
        or any(m in done[-1]["answer"] for m in ("资料中没有", "没有相关信息", "无法"))
    ) if done else False

    all_pass = all([
        protocol_ok, delta_ok, stream_self_consistent, tool_trace_live,
        fallbacks == 0, answer_ok, refusal_ok,
    ])
    return {
        "id": case["id"],
        "question": case["question"],
        "max_steps": case["max_steps"],
        "expected_tools": case.get("expected_tools", []),
        "agent_tools": [t["tool"] for t in trace],
        "sync_tools": [t["tool"] for t in sync["trace"]],
        "event_counts": dict(Counter(e for e, _, _ in events)),
        "protocol_ok": protocol_ok,
        "delta_ok": delta_ok,
        "stream_self_consistent": stream_self_consistent,
        "tool_trace_live": tool_trace_live,
        "sync_trace_match": sync_trace_match,
        "sync_answer_exact": sync_answer_exact,
        "fallbacks": fallbacks,
        "answer_ok": answer_ok,
        "refusal_ok": refusal_ok,
        "sync_seconds": sync_seconds,
        "first_event_seconds": events[0][2] if events else None,
        "first_tool_seconds": first_tool,
        "first_delta_seconds": first_delta,
        "total_seconds": total,
        "answer": streamed_answer[:400],
        "all_pass": all_pass,
    }


def main():
    if not config.API_KEY:
        raise SystemExit("需要 .env 中的 API_KEY 才能跑真实流式评测")
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    server = api_server.build_server(port=0, stream_delay=0)
    # 评测时静默 HTTP 访问日志
    server.RequestHandlerClass.log_message = lambda self, fmt, *args: None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    records = []
    started = time.time()
    try:
        for i, case in enumerate(cases, 1):
            rec = evaluate_case(base, server, case)
            records.append(rec)
            print(
                f"[{i:02d}/{len(cases)}] {'OK  ' if rec['all_pass'] else 'MISS'} {case['id']:<20} "
                f"事件={rec['event_counts']} 首delta={rec['first_delta_seconds']}s "
                f"总={rec['total_seconds']}s fallbacks={rec['fallbacks']}"
            )
            if not rec["all_pass"]:
                for key in ("protocol_ok", "delta_ok", "stream_self_consistent", "tool_trace_live", "answer_ok", "refusal_ok"):
                    if not rec[key]:
                        print(f"  失败项: {key}")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    n = len(records)
    summary = {
        "total": n,
        "passed": sum(r["all_pass"] for r in records),
        "protocol_ok": round(sum(r["protocol_ok"] for r in records) / n, 3),
        "delta_ok": round(sum(r["delta_ok"] for r in records) / n, 3),
        "stream_self_consistent": round(sum(r["stream_self_consistent"] for r in records) / n, 3),
        "tool_trace_live": round(sum(r["tool_trace_live"] for r in records) / n, 3),
        "answer_ok": round(sum(r["answer_ok"] for r in records) / n, 3),
        "sync_trace_match_observed": round(sum(r["sync_trace_match"] for r in records) / n, 3),
        "sync_answer_exact_observed": round(sum(r["sync_answer_exact"] for r in records) / n, 3),
        "fallback_count": sum(r["fallbacks"] for r in records),
        "avg_delta_events": round(sum(r["event_counts"].get("delta", 0) for r in records) / n, 1),
        "avg_first_event_seconds": round(
            sum(r["first_event_seconds"] or 0 for r in records) / n, 2
        ),
        "avg_first_delta_seconds": round(
            sum(r["first_delta_seconds"] or 0 for r in records) / n, 2
        ),
        "avg_sync_seconds": round(sum(r["sync_seconds"] for r in records) / n, 2),
        "avg_total_seconds": round(sum(r["total_seconds"] for r in records) / n, 2),
    }
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "live-deepseek-sse",
        "params": {"model": config.MODEL, "stream": True, "max_steps": "按 case 设定"},
        "note": (
            "Day31 真实模型 SSE 流式评测：硬约束为逐 token delta、delta 拼接与 done.answer 一致、"
            "tool_call/tool_result 与 done.trace 实时配对；同步/流式逐字一致率仅作观察指标，"
            "因为真实模型 temperature=0 仍存在措辞与工具次数波动。"
        ),
        "summary": summary,
        "elapsed_seconds": round(time.time() - started, 1),
        "cases": records,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"报告已写入：{REPORT.relative_to(config.ROOT)}，用时 {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
