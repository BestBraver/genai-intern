"""对比固定工作流 RAG 与 Agent 自主检索决策，并输出评测汇总。"""
import json
import sys
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src.agent import Agent, RuleBasedMockLLM
from src.rag import ask

CASES_PATH = ROOT / "data" / "eval" / "agent_cases.json"
OUTPUT = ROOT / "data" / "eval" / "agent_decision.json"


def load_cases():
    payload = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    return payload["cases"]


def main():
    cases = load_cases()
    records = []

    # 对比脚本必须离线可跑：禁用外部 API，避免校园网连接失败干扰结果。
    with mock.patch.object(config, "API_KEY", ""), \
         mock.patch.object(config, "EMBED_KEY", ""), \
         mock.patch.object(config, "EMBED_MODEL", ""), \
         mock.patch.object(config, "LOCAL_EMBED_MODE", "char"):

        for case in cases:
            rag_result = ask(case["question"])

            agent = Agent(llm_client=RuleBasedMockLLM())
            agent_result = agent.run(case["question"])
            tools = [item["tool"] for item in agent_result["trace"]]
            searched = "knowledge_search" in tools

            search_correct = searched == case["need_search"]
            if not search_correct and searched:
                error_type = "false_positive（不该检索却检索）"
            elif not search_correct:
                error_type = "false_negative（该检索却没检索）"
            else:
                error_type = ""

            expected = set(case.get("expected_tools") or [])
            tool_correct = set(tools) == expected
            answer = str(agent_result["answer"])
            keywords = case.get("answer_expect") or []
            answer_correct = any(k in answer for k in keywords)

            record = {
                "id": case["id"],
                "kind": case["kind"],
                "question": case["question"],
                "expect_search": case["need_search"],
                "rag_context_count": len(rag_result["contexts"]),
                "agent_tools": tools,
                "agent_searched": searched,
                "agent_answer": answer,
                "search_correct": search_correct,
                "tool_correct": tool_correct,
                "answer_correct": answer_correct,
                "error_type": error_type,
            }
            records.append(record)

            flag = "OK" if search_correct else error_type.split("（")[0]
            print(f"[{flag:>14}] {case['id']:<22} 工具={tools or '无'}")

    total = len(records)
    search_ok = sum(1 for item in records if item["search_correct"])
    tool_ok = sum(1 for item in records if item["tool_correct"])
    answer_ok = sum(1 for item in records if item["answer_correct"])
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "offline-mock",
        "note": (
            "Agent 与工作流的差别：谁决定下一步。普通 RAG 永远检索；Agent 按问题决定是否检索。"
            "三类指标：检索决策（是否调用 knowledge_search）、工具选择（工具集合完全一致）、"
            "答案正确（回答含预期关键词）。"
        ),
        "cases": records,
        "summary": {
            "total": total,
            "search_correct": search_ok,
            "search_accuracy": round(search_ok / total, 3) if total else 0,
            "tool_correct": tool_ok,
            "tool_accuracy": round(tool_ok / total, 3) if total else 0,
            "answer_correct": answer_ok,
            "answer_accuracy": round(answer_ok / total, 3) if total else 0,
            "false_positive": sum(1 for item in records if item["error_type"].startswith("false_positive")),
            "false_negative": sum(1 for item in records if item["error_type"].startswith("false_negative")),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n汇总：")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"决策记录已写入：{OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
