"""交互式多轮 Agent 演示：记忆和对话历史在同一个 Agent 实例里持续存在。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import Agent, RuleBasedMockLLM


def main():
    parser = argparse.ArgumentParser(description="多轮 Agent 对话")
    parser.add_argument("--mock", action="store_true", help="强制使用规则 mock，方便离线演示")
    parser.add_argument("--history-limit", type=int, default=3, help="保留最近几轮对话")
    args = parser.parse_args()

    client = RuleBasedMockLLM() if args.mock else None
    agent = Agent(llm_client=client, history_limit=args.history_limit)

    print("输入问题开始对话。")
    print("命令：exit 退出 / /memory 查看记忆 / /history 查看轮数 / /clear 清空状态")

    while True:
        try:
            question = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("再见。")
            break
        if question == "/memory":
            print("记忆：", json.dumps(agent.tools.memory, ensure_ascii=False))
            continue
        if question == "/history":
            print("对话轮数：", len(agent.history) // 2)
            continue
        if question == "/clear":
            agent.clear()
            print("已清空历史、记忆和调用轨迹。")
            continue

        result = agent.run(question)
        print("Agent>", result["answer"])
        for item in result["trace"]:
            print(
                f"  [tool] {item['tool']} "
                f"{json.dumps(item['arguments'], ensure_ascii=False)} "
                f"-> {json.dumps(item['result'], ensure_ascii=False)}"
            )


if __name__ == "__main__":
    main()
