import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import Agent, RuleBasedMockLLM


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行最小 Agent（工具调用版）")
    parser.add_argument("question", nargs="+", help="问题")
    parser.add_argument("--max-steps", type=int, default=5, help="最多工具调用轮数")
    parser.add_argument("--mock", action="store_true", help="强制使用规则 mock，方便离线演示")
    args = parser.parse_args()

    client = RuleBasedMockLLM() if args.mock else None
    result = Agent(llm_client=client, max_steps=args.max_steps).run(" ".join(args.question))

    print("回答：", result["answer"])
    if result["trace"]:
        print("\n工具调用轨迹：")
        for item in result["trace"]:
            print(
                f"  第 {item['step']} 步 | {item['tool']} "
                f"| 参数 {json.dumps(item['arguments'], ensure_ascii=False)} "
                f"| 结果 {json.dumps(item['result'], ensure_ascii=False)}"
            )
