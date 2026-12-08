"""Day 19 演示：Agent 连续调用多个工具，前一步结果作为后一步参数。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import Agent, MultiStepMockLLM

QUESTION = "先算 12*(3+4)，把结果记下来，再读回来确认"


def chain_script():
    """正常链路：算 → 记 → 读，每一步参数都来自上一步结果。"""
    return [
        {"call": "calculator", "args": {"expression": "12*(3+4)"}},
        {
            "call": "remember",
            "args": lambda r: {"key": "last_result", "value": str(r[0]["result"])},
        },
        {"call": "recall", "args": lambda r: {"key": r[1]["key"]}},
        {
            "final": lambda r: (
                f"计算结果 {r[0]['result']} 已存入 last_result，"
                f"回读确认 {r[2]['value']}。"
            )
        },
    ]


def error_script():
    """失败链路：第 2 步故意漏传参数，观察 error 如何向后传播。"""
    return [
        {"call": "calculator", "args": {"expression": "12*(3+4)"}},
        {"call": "remember", "args": {"wrong_key": "x"}},  # 缺 value → 工具返回 error
        {
            "final": lambda r: (
                f"第 2 步失败：{r[1].get('error', '未知错误')}；"
                f"但第 1 步结果 {r[0]['result']} 仍然有效。"
            )
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="演示多步工具调用与失败点")
    parser.add_argument(
        "--scenario",
        choices=["chain", "error", "limit"],
        default="chain",
        help="chain=正常数据依赖链；error=工具失败传播；limit=最大步数截断",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖最大步数")
    args = parser.parse_args()

    script = error_script() if args.scenario == "error" else chain_script()
    max_steps = args.max_steps or (2 if args.scenario == "limit" else 5)

    agent = Agent(llm_client=MultiStepMockLLM(script), max_steps=max_steps)
    result = agent.run(QUESTION)

    print(f"场景：{args.scenario} | max_steps={max_steps}")
    print(f"问题：{QUESTION}")
    print(f"回答：{result['answer']}")
    print("\n工具调用轨迹（注意每一步参数来自上一步结果）：")
    for item in result["trace"]:
        print(
            f"  第 {item['step']} 步 | {item['tool']} "
            f"| 参数 {json.dumps(item['arguments'], ensure_ascii=False)} "
            f"| 结果 {json.dumps(item['result'], ensure_ascii=False)}"
        )
    print(f"\n共 {len(result['trace'])} 次工具调用。")


if __name__ == "__main__":
    main()
