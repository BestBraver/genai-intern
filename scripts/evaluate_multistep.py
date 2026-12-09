"""Day 22 CLI：运行多步工具调用评测并写入结果文件。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate_multistep import DEFAULT_CASES, DEFAULT_OUTPUT, run, write_payload


def _status(item):
    """任一适用指标不通过就标 FAIL，避免单一准确率掩盖失败点。"""
    checks = [item["tool_order_correct"], item["answer_correct"]]
    checks.extend(
        value
        for value in (
            item["data_dependency_correct"],
            item["memory_correct"],
            item["error_visible"],
            item["max_steps_respected"],
        )
        if value is not None
    )
    return "OK" if all(checks) else "FAIL"


def main():
    parser = argparse.ArgumentParser(description="运行多步工具调用评测")
    parser.add_argument("--cases", default=str(DEFAULT_CASES), help="评测集路径")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="结果输出路径")
    args = parser.parse_args()

    payload = run(args.cases)
    output = write_payload(payload, args.output)

    for item in payload["cases"]:
        print(
            f"[{_status(item):>4}] {item['id']:<30} "
            f"工具={item['actual_tools'] or '无'}"
        )
        print(f"       回答：{item['answer']}")

    print("\n汇总：")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    try:
        location = output.relative_to(ROOT)
    except ValueError:
        location = output
    print(f"评测记录已写入：{location}")


if __name__ == "__main__":
    main()
