"""Day 22：多步工具调用评测。

把 Day 19 演示脚本里的断言沉淀成可复现评测集，而不是只靠肉眼看 demo 输出。
评测集用声明式占位符描述「下一步参数来自哪一步结果」，runner 负责解析成
MultiStepMockLLM 可执行的脚本，并从 trace 里独立校验数据依赖。
"""
import json
from datetime import datetime
from pathlib import Path

from .agent import Agent, MultiStepMockLLM

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "data" / "eval" / "agent_multistep_cases.json"
DEFAULT_OUTPUT = ROOT / "data" / "eval" / "multistep_decision.json"


def load_cases(path=None):
    """读取多步评测集。"""
    path = path or DEFAULT_CASES
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["cases"]


def _get_path(value, path):
    """从 dict / list 结果里按点分隔路径取值；path 为空时返回原值。"""
    if not path:
        return value
    current = value
    for part in path.split("."):
        if isinstance(current, dict):
            current = current[part]
        elif isinstance(current, (list, tuple)) and part.isdigit():
            current = current[int(part)]
        else:
            raise KeyError(f"无法从结果中读取路径：{path}")
    return current


def resolve(spec, results):
    """解析 JSON 里的声明式占位符。

    支持三种写法：
      - {"from_result": 0, "path": "result"}：取第 0 步结果里的 result 字段
      - {"from_result": 0, "as_string": true}：取第 0 步结果并转成字符串
      - {"template": "...", "fields": {...}}：把占位符填进模板字符串
    """
    if isinstance(spec, dict) and "from_result" in spec:
        value = _get_path(results[spec["from_result"]], spec.get("path", ""))
        return str(value) if spec.get("as_string") else value
    if isinstance(spec, dict) and "template" in spec:
        fields = {
            key: resolve(value, results)
            for key, value in spec.get("fields", {}).items()
        }
        return spec["template"].format(**fields)
    if isinstance(spec, list):
        return [resolve(item, results) for item in spec]
    if isinstance(spec, dict):
        return {key: resolve(value, results) for key, value in spec.items()}
    return spec


def build_script(case):
    """把声明式脚本转成 MultiStepMockLLM 可执行的脚本。

    用默认参数绑定当前 spec，避免 lambda 闭包在循环里全部指向最后一步。
    """
    script = []
    for step in case["script"]:
        if "call" in step:
            args_spec = step.get("args", {})
            script.append({
                "call": step["call"],
                "args": lambda results, spec=args_spec: resolve(spec, results),
            })
        else:
            final_spec = step.get("final", "")
            script.append({
                "final": lambda results, spec=final_spec: resolve(spec, results),
            })
    return script


def _accuracy(correct, total):
    return round(correct / total, 3) if total else 0.0


def evaluate_case(case):
    """跑一个多步用例，并从 trace 独立校验各项指标。"""
    agent = Agent(
        llm_client=MultiStepMockLLM(build_script(case)),
        max_steps=case.get("max_steps", 5),
    )
    result = agent.run(case["question"])
    trace = result["trace"]
    tools = [item["tool"] for item in trace]
    answer = str(result["answer"])

    tool_order_correct = tools == list(case.get("expected_tools") or [])

    # 数据依赖不信任脚本本身，直接从 trace 里核对实际参数是否来自前序结果。
    dependency_checks = []
    for dep in case.get("data_dependencies", []):
        step = dep["step"]
        from_step = dep["from_step"]
        actual = trace[step]["arguments"].get(dep["field"])
        expected = _get_path(trace[from_step]["result"], dep.get("path", ""))
        if dep.get("as_string"):
            expected = str(expected)
        dependency_checks.append({
            "step": step,
            "field": dep["field"],
            "actual": actual,
            "expected": expected,
            "correct": actual == expected,
        })
    dependency_correct = (
        all(item["correct"] for item in dependency_checks)
        if dependency_checks else None
    )

    memory_checks = []
    for key, expected in case.get("expected_memory", {}).items():
        actual = agent.tools.memory.get(key)
        memory_checks.append({
            "key": key,
            "actual": actual,
            "expected": expected,
            "correct": actual == expected,
        })
    memory_correct = (
        all(item["correct"] for item in memory_checks)
        if memory_checks else None
    )

    error_step = case.get("expect_error_at_step")
    if error_step is None:
        error_visible = None
    else:
        error_visible = (
            "error" in trace[error_step]["result"]
            and "失败" in answer
        )

    if case.get("expect_max_steps"):
        max_steps_respected = (
            len(trace) == case["max_steps"]
            and "最大步数" in answer
        )
    else:
        max_steps_respected = None

    keywords = case.get("answer_expect") or []
    answer_correct = any(keyword in answer for keyword in keywords)

    return {
        "id": case["id"],
        "kind": case["kind"],
        "question": case["question"],
        "max_steps": case.get("max_steps", 5),
        "expected_tools": list(case.get("expected_tools") or []),
        "actual_tools": tools,
        "answer": answer,
        "trace": trace,
        "tool_order_correct": tool_order_correct,
        "dependency_checks": dependency_checks,
        "data_dependency_correct": dependency_correct,
        "memory_checks": memory_checks,
        "memory_correct": memory_correct,
        "error_visible": error_visible,
        "max_steps_respected": max_steps_respected,
        "answer_correct": answer_correct,
    }


def run(path=None):
    """运行全部多步用例，返回结果 payload（不写文件，便于测试）。"""
    cases = load_cases(path)
    records = [evaluate_case(case) for case in cases]

    def count(field):
        return sum(1 for item in records if item.get(field) is True)

    def applicable(field):
        return sum(1 for item in records if item.get(field) is not None)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "offline-mock",
        "note": (
            "多步工具调用评测：把演示脚本里的断言沉淀成可复现评测集。"
            "指标分别看工具顺序、数据依赖、短期记忆、错误可见性、步数上限与答案关键词，"
            "避免用单一准确率掩盖失败点。"
        ),
        "cases": records,
        "summary": {
            "total": len(records),
            "tool_order_correct": count("tool_order_correct"),
            "tool_order_accuracy": _accuracy(count("tool_order_correct"), len(records)),
            "dependency_cases": applicable("data_dependency_correct"),
            "data_dependency_correct": count("data_dependency_correct"),
            "data_dependency_accuracy": _accuracy(
                count("data_dependency_correct"),
                applicable("data_dependency_correct"),
            ),
            "memory_cases": applicable("memory_correct"),
            "memory_correct": count("memory_correct"),
            "memory_accuracy": _accuracy(
                count("memory_correct"),
                applicable("memory_correct"),
            ),
            "error_cases": applicable("error_visible"),
            "error_visible": count("error_visible"),
            "error_visibility_accuracy": _accuracy(
                count("error_visible"),
                applicable("error_visible"),
            ),
            "limit_cases": applicable("max_steps_respected"),
            "max_steps_respected": count("max_steps_respected"),
            "max_steps_accuracy": _accuracy(
                count("max_steps_respected"),
                applicable("max_steps_respected"),
            ),
            "answer_correct": count("answer_correct"),
            "answer_accuracy": _accuracy(count("answer_correct"), len(records)),
        },
    }
    return payload


def write_payload(payload, output=None):
    """把评测结果写到 JSON 文件。"""
    output = Path(output or DEFAULT_OUTPUT)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output
