"""最小 Agent 循环：工具调用 → 结果回填 → 最终回答。"""
import json
import re

import config
from . import llm
from .tools import build_default_registry

AGENT_SYSTEM_PROMPT = """你是一个可以使用工具的助手。

可用工具：
__TOOLS__

输出规则：
1. 如果要调用工具，只输出一个 JSON：{"tool": "工具名", "arguments": {...}}
2. 如果已经可以回答，只输出一个 JSON：{"final": "最终回答"}
3. 不要输出 JSON 以外的解释文字。
4. 工具结果不够时，可以再调用一次工具；足够时直接给 final。

当前短期记忆（key-value）：
__MEMORY__

注意：对话历史会单独作为消息传入；工具调用轨迹只用于调试，不要输出。
"""


def _parse_json(text):
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            return None
    return None


def _tool_call(name, arguments):
    return {
        "role": "assistant",
        "content": json.dumps({"tool": name, "arguments": arguments}, ensure_ascii=False),
    }


def _extract_memory(messages):
    """从 system prompt 中取出当前短期记忆，供规则 mock 回答回查问题。"""
    system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    marker = "当前短期记忆（key-value）："
    if marker not in system:
        return {}
    parsed = _parse_json(system.split(marker, 1)[1].strip())
    return parsed if isinstance(parsed, dict) else {}


class RuleBasedMockLLM:
    """无 API_KEY 时的确定性 mock，只用来演示工具调用协议。"""

    def __call__(self, messages, tools=None, temperature=0):
        user_messages = [m.get("content", "") for m in messages if m.get("role") == "user"]
        last = user_messages[-1] if user_messages else ""

        if "工具" in last and "结果" in last:
            starts = [pos for pos in (last.find("{"), last.find("[")) if pos != -1]
            ends = [pos for pos in (last.rfind("}"), last.rfind("]")) if pos != -1]
            start = min(starts) if starts else -1
            end = max(ends) if ends else -1
            result = _parse_json(last[start:end + 1]) if start != -1 and end > start else None
            if isinstance(result, dict) and "result" in result:
                final = f"计算结果是 {result['result']}。"
            elif isinstance(result, dict) and "now" in result:
                final = f"当前时间是 {result['now']}。"
            elif isinstance(result, dict) and result.get("status") == "ok":
                final = f"已记住：{result.get('key')} = {result.get('value')}。"
            elif isinstance(result, list) and result:
                sources = [
                    str(item.get("source", ""))
                    for item in result[:2]
                    if isinstance(item, dict)
                ]
                final = f"我在知识库中找到 {len(result)} 条相关资料：" + "、".join(sources) + "。"
            else:
                final = "工具已返回结果：" + json.dumps(result, ensure_ascii=False)[:200]
            return {
                "role": "assistant",
                "content": json.dumps({"final": final}, ensure_ascii=False),
            }

        if "记住" in last:
            match = re.search(r"记住(.+?)是(.+)", last)
            if match:
                return _tool_call(
                    "remember",
                    {
                        "key": match.group(1).strip(),
                        "value": match.group(2).strip("。！？ "),
                    },
                )

        memory = _extract_memory(messages)
        match = re.search(r"(?:我的)?(.+?)(?:是什么来着|是什么|呢)(?:？?)$", last)
        if match and not any(word in last for word in ["工具", "结果", "计算", "几点", "时间", "日期"]):
            key = re.sub(r"^(请问|告诉我|说说|说一下)", "", match.group(1)).strip("？? 。，, ")
            if key in memory:
                return {
                    "role": "assistant",
                    "content": json.dumps(
                        {"final": f"你之前告诉我：{key} 是 {memory[key]}。"},
                        ensure_ascii=False,
                    ),
                }

        if "几点" in last or "时间" in last or "日期" in last:
            return _tool_call("current_time", {})

        expr_match = re.search(r"[\d\s\+\-\*\/\(\)\.]+", last)
        if expr_match and any(op in last for op in ["+", "-", "*", "/", "计算", "算"]):
            expression = expr_match.group().strip()
            if re.search(r"\d", expression):
                return _tool_call("calculator", {"expression": expression})

        # 知识库意图关键词表。注意：关键词命中只是"可能需要检索"的粗略信号，
        # 观点题里出现 RAG 也会被误触发（评测集里的 opinion_rag 就是这个反例）。
        knowledge_keywords = [
            "知识库", "RAG", "overlap", "function calling", "函数调用",
            "向量", "embedding", "chunk", "切分",
        ]
        if any(keyword in last for keyword in knowledge_keywords):
            return _tool_call("knowledge_search", {"query": last, "top_k": 3})

        return {
            "role": "assistant",
            "content": json.dumps(
                {"final": f"[mock 回答] 我理解你的问题是：{last}"},
                ensure_ascii=False,
            ),
        }


class Agent:
    def __init__(self, tools=None, llm_client=None, max_steps=5, history_limit=6):
        self.tools = tools or build_default_registry()
        self.llm_client = llm_client
        self.max_steps = max_steps
        self.history_limit = history_limit
        self.history = []
        self.trace = []

    def _memory_summary(self):
        text = json.dumps(self.tools.memory, ensure_ascii=False)
        return text if len(text) <= 800 else text[:800] + "...(已截断)"

    def _system_message(self):
        content = (
            AGENT_SYSTEM_PROMPT
            .replace("__TOOLS__", json.dumps(self.tools.list_brief(), ensure_ascii=False, indent=2))
            .replace("__MEMORY__", self._memory_summary())
        )
        return {"role": "system", "content": content}

    def state_summary(self):
        """给交互式脚本看的三层状态摘要。"""
        return {
            "history_turns": len(self.history) // 2,
            "memory": dict(self.tools.memory),
            "last_trace": list(self.trace),
        }

    def clear(self):
        self.history = []
        self.trace = []
        self.tools.memory.clear()

    def _call_llm(self, messages):
        tools = self.tools.list_schemas()
        if self.llm_client is not None:
            return self.llm_client(messages, tools=tools, temperature=0)
        if not config.API_KEY:
            return RuleBasedMockLLM()(messages, tools=tools, temperature=0)
        try:
            return llm.chat(messages, tools=tools, temperature=0)
        except RuntimeError as exc:
            # 网络不通时仍然能离线演示 Agent 循环。
            print(f"[warn] LLM API failed, fallback to rule mock: {exc}")
            return RuleBasedMockLLM()(messages, tools=tools, temperature=0)

    def _remember_turn(self, question, answer):
        self.history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": str(answer)[:1000]},
            ]
        )
        if len(self.history) > self.history_limit * 2:
            self.history = self.history[-self.history_limit * 2:]

    def run(self, question):
        self.trace = []
        messages = [self._system_message()]
        messages.extend(self.history)
        messages.append({"role": "user", "content": question})

        for step in range(1, self.max_steps + 1):
            message = self._call_llm(messages)

            # 原生 function calling：模型返回 tool_calls
            for call in message.get("tool_calls") or []:
                function = call.get("function", {})
                name = function.get("name", "")
                arguments = _parse_json(function.get("arguments", "{}")) or {}
                result = self.tools.call(name, arguments)
                messages.append(message)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", f"call_{step}"),
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                self.trace.append({"step": step, "tool": name, "arguments": arguments, "result": result})

            if message.get("tool_calls"):
                continue

            # 兼容模式：模型用 JSON 文本表达工具调用或最终回答
            parsed = _parse_json(message.get("content", ""))
            if isinstance(parsed, dict) and "tool" in parsed:
                name = parsed["tool"]
                arguments = parsed.get("arguments") or {}
                result = self.tools.call(name, arguments)
                messages.append({"role": "assistant", "content": message.get("content", "")})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"工具 {name} 的结果：{json.dumps(result, ensure_ascii=False)}。"
                            f"请基于结果回答用户问题：{question}"
                        ),
                    }
                )
                self.trace.append({"step": step, "tool": name, "arguments": arguments, "result": result})
                continue

            final = parsed.get("final") if isinstance(parsed, dict) and "final" in parsed else message.get("content", "")
            self._remember_turn(question, final)
            return {"answer": final, "trace": list(self.trace)}

        answer = "达到最大步数，仍未生成最终答案。"
        self._remember_turn(question, answer)
        return {"answer": answer, "trace": list(self.trace)}
