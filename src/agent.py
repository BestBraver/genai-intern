"""最小 Agent 循环：工具调用 → 结果回填 → 最终回答。"""
import json
import re
import time

import config
from . import llm
from .cache import get_default_cache
from .retry import error_metadata
from .tools import build_default_registry

AGENT_SYSTEM_PROMPT = """你是一个可以使用工具的助手。

可用工具：
__TOOLS__

输出规则：
1. 优先使用平台原生 function calling 发起工具调用；只有接口不支持工具调用时，
   才用 JSON 文本协议：{"tool": "工具名", "arguments": {...}} 或 {"final": "最终回答"}，
   且不要输出 JSON 以外的解释文字。
2. 涉及知识库事实（文档、概念、配置、术语）时必须先调用 knowledge_search，
   不要凭模型记忆编造资料内容；回答时只依据工具返回的片段。
3. knowledge_search 返回空列表，或片段明显与问题无关时，明确回答「资料中没有相关信息」，
   不要用低分片段硬凑答案。
4. 寒暄、观点评价、常识判断、算术与时间查询不要调用 knowledge_search。
5. 工具结果不够时可以再调用一次工具；足够时直接给最终回答。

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


def chunk_text(text, size=3):
    """把文本切成小块用于 SSE 推送；拼接后与原文本完全一致。"""
    if size < 1:
        size = 1
    text = str(text)
    return [text[i:i + size] for i in range(0, len(text), size)] or [""]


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


def _tool_results(messages):
    """按回填顺序取出所有工具结果，供多步 mock 决定下一步。

    兼容两种回填格式：
      - 原生 function calling：role=tool 的消息，content 是结果 JSON
      - JSON 文本协议：role=user 的消息，形如「工具 X 的结果：{...}。请基于结果回答...」
    """
    results = []
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role == "tool":
            parsed = _parse_json(content)
            if parsed is not None:
                results.append(parsed)
        elif role == "user":
            match = re.search(r"的结果：(.*?)。请基于结果回答", content, re.S)
            if match:
                parsed = _parse_json(match.group(1))
                if parsed is not None:
                    results.append(parsed)
    return results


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


class MultiStepMockLLM:
    """脚本驱动的多步 mock，用来演示「结果回填 → 下一步决策」。

    真实模型靠读 messages 里的工具结果决定下一步；这里把这个能力写成显式脚本。
    script 的每一项是：
      {"call": "工具名", "args": dict 或 callable(results)}
      {"final": 字符串 或 callable(results)}

    callable 能拿到此前所有工具结果（按发生顺序），因此可以构造**数据依赖链**：
    第 2 步的参数来自第 1 步的结果，第 3 步又依赖第 2 步。步数由已回填的结果数
    决定，和 Agent 的循环天然对齐，不需要 mock 自己维护计数器。
    """

    def __init__(self, script):
        self.script = script

    def __call__(self, messages, tools=None, temperature=0):
        results = _tool_results(messages)
        index = min(len(results), len(self.script) - 1)
        action = self.script[index]

        if "call" in action:
            args = action["args"]
            if callable(args):
                args = args(results)
            return _tool_call(action["call"], args)

        final = action.get("final", "")
        if callable(final):
            final = final(results)
        return {
            "role": "assistant",
            "content": json.dumps({"final": final}, ensure_ascii=False),
        }


class Agent:
    def __init__(self, tools=None, llm_client=None, max_steps=5, history_limit=6, kb_scope=None):
        self.tools = tools or build_default_registry()
        self.llm_client = llm_client
        self.max_steps = max_steps
        self.history_limit = history_limit
        self.kb_scope = config.AGENT_KB_SCOPE if kb_scope is None else kb_scope
        self.history = []
        self.trace = []
        self.errors = []
        self.fallbacks = 0

    def _trace_entry(self, step, tool, arguments, result):
        """工具调用轨迹条目；失败时把 error_class / attempts 提到 trace 顶层便于审计。"""
        entry = {"step": step, "tool": tool, "arguments": arguments, "result": result}
        if isinstance(result, dict) and "error" in result:
            meta = error_metadata()
            meta["error_class"] = result.get("error_class", meta["error_class"])
            meta["attempts"] = result.get("attempts", meta["attempts"])
            entry.update(meta)
            if result.get("status_code") is not None:
                entry["status_code"] = result["status_code"]
        return entry

    @staticmethod
    def _attach_cache_status(entry, cache_status):
        entry["cache_hit"] = bool(cache_status and cache_status.get("hit"))
        if cache_status:
            entry["cache"] = dict(cache_status)
        return entry

    def _memory_summary(self):
        text = json.dumps(self.tools.memory, ensure_ascii=False)
        return text if len(text) <= 800 else text[:800] + "...(已截断)"

    def _system_message(self):
        content = (
            AGENT_SYSTEM_PROMPT
            .replace("__TOOLS__", json.dumps(self.tools.list_brief(), ensure_ascii=False, indent=2))
            .replace("__MEMORY__", self._memory_summary())
        )
        if self.kb_scope:
            content += "\n\n知识库覆盖范围：" + self.kb_scope
        return {"role": "system", "content": content}

    def state_summary(self):
        """给交互式脚本看的三层状态摘要。"""
        return {
            "history_turns": len(self.history) // 2,
            "memory": dict(self.tools.memory),
            "last_trace": list(self.trace),
            "cache": get_default_cache().stats(),
        }

    def clear(self):
        self.history = []
        self.trace = []
        self.errors = []
        self.tools.memory.clear()

    def _stream_llm(self, messages):
        """产出 ('delta', 文本) / ('tool_calls', 列表) / ('mock_message', 消息) / ('error', 信息)。"""
        tools = self.tools.list_schemas()
        if self.llm_client is not None:
            yield ("mock_message", self.llm_client(messages, tools=tools, temperature=0))
            return
        if not config.API_KEY:
            yield ("mock_message", RuleBasedMockLLM()(messages, tools=tools, temperature=0))
            return
        try:
            yield from llm.chat_stream(messages, tools=tools, temperature=0)
        except RuntimeError as exc:
            # 网络不通时仍然能离线演示 Agent 循环；计数供评测识别「假成功」。
            self.fallbacks += 1
            print(f"[warn] LLM API failed, fallback to rule mock: {exc}")
            yield ("error", {"message": str(exc), "fallback": True, **error_metadata(exc)})
            yield ("mock_message", RuleBasedMockLLM()(messages, tools=tools, temperature=0))

    def _emit_answer(self, text, stream_chunk, stream_delay):
        content = "" if text is None else str(text)
        for piece in chunk_text(content, stream_chunk):
            yield {"event": "delta", "data": {"delta": piece}}
            if stream_delay:
                time.sleep(stream_delay)

    def _execute_tool_calls(self, tool_calls, step, messages, native_stream):
        # assistant 消息只追加一次，后面紧跟全部 tool 结果，才符合 OpenAI 协议。
        messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
        for call in tool_calls:
            function = call.get("function", {})
            name = function.get("name", "")
            arguments = _parse_json(function.get("arguments", "{}")) or {}
            if native_stream:
                yield {"event": "tool_call", "data": {"step": step, "tool": name, "arguments": arguments}}
            result = self.tools.call(name, arguments)
            cache_status = getattr(self.tools, "last_cache_status", None)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", f"call_{step}"),
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
            entry = self._trace_entry(step, name, arguments, result)
            self._attach_cache_status(entry, cache_status)
            self.trace.append(entry)
            if native_stream:
                yield {"event": "tool_result", "data": {"step": step, "tool": name, "result": result}}

    def _truncation_answer(self):
        """步数上限截断时保留已完成的工具轨迹与记忆状态，便于审计与续跑。"""
        head = "达到最大步数，仍未生成最终答案。"
        if not self.trace:
            return head
        lines = [head, f"已完成 {len(self.trace)} 次工具调用："]
        for item in self.trace[-5:]:
            result = item["result"]
            if isinstance(result, dict) and "error" in result:
                desc = f"错误：{result['error']}"
            elif isinstance(result, list):
                desc = f"{len(result)} 条结果"
            else:
                desc = json.dumps(result, ensure_ascii=False)[:120]
            args = json.dumps(item["arguments"], ensure_ascii=False)[:80]
            lines.append(f"- {item['tool']}({args}) → {desc}")
        if self.tools.memory:
            lines.append("已写入短期记忆：" + json.dumps(self.tools.memory, ensure_ascii=False)[:200])
        err_classes = [item.get("error_class") for item in self.trace if item.get("error_class")]
        if err_classes:
            counts = ", ".join(f"{c} x{err_classes.count(c)}" for c in dict.fromkeys(err_classes))
            lines.append("失败分类：" + counts)
        lines.append("可提高 max_steps 或拆分子任务后重试。")
        return "\n".join(lines)

    def _remember_turn(self, question, answer):
        self.history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": str(answer)[:1000]},
            ]
        )
        if len(self.history) > self.history_limit * 2:
            self.history = self.history[-self.history_limit * 2:]

    def run_stream(self, question, stream_chunk=3, stream_delay=0):
        """流式 Agent 循环，yield SSE 事件字典。

        真实模型：逐 token 发 delta，工具调用实时发 tool_call / tool_result，结束发 done。
        离线 mock：仅发 delta + done，保持既有 SSE 消费者与测试兼容。
        run() 消费同一生成器的 done 事件，确保同步与流式答案严格一致。
        """
        self.trace = []
        self.errors = []
        self.fallbacks = 0
        native_stream = self.llm_client is None and bool(config.API_KEY)
        messages = [self._system_message()]
        messages.extend(self.history)
        messages.append({"role": "user", "content": question})

        def finish(answer):
            self._remember_turn(question, answer)
            return {
                "event": "done",
                "data": {
                    "answer": answer,
                    "trace": list(self.trace),
                    "steps": len(self.trace),
                    "fallbacks": self.fallbacks,
                    "errors": list(self.errors),
                    "cache_hits": sum(1 for t in self.trace if t.get("cache_hit")),
                    "history_turns": len(self.history) // 2,
                },
            }

        for step in range(1, self.max_steps + 1):
            text_parts = []
            mock_message = None
            for kind, value in self._stream_llm(messages):
                if kind == "delta":
                    text_parts.append(value)
                    if native_stream:
                        yield {"event": "delta", "data": {"delta": value}}
                elif kind == "tool_calls":
                    yield from self._execute_tool_calls(value, step, messages, native_stream)
                elif kind == "error":
                    self.errors.append({"step": step, "source": "llm", **value})
                    yield {"event": "error", "data": value}
                elif kind == "mock_message":
                    mock_message = value

            if mock_message is not None:
                message = mock_message
                tool_calls = message.get("tool_calls") or []
                if tool_calls:
                    yield from self._execute_tool_calls(tool_calls, step, messages, native_stream)
                    continue

                # 兼容模式：模型用 JSON 文本表达工具调用或最终回答
                parsed = _parse_json(message.get("content", ""))
                if isinstance(parsed, dict) and "tool" in parsed:
                    name = parsed["tool"]
                    arguments = parsed.get("arguments") or {}
                    result = self.tools.call(name, arguments)
                    cache_status = getattr(self.tools, "last_cache_status", None)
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
                    entry = self._trace_entry(step, name, arguments, result)
                    self._attach_cache_status(entry, cache_status)
                    self.trace.append(entry)
                    continue

                final = parsed.get("final") if isinstance(parsed, dict) and "final" in parsed else message.get("content", "")
                yield from self._emit_answer(final, stream_chunk, stream_delay)
                yield finish(final)
                return

            if text_parts:
                final = "".join(text_parts)
                yield finish(final)
                return

        answer = self._truncation_answer()
        yield from self._emit_answer(answer, stream_chunk, stream_delay)
        yield finish(answer)

    def run(self, question):
        final = None
        for event in self.run_stream(question):
            if event["event"] == "done":
                final = event["data"]
        return {
            "answer": final["answer"],
            "trace": final["trace"],
            "steps": final["steps"],
            "fallbacks": final["fallbacks"],
            "errors": final["errors"],
            "cache_hits": final["cache_hits"],
        }
