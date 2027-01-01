"""工具注册表与内置工具：全部只用 Python 标准库。"""
import ast
import operator
from datetime import datetime

import config
from . import embeddings
from .cache import get_default_cache, tool_cache_key
from .rag import evidence_gate
from .retry import error_metadata
from .vectorstore import VectorStore


def _error_result(message, exc=None):
    """工具错误统一带 error_class / attempts，避免分类在工具边界丢失。"""
    return {"error": message, **error_metadata(exc)}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("只支持数字和 + - * / ** 运算")


def calculator(expression):
    """安全算术：用 ast 解析，不用 eval。"""
    value = _safe_eval(ast.parse(expression, mode="eval"))
    return {"expression": expression, "result": value}


def current_time():
    return {"now": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


def knowledge_search(query, top_k=None):
    """把已有 RAG 检索层包装成工具。

    W6 Day29：
      1. 按当前 embed 模式选择索引（api 模式读 index_api.json），避免向量维度错配；
      2. 复用 W5 Day25 的证据门，无相关证据时返回空列表，
         让真实模型看到「资料中没有」而不是拿低分片段硬凑答案。
    """
    try:
        store = VectorStore.load(config.active_index_path())
        hits = store.search(embeddings.embed_query(query), top_k or config.TOP_K)
        contexts = [
            {"text": item["text"], "meta": item["meta"], "score": score}
            for item, score in hits
        ]
        kept = evidence_gate(query, contexts)
        return [
            {
                "source": c["meta"].get("source", ""),
                "score": round(c["score"], 4),
                "text": c["text"][:300],
            }
            for c in kept
        ]
    except Exception as exc:
        return _error_result(f"知识库检索失败：{exc}", exc)


class ToolRegistry:
    """cache='default' 使用进程内 TTL+LRU 单例；cache=None 禁用；也可注入实例。"""

    def __init__(self, cache="default"):
        self._tools = {}
        self.memory = {}
        self.cache = get_default_cache() if cache == "default" else cache
        self.last_cache_status = None

    def register(self, name, description, parameters, func, cacheable=False):
        self._tools[name] = {
            "name": name,
            "description": description,
            "parameters": parameters,
            "func": func,
            "cacheable": cacheable,
        }

    def list_schemas(self):
        """OpenAI 兼容的 tools 字段格式。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
            for tool in self._tools.values()
        ]

    def list_brief(self):
        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            }
            for tool in self._tools.values()
        ]

    def call(self, name, arguments=None):
        self.last_cache_status = None
        if name not in self._tools:
            return _error_result(f"未注册工具：{name}")
        args = arguments or {}
        if not isinstance(args, dict):
            return _error_result("arguments 必须是对象")

        cacheable = self._tools[name].get("cacheable") and self.cache is not None and config.CACHE_ENABLED
        key = tool_cache_key(name, args) if cacheable else None
        if cacheable:
            hit, value, info = self.cache.lookup(key)
            if hit:
                self.last_cache_status = {"hit": True, "tool": name, "key": key, **info}
                return value

        try:
            result = self._tools[name]["func"](**args)
        except TypeError:
            expected = list(self._tools[name]["parameters"].get("properties", {}))
            return _error_result(f"参数不匹配：期望 {expected}，收到 {list(args)}")
        except Exception as exc:
            return _error_result(f"工具执行失败：{exc}", exc)
        if isinstance(result, dict) and "error" in result:
            result.setdefault("error_class", "fatal")
            result.setdefault("attempts", 1)
            return result  # 瞬时错误不缓存，避免把 429/503 固化到整个 TTL
        if cacheable:
            self.cache.set(key, result)
            self.last_cache_status = {
                "hit": False, "tool": name, "key": key, "ttl_sec": self.cache.ttl_sec,
            }
        return result


def build_default_registry(memory_store=None, cache="default"):
    memory_store = memory_store if memory_store is not None else {}
    registry = ToolRegistry(cache=cache)
    registry.memory = memory_store

    registry.register(
        "calculator",
        "计算数学表达式，支持 + - * / ** 和括号。输入 expression 是字符串表达式。",
        {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "例如 12*(3+4)"}
            },
            "required": ["expression"],
        },
        calculator,
    )
    registry.register(
        "current_time",
        "获取今天的日期和当前时间。不需要参数。",
        {"type": "object", "properties": {}},
        current_time,
    )
    registry.register(
        "knowledge_search",
        "在本地知识库中检索与问题相关的资料片段。用于回答项目文档、RAG、Embedding 等知识库内的问题。",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索问题"},
                "top_k": {"type": "integer", "description": "返回片段数量，默认 3"},
            },
            "required": ["query"],
        },
        knowledge_search,
        cacheable=True,
    )
    registry.register(
        "remember",
        "把一条信息写入短期记忆，供后续对话使用。key 是名称，value 是内容。",
        {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "记忆名称"},
                "value": {"type": "string", "description": "记忆内容"},
            },
            "required": ["key", "value"],
        },
        lambda key, value: memory_store.__setitem__(key, value) or {"status": "ok", "key": key, "value": value},
    )
    registry.register(
        "recall",
        "从短期记忆中读取指定名称的信息。",
        {
            "type": "object",
            "properties": {"key": {"type": "string", "description": "记忆名称"}},
            "required": ["key"],
        },
        lambda key: {"key": key, "value": memory_store.get(key, "")},
    )
    return registry
