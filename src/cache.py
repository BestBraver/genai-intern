"""TTL + LRU 缓存层（W7 Day39）。

设计要点：
  1. key 由 query / 工具参数 + 索引指纹 + 模型与参数共同决定，索引重建自动失效；
  2. 拒答结果（空检索 / REFUSAL_ANSWER）照常缓存，瞬时错误结果不缓存；
  3. 默认进程内单例，可用 config.CACHE_ENABLED 关闭，也可注入独立实例做离线测试。
"""
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import config

_FP_STAT_CACHE = {}
_DEFAULT_CACHE = None


class TTLLRUCache:
    """基于 OrderedDict 的 TTL + LRU 缓存；clock 可注入以便离线测试时间流逝。"""

    def __init__(self, max_size=None, ttl_sec=None, clock=None):
        self.max_size = config.CACHE_MAX_SIZE if max_size is None else int(max_size)
        self.ttl_sec = config.CACHE_TTL_SEC if ttl_sec is None else float(ttl_sec)
        self.clock = time.monotonic if clock is None else clock
        self._items = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

    def lookup(self, key):
        """返回 (hit, value, info)；命中时刷新 LRU 顺序并累加 hits。"""
        if self.max_size <= 0 or self.ttl_sec <= 0:
            self.misses += 1
            return False, None, None
        now = self.clock()
        entry = self._items.get(key)
        if entry is None:
            self.misses += 1
            return False, None, None
        if entry["expires_at"] <= now:
            del self._items[key]
            self.expirations += 1
            self.misses += 1
            return False, None, None
        self._items.move_to_end(key)
        entry["hits"] += 1
        self.hits += 1
        info = {
            "hits": entry["hits"],
            "age_sec": round(now - entry["created_at"], 3),
            "ttl_remaining_sec": round(entry["expires_at"] - now, 3),
        }
        return True, entry["value"], info

    def set(self, key, value, ttl_sec=None):
        ttl = self.ttl_sec if ttl_sec is None else float(ttl_sec)
        if self.max_size <= 0 or ttl <= 0:
            return False
        now = self.clock()
        self._items[key] = {
            "value": value,
            "created_at": now,
            "expires_at": now + ttl,
            "hits": 0,
        }
        self._items.move_to_end(key)
        self._prune_expired(now)
        while len(self._items) > self.max_size:
            self._items.popitem(last=False)
            self.evictions += 1
        return True

    def _prune_expired(self, now=None):
        now = self.clock() if now is None else now
        stale = [k for k, v in self._items.items() if v["expires_at"] <= now]
        for key in stale:
            del self._items[key]
            self.expirations += 1
        return len(stale)

    def delete(self, key):
        return self._items.pop(key, None) is not None

    def clear(self):
        self._items.clear()
        self.hits = self.misses = self.evictions = self.expirations = 0

    def stats(self):
        self._prune_expired()
        total = self.hits + self.misses
        return {
            "size": len(self._items),
            "max_size": self.max_size,
            "ttl_sec": self.ttl_sec,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "evictions": self.evictions,
            "expirations": self.expirations,
        }


def cache_key(namespace, **fields):
    """确定性 key：canonical JSON + sha256，避免参数顺序影响命中。"""
    payload = json.dumps(fields, ensure_ascii=False, sort_keys=True, default=str)
    return f"{namespace}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"


def index_fingerprint(path=None):
    """索引内容指纹；用 stat 快路径避免每次重复读 278KB 索引文件。"""
    target = Path(path) if path is not None else Path(config.active_index_path())
    try:
        st = target.stat()
    except OSError:
        return "no-index"
    sig = (str(target.resolve()), st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    if sig in _FP_STAT_CACHE:
        return _FP_STAT_CACHE[sig]
    digest = hashlib.sha256(target.read_bytes()).hexdigest()[:16]
    try:
        mode = json.loads(target.read_text(encoding="utf-8")).get("embed_mode", "")
    except (OSError, ValueError, AttributeError):
        mode = ""
    fp = f"{digest}:{mode}"
    if len(_FP_STAT_CACHE) > 32:
        _FP_STAT_CACHE.clear()
    _FP_STAT_CACHE[sig] = fp
    return fp


def _common_fields(path=None):
    return {
        "index": index_fingerprint(path),
        "model": config.MODEL,
        "api_base": config.API_BASE,
        "chat_ready": bool(config.API_KEY),
        "embed_model": config.EMBED_MODEL,
        "embed_base": config.EMBED_BASE,
        "embed_mode": config.LOCAL_EMBED_MODE,
        "gate": config.EVIDENCE_GATE_THRESHOLD,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
    }


def rag_cache_key(question, top_k=None, path=None):
    """RAG 答案缓存 key：query + 索引指纹 + 模型与检索参数。"""
    fields = _common_fields(path)
    fields.update(question=question, top_k=config.TOP_K if top_k is None else top_k, layer="rag")
    return cache_key("rag", **fields)


def tool_cache_key(tool, arguments, path=None):
    """工具结果缓存 key：工具名 + 参数 + 索引指纹 + 模型与检索参数。"""
    fields = _common_fields(path)
    fields.update(tool=tool, arguments=arguments, layer="tool")
    return cache_key("tool", **fields)


def get_default_cache():
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = TTLLRUCache()
    return _DEFAULT_CACHE


def resolve_cache(cache):
    """None → 默认单例；False → 显式禁用；TTLLRUCache → 注入实例。"""
    if cache is False or not config.CACHE_ENABLED:
        return None
    return cache if cache is not None else get_default_cache()
