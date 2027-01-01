import config
from . import embeddings, llm
from .cache import rag_cache_key, resolve_cache
from .chunking import chunk_documents
from .loaders import load_documents
from .utils import tokenize
from .vectorstore import VectorStore

# 停用词：出现在 query 里也不构成"内容证据"，算覆盖率时排除。
# 与 Day25 阈值实验脚本保持一致，改这里就要重扫阈值曲线。
_EVIDENCE_STOP = set(
    "这个 那个 的 了 是 在 有 和 与 多少 什么 哪 几 个 如何 怎么 为什么 请 问 一下 项目 本项目".split()
)


def evidence_coverage(question, contexts):
    """query 内容词（bigram）出现在检索片段中的比例，返回 (覆盖率, 内容词数)。

    零依赖判据：hash embedding 下正负样本 top1 相似度完全重叠（0.12–0.53），
    单靠分数阈值无法分开；内容词覆盖率区分度更好（负 0.00–0.40 / 正 0.11–1.00）。
    """
    q_tokens = [t for t in tokenize(question, "bigram")
                if t not in _EVIDENCE_STOP and len(t) >= 2]
    if not q_tokens:
        return 1.0, 0  # 无可提取内容词时保守放行，不误判拒答
    ctx_tokens = set(tokenize(" ".join(c["text"] for c in contexts), "bigram"))
    hit = sum(1 for t in q_tokens if t in ctx_tokens)
    return hit / len(q_tokens), len(q_tokens)


def evidence_gate(question, contexts, threshold=None):
    """检索层证据门：覆盖率低于阈值判为无相关证据，返回空 contexts 让生成层拒答。"""
    if not contexts:
        return contexts
    threshold = config.EVIDENCE_GATE_THRESHOLD if threshold is None else threshold
    coverage, _ = evidence_coverage(question, contexts)
    return [] if coverage < threshold else contexts


def build_index(folder=None, save_path=None):
    """构建索引并落盘。默认写到当前模式对应的索引；save_path 可覆盖（测试写临时文件）。"""
    docs = load_documents(folder)
    chunks = chunk_documents(docs)
    vectors = embeddings.embed_texts([c["text"] for c in chunks])
    items = [
        {"id": c["id"], "text": c["text"], "meta": c["meta"], "vector": v}
        for c, v in zip(chunks, vectors)
    ]
    store = VectorStore()
    store.add(items)
    store.build()
    target = save_path or config.active_index_path()
    store.save(target)
    return store, len(chunks)


def ask(question, store=None, top_k=None, cache=None):
    """固定 RAG 问答；cache=None 走默认 TTL+LRU 缓存，cache=False 显式绕过。

    只在使用默认索引时缓存（传入自定义 store 时跳过），避免测试/临时索引污染全局缓存。
    拒答结果（contexts 为空）同样缓存；key 含索引指纹与模型参数，重建索引自动失效。
    """
    cache_obj = resolve_cache(cache) if store is None else None
    key = rag_cache_key(question, top_k) if cache_obj is not None else None
    if cache_obj is not None:
        hit, value, info = cache_obj.lookup(key)
        if hit:
            result = dict(value)
            result["cache"] = {"hit": True, "layer": "rag", **info}
            return result

    store = store or VectorStore.load(config.active_index_path())
    hits = store.search(embeddings.embed_query(question), top_k)
    contexts = [
        {"text": item["text"], "meta": item["meta"], "score": score}
        for item, score in hits
    ]
    # W5 Day25：检索层证据门，覆盖率不足时清空 contexts，生成层据此拒答。
    # 保留原始 hits 分数到 gate_scores 便于调试，不进入答案。
    contexts = evidence_gate(question, contexts)
    answer = llm.generate(question, contexts)
    result = {"question": question, "answer": answer, "contexts": contexts}
    if cache_obj is not None:
        cache_obj.set(key, result)
        result["cache"] = {"hit": False, "layer": "rag", "ttl_sec": cache_obj.ttl_sec}
    return result
