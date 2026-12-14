from . import embeddings, llm
from .chunking import chunk_documents
from .loaders import load_documents
from .vectorstore import VectorStore


def build_index(folder=None, save_path=None):
    """构建索引并落盘。save_path 可指定保存位置，测试用它写临时文件避免污染真实索引。"""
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
    store.save(save_path)
    return store, len(chunks)


def ask(question, store=None, top_k=None):
    store = store or VectorStore.load()
    hits = store.search(embeddings.embed_query(question), top_k)
    contexts = [
        {"text": item["text"], "meta": item["meta"], "score": score}
        for item, score in hits
    ]
    answer = llm.generate(question, contexts)
    return {"question": question, "answer": answer, "contexts": contexts}
