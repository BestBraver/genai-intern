import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking import split_text
from src.embeddings import embed_texts
from src.rag import ask, build_index
from src.vectorstore import VectorStore


class SmokeTest(unittest.TestCase):
    def test_chunking(self):
        chunks = split_text("第一段内容。\n\n第二段内容。" * 40, size=120, overlap=20)
        self.assertTrue(chunks)
        self.assertTrue(all(len(c) <= 120 for c in chunks))

    def test_embedding_and_search(self):
        texts = [
            "RAG 使用向量检索增强生成",
            "温度是模型的采样参数",
            "PyTorch 训练循环包含前向和反向",
        ]
        items = [
            {"id": str(i), "text": text, "meta": {}, "vector": vector}
            for i, (text, vector) in enumerate(zip(texts, embed_texts(texts)))
        ]
        store = VectorStore("python")
        store.add(items)
        store.build()
        hits = store.search(embed_texts(["向量检索"])[0], top_k=1)
        self.assertEqual(hits[0][0]["id"], "0")

    def test_full_pipeline(self):
        store, n = build_index()
        self.assertGreater(n, 0)
        result = ask("RAG 是什么", store)
        self.assertTrue(result["answer"])
        self.assertTrue(result["contexts"])


if __name__ == "__main__":
    unittest.main()
