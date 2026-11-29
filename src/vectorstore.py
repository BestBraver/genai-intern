import json

import config


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


class VectorStore:
    """两种后端：python（零依赖）与 faiss（需安装 faiss-cpu numpy）。"""

    def __init__(self, backend=None):
        self.backend = (backend or config.VECTOR_BACKEND).lower()
        self.items = []
        self._index = None
        self._faiss = None
        self._np = None
        if self.backend == "faiss":
            try:
                import faiss
                import numpy as np
                self._faiss = faiss
                self._np = np
            except ImportError as exc:
                raise RuntimeError("请安装 faiss-cpu 和 numpy：pip install faiss-cpu numpy") from exc

    @staticmethod
    def _unit(vectors, np):
        matrix = np.array(vectors, dtype="float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return matrix / norms

    def add(self, items):
        self.items.extend(items)

    def build(self):
        if self.backend == "faiss" and self.items:
            dim = len(self.items[0]["vector"])
            self._index = self._faiss.IndexFlatIP(dim)
            self._index.add(self._unit([it["vector"] for it in self.items], self._np))

    def search(self, query_vec, top_k=None):
        top_k = top_k or config.TOP_K
        if self._index is not None:
            q = self._unit([query_vec], self._np)
            scores, idxs = self._index.search(q, top_k)
            return [(self.items[int(i)], float(s)) for s, i in zip(scores[0], idxs[0]) if int(i) >= 0]
        scored = [(item, _cosine(query_vec, item["vector"])) for item in self.items]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def save(self, path=None):
        path = path or config.INDEX_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"backend": self.backend, "items": self.items}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path=None):
        path = path or config.INDEX_PATH
        data = json.loads(path.read_text(encoding="utf-8"))
        store = cls(data.get("backend", "python"))
        store.add(data["items"])
        store.build()
        return store
