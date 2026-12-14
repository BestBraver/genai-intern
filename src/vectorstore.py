import json
import warnings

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
        """落盘时把构建用的 embedding 模式写进元数据，供加载时校验。

        items 里的向量由 embed_texts 按 config.LOCAL_EMBED_MODE 生成，所以这里
        记录当前模式即代表索引的真实构建模式；加载时若与配置不符就会告警。
        """
        path = path or config.INDEX_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": self.backend,
            "embed_mode": config.LOCAL_EMBED_MODE,
            "items": self.items,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @staticmethod
    def check_embed_mode(data):
        """校验索引元数据里的 embed_mode 是否与当前配置一致。

        返回 (status, stored, current)：
          - ok      一致
          - mismatch 不一致，检索会用到错误的向量
          - unknown  旧索引没有该字段，无法校验（不告警，保持向后兼容）
        """
        current = config.LOCAL_EMBED_MODE
        stored = data.get("embed_mode")
        if not stored:
            return "unknown", None, current
        return ("ok" if stored == current else "mismatch"), stored, current

    @classmethod
    def load(cls, path=None):
        path = path or config.INDEX_PATH
        data = json.loads(path.read_text(encoding="utf-8"))
        status, stored, current = cls.check_embed_mode(data)
        if status == "mismatch":
            warnings.warn(
                f"索引由 embed_mode={stored} 构建，但当前 config.LOCAL_EMBED_MODE={current}；"
                "检索向量与索引不同模式，结果不可信。请运行 python scripts/build_index.py 重建索引。",
                RuntimeWarning,
                stacklevel=2,
            )
        store = cls(data.get("backend", "python"))
        store.add(data["items"])
        store.build()
        return store
