import hashlib
import json
import math
import urllib.request

import config
from .observability import observe
from .retry import open_with_retry
from .utils import tokenize

DIM = 256


def _hash_embedding(text):
    """零依赖的本地 embedding，用于跑通全流程；效果有限但确定性可复现。"""
    vec = [0.0] * DIM
    for tok in tokenize(text, mode=config.LOCAL_EMBED_MODE):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def _api_embedding(texts):
    payload = json.dumps({"model": config.EMBED_MODEL, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        config.EMBED_BASE + "/embeddings",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + config.EMBED_KEY},
        method="POST",
    )
    with observe("embed", count=len(texts)) as ev:
        resp = open_with_retry(req, timeout=config.EMBED_TIMEOUT_SEC, label="向量 API")
        ev["attempts"] = getattr(resp, "_retry_attempts", 1)
        try:
            data = json.loads(resp.read().decode("utf-8"))
        finally:
            resp.close()
        ev["usage"] = data.get("usage") or {}
    return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]


def embed_texts(texts):
    use_api = config.LOCAL_EMBED_MODE == "api" or (config.EMBED_MODEL and config.EMBED_KEY)
    if use_api and config.EMBED_MODEL and config.EMBED_KEY:
        try:
            return _api_embedding(texts)
        except Exception as exc:
            print(f"[warn] embedding API failed, fallback to hash: {exc}")
    return [_hash_embedding(t) for t in texts]


def embed_query(text):
    return embed_texts([text])[0]
