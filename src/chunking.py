import config
from .utils import normalize


def split_text(text, size=None, overlap=None):
    """按段落切分，长段落用滑动窗口保留 overlap。"""
    size = size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP
    step = max(1, size - overlap)

    units = []
    for para in [normalize(p) for p in text.split("\n\n") if normalize(p)]:
        if len(para) <= size:
            units.append(para)
        else:
            for i in range(0, len(para), step):
                piece = para[i:i + size]
                if piece:
                    units.append(piece)

    chunks, buf = [], ""
    for unit in units:
        if not buf:
            buf = unit
        elif len(buf) + 1 + len(unit) <= size:
            buf += " " + unit
        else:
            chunks.append(buf)
            buf = unit
    if buf:
        chunks.append(buf)
    return chunks


def chunk_documents(docs, size=None, overlap=None):
    out = []
    for doc in docs:
        for i, chunk in enumerate(split_text(doc["text"], size, overlap)):
            out.append({
                "id": f"{doc['id']}-{i}",
                "text": chunk,
                "meta": {"source": doc["source"]},
            })
    return out
