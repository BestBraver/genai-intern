from pathlib import Path

import config


def load_documents(folder=None):
    """读取 data/raw 下的 md/txt 文档。"""
    folder = Path(folder) if folder else config.DATA_DIR / "raw"
    docs = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        docs.append({
            "id": path.stem,
            "text": path.read_text(encoding="utf-8"),
            "source": path.name,
        })
    return docs
