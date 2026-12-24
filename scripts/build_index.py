import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.rag import build_index


if __name__ == "__main__":
    store, n = build_index()
    print(
        f"索引构建完成：{n} 个 chunk，后端={store.backend}，"
        f"模式={config.LOCAL_EMBED_MODE}，保存至 {config.active_index_path().relative_to(config.ROOT)}"
    )
