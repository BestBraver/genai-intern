"""项目配置：优先读环境变量，其次读 .env 文件。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_dotenv(path: Path) -> dict:
    if not path.exists():
        return {}
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        data[key.strip()] = value.strip().strip('"').strip("'")
    return data


ENV = _load_dotenv(ROOT / ".env")


def get(key: str, default: str = "") -> str:
    return os.environ.get(key) or ENV.get(key, default)


API_BASE = get("API_BASE", "https://api.openai.com/v1").rstrip("/")
API_KEY = get("API_KEY", "")
MODEL = get("MODEL", "gpt-4o-mini")
EMBED_MODEL = get("EMBED_MODEL", "")
# embedding 可以用独立供应商（如智谱 embedding-3），与 chat 的 API_BASE/API_KEY 分开
EMBED_BASE = get("EMBED_BASE", "") or API_BASE
EMBED_KEY = get("EMBED_KEY", "") or API_KEY
VECTOR_BACKEND = get("VECTOR_BACKEND", "python").lower()
# char=单字 hash 基线（W2）；bigram=2-gram+同义词归一，零依赖推荐（W5 Day24）；api=真实向量
# 切回 char 可复现 W2 历史基线：LOCAL_EMBED_MODE=char python scripts/build_index.py
LOCAL_EMBED_MODE = get("LOCAL_EMBED_MODE", "bigram").lower()  # char / bigram / api
CHUNK_SIZE = int(get("CHUNK_SIZE", "300"))
CHUNK_OVERLAP = int(get("CHUNK_OVERLAP", "50"))
TOP_K = int(get("TOP_K", "3"))
# W5 Day25 负样本拒答：query 内容词在检索片段中的覆盖率低于此值时判为无证据。
# 0.10 是实测帕累托点——零误杀正样本的前提下拒答率最高（5/9），见 WEEK1.md Day25 记录。
EVIDENCE_GATE_THRESHOLD = float(get("EVIDENCE_GATE_THRESHOLD", "0.10"))
DATA_DIR = ROOT / "data"
INDEX_PATH = DATA_DIR / "index.json"
