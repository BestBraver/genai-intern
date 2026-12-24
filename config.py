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
# 真实向量索引由 scripts/evaluate_live.py 构建；api 模式必须读它，
# 否则会出现「2048 维 api query 搜 256 维 bigram 索引」的静默错配。
API_INDEX_PATH = DATA_DIR / "index_api.json"


def active_index_path():
    """按当前 embedding 模式返回对应索引，供 RAG 与 Agent 工具共用。"""
    return API_INDEX_PATH if LOCAL_EMBED_MODE == "api" else INDEX_PATH


# W6 Day29：让 Agent 知道知识库里到底有什么，避免「凭自身知识答对但漏检索」
# 与「观点题里出现专业词就误检索」两类相反的决策错误。
AGENT_KB_SCOPE = (
    "本项目知识库包含三篇笔记：RAG fundamentals（RAG 定义、向量库 FAISS/Chroma、"
    "recall@k 与 answer_hit、overlap 切分、Agent 与普通 API 的区别）、"
    "Agent 工具调用实战笔记（function calling 定义与五步流程、工具描述写法、"
    "失败模式、记忆与状态管理）、Embedding 模型选型笔记（哈希/text-embedding-3-small/"
    "BGE/M3E、768 与 1536 维度、余弦相似度）。"
    "上述主题的事实性问题即使你能凭自身知识回答，也必须先调用 knowledge_search 以保证可溯源。"
)
