"""项目配置：优先读环境变量，其次读 .env 文件。"""
import json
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

# W7 Day37：生产化运行参数。默认值与现有 llm.py / embeddings.py / agent.py 的实际行为一致，
# 留空或写错都不会在 import 时崩溃，而是回退默认值并在 validate() 中给出告警。
_INT_SPECS = (
    ("API_TIMEOUT_SEC", 120, 1, 600),
    ("EMBED_TIMEOUT_SEC", 60, 1, 600),
    ("MAX_RETRIES", 2, 0, 10),
    ("AGENT_MAX_STEPS", 5, 1, 20),
    ("AGENT_MAX_HISTORY_TURNS", 6, 0, 50),
    ("AGENT_CONTEXT_TOKEN_BUDGET", 6000, 256, 200000),
    ("CACHE_MAX_SIZE", 256, 1, 10000),
    ("CACHE_TTL_SEC", 300, 0, 86400),
)
_FLOAT_SPECS = (
    ("RETRY_BASE_DELAY_SEC", 0.5, 0.0, 30.0),
)
_BOOL_SPECS = (
    ("CACHE_ENABLED", True),
)
_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_BOOL_FALSE = frozenset({"0", "false", "no", "off"})


def parse_env(env: dict | None = None) -> tuple[dict, list[str]]:
    """纯函数解析新增运行参数，返回 (values, warnings)；非法值回退默认值。"""
    source = ENV if env is None else env
    values, warnings = {}, []
    for name, default, minimum, maximum in _INT_SPECS:
        raw = source.get(name) or str(default)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            warnings.append(f"{name}={raw!r} 不是合法整数，已回退默认值 {default}")
            values[name] = default
            continue
        if not minimum <= value <= maximum:
            warnings.append(f"{name}={value} 超出范围 [{minimum}, {maximum}]，已回退默认值 {default}")
            values[name] = default
        else:
            values[name] = value
    for name, default, minimum, maximum in _FLOAT_SPECS:
        raw = source.get(name) or str(default)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            warnings.append(f"{name}={raw!r} 不是合法浮点数，已回退默认值 {default}")
            values[name] = default
            continue
        if not minimum <= value <= maximum or value != value:
            warnings.append(f"{name}={value} 超出范围 [{minimum}, {maximum}]，已回退默认值 {default}")
            values[name] = default
        else:
            values[name] = value
    for name, default in _BOOL_SPECS:
        raw = source.get(name)
        if raw is None or str(raw).strip() == "":
            values[name] = default
            continue
        norm = str(raw).strip().lower()
        if norm in _BOOL_TRUE:
            values[name] = True
        elif norm in _BOOL_FALSE:
            values[name] = False
        else:
            warnings.append(f"{name}={raw!r} 不是合法布尔值，已回退默认值 {default}")
            values[name] = default
    raw_level = str(source.get("LOG_LEVEL") or "INFO").upper()
    if raw_level in _LOG_LEVELS:
        values["LOG_LEVEL"] = raw_level
    else:
        warnings.append(f"LOG_LEVEL={raw_level!r} 非法，已回退默认值 INFO")
        values["LOG_LEVEL"] = "INFO"
    return values, warnings


_PARSED, _PARSE_WARNINGS = parse_env(ENV)
API_TIMEOUT_SEC = _PARSED["API_TIMEOUT_SEC"]
EMBED_TIMEOUT_SEC = _PARSED["EMBED_TIMEOUT_SEC"]
MAX_RETRIES = _PARSED["MAX_RETRIES"]
AGENT_MAX_STEPS = _PARSED["AGENT_MAX_STEPS"]
AGENT_MAX_HISTORY_TURNS = _PARSED["AGENT_MAX_HISTORY_TURNS"]
AGENT_CONTEXT_TOKEN_BUDGET = _PARSED["AGENT_CONTEXT_TOKEN_BUDGET"]
RETRY_BASE_DELAY_SEC = _PARSED["RETRY_BASE_DELAY_SEC"]
CACHE_ENABLED = _PARSED["CACHE_ENABLED"]
CACHE_MAX_SIZE = _PARSED["CACHE_MAX_SIZE"]
CACHE_TTL_SEC = _PARSED["CACHE_TTL_SEC"]
LOG_LEVEL = _PARSED["LOG_LEVEL"]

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


_CONFIG_KEYS = (
    "API_BASE", "API_KEY", "MODEL", "EMBED_MODEL", "EMBED_BASE", "EMBED_KEY",
    "VECTOR_BACKEND", "LOCAL_EMBED_MODE", "CHUNK_SIZE", "CHUNK_OVERLAP", "TOP_K",
    "EVIDENCE_GATE_THRESHOLD", "API_TIMEOUT_SEC", "EMBED_TIMEOUT_SEC", "MAX_RETRIES",
    "AGENT_MAX_STEPS", "AGENT_MAX_HISTORY_TURNS", "AGENT_CONTEXT_TOKEN_BUDGET",
    "RETRY_BASE_DELAY_SEC", "CACHE_ENABLED", "CACHE_MAX_SIZE", "CACHE_TTL_SEC",
    "LOG_LEVEL",
)


def _snapshot(env=None):
    """返回自检用的配置快照；默认读模块常量（可被 patch.multiple 隔离测试）。"""
    snap = {k: globals()[k] for k in _CONFIG_KEYS}
    if env is None:
        return snap, list(_PARSE_WARNINGS)
    for key, value in env.items():
        if key in _CONFIG_KEYS:
            snap[key] = value
    parsed, warnings = parse_env(env)
    snap.update(parsed)
    return snap, warnings


def validate(env=None, root=None) -> dict:
    """自检配置、凭据、索引模式与参数合法性，返回结构化报告。

    纯函数：不发网络请求、不修改全局状态、不读真实密钥内容。
    mode 三态：live（真实链路）/ mock（无密钥的正常离线降级）/ degraded（配置错误需修复）。
    """
    snap, warnings = _snapshot(env)
    issues = []
    base = Path(root) if root else ROOT

    mode = str(snap["LOCAL_EMBED_MODE"]).lower()
    if mode not in ("char", "bigram", "api"):
        issues.append(f"LOCAL_EMBED_MODE={mode!r} 非法（应为 char / bigram / api）；请修正 .env")
    if not str(snap["API_BASE"]).startswith(("http://", "https://")):
        issues.append(f"API_BASE={snap['API_BASE']!r} 不是 http(s) 地址")

    try:
        if int(snap["TOP_K"]) < 1:
            issues.append("TOP_K 必须 >= 1")
    except (TypeError, ValueError):
        issues.append(f"TOP_K={snap['TOP_K']!r} 不是合法整数")
    try:
        chunk_size, overlap = int(snap["CHUNK_SIZE"]), int(snap["CHUNK_OVERLAP"])
        if chunk_size < 1:
            issues.append("CHUNK_SIZE 必须 >= 1")
        if overlap < 0 or overlap >= chunk_size:
            issues.append(f"CHUNK_OVERLAP={overlap} 必须满足 0 <= overlap < CHUNK_SIZE({chunk_size})")
    except (TypeError, ValueError):
        issues.append("CHUNK_SIZE / CHUNK_OVERLAP 不是合法整数")
    try:
        gate = float(snap["EVIDENCE_GATE_THRESHOLD"])
        if not 0.0 <= gate <= 1.0:
            issues.append(f"EVIDENCE_GATE_THRESHOLD={gate} 必须位于 [0, 1]")
    except (TypeError, ValueError):
        issues.append("EVIDENCE_GATE_THRESHOLD 不是合法浮点数")

    for name, _, minimum, maximum in _INT_SPECS:
        value = snap[name]
        if not isinstance(value, int) or not minimum <= value <= maximum:
            issues.append(f"{name}={value!r} 超出范围 [{minimum}, {maximum}]")
    for name, _, minimum, maximum in _FLOAT_SPECS:
        value = snap[name]
        if not isinstance(value, (int, float)) or not minimum <= float(value) <= maximum:
            issues.append(f"{name}={value!r} 超出范围 [{minimum}, {maximum}]")
    if snap["LOG_LEVEL"] not in _LOG_LEVELS:
        issues.append(f"LOG_LEVEL={snap['LOG_LEVEL']!r} 非法")
    if not isinstance(snap["CACHE_ENABLED"], bool):
        issues.append(f"CACHE_ENABLED={snap['CACHE_ENABLED']!r} 不是布尔值")

    chat_ready = bool(snap["API_KEY"])
    chat = {
        "ready": chat_ready,
        "detail": (f"真实模型（{snap['MODEL']} @ {snap['API_BASE']}）" if chat_ready
                   else "规则 mock（未设置 API_KEY；设置后自动切真实模型）"),
    }
    if mode == "api":
        embed_ready = bool(snap["EMBED_MODEL"] and snap["EMBED_KEY"])
        if embed_ready:
            embed = {"ready": True, "detail": f"真实向量（{snap['EMBED_MODEL']}）"}
        else:
            embed = {"ready": False, "detail": "api 模式缺少 EMBED_MODEL 或 EMBED_KEY，无法向量化"}
            issues.append("LOCAL_EMBED_MODE=api 需要同时设置 EMBED_MODEL 与 EMBED_KEY；"
                          "请补齐，或改回 bigram 走本地零依赖向量")
    elif mode in ("char", "bigram"):
        embed = {"ready": True, "detail": f"本地 {mode} 向量（零依赖）"}
    else:
        embed = {"ready": False, "detail": f"未知模式 {mode!r}，无法向量化"}

    index_path = base / "data" / ("index_api.json" if mode == "api" else "index.json")
    if not index_path.exists():
        warnings.append(f"索引不存在：{index_path}；运行 python scripts/build_index.py 构建")
        index = {"path": str(index_path), "exists": False, "embed_mode": None,
                 "mode_check": "missing", "detail": "缺失，运行 python scripts/build_index.py 构建"}
    else:
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            stored = data.get("embed_mode") if isinstance(data, dict) else None
        except (OSError, ValueError) as exc:
            warnings.append(f"索引读取失败：{index_path}（{exc}）")
            index = {"path": str(index_path), "exists": True, "embed_mode": None,
                     "mode_check": "invalid", "detail": "损坏或不可读，请重建索引"}
        else:
            if not stored:
                status, detail = "unknown", "无模式元数据，建议重建"
                warnings.append("索引无 embed_mode 元数据，无法校验模式一致性；建议重建索引")
            elif stored == mode:
                status, detail = "ok", f"embed_mode={stored} 一致"
            else:
                status, detail = "mismatch", f"embed_mode={stored} 与当前 {mode} 错配"
                issues.append(f"索引 embed_mode={stored} 与当前 LOCAL_EMBED_MODE={mode} 不一致，"
                              "检索向量与索引不同模式，结果不可信；请运行 python scripts/build_index.py 重建")
            index = {"path": str(index_path), "exists": True, "embed_mode": stored,
                     "mode_check": status, "detail": detail}

    run_mode = "degraded" if issues else ("live" if chat_ready else "mock")
    notes = []
    if not chat_ready:
        notes.append("无 API_KEY：chat 走规则 mock，可离线演示全链路；设置真实密钥后自动切真实模型")
    if not embed["ready"]:
        notes.append("api 向量模式缺凭据：请补齐 EMBED_MODEL/EMBED_KEY，或改 LOCAL_EMBED_MODE=bigram")
    if not index["exists"]:
        notes.append("索引缺失：先运行 python scripts/build_index.py")

    return {
        "mode": run_mode,
        "chat": chat,
        "embed": embed,
        "index": index,
        "params": snap,
        "issues": issues,
        "warnings": warnings,
        "degradation_notes": notes,
    }


def format_report(report=None) -> str:
    """把自检结果格式化成可直接打印的服务启动日志。"""
    result = validate() if report is None else report
    lines = [
        f"[config] mode={result['mode']} | chat: {result['chat']['detail']} | embed: {result['embed']['detail']}",
        f"[config] index: {result['index']['path']} -> {result['index']['detail']}",
    ]
    lines.extend(f"[config] WARN: {msg}" for msg in result["warnings"])
    lines.extend(f"[config] ERROR: {msg}" for msg in result["issues"])
    return "\n".join(lines)
