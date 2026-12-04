import re
import unicodedata

# 同义词映射：把不同表述归一到同一个词，缓解 hash embedding 无法理解语义的问题。
# key 是变体，value 是统一后的代表词。这是最简单的"语义"注入手段。
SYNONYMS = {
    "overlap": "重叠",
    "重叠": "重叠",
    "重合": "重叠",
    "检索增强生成": "rag",
    "retrieval-augmented generation": "rag",
    "召回率": "recall",
    "准确率": "hit",
    "命中率": "hit",
    "向量": "embedding",
    "嵌入": "embedding",
    "函数调用": "function calling",
    "工具调用": "function calling",
    "余弦相似度": "cosine",
    "余弦": "cosine",
    "幻觉": "hallucination",
}


def normalize(text: str) -> str:
    """统一全角字符与空白，便于切分和检索。"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def tokenize(text: str, mode: str = "char") -> list[str]:
    """分词。三种模式对应三轮实验：

    - char: 英文按词、中文按单字（原始基线，语义弱）
    - bigram: 中文额外生成 2-gram，并做同义词归一（方案 A）
    - api:    不在本地分词，由真实 embedding 模型处理（方案 B）
    """
    text = normalize(text).lower()
    words = re.findall(r"[a-z0-9-]+|[\u4e00-\u9fff]+", text)

    tokens = []
    for w in words:
        if re.match(r"^[a-z0-9-]+$", w):
            tokens.append(SYNONYMS.get(w, w))
        else:
            # 同义词归一（针对整词）
            w = SYNONYMS.get(w, w)
            if mode == "bigram":
                # 中文按 2-gram 切分，保留相邻字的组合信息
                if len(w) == 1:
                    tokens.append(w)
                else:
                    tokens.extend(w[i:i + 2] for i in range(len(w) - 1))
            else:
                tokens.extend(w)

    # 同义词映射里 value 可能是多字词（如 "function calling"），补充分词结果
    if mode == "bigram":
        extra = []
        for t in tokens:
            if " " in t:
                extra.extend(t.split())
        tokens.extend(extra)

    return tokens
