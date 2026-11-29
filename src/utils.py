import re
import unicodedata


def normalize(text: str) -> str:
    """统一全角字符与空白，便于切分和检索。"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def tokenize(text: str) -> list[str]:
    """英文按词、中文按字切分，作为本地 hash embedding 的 token。"""
    text = normalize(text).lower()
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text)
