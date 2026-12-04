import json
import urllib.error
import urllib.request

import config

SYSTEM_PROMPT = (
    "你是知识库问答助手。逐条核对所有资料：综合与问题相关的句子完整作答，"
    "保留资料中的专业术语原词，并标注来源编号；不要自行判断资料解释得够不够，"
    "也不要只引用其中一句。只有所有资料都与问题无关时，才说资料中没有。回答简洁。"
)


def generate(question, contexts):
    if not config.API_KEY:
        top = "\n".join(c["text"] for c in contexts[:2]) if contexts else "（无资料）"
        return f"[mock 回答] 根据资料：{top[:500]}（配置 .env 的 API_KEY 后使用真实模型）"

    context_text = "\n\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(contexts))
    payload = {
        "model": config.MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"资料：\n{context_text}\n\n问题：{question}"},
        ],
        "temperature": 0,
    }
    req = urllib.request.Request(
        config.API_BASE + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + config.API_KEY},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # 把中转站返回的错误体打出来，便于判断是限流/余额/模型名问题
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"模型 API 返回 HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"连不上模型 API（{config.API_BASE}）：{e.reason}") from e
    return data["choices"][0]["message"]["content"].strip()
