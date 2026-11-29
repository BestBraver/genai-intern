import json
import urllib.request

import config

SYSTEM_PROMPT = "你是知识库问答助手。只根据提供的资料回答；资料不足时明确说资料中没有。回答简洁。"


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
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        config.API_BASE + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + config.API_KEY},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()
