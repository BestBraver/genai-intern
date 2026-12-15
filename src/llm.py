import json
import urllib.error
import urllib.request

import config

SYSTEM_PROMPT = (
    "你是知识库问答助手。逐条核对所有资料：综合与问题相关的句子完整作答，"
    "保留资料中的专业术语原词，并标注来源编号；不要自行判断资料解释得够不够，"
    "也不要只引用其中一句。只有所有资料都与问题无关时，才说资料中没有。回答简洁。"
)


def _post_chat(payload):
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
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"模型 API 返回 HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"连不上模型 API（{config.API_BASE}）：{e.reason}") from e
    return data["choices"][0]["message"]


def chat(messages, tools=None, temperature=0):
    """OpenAI 兼容的 chat 接口；tools 可选，失败时自动退回纯文本 JSON 模式。"""
    if not config.API_KEY:
        return {"role": "assistant", "content": "[mock 回答] 未配置 API_KEY。"}

    payload = {
        "model": config.MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
        try:
            return _post_chat(payload)
        except RuntimeError as exc:
            text = str(exc).lower()
            if "http 400" in text or "http 404" in text or "tool" in text:
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
                return _post_chat(payload)
            raise
    return _post_chat(payload)


REFUSAL_ANSWER = "资料中没有相关信息。"


def _mock_answer(contexts):
    if not contexts:
        # W5 Day25：证据门清空 contexts 后，mock 也要给出明确拒答信号，
        # 措辞与 evaluate.py 的 REFUSAL_MARKERS 对齐，负样本才算通过。
        return f"[mock 回答] {REFUSAL_ANSWER}（配置 .env 的 API_KEY 后使用真实模型）"
    top = "\n".join(c["text"] for c in contexts[:2])
    return f"[mock 回答] 根据资料：{top[:500]}（配置 .env 的 API_KEY 后使用真实模型）"


def generate(question, contexts):
    # W5 Day25：无相关证据时不调用模型——mock 与真实 API 统一短路拒答，
    # 既避免拿空资料让模型自由发挥，也省一次 API 费用。
    if not contexts:
        return REFUSAL_ANSWER if config.API_KEY else _mock_answer([])
    if not config.API_KEY:
        return _mock_answer(contexts)

    context_text = "\n\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(contexts))
    try:
        message = chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"资料：\n{context_text}\n\n问题：{question}"},
            ],
            temperature=0,
        )
    except RuntimeError as exc:
        # 网络不通时不要让整个 RAG 管线崩掉；打印原因后回退 mock。
        print(f"[warn] chat API failed, fallback to mock: {exc}")
        return _mock_answer(contexts)
    return (message.get("content") or "").strip()
