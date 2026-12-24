"""轻量请求观测钩子：默认关闭，仅评测时注册 listener，不侵入业务主流程。

用于统计真实链路的 API 调用次数、等待耗时与 token 用量，支撑
「固定工作流 RAG vs Agent」的成本/质量对照实验。
"""
import time
from contextlib import contextmanager

_LISTENER = None


def set_listener(fn):
    """注册观测回调 fn(event_dict)；传 None 关闭。"""
    global _LISTENER
    _LISTENER = fn


@contextmanager
def observe(kind, **fields):
    """记录一次外部请求的 kind、附加字段与耗时；异常时仍通知但不影响主流程。"""
    start = time.perf_counter()
    event = {"kind": kind, **fields}
    try:
        yield event
    finally:
        event["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        if _LISTENER is not None:
            try:
                _LISTENER(dict(event))
            except Exception:
                pass
