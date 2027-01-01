"""统一 HTTP 错误分类与指数退避重试（W7 Day38）。

只重试 429/5xx 与网络超时/连接错误；4xx 参数错误与额度耗尽（402 / quota exceeded）
立即失败，避免把确定性错误拖成多次付费请求或长时间等待。
"""
import re
import socket
import time
import urllib.error
import urllib.request

import config

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
BUDGET_MARKERS = ("insufficient_quota", "quota exceeded", "exceeded your quota",
                  "billing", "payment_required", "no credit")
MAX_BACKOFF_SEC = 30.0


class ApiError(RuntimeError):
    """带分类与尝试次数的请求异常；继承 RuntimeError 以兼容现有调用方。"""

    def __init__(self, message, error_class, attempts=1, status_code=None):
        super().__init__(f"[{error_class}] {message}")
        self.error_class = error_class
        self.attempts = attempts
        self.status_code = status_code


def classify_http_error(code, body=""):
    """按状态码与响应体把 HTTP 错误分为 retryable / budget / fatal。"""
    if code in RETRYABLE_STATUS:
        return "retryable"
    if code == 402 or any(marker in (body or "").lower() for marker in BUDGET_MARKERS):
        return "budget"
    return "fatal"


def _http_error_body(exc):
    try:
        return exc.read().decode("utf-8", errors="replace")[:500]
    except Exception:
        return ""


def error_metadata(exc=None):
    """从异常提取可追溯的错误分类与尝试次数，供工具结果与 Agent trace 使用。

    ApiError 带精确分类/尝试次数/状态码；普通异常按默认 fatal、1 次处理，
    兼容旧式带 [retryable] / [budget] / [fatal] 前缀的 RuntimeError 文案。
    """
    if isinstance(exc, ApiError):
        meta = {"error_class": exc.error_class, "attempts": exc.attempts}
        if exc.status_code is not None:
            meta["status_code"] = exc.status_code
        return meta
    text = str(exc or "")
    match = re.match(r"^\[(retryable|budget|fatal)\]", text)
    return {"error_class": match.group(1) if match else "fatal", "attempts": 1}


def backoff_delay(base_delay, attempt):
    """指数退避，上限 MAX_BACKOFF_SEC，避免长尾等待。"""
    return min(MAX_BACKOFF_SEC, base_delay * (2 ** attempt))


def open_with_retry(request, timeout=None, *, max_retries=None, base_delay=None,
                    sleep=None, label="API"):
    """打开 HTTP 连接并对可重试错误做指数退避，返回 response（附带 _retry_attempts）。

    timeout / max_retries / base_delay 均取自 config，可被单测显式覆盖；
    sleep 可注入，离线故障注入测试无需真实等待。
    """
    timeout = config.API_TIMEOUT_SEC if timeout is None else timeout
    max_retries = config.MAX_RETRIES if max_retries is None else max_retries
    base_delay = config.RETRY_BASE_DELAY_SEC if base_delay is None else base_delay
    sleep = time.sleep if sleep is None else sleep
    url = getattr(request, "full_url", "")

    for attempt in range(max_retries + 1):
        try:
            # 进入响应上下文后返回，调用方负责 close()；兼容真实 HTTPResponse
            # 与既有测试中 mock 的 urlopen().__enter__().read() 形式。
            resp = urllib.request.urlopen(request, timeout=timeout).__enter__()
            resp._retry_attempts = attempt + 1
            return resp
        except urllib.error.HTTPError as exc:
            body = _http_error_body(exc)
            error_class = classify_http_error(exc.code, body)
            err = ApiError(
                f"{label} 返回 HTTP {exc.code}: {body}",
                error_class, attempts=attempt + 1, status_code=exc.code,
            )
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as exc:
            error_class = "retryable"
            reason = getattr(exc, "reason", exc)
            err = ApiError(
                f"连不上{label}（{url}）：{reason}",
                error_class, attempts=attempt + 1,
            )
        except Exception as exc:
            raise ApiError(f"{label} 请求失败：{exc}", "fatal", attempt + 1) from exc

        if error_class != "retryable" or attempt >= max_retries:
            raise err
        sleep(backoff_delay(base_delay, attempt))

    raise err
