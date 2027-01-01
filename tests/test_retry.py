"""W7 Day38：超时、错误分类与指数退避重试的离线单测。

全部用 mock urlopen 与注入 sleep，不发真实请求、不消耗真实密钥。
"""
import io
import json
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import config
from src import embeddings, llm, retry
from src.observability import set_listener


class FakeResponse:
    def __init__(self, body=b"", status=200):
        self.body = body
        self.status = status

    def read(self):
        return self.body

    def __iter__(self):
        return iter(self.body.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def close(self):
        self.closed = True


def http_error(code, body="error"):
    return urllib.error.HTTPError(
        "https://api.test/v1/chat/completions", code, "error", {},
        io.BytesIO(body.encode("utf-8")),
    )


def json_response(obj):
    return FakeResponse(json.dumps(obj).encode("utf-8"))


class ErrorClassificationTest(unittest.TestCase):
    def test_classify_http_error(self):
        for code in (429, 500, 502, 503, 504):
            self.assertEqual(retry.classify_http_error(code), "retryable", code)
        for code in (400, 401, 403, 404, 422):
            self.assertEqual(retry.classify_http_error(code), "fatal", code)
        self.assertEqual(retry.classify_http_error(402), "budget")
        self.assertEqual(retry.classify_http_error(400, "insufficient_quota"), "budget")
        self.assertEqual(retry.classify_http_error(403, "You have exceeded your quota"), "budget")

    def test_backoff_delay_caps_at_max(self):
        self.assertEqual(retry.backoff_delay(0.5, 0), 0.5)
        self.assertEqual(retry.backoff_delay(0.5, 1), 1.0)
        self.assertEqual(retry.backoff_delay(0.5, 2), 2.0)
        self.assertEqual(retry.backoff_delay(5.0, 10), retry.MAX_BACKOFF_SEC)


class OpenWithRetryTest(unittest.TestCase):
    def test_success_uses_config_timeout_and_records_attempts(self):
        req = urllib.request.Request("https://api.test/v1/chat/completions")
        resp = FakeResponse(b"ok")
        with patch.object(retry.urllib.request, "urlopen", return_value=resp) as urlopen:
            got = retry.open_with_retry(req, label="模型 API")
        self.assertIs(got, resp)
        self.assertEqual(got._retry_attempts, 1)
        urlopen.assert_called_once_with(req, timeout=config.API_TIMEOUT_SEC)

    def test_429_retries_with_exponential_backoff_then_succeeds(self):
        req = urllib.request.Request("https://api.test/v1/chat/completions")
        sleeps = []
        with patch.object(retry.urllib.request, "urlopen", side_effect=[
            http_error(429, "rate limit"),
            http_error(503, "unavailable"),
            FakeResponse(b"ok"),
        ]) as urlopen, patch.object(config, "MAX_RETRIES", 2), \
             patch.object(config, "RETRY_BASE_DELAY_SEC", 0.5):
            got = retry.open_with_retry(req, sleep=sleeps.append)
        self.assertEqual(got.body, b"ok")
        self.assertEqual(got._retry_attempts, 3)
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(sleeps, [0.5, 1.0])

    def test_retryable_exhaustion_raises_typed_error(self):
        req = urllib.request.Request("https://api.test/v1/chat/completions")
        sleeps = []
        with patch.object(retry.urllib.request, "urlopen", side_effect=http_error(429, "slow down")), \
             patch.object(config, "MAX_RETRIES", 2), \
             patch.object(config, "RETRY_BASE_DELAY_SEC", 0.1):
            with self.assertRaises(retry.ApiError) as ctx:
                retry.open_with_retry(req, sleep=sleeps.append, label="模型 API")
        self.assertEqual(ctx.exception.error_class, "retryable")
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.attempts, 3)
        self.assertIn("[retryable]", str(ctx.exception))
        self.assertEqual(sleeps, [0.1, 0.2])

    def test_fatal_4xx_and_budget_errors_never_retry(self):
        req = urllib.request.Request("https://api.test/v1/chat/completions")
        for code, body, expected in (
            (400, "bad request", "fatal"),
            (401, "invalid key", "fatal"),
            (402, "payment required", "budget"),
            (403, "insufficient_quota", "budget"),
        ):
            with patch.object(retry.urllib.request, "urlopen", side_effect=http_error(code, body)) as urlopen:
                with self.assertRaises(retry.ApiError) as ctx:
                    retry.open_with_retry(req, label="模型 API")
            self.assertEqual(urlopen.call_count, 1, (code, body))
            self.assertEqual(ctx.exception.error_class, expected)
            self.assertEqual(ctx.exception.attempts, 1)
            self.assertIn(f"[{expected}]", str(ctx.exception))

    def test_network_timeout_retries_then_succeeds(self):
        req = urllib.request.Request("https://api.test/v1/chat/completions")
        with patch.object(retry.urllib.request, "urlopen", side_effect=[
            urllib.error.URLError("timed out"),
            FakeResponse(b"ok"),
        ]), patch.object(config, "MAX_RETRIES", 2):
            got = retry.open_with_retry(req, sleep=lambda _: None)
        self.assertEqual(got.body, b"ok")
        self.assertEqual(got._retry_attempts, 2)


class ClientIntegrationTest(unittest.TestCase):
    def tearDown(self):
        set_listener(None)

    def test_post_chat_retries_and_records_attempts_in_observability(self):
        events = []
        set_listener(events.append)
        body = {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 2}}
        with patch.object(config, "API_KEY", "test-key"), \
             patch.object(retry.urllib.request, "urlopen", side_effect=[
                 http_error(429, "rate limit"), json_response(body),
             ]), patch.object(config, "MAX_RETRIES", 2):
            msg = llm._post_chat({"model": "x", "messages": []})
        self.assertEqual(msg["content"], "ok")
        self.assertEqual(events[0]["attempts"], 2)

    def test_stream_deltas_retry_before_first_byte(self):
        events = []
        set_listener(events.append)
        sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
        with patch.object(config, "API_KEY", "test-key"), \
             patch.object(retry.urllib.request, "urlopen", side_effect=[
                 http_error(502, "bad gateway"), FakeResponse(sse),
             ]), patch.object(config, "MAX_RETRIES", 2):
            deltas = list(llm._iter_stream_deltas({"model": "x", "messages": [], "stream": True}))
        self.assertEqual(deltas, [{"content": "hi"}])
        self.assertEqual(events[0]["attempts"], 2)

    def test_embed_uses_embed_timeout_and_retries(self):
        events = []
        set_listener(events.append)
        body = {"data": [{"index": 0, "embedding": [0.1]}], "usage": {"prompt_tokens": 1}}
        with patch.object(config, "LOCAL_EMBED_MODE", "api"), \
             patch.object(config, "EMBED_MODEL", "e"), \
             patch.object(config, "EMBED_KEY", "k"), \
             patch.object(retry.urllib.request, "urlopen", side_effect=[
                 http_error(500, "server error"), json_response(body),
             ]) as urlopen, patch.object(config, "MAX_RETRIES", 2), \
             patch.object(config, "EMBED_TIMEOUT_SEC", 15):
            vec = embeddings.embed_query("hello")
        self.assertEqual(vec, [0.1])
        self.assertEqual(events[0]["attempts"], 2)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 15)

    def test_budget_error_does_not_trigger_tools_fallback_retry(self):
        with patch.object(config, "API_KEY", "test-key"), \
             patch.object(retry.urllib.request, "urlopen", side_effect=http_error(402, "no credit")) as urlopen:
            with self.assertRaises(retry.ApiError) as ctx:
                llm.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
        self.assertEqual(ctx.exception.error_class, "budget")
        self.assertEqual(urlopen.call_count, 1)


if __name__ == "__main__":
    unittest.main()
