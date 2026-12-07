"""用 Python 标准库把 Agent 包成 HTTP API（含 SSE 流式输出）。"""
import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import Agent, RuleBasedMockLLM


def chunk_answer(text, size=3):
    """把答案切成小块用于 SSE 推送；拼接后与原文本完全一致。"""
    if size < 1:
        size = 1
    return [text[i:i + size] for i in range(0, len(text), size)] or [""]


class AgentHandler(BaseHTTPRequestHandler):
    server_version = "GenAIInternAgent/1.1"

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _start_stream(self):
        """发 SSE 响应头；无 Content-Length，靠 done 事件 + 关闭连接结束流。"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def _sse_event(self, event, payload):
        """发一个 SSE 事件：event 名 + JSON data，以空行分隔。"""
        body = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        self.wfile.write(body.encode("utf-8"))
        self.wfile.flush()

    def _parse_question(self):
        """返回 (question, error)；error 非空时由调用方回 400。"""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            return None, f"invalid JSON: {exc}"
        question = payload.get("question") if isinstance(payload, dict) else None
        if not isinstance(question, str) or not question.strip():
            return None, "question 必须是非空字符串"
        return question, None

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(200, {"status": "ok", "agent": True, "stream": True})
        elif path == "/memory":
            self._send_json(200, self.server.agent.state_summary())
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/agent", "/agent/stream"):
            self._send_json(404, {"error": "not found"})
            return

        question, error = self._parse_question()
        if error:
            self._send_json(400, {"error": error})
            return

        try:
            result = self.server.agent.run(question)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})
            return

        done_payload = {
            "trace": result["trace"],
            "history_turns": len(self.server.agent.history) // 2,
        }

        if path == "/agent/stream":
            self._start_stream()
            for piece in chunk_answer(result["answer"], self.server.stream_chunk):
                self._sse_event("delta", {"delta": piece})
                if self.server.stream_delay:
                    time.sleep(self.server.stream_delay)
            self._sse_event("done", done_payload)
            return

        self._send_json(
            200,
            {
                "answer": result["answer"],
                "trace": result["trace"],
                "history_turns": done_payload["history_turns"],
            },
        )

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def log_message(self, fmt, *args):
        print("[http]", fmt % args)


def build_server(host="127.0.0.1", port=8000, mock=False, history_limit=3,
                 stream_chunk=3, stream_delay=0.02):
    """构造服务实例；测试时传 port=0 自动分配端口、stream_delay=0 免等待。"""
    client = RuleBasedMockLLM() if mock else None
    agent = Agent(llm_client=client, history_limit=history_limit)
    server = ThreadingHTTPServer((host, port), AgentHandler)
    server.agent = agent
    server.stream_chunk = stream_chunk
    server.stream_delay = stream_delay
    return server


def main():
    parser = argparse.ArgumentParser(description="Agent HTTP API（标准库实现）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mock", action="store_true", help="强制使用规则 mock，离线可跑")
    parser.add_argument("--history-limit", type=int, default=3)
    parser.add_argument("--stream-chunk", type=int, default=3, help="SSE 每块字符数")
    parser.add_argument("--stream-delay", type=float, default=0.02, help="SSE 每块间隔秒数")
    args = parser.parse_args()

    server = build_server(
        args.host, args.port, args.mock, args.history_limit,
        args.stream_chunk, args.stream_delay,
    )
    print(f"Agent API: http://{args.host}:{args.port}/agent")
    print(f"SSE 流式:  http://{args.host}:{args.port}/agent/stream")
    print("GET /health | GET /memory | POST /agent {\"question\": \"...\"}")
    print("Ctrl+C 退出")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
