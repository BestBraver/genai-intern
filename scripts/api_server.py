"""用 Python 标准库把 Agent 包成 HTTP API。"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import Agent, RuleBasedMockLLM


class AgentHandler(BaseHTTPRequestHandler):
    server_version = "GenAIInternAgent/1.0"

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

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(200, {"status": "ok", "agent": True})
        elif path == "/memory":
            self._send_json(200, self.server.agent.state_summary())
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/agent":
            self._send_json(404, {"error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        question = payload.get("question") if isinstance(payload, dict) else None
        if not isinstance(question, str) or not question.strip():
            self._send_json(400, {"error": "question 必须是非空字符串"})
            return

        try:
            result = self.server.agent.run(question)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})
            return

        self._send_json(
            200,
            {
                "answer": result["answer"],
                "trace": result["trace"],
                "history_turns": len(self.server.agent.history) // 2,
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


def build_server(host="127.0.0.1", port=8000, mock=False, history_limit=3):
    """构造服务实例；测试时传 port=0 可自动分配端口。"""
    client = RuleBasedMockLLM() if mock else None
    agent = Agent(llm_client=client, history_limit=history_limit)
    server = ThreadingHTTPServer((host, port), AgentHandler)
    server.agent = agent
    return server


def main():
    parser = argparse.ArgumentParser(description="Agent HTTP API（标准库实现）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mock", action="store_true", help="强制使用规则 mock，离线可跑")
    parser.add_argument("--history-limit", type=int, default=3)
    args = parser.parse_args()

    server = build_server(args.host, args.port, args.mock, args.history_limit)
    print(f"Agent API: http://{args.host}:{args.port}/agent")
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
