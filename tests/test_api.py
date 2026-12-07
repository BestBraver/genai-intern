import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import api_server


class ApiTest(unittest.TestCase):
    def setUp(self):
        # stream_delay=0 让 SSE 测试无需等待；chunk 大小固定便于校验拼接。
        self.server = api_server.build_server(mock=True, port=0, stream_delay=0, stream_chunk=2)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _post(self, path, payload):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_health(self):
        with urllib.request.urlopen(self.base + "/health", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(resp.status, 200)
        self.assertEqual(data["status"], "ok")

    def test_agent_endpoint(self):
        status, data = self._post("/agent", {"question": "计算 12*(3+4)"})
        self.assertEqual(status, 200)
        self.assertIn("84", str(data["answer"]))
        self.assertEqual(data["trace"][0]["tool"], "calculator")

    def test_invalid_request(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/agent", {"question": ""})
        self.assertEqual(ctx.exception.code, 400)

    def test_memory_shared_across_requests(self):
        self._post("/agent", {"question": "记住方向是GenAI"})
        status, data = self._post("/agent", {"question": "方向是什么"})
        self.assertEqual(status, 200)
        self.assertIn("GenAI", str(data["answer"]))
        self.assertEqual(data["history_turns"], 2)

    def _stream_events(self, payload):
        """返回 SSE 事件列表 [(event, data_dict), ...]。"""
        req = urllib.request.Request(
            self.base + "/agent/stream",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        events = []
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            event, data_line = None, None
            for raw in resp:
                line = raw.decode("utf-8").rstrip("\n")
                if line.startswith("event: "):
                    event = line[len("event: "):]
                elif line.startswith("data: "):
                    data_line = line[len("data: "):]
                elif line == "" and event and data_line:
                    is_done = event == "done"
                    events.append((event, json.loads(data_line)))
                    event, data_line = None, None
                    if is_done:
                        break
        return events

    def test_stream_events_order_and_content(self):
        events = self._stream_events({"question": "计算 12*(3+4)"})
        self.assertGreater(len(events), 1)
        self.assertTrue(all(e == "delta" for e, _ in events[:-1]))
        self.assertEqual(events[-1][0], "done")
        answer = "".join(d["delta"] for e, d in events if e == "delta")
        self.assertIn("84", answer)

    def test_stream_matches_sync_answer(self):
        _, sync = self._post("/agent", {"question": "现在几点"})
        events = self._stream_events({"question": "现在几点"})
        streamed = "".join(d["delta"] for e, d in events if e == "delta")
        self.assertEqual(streamed, sync["answer"])
        self.assertEqual(events[-1][1]["trace"], sync["trace"])

    def test_stream_invalid_request(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._stream_events({"question": ""})
        self.assertEqual(ctx.exception.code, 400)

    def test_chunk_answer_roundtrip(self):
        text = "计算结果是 84。"
        self.assertEqual("".join(api_server.chunk_answer(text, 2)), text)
        self.assertEqual("".join(api_server.chunk_answer(text, 100)), text)
        self.assertEqual("".join(api_server.chunk_answer("", 2)), "")


if __name__ == "__main__":
    unittest.main()
