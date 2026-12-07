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
        self.server = api_server.build_server(mock=True, port=0)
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


if __name__ == "__main__":
    unittest.main()
