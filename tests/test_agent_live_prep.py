"""W6 Day29：真实 LLM 驱动 Agent 的前置修复——索引模式一致性与工具层证据门。

全部离线跑：固定 mock 配置，不读取本地 .env 的密钥，不调用外部 API。
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src import tools
from src.agent import Agent


class FakeStore:
    def __init__(self, items):
        self.items = items

    def search(self, query_vec, top_k=None):
        return [(item, 0.5) for item in self.items[:top_k or config.TOP_K]]


class AgentLivePrepTest(unittest.TestCase):
    def test_active_index_path_follows_embed_mode(self):
        with mock.patch.object(config, "LOCAL_EMBED_MODE", "api"):
            self.assertEqual(config.active_index_path(), config.API_INDEX_PATH)
        for mode in ("bigram", "char"):
            with mock.patch.object(config, "LOCAL_EMBED_MODE", mode):
                self.assertEqual(config.active_index_path(), config.INDEX_PATH)

    def test_api_mode_never_searches_bigram_index(self):
        """回归 W6 Day29 发现的错配：api query 搜 256 维 bigram 索引。"""
        calls = []
        fake = FakeStore([
            {"id": "1", "text": "RAG 是检索增强生成。", "meta": {"source": "sample.md"}}
        ])
        with mock.patch.object(config, "LOCAL_EMBED_MODE", "api"), \
             mock.patch.object(config, "API_KEY", ""), \
             mock.patch.object(config, "EMBED_KEY", ""), \
             mock.patch.object(config, "EMBED_MODEL", ""), \
             mock.patch.object(tools.VectorStore, "load", side_effect=lambda p=None: (calls.append(p), fake)[1]), \
             mock.patch.object(tools.embeddings, "embed_query", return_value=[0.0] * 2048):
            result = tools.knowledge_search("RAG 是什么", top_k=2)

        self.assertEqual(calls, [config.API_INDEX_PATH])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source"], "sample.md")

    def test_knowledge_search_gate_drops_unrelated_evidence(self):
        fake = FakeStore([
            {"id": "1", "text": "RAG 是检索增强生成。", "meta": {"source": "sample.md"}}
        ])
        with mock.patch.object(config, "LOCAL_EMBED_MODE", "bigram"), \
             mock.patch.object(config, "API_KEY", ""), \
             mock.patch.object(config, "EMBED_KEY", ""), \
             mock.patch.object(config, "EMBED_MODEL", ""), \
             mock.patch.object(tools.VectorStore, "load", return_value=fake), \
             mock.patch.object(tools.embeddings, "embed_query", return_value=[0.0] * 256):
            result = tools.knowledge_search("这个项目的数据库连接串是什么")

        self.assertEqual(result, [])

    def test_knowledge_search_truncates_text_and_keeps_score(self):
        fake = FakeStore([
            {"id": "1", "text": "chunk " * 200, "meta": {"source": "sample.md"}}
        ])
        with mock.patch.object(config, "LOCAL_EMBED_MODE", "bigram"), \
             mock.patch.object(config, "API_KEY", ""), \
             mock.patch.object(config, "EMBED_KEY", ""), \
             mock.patch.object(config, "EMBED_MODEL", ""), \
             mock.patch.object(tools.VectorStore, "load", return_value=fake), \
             mock.patch.object(tools.embeddings, "embed_query", return_value=[0.0] * 256):
            result = tools.knowledge_search("chunk 切分", top_k=1)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["score"], 0.5)
        self.assertLessEqual(len(result[0]["text"]), 300)

    def test_kb_scope_injection(self):
        """默认注入知识库范围，传空串可关闭以复现无范围基线。"""
        self.assertIn("知识库覆盖范围", Agent()._system_message()["content"])
        off = Agent(kb_scope="")
        self.assertNotIn("知识库覆盖范围", off._system_message()["content"])
        custom = Agent(kb_scope="自定义范围")
        self.assertIn("自定义范围", custom._system_message()["content"])

    def test_fallback_counter_records_api_failure(self):
        """真实 API 失败回退 mock 时要计数，评测才能识别「假成功」。"""
        with mock.patch("src.agent.llm.chat", side_effect=RuntimeError("offline")), \
             mock.patch.object(config, "API_KEY", "sk-fake"):
            out = Agent().run("你好")
        self.assertEqual(out["fallbacks"], 1)
        self.assertIn("steps", out)


if __name__ == "__main__":
    unittest.main()
