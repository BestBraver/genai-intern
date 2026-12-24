"""索引 embedding 模式与 config 的一致性校验（W5 Day24 补丁）。

背景：曾出现落盘索引用 char 构建、config 默认已改 bigram 的错配，
向量相似度仅 0.26，导致评测数字与文档记录对不上且检索结果不可信。
这组测试锁住"save 写元数据 / load 验一致性"的防护，避免再踩。
"""
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import config
from src.vectorstore import VectorStore


def _fake_item(text="hello", vec=None):
    return {"id": "c0", "text": text, "meta": {"source": "t.md"}, "vector": vec or [1.0, 0.0]}


class TestIndexEmbedModeMetadata(unittest.TestCase):
    def test_save_writes_current_mode(self):
        """save 必须把 config.LOCAL_EMBED_MODE 写进元数据。"""
        store = VectorStore()
        store.add([_fake_item()])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "index.json"
            with patch.object(config, "LOCAL_EMBED_MODE", "char"):
                store.save(p)
            data = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(data["embed_mode"], "char")
        self.assertEqual(data["backend"], "python")
        self.assertIn("items", data)

    def test_check_ok_when_modes_match(self):
        data = {"embed_mode": "bigram"}
        with patch.object(config, "LOCAL_EMBED_MODE", "bigram"):
            status, stored, current = VectorStore.check_embed_mode(data)
        self.assertEqual((status, stored, current), ("ok", "bigram", "bigram"))

    def test_check_mismatch_when_modes_differ(self):
        data = {"embed_mode": "char"}
        with patch.object(config, "LOCAL_EMBED_MODE", "bigram"):
            status, stored, current = VectorStore.check_embed_mode(data)
        self.assertEqual((status, stored, current), ("mismatch", "char", "bigram"))

    def test_check_unknown_for_legacy_index_without_metadata(self):
        """旧索引没有 embed_mode 字段时应判 unknown，保持向后兼容。"""
        with patch.object(config, "LOCAL_EMBED_MODE", "bigram"):
            status, stored, current = VectorStore.check_embed_mode({"items": []})
        self.assertEqual((status, stored, current), ("unknown", None, "bigram"))


class TestLoadConsistencyWarning(unittest.TestCase):
    def _write_index(self, folder, mode):
        p = Path(folder) / "index.json"
        payload = {"backend": "python", "embed_mode": mode, "items": [_fake_item()]}
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return p

    def test_load_silent_when_match(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write_index(d, "bigram")
            with patch.object(config, "LOCAL_EMBED_MODE", "bigram"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    VectorStore.load(p)
            self.assertEqual(len(caught), 0)

    def test_load_warns_on_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write_index(d, "char")
            with patch.object(config, "LOCAL_EMBED_MODE", "bigram"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    VectorStore.load(p)
            self.assertEqual(len(caught), 1)
            self.assertIs(caught[0].category, RuntimeWarning)
            msg = str(caught[0].message)
            self.assertIn("embed_mode=char", msg)
            self.assertIn("LOCAL_EMBED_MODE=bigram", msg)
            self.assertIn("build_index.py", msg)

    def test_load_silent_on_legacy_index(self):
        """无元数据的旧索引不应告警。"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "index.json"
            p.write_text(json.dumps({"backend": "python", "items": [_fake_item()]}), encoding="utf-8")
            with patch.object(config, "LOCAL_EMBED_MODE", "bigram"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    VectorStore.load(p)
            self.assertEqual(len(caught), 0)


class TestRealIndexFingerprint(unittest.TestCase):
    def test_persisted_index_matches_current_mode(self):
        """落盘索引的元数据与当前 config 一致，且向量指纹抽样吻合。

        这条守的是本次真 bug：config 默认改成 bigram 后索引却仍是 char。
        """
        from src import embeddings

        data = json.loads(config.INDEX_PATH.read_text(encoding="utf-8"))
        # 仓库里的基线索引固定为 bigram，与开发者本地 .env 的 LOCAL_EMBED_MODE 无关
        self.assertEqual(data.get("embed_mode"), "bigram", "仓库基线索引应保持 bigram 模式")
        with patch.multiple(config, LOCAL_EMBED_MODE="bigram", EMBED_MODEL="", EMBED_KEY=""):
            status, stored, current = VectorStore.check_embed_mode(data)
            self.assertEqual(status, "ok", f"索引用 {stored} 构建，当前配置为 {current}")

            # 抽样第一个 chunk：用 bigram 重算向量，与落盘向量余弦相似度应接近 1
            item = data["items"][0]
            recomputed = embeddings.embed_texts([item["text"]])[0]
            sim = sum(a * b for a, b in zip(item["vector"], recomputed))
            self.assertGreater(sim, 0.99, f"向量指纹相似度仅 {sim:.3f}，索引与当前模式错配")


if __name__ == "__main__":
    unittest.main()
