"""W7 Day37：config 运行参数解析与启动自检的离线单测。

测试全部用 patch.multiple 锁死配置并使用临时目录，绝不读本地 .env 密钥、
不触碰真实索引、不发网络请求。
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config


def _base(root, **overrides):
    cfg = {
        "API_BASE": "https://api.example.com/v1",
        "API_KEY": "",
        "MODEL": "test-model",
        "EMBED_MODEL": "",
        "EMBED_BASE": "https://api.example.com/v1",
        "EMBED_KEY": "",
        "LOCAL_EMBED_MODE": "bigram",
        "TOP_K": 4,
        "CHUNK_SIZE": 300,
        "CHUNK_OVERLAP": 50,
        "EVIDENCE_GATE_THRESHOLD": 0.10,
        "API_TIMEOUT_SEC": 120,
        "EMBED_TIMEOUT_SEC": 60,
        "MAX_RETRIES": 2,
        "AGENT_MAX_STEPS": 5,
        "AGENT_MAX_HISTORY_TURNS": 6,
        "AGENT_CONTEXT_TOKEN_BUDGET": 6000,
        "RETRY_BASE_DELAY_SEC": 0.5,
        "LOG_LEVEL": "INFO",
    }
    cfg.update(overrides)
    return patch.multiple(config, **cfg)


def _write_index(root, mode, name="index.json"):
    path = Path(root) / "data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"items": []}
    if mode is not None:
        data["embed_mode"] = mode
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class ConfigParsingTest(unittest.TestCase):
    def test_parse_env_defaults_and_valid_values(self):
        values, warnings = config.parse_env({})
        self.assertEqual(warnings, [])
        self.assertEqual(values["API_TIMEOUT_SEC"], 120)
        self.assertEqual(values["EMBED_TIMEOUT_SEC"], 60)
        self.assertEqual(values["MAX_RETRIES"], 2)
        self.assertEqual(values["AGENT_MAX_STEPS"], 5)
        self.assertEqual(values["AGENT_MAX_HISTORY_TURNS"], 6)
        self.assertEqual(values["AGENT_CONTEXT_TOKEN_BUDGET"], 6000)
        self.assertEqual(values["RETRY_BASE_DELAY_SEC"], 0.5)
        self.assertEqual(values["LOG_LEVEL"], "INFO")

        custom = {
            "API_TIMEOUT_SEC": "30", "EMBED_TIMEOUT_SEC": "15", "MAX_RETRIES": "3",
            "RETRY_BASE_DELAY_SEC": "1.25", "LOG_LEVEL": "warning",
            "AGENT_MAX_STEPS": "8", "AGENT_MAX_HISTORY_TURNS": "4",
            "AGENT_CONTEXT_TOKEN_BUDGET": "4000",
        }
        values, warnings = config.parse_env(custom)
        self.assertEqual(warnings, [])
        self.assertEqual(values["API_TIMEOUT_SEC"], 30)
        self.assertEqual(values["RETRY_BASE_DELAY_SEC"], 1.25)
        self.assertEqual(values["LOG_LEVEL"], "WARNING")
        self.assertEqual(values["AGENT_MAX_STEPS"], 8)

    def test_parse_env_invalid_values_fall_back_with_warnings(self):
        custom = {
            "API_TIMEOUT_SEC": "abc", "MAX_RETRIES": "-1",
            "RETRY_BASE_DELAY_SEC": "nan", "LOG_LEVEL": "LOUD",
        }
        values, warnings = config.parse_env(custom)
        self.assertEqual(values["API_TIMEOUT_SEC"], 120)
        self.assertEqual(values["MAX_RETRIES"], 2)
        self.assertEqual(values["RETRY_BASE_DELAY_SEC"], 0.5)
        self.assertEqual(values["LOG_LEVEL"], "INFO")
        self.assertEqual(len(warnings), 4)
        self.assertTrue(any("API_TIMEOUT_SEC" in w for w in warnings))
        self.assertTrue(any("LOG_LEVEL" in w for w in warnings))


class ConfigValidationTest(unittest.TestCase):
    def test_validate_no_keys_and_no_index_degrades_to_mock_explicitly(self):
        with tempfile.TemporaryDirectory() as root, _base(root):
            report = config.validate(root=root)
        self.assertEqual(report["mode"], "mock")
        self.assertFalse(report["chat"]["ready"])
        self.assertFalse(report["chat"]["ready"])
        self.assertEqual(report["index"]["mode_check"], "missing")
        self.assertIn("规则 mock", report["chat"]["detail"])
        self.assertIn("本地 bigram", report["embed"]["detail"])
        self.assertTrue(any("build_index.py" in w for w in report["warnings"]))
        self.assertTrue(any("无 API_KEY" in n for n in report["degradation_notes"]))
        self.assertEqual(report["issues"], [])

    def test_validate_live_with_keys_and_matching_index(self):
        with tempfile.TemporaryDirectory() as root:
            _write_index(root, "bigram")
            with _base(root, API_KEY="test-key", EMBED_KEY="test-embed-key"):
                report = config.validate(root=root)
        self.assertEqual(report["mode"], "live")
        self.assertTrue(report["chat"]["ready"])
        self.assertTrue(report["embed"]["ready"])
        self.assertEqual(report["index"]["mode_check"], "ok")
        self.assertEqual(report["issues"], [])

    def test_validate_api_mode_requires_embed_credentials(self):
        with tempfile.TemporaryDirectory() as root:
            _write_index(root, "api", "index_api.json")
            with _base(root, API_KEY="test-key", LOCAL_EMBED_MODE="api"):
                report = config.validate(root=root)
        self.assertEqual(report["mode"], "degraded")
        self.assertFalse(report["embed"]["ready"])
        self.assertTrue(any("EMBED_MODEL" in i and "EMBED_KEY" in i for i in report["issues"]))
        self.assertEqual(report["index"]["mode_check"], "ok")

    def test_validate_index_mode_mismatch_is_error(self):
        with tempfile.TemporaryDirectory() as root:
            _write_index(root, "bigram", "index_api.json")
            with _base(root, LOCAL_EMBED_MODE="api", EMBED_MODEL="m", EMBED_KEY="k", API_KEY="k"):
                report = config.validate(root=root)
        self.assertEqual(report["mode"], "degraded")
        self.assertEqual(report["index"]["mode_check"], "mismatch")
        self.assertTrue(any("embed_mode=bigram" in i and "api" in i for i in report["issues"]))

    def test_validate_legacy_index_without_mode_is_warning_only(self):
        with tempfile.TemporaryDirectory() as root:
            _write_index(root, None)
            with _base(root):
                report = config.validate(root=root)
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(report["index"]["mode_check"], "unknown")
        self.assertEqual(report["issues"], [])
        self.assertTrue(any("embed_mode" in w for w in report["warnings"]))

    def test_validate_rejects_invalid_numbers_and_mode(self):
        with tempfile.TemporaryDirectory() as root:
            _write_index(root, "bigram")
            with _base(root, TOP_K=0, CHUNK_OVERLAP=350, EVIDENCE_GATE_THRESHOLD=1.5,
                       LOCAL_EMBED_MODE="unknown", MAX_RETRIES=99):
                report = config.validate(root=root)
        self.assertEqual(report["mode"], "degraded")
        self.assertTrue(any("TOP_K" in i for i in report["issues"]))
        self.assertTrue(any("CHUNK_OVERLAP" in i for i in report["issues"]))
        self.assertTrue(any("EVIDENCE_GATE_THRESHOLD" in i for i in report["issues"]))
        self.assertTrue(any("LOCAL_EMBED_MODE" in i for i in report["issues"]))
        self.assertTrue(any("MAX_RETRIES" in i for i in report["issues"]))

    def test_validate_env_arg_is_pure_and_does_not_mutate_globals(self):
        with tempfile.TemporaryDirectory() as root:
            _write_index(root, "bigram")
            before = {k: getattr(config, k) for k in config._CONFIG_KEYS}
            report = config.validate(
                env={"API_KEY": "test-key", "LOCAL_EMBED_MODE": "bigram"},
                root=root,
            )
            after = {k: getattr(config, k) for k in config._CONFIG_KEYS}
        self.assertEqual(before, after)
        self.assertEqual(report["mode"], "live")
        self.assertTrue(report["chat"]["ready"])

    def test_format_report_includes_status_and_issues(self):
        with tempfile.TemporaryDirectory() as root, _base(root, API_KEY="test-key"):
            text = config.format_report(config.validate(root=root))
        self.assertIn("mode=live", text)
        self.assertIn("chat:", text)
        self.assertIn("embed:", text)
        self.assertIn("index:", text)
        with tempfile.TemporaryDirectory() as root:
            _write_index(root, "char")
            with _base(root, API_KEY="test-key"):
                text = config.format_report(config.validate(root=root))
        self.assertIn("[config] ERROR:", text)
        self.assertIn("embed_mode=char", text)


if __name__ == "__main__":
    unittest.main()
