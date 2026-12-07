import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.core import llm_settings_store as settings_store
from app.services import llm_settings_service as llm_service


def _fake_context(api_key: str = "sk-old-secret-1234"):
    config = SimpleNamespace(
        model_init_kwargs={
            "generate_model_type": "deepseek",
            "generate_model_name_or_path": "deepseek-chat",
            "api_base_url": "https://api.deepseek.com",
            "api_key": api_key,
            "api_protocol": "openai",
            "api_timeout": 120,
            "api_version": "2023-06-01",
            "ollama_host": "http://127.0.0.1:11434",
        }
    )
    rag = SimpleNamespace(
        api_key=api_key,
        api_model="deepseek-chat",
        api_base_url="https://api.deepseek.com",
        api_protocol="openai",
        api_timeout=120,
        api_version="2023-06-01",
        generate_model_type="deepseek",
        ollama_host=None,
        ollama_model=None,
        llm=object(),
        chains=object(),
        query_expander=SimpleNamespace(chains=object()),
    )
    return SimpleNamespace(
        config=config,
        model=SimpleNamespace(rag=rag),
        rag_lock=threading.Lock(),
    )


class LlmSettingsServiceTests(unittest.TestCase):
    def test_mask_api_key_never_returns_full_secret(self):
        masked = llm_service.mask_api_key("sk-1234567890abcdef")
        self.assertNotEqual(masked, "sk-1234567890abcdef")
        self.assertIn("…", masked)
        self.assertTrue(masked.startswith("sk-"))

    def test_payload_validation_rejects_invalid_url_and_protocol(self):
        context = _fake_context()
        base = {
            "gen_model_type": "deepseek",
            "gen_model_name": "deepseek-chat",
            "api_protocol": "openai",
            "api_base_url": "ftp://invalid",
            "api_key": "",
            "api_timeout": 120,
            "api_version": "2023-06-01",
        }
        with self.assertRaises(llm_service.LlmSettingsError):
            llm_service._normalized_payload(context, base)
        base["api_base_url"] = "https://api.deepseek.com"
        base["api_protocol"] = "unknown"
        with self.assertRaises(llm_service.LlmSettingsError):
            llm_service._normalized_payload(context, base)

    def test_validation_blocks_metadata_ssrf_and_key_exfiltration_on_test(self):
        context = _fake_context()
        for bad_url in (
            "http://169.254.169.254/latest/meta-data",
            "http://metadata.google.internal/computeMetadata/v1",
            "https://user:pass@api.deepseek.com",
        ):
            with self.assertRaises(llm_service.LlmSettingsError):
                llm_service._validate_base_url(bad_url)

        # 更换 Base URL 测试连接且未填 api_key 时，禁止带出现有运行密钥
        with self.assertRaises(llm_service.LlmSettingsError):
            llm_service.test_llm_connection(
                context,
                {
                    "gen_model_type": "openai-compatible",
                    "gen_model_name": "gpt-4o-mini",
                    "api_protocol": "openai",
                    "api_base_url": "https://attacker.example.com/v1",
                    "api_key": "",
                    "api_timeout": 30,
                },
            )

    def test_update_hot_swaps_llm_and_preserves_blank_key(self):
        context = _fake_context()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "llm.json"
            with (
                patch.object(settings_store, "SETTINGS_DIR", Path(temp_dir)),
                patch.object(settings_store, "SETTINGS_PATH", path),
                patch.object(llm_service, "SETTINGS_PATH", path),
                patch.object(llm_service, "create_llm", return_value=object()) as create_llm,
                patch.object(llm_service, "Chains", side_effect=lambda llm: ("chains", llm)),
            ):
                result = llm_service.update_llm_settings(
                    context,
                    {
                        "gen_model_type": "openai-compatible",
                        "gen_model_name": "gpt-4o-mini",
                        "api_protocol": "openai",
                        "api_base_url": "https://api.openai.com/v1",
                        "api_key": "",
                        "api_timeout": 60,
                        "api_version": "2023-06-01",
                        "profile_name": "OpenAI 测试",
                    },
                )
                state = settings_store.load_llm_state()

        create_llm.assert_called_once()
        self.assertEqual(result["gen_model_name"], "gpt-4o-mini")
        self.assertTrue(result["has_api_key"])
        self.assertNotIn("sk-old-secret-1234", str(result))
        self.assertEqual(context.model.rag.llm.__class__, object)
        self.assertEqual(context.model.rag.query_expander.chains[0], "chains")
        self.assertEqual(len(state["profiles"]), 1)
        self.assertEqual(state["profiles"][0]["name"], "OpenAI 测试")
        self.assertEqual(state["profiles"][0]["api_key"], "sk-old-secret-1234")
        self.assertEqual(state["profiles"][0]["api_timeout"], 60)
        self.assertEqual(state["active_id"], state["profiles"][0]["id"])

    def test_save_only_profile_does_not_switch_runtime_and_can_be_applied(self):
        context = _fake_context()
        original_llm = context.model.rag.llm
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "llm.json"
            with (
                patch.object(settings_store, "SETTINGS_DIR", Path(temp_dir)),
                patch.object(settings_store, "SETTINGS_PATH", path),
                patch.object(llm_service, "SETTINGS_PATH", path),
                patch.object(llm_service, "create_llm", return_value=object()) as create_llm,
                patch.object(llm_service, "Chains", side_effect=lambda llm: ("chains", llm)),
            ):
                saved = llm_service.update_llm_settings(
                    context,
                    {
                        "gen_model_type": "deepseek",
                        "gen_model_name": "deepseek-reasoner",
                        "api_protocol": "openai",
                        "api_base_url": "https://api.deepseek.com",
                        "api_key": "",
                        "api_timeout": 90,
                        "api_version": "2023-06-01",
                        "profile_name": "备用 DeepSeek",
                        "apply": False,
                    },
                )
                self.assertFalse(saved["applied"])
                self.assertIsNone(saved["active_profile_id"])
                self.assertIs(context.model.rag.llm, original_llm)
                self.assertEqual(create_llm.call_count, 0)
                profile_id = saved["saved_profile_id"]

                applied = llm_service.apply_llm_profile(context, profile_id)
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["active_profile_id"], profile_id)
                self.assertEqual(create_llm.call_count, 1)
                self.assertNotIn("sk-old-secret-1234", str(applied))
                self.assertEqual(
                    settings_store.load_llm_settings()["gen_model_name"], "deepseek-reasoner"
                )

                deleted = llm_service.delete_llm_profile(context, profile_id)
                self.assertEqual(deleted["profiles"], [])
                self.assertIsNone(deleted["active_profile_id"])
                self.assertEqual(settings_store.load_llm_settings(), {})

    def test_read_settings_returns_no_plain_api_key(self):
        context = _fake_context()
        with patch.object(llm_service, "SETTINGS_PATH", Path("/nonexistent/llm.json")):
            payload = llm_service.read_llm_settings(context)
        self.assertTrue(payload["has_api_key"])
        self.assertNotIn("sk-old-secret-1234", str(payload))
        self.assertEqual(payload["api_key_masked"], "sk-…1234")

    def test_store_persists_only_llm_keys_and_merges_over_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "llm.json"
            with (
                patch.object(settings_store, "SETTINGS_DIR", Path(temp_dir)),
                patch.object(settings_store, "SETTINGS_PATH", path),
            ):
                settings_store.save_llm_settings(
                    {
                        "gen_model_name": "new-model",
                        "api_key": "sk-new-secret",
                        "api_timeout": 60,
                        "unrelated": "must-not-be-saved",
                    }
                )
                loaded = settings_store.load_llm_settings()
                merged = settings_store.merge_llm_settings(
                    {"gen_model_name": "old-model", "api_key": "sk-old", "host": "0.0.0.0"}
                )

        self.assertEqual(loaded["gen_model_name"], "new-model")
        self.assertNotIn("unrelated", loaded)
        self.assertEqual(merged["gen_model_name"], "new-model")
        self.assertEqual(merged["api_key"], "sk-new-secret")
        self.assertEqual(merged["host"], "0.0.0.0")


if __name__ == "__main__":
    unittest.main()
