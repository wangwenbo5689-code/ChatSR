import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.core import model_settings_store as store
from app.services import model_settings_service as svc
from app.services.llm_settings_service import LlmSettingsError


def _fake_context(emb_key: str = "sk-emb-secret-1234", rerank_key: str = "sk-rr-secret-5678"):
    config = SimpleNamespace(
        model_init_kwargs={
            "embedding_provider": "api",
            "embedding_model_name_or_path": "BAAI/bge-m3",
            "embedding_api_base_url": "https://api.siliconflow.cn/v1",
            "embedding_api_key": emb_key,
            "embedding_api_timeout": 60,
            "embedding_batch_size": 16,
            "rerank_provider": "api",
            "rerank_api_model": "BAAI/bge-reranker-v2-m3",
            "rerank_model_name_or_path": "models/bge-reranker-base",
            "rerank_api_base_url": "https://api.siliconflow.cn/v1",
            "rerank_api_key": rerank_key,
            "rerank_api_timeout": 30,
        }
    )
    emb_fn = SimpleNamespace(
        provider="api",
        model_name="BAAI/bge-m3",
        api_base_url="https://api.siliconflow.cn/v1",
        api_key=emb_key,
        timeout=60,
        batch_size=16,
        model_identifier="BAAI/bge-m3",
    )
    reranker = SimpleNamespace(
        provider="api",
        api_model="BAAI/bge-reranker-v2-m3",
        model_name_or_path="models/bge-reranker-base",
        api_base_url="https://api.siliconflow.cn/v1",
        api_key=rerank_key,
        api_timeout=30,
    )

    class _FakeHybrid:
        def __init__(self):
            self.device = "cpu"
            self.embedding_fn = emb_fn
            self.embedding_model_name_or_path = "BAAI/bge-m3"
            self.embedding_config = {"provider": "api", "api_key": emb_key}
            self.reranker = reranker
            self.rerank_config = {"provider": "api", "api_key": rerank_key}
            self.config = {}
            self.refreshed = False
            self.checked = False

        def get_embedding_status(self):
            return {
                "provider": self.embedding_fn.provider,
                "model": self.embedding_fn.model_identifier,
                "index_fingerprint": {"model": "BAAI/bge-m3", "dimension": 1024},
                "mismatch": None,
            }

        def _check_index_fingerprint(self):
            self.checked = True

        def refresh_indexes(self):
            self.refreshed = True

    hybrid = _FakeHybrid()
    hr = SimpleNamespace(
        retriever=hybrid,
        embedding_model_name_or_path="BAAI/bge-m3",
        embedding_config={},
        rerank_model_name_or_path="models/bge-reranker-base",
        rerank_config={},
    )
    rag = SimpleNamespace(
        device="cpu",
        hierarchical_retriever=hr,
        embedding_model_name_or_path="BAAI/bge-m3",
        embedding_config={"provider": "api", "api_key": emb_key},
        rerank_model_name_or_path="models/bge-reranker-base",
        rerank_config={"provider": "api", "api_key": rerank_key},
    )
    return SimpleNamespace(
        config=config,
        model=SimpleNamespace(rag=rag),
        rag_lock=threading.Lock(),
    )


class ModelSettingsTests(unittest.TestCase):
    def test_store_roundtrip_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with (
                patch.object(store, "SETTINGS_DIR", tmp_dir),
                patch.object(store, "MODEL_SETTINGS_PATH", tmp_dir / "models.json"),
            ):
                store.save_model_state(
                    {
                        "embedding": {
                            "embedding_provider": "api",
                            "embedding_model_name": "BAAI/bge-m3",
                            "embedding_api_base_url": "https://api.siliconflow.cn/v1",
                            "embedding_api_key": "sk-test-emb",
                        },
                        "rerank": {
                            "rerank_provider": "api",
                            "rerank_api_model": "BAAI/bge-reranker-v2-m3",
                            "rerank_api_base_url": "https://api.siliconflow.cn/v1",
                        },
                    }
                )
                merged = store.merge_model_settings({"embedding_provider": "local"})
                self.assertEqual(merged["embedding_provider"], "api")
                self.assertEqual(merged["embedding_model_name"], "BAAI/bge-m3")
                self.assertEqual(merged["rerank_api_model"], "BAAI/bge-reranker-v2-m3")

    def test_embedding_update_hot_swaps_and_masks_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ctx = _fake_context()
            with (
                patch.object(store, "SETTINGS_DIR", tmp_dir),
                patch.object(store, "MODEL_SETTINGS_PATH", tmp_dir / "models.json"),
                patch.object(svc, "MODEL_SETTINGS_PATH", tmp_dir / "models.json"),
            ):
                result = svc.update_embedding_settings(
                    ctx,
                    {
                        "embedding_provider": "api",
                        "embedding_model_name": "text-embedding-3-small",
                        "embedding_api_base_url": "https://api.openai.com/v1",
                        "embedding_api_key": "sk-new-openai-key-9999",
                        "embedding_api_timeout": 45,
                        "embedding_batch_size": 8,
                        "apply": True,
                    },
                )
                self.assertTrue(result["applied"])
                self.assertEqual(result["embedding_model_name"], "text-embedding-3-small")
                self.assertEqual(result["api_key_masked"], "sk-…9999")
                self.assertTrue(ctx.model.rag.hierarchical_retriever.retriever.refreshed)
                self.assertTrue(ctx.model.rag.hierarchical_retriever.retriever.checked)

    def test_rerank_update_none_disables_reranker(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ctx = _fake_context()
            with (
                patch.object(store, "SETTINGS_DIR", tmp_dir),
                patch.object(store, "MODEL_SETTINGS_PATH", tmp_dir / "models.json"),
                patch.object(svc, "MODEL_SETTINGS_PATH", tmp_dir / "models.json"),
            ):
                result = svc.update_rerank_settings(
                    ctx,
                    {
                        "rerank_provider": "none",
                        "rerank_api_timeout": 30,
                        "apply": True,
                    },
                )
                self.assertTrue(result["applied"])
                self.assertEqual(result["rerank_provider"], "none")
                self.assertIsNone(ctx.model.rag.hierarchical_retriever.retriever.reranker)

    def test_cross_origin_test_blocks_implicit_key_exfiltration(self):
        ctx = _fake_context()
        with self.assertRaises(LlmSettingsError):
            svc.test_embedding_connection(
                ctx,
                {
                    "embedding_provider": "api",
                    "embedding_model_name": "BAAI/bge-m3",
                    "embedding_api_base_url": "https://evil.example.com/v1",
                    "embedding_api_key": "",
                },
            )
            with self.assertRaises(LlmSettingsError):
                svc.test_rerank_connection(
                    ctx,
                    {
                        "rerank_provider": "api",
                        "rerank_api_model": "BAAI/bge-reranker-v2-m3",
                        "rerank_api_base_url": "https://evil.example.com/v1",
                        "rerank_api_key": "",
                    },
                )

    def test_v1_migrates_to_v2_and_supports_multi_profile_crud(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            models_path = tmp_dir / "models.json"
            models_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "embedding": {
                            "embedding_provider": "api",
                            "embedding_model_name": "BAAI/bge-m3",
                            "embedding_api_base_url": "https://api.siliconflow.cn/v1",
                            "embedding_api_key": "sk-v1-emb",
                        },
                        "rerank": {
                            "rerank_provider": "api",
                            "rerank_api_model": "BAAI/bge-reranker-v2-m3",
                            "rerank_api_base_url": "https://api.siliconflow.cn/v1",
                            "rerank_api_key": "sk-v1-rr",
                        },
                    }
                ),
                encoding="utf-8",
            )
            ctx = _fake_context()
            with (
                patch.object(store, "SETTINGS_DIR", tmp_dir),
                patch.object(store, "MODEL_SETTINGS_PATH", models_path),
                patch.object(svc, "MODEL_SETTINGS_PATH", models_path),
            ):
                emb = svc.read_embedding_settings(ctx)
                self.assertEqual(emb["profile_count"], 1)
                self.assertTrue(emb["profiles"][0]["is_active"])

                # 新建但不应用第二套嵌入配置
                saved = svc.update_embedding_settings(
                    ctx,
                    {
                        "profile_name": "OpenAI Small",
                        "embedding_provider": "api",
                        "embedding_model_name": "text-embedding-3-small",
                        "embedding_api_base_url": "https://api.openai.com/v1",
                        "embedding_api_key": "sk-openai-2",
                        "embedding_api_timeout": 45,
                        "embedding_batch_size": 8,
                        "apply": False,
                    },
                )
                self.assertFalse(saved["applied"])
                self.assertEqual(saved["profile_count"], 2)
                new_id = saved["saved_profile_id"]
                self.assertTrue(new_id)

                # 应用新建配置，再删除旧配置
                applied = svc.apply_embedding_profile(ctx, new_id)
                self.assertTrue(applied["applied"])
                self.assertEqual(applied["active_profile_id"], new_id)

                deleted = svc.delete_embedding_profile(ctx, "emb-default")
                self.assertEqual(deleted["profile_count"], 1)

                # 重排模型多配置保存/应用/删除
                rr_saved = svc.update_rerank_settings(
                    ctx,
                    {
                        "profile_name": "禁用重排",
                        "rerank_provider": "none",
                        "rerank_api_timeout": 30,
                        "apply": False,
                    },
                )
                self.assertEqual(rr_saved["profile_count"], 2)
                rr_applied = svc.apply_rerank_profile(ctx, rr_saved["saved_profile_id"])
                self.assertTrue(rr_applied["applied"])
                self.assertEqual(rr_applied["rerank_provider"], "none")
                rr_deleted = svc.delete_rerank_profile(ctx, "rrk-default")
                self.assertEqual(rr_deleted["profile_count"], 1)


if __name__ == "__main__":
    unittest.main()
