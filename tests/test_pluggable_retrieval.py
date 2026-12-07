"""可插拔跨语种 Embedding / Rerank 架构与索引指纹保护测试。"""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.chroma_similarity import (
    ApiEmbeddingFunction,
    _detect_default_max_length,
    _detect_pooling_mode,
    create_embedding_function,
)
from app.core.hierarchical_ranking import ResultReranker
from app.core.hierarchical_types import FusedResult, RetrievalResult
from app.core.hybrid_retriever import HybridRetriever


def _make_fused(doc_id: str, text: str, score: float) -> FusedResult:
    return FusedResult(
        result=RetrievalResult(id=doc_id, content=text, score=score, level="element", metadata={}),
        fused_score=score,
        source_scores={"element": score},
    )


class PluggableEmbeddingTests(unittest.TestCase):
    def test_pooling_and_max_length_auto_detection(self):
        self.assertEqual(_detect_pooling_mode("models/bge-m3"), "cls")
        self.assertEqual(_detect_pooling_mode("BAAI/bge-large-zh-v1.5"), "cls")
        self.assertEqual(_detect_pooling_mode("models/all-MiniLM-L12-v2"), "mean")
        self.assertEqual(_detect_pooling_mode("models/text2vec-base-multilingual"), "mean")
        self.assertEqual(_detect_default_max_length("models/bge-m3", None), 1024)
        self.assertEqual(_detect_default_max_length("models/all-MiniLM-L12-v2", None), 512)

        with tempfile.TemporaryDirectory() as tmp:
            pooling_dir = Path(tmp) / "1_Pooling"
            pooling_dir.mkdir(parents=True)
            (pooling_dir / "config.json").write_text(
                json.dumps({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}),
                encoding="utf-8",
            )
            self.assertEqual(_detect_pooling_mode(tmp), "cls")

    def test_api_embedding_batches_orders_and_normalizes(self):
        calls = []

        class _FakeResp:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self._payload

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, headers=None, json=None):
                calls.append((url, json["model"], list(json["input"])))
                # 故意倒序返回，验证按 index 重排
                n = len(json["input"])
                data = [
                    {"index": idx, "embedding": [3.0, 4.0] if idx % 2 == 0 else [0.0, 5.0]}
                    for idx in reversed(range(n))
                ]
                return _FakeResp({"data": data})

        with patch("httpx.Client", _FakeClient):
            fn = create_embedding_function(
                provider="api",
                model_name_or_path="BAAI/bge-m3",
                api_base_url="https://api.siliconflow.cn/v1",
                api_key="sk-test",
                batch_size=2,
            )
            self.assertIsInstance(fn, ApiEmbeddingFunction)
            vectors = fn(["a", "b", "c", "d", "e"])

        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][0], "https://api.siliconflow.cn/v1/embeddings")
        self.assertEqual(calls[0][1], "BAAI/bge-m3")
        self.assertEqual(len(vectors), 5)
        self.assertAlmostEqual(vectors[0][0], 0.6, places=5)
        self.assertAlmostEqual(vectors[0][1], 0.8, places=5)
        self.assertAlmostEqual(vectors[1][0], 0.0, places=5)
        self.assertAlmostEqual(vectors[1][1], 1.0, places=5)
        for vec in vectors:
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in vec)), 1.0, places=5)

    def test_api_embedding_requires_api_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                ApiEmbeddingFunction(api_key=None)

    def test_api_embedding_same_model_local_fallback_and_rejects_mismatched_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            same_dir = Path(tmp) / "bge-m3"
            same_dir.mkdir()
            diff_dir = Path(tmp) / "all-MiniLM-L12-v2"
            diff_dir.mkdir()

            # 不同模型目录不允许回退，防止污染 1024 维索引
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(ValueError):
                    ApiEmbeddingFunction(
                        model_name="BAAI/bge-m3",
                        api_key=None,
                        fallback_local_path=str(diff_dir),
                    )

            # 同模型目录（bge-m3 ↔ BAAI/bge-m3）在 API 异常时自动回退本地编码
            fn = ApiEmbeddingFunction(
                model_name="BAAI/bge-m3",
                api_key="sk-test",
                fallback_local_path=str(same_dir),
            )
            fake_local = MagicMock(return_value=[[0.1, 0.2]])
            with (
                patch.object(fn, "_post_batch", side_effect=RuntimeError("offline")),
                patch("app.core.chroma_similarity.ProjectEmbeddingFunction", return_value=fake_local)
                as local_cls,
            ):
                vecs = fn(["中文查询"])
            local_cls.assert_called_once()
            self.assertEqual(vecs, [[0.1, 0.2]])


class PluggableRerankerTests(unittest.TestCase):
    def test_standard_api_rerank_reorders_candidates(self):
        class _FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "results": [
                        {"index": 1, "relevance_score": 0.98},
                        {"index": 0, "relevance_score": 0.12},
                    ]
                }

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, headers=None, json=None):
                self.last = (url, json)
                return _FakeResp()

        with patch("httpx.Client", _FakeClient):
            reranker = ResultReranker(
                provider="api",
                api_base_url="https://api.siliconflow.cn/v1",
                api_key="sk-rerank",
                api_model="BAAI/bge-reranker-v2-m3",
                fallback_local=False,
            )
            items = [_make_fused("d0", "weak doc", 10.0), _make_fused("d1", "best doc", 5.0)]
            ranked = reranker.rerank(
                "query", items, original_score_weight=0.2, rerank_score_weight=0.8
            )

        self.assertEqual(ranked[0].result.id, "d1")

    def test_dashscope_native_rerank_format(self):
        captured = {}

        class _FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "output": {
                        "results": [
                            {"index": 1, "relevance_score": 0.95},
                            {"index": 0, "relevance_score": 0.2},
                        ]
                    }
                }

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, headers=None, json=None):
                captured["url"] = url
                captured["json"] = json
                return _FakeResp()

        with patch("httpx.Client", _FakeClient):
            reranker = ResultReranker(
                provider="api",
                api_base_url="https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
                api_key="sk-bailian",
                api_model="gte-rerank-v2",
                fallback_local=False,
            )
            items = [_make_fused("d0", "a", 10.0), _make_fused("d1", "b", 5.0)]
            ranked = reranker.rerank(
                "q", items, original_score_weight=0.2, rerank_score_weight=0.8
            )

        self.assertIn("input", captured["json"])
        self.assertEqual(ranked[0].result.id, "d1")

    def test_api_rerank_falls_back_to_local_on_failure(self):
        reranker = ResultReranker(
            provider="api",
            api_base_url="https://api.siliconflow.cn/v1",
            api_key="sk-test",
            api_model="BAAI/bge-reranker-v2-m3",
            fallback_local=True,
        )
        items = [_make_fused("d0", "first", 10.0), _make_fused("d1", "second", 5.0)]

        def _fake_load():
            reranker.rerank_model = object()
            reranker.rerank_tokenizer = object()

        with (
            patch.object(reranker, "_score_with_api", side_effect=RuntimeError("network down")),
            patch.object(reranker, "_load_model", side_effect=_fake_load) as load_mock,
            patch.object(
                reranker, "_rerank_with_model", return_value=[items[1], items[0]]
            ) as local_mock,
        ):
            ranked = reranker.rerank("query", items)

        load_mock.assert_called_once()
        local_mock.assert_called_once()
        self.assertEqual(ranked[0].result.id, "d1")

    def test_disabled_rerank_skips_model_loading(self):
        reranker = ResultReranker(provider="none")
        self.assertIsNone(reranker.rerank_model)
        items = [_make_fused("d0", "first", 10.0), _make_fused("d1", "second", 5.0)]
        self.assertEqual([r.result.id for r in reranker.rerank("q", items, top_k=1)], ["d0"])


class IndexFingerprintTests(unittest.TestCase):
    def test_detects_embedding_model_mismatch_and_saves_dimension(self):
        with tempfile.TemporaryDirectory() as tmp:
            retriever = HybridRetriever.__new__(HybridRetriever)
            retriever.persist_directory = tmp
            retriever.embedding_model_name_or_path = "BAAI/bge-m3"
            retriever.embedding_fn = SimpleNamespace(provider="api", model_identifier="BAAI/bge-m3")
            retriever.reranker = None
            retriever.paper_collection = MagicMock()
            retriever.paper_collection.count.return_value = 3
            retriever.element_collection = MagicMock()
            retriever.element_collection.count.return_value = 100

            (Path(tmp) / "embedding_meta.json").write_text(
                json.dumps(
                    {
                        "provider": "local",
                        "model": "all-MiniLM-L12-v2",
                        "dimension": 384,
                    }
                ),
                encoding="utf-8",
            )

            mismatch = retriever._check_index_fingerprint()
            self.assertIsNotNone(mismatch)
            self.assertEqual(mismatch["stored_model"], "all-MiniLM-L12-v2")
            self.assertEqual(mismatch["current_model"], "BAAI/bge-m3")

            # 维度冲突报错转成清晰的中文指引
            bad_collection = MagicMock()
            bad_collection.upsert.side_effect = RuntimeError(
                "Collection expecting embedding with dimension of 384, got 1024"
            )
            retriever.embedding_fn = lambda docs: [[0.1] * 1024 for _ in docs]
            with self.assertRaises(ValueError) as ctx:
                retriever.upsert_collection(bad_collection, ["1"], ["hello"], [{}])
            self.assertIn("向量维度不匹配", str(ctx.exception))


class BboxAndCitationPropagationTests(unittest.TestCase):
    def test_docling_bbox_extraction_and_source_propagation(self):
        from app.core.docling_academic_chunker import DoclingAcademicChunker
        from app.core.hierarchical_payload_builder import build_hierarchical_document_payloads
        from app.services.rag_generation_service import RagGenerationService

        chunker = DoclingAcademicChunker.__new__(DoclingAcademicChunker)
        fake_chunk = SimpleNamespace(
            meta=SimpleNamespace(
                doc_items=[
                    SimpleNamespace(
                        prov=[
                            SimpleNamespace(
                                page_no=3,
                                bbox=SimpleNamespace(l=72.123, t=540.456, r=290.789, b=480.0),
                            )
                        ]
                    )
                ]
            )
        )
        boxes = chunker._extract_bboxes(fake_chunk)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0], {"page": 3, "l": 72.12, "t": 540.46, "r": 290.79, "b": 480.0})

        payloads = build_hierarchical_document_payloads(
            doc_hash="a" * 32,
            doc_file="/tmp/demo.pdf",
            chunk_items=[
                {
                    "text": "Attention formula derivation.",
                    "metadata": {
                        "section_title": "3 Method",
                        "section_hierarchy": "3 Method",
                        "page": 3,
                        "source_type": "text",
                        "bboxes": json.dumps(boxes),
                    },
                }
            ],
        )
        self.assertEqual(payloads["element"]["metadatas"][0]["bboxes"], json.dumps(boxes))

        gen = RagGenerationService(SimpleNamespace())
        sources = gen._collect_source_details(
            ['[3] (来源: Demo Paper - 3 Method (第 3 页))\n"Attention formula derivation."'],
            reference_meta={3: {"doc_hash": "a" * 32, "bboxes": boxes}},
        )
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["index"], 1)
        self.assertEqual(sources[0]["ref_indexes"], [3])
        self.assertEqual(sources[0]["doc_hash"], "a" * 32)
        self.assertEqual(sources[0]["bboxes"], boxes)


if __name__ == "__main__":
    unittest.main()
