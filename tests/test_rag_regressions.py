import argparse
import json
import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.api.app_config import build_runtime_config
from app.core.docling_academic_chunker import DoclingAcademicChunker
from app.core.docling_extractor import DoclingExtractor, normalize_ocr_language
from app.core.hierarchical_retriever import (
    HierarchicalChromaRetriever,
    build_hierarchical_document_payloads,
)
from app.core.hierarchical_types import FusedResult, RetrievalResult
from app.core.rag import EMBEDDING_MODEL_NAME, Rag
from app.core.rag_common import (
    ACADEMIC_TOKENIZER_LOCAL_DIRNAME,
    ACADEMIC_TOKENIZER_MODEL_NAME,
)
from app.core.rag_hash_utils import file_md5_hex_32
from app.services.embedding_lifecycle_service import EmbeddingLifecycleService
from app.services.rag_document_service import RagDocumentService
from app.services.rag_generation_service import (
    ABSTAIN_MESSAGE,
    CITATION_UNRESOLVED_NOTE,
    DOCUMENT_SELECTION_REQUIRED_MESSAGE,
    RagGenerationService,
)
from app.services.rag_index_service import RagIndexService
from app.services.rag_retrieval_service import (
    DocumentSelectionRequiredError,
    RagRetrievalService,
)
from app.services.session_store import SessionStore

try:
    from fastapi.testclient import TestClient

    from app.api.fastapi_app import create_app
except ModuleNotFoundError:
    TestClient = None
    create_app = None


class DummyEmbeddingFunction:
    def name(self):
        return "dummy_embedding_function"

    def is_legacy(self):
        return False

    def __call__(self, input):
        return [[0.1, 0.2, 0.3] for _ in input]


class RagRegressionTests(unittest.TestCase):
    def test_generation_window_clamps_when_max_new_tokens_exceeds_context(self):
        safe_new_tokens, max_src_len = RagGenerationService._resolve_generation_window(
            context_len=1024,
            max_new_tokens=4096,
        )

        self.assertEqual(safe_new_tokens, 1016)
        self.assertEqual(max_src_len, 1)

    def test_predict_stream_yields_incremental_deltas(self):
        rag = Rag.__new__(Rag)
        rag.enable_history = True
        rag.use_ollama = True
        rag.logger = MagicMock()
        rag._retrieval_service = MagicMock()
        rag._retrieval_service.build_prompt_and_references.return_value = (
            "prompt",
            ['[1] (来源: Paper A - Intro (第 1 页))\n"evidence"'],
        )
        gen = RagGenerationService(rag)
        gen.stream_generate_answer = lambda **kwargs: iter(["你", "好"])

        chunks = list(gen.predict_stream("问题", history=[], history_summary=""))

        self.assertEqual(chunks[0], "你")
        self.assertEqual(chunks[1], "好")
        self.assertEqual(chunks[-1]["history"][-1][0], "问题")
        self.assertTrue(chunks[-1]["history"][-1][1].startswith("你好"))
        self.assertIn("回答引用内容", chunks[-1]["history"][-1][1])

    def test_predict_stream_abstains_when_no_evidence(self):
        rag = Rag.__new__(Rag)
        rag.enable_history = True
        rag.use_ollama = True
        rag.logger = MagicMock()
        rag._retrieval_service = MagicMock()
        rag._retrieval_service.build_prompt_and_references.return_value = ("prompt", [])
        gen = RagGenerationService(rag)
        gen.stream_generate_answer = MagicMock(return_value=iter(["不该生成"]))

        chunks = list(gen.predict_stream("问题", history=[], history_summary=""))

        self.assertEqual(chunks[0], ABSTAIN_MESSAGE)
        self.assertTrue(chunks[-1]["abstained"])
        self.assertEqual(chunks[-1]["abstain_reason"], "no_evidence")
        gen.stream_generate_answer.assert_not_called()

    def test_reference_tail_keeps_only_model_attributed_sources(self):
        rag = Rag.__new__(Rag)
        rag.chains = SimpleNamespace(reference_attribution=MagicMock())
        rag.chains.reference_attribution.invoke.return_value = "[2]"
        gen = RagGenerationService(rag)
        references = [
            '[1] (\u6765\u6e90: Paper A - Intro (\u7b2c 1 \u9875))\n"unused background"',
            '[2] (\u6765\u6e90: Paper B - Method (\u7b2c 2 \u9875))\n"used evidence"',
            '[3] (\u6765\u6e90: Paper C - Results (\u7b2c 3 \u9875))\n"related but unused"',
        ]

        tail = gen._build_reference_tail("The answer uses method evidence.", references)

        self.assertIn("Paper B - Method", tail)
        self.assertNotIn("Paper A - Intro", tail)
        self.assertNotIn("Paper C - Results", tail)

    def test_reference_tail_dedupes_same_source_from_multiple_chunks(self):
        rag = Rag.__new__(Rag)
        rag.chains = SimpleNamespace(reference_attribution=MagicMock())
        rag.chains.reference_attribution.invoke.return_value = "[3],[4]"
        gen = RagGenerationService(rag)
        references = [
            '[1] (\u6765\u6e90: Paper A - Intro (\u7b2c 1 \u9875))\n"background"',
            '[2] (\u6765\u6e90: Paper B - Method (\u7b2c 2 \u9875))\n"evidence"',
            '[3] (\u6765\u6e90: Paper C - 3.1 Encoder (\u7b2c 3 \u9875))\n"chunk one"',
            '[4] (\u6765\u6e90: Paper C - 3.1 Encoder (\u7b2c 3 \u9875))\n"chunk two"',
        ]

        tail = gen._build_reference_tail("答案引用 [3][4]。", references)

        self.assertEqual(tail.count("Paper C - 3.1 Encoder"), 1)
        self.assertNotIn("[2]", tail)

    def test_reference_tail_exposes_source_detail_with_aligned_index(self):
        rag = Rag.__new__(Rag)
        rag.chains = SimpleNamespace(reference_attribution=MagicMock())
        rag.chains.reference_attribution.invoke.return_value = "[1, 2]"
        gen = RagGenerationService(rag)
        references = [
            "[1] (\u6765\u6e90: Paper C - 3.1 Encoder (\u7b2c 3 \u9875))\n"
            '"【文本段落信息】\n来源论文: Paper C\n所属章节: 3.1 Encoder\n位置: 第3页\n类型: text\n\n【内容】\nchunk one\n\n【上下文】\nneighbor context"',
            '[2] (\u6765\u6e90: Paper C - 3.1 Encoder (\u7b2c 3 \u9875))\n"chunk two"',
        ]

        tail, sources = gen._ensure_reference_tail_with_sources("答案引用 [1][2]。", references)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["index"], 1)
        self.assertEqual(sources[0]["doc_title"], "Paper C")
        self.assertEqual(sources[0]["section_title"], "3.1 Encoder")
        self.assertEqual(sources[0]["page"], 3)
        self.assertIn("chunk one", sources[0]["text"])
        self.assertIn("chunk two", sources[0]["text"])
        self.assertNotIn("文本段落信息", sources[0]["text"])
        self.assertNotIn("neighbor context", sources[0]["text"])
        self.assertNotIn("上下文", sources[0]["text"])
        self.assertIn("[1] Paper C - 3.1 Encoder", tail)

    def test_reference_tail_falls_back_when_attribution_is_unparseable(self):
        rag = Rag.__new__(Rag)
        rag.chains = SimpleNamespace(reference_attribution=MagicMock())
        rag.chains.reference_attribution.invoke.return_value = "not sure"
        gen = RagGenerationService(rag)
        references = [
            '[1] (\u6765\u6e90: Paper A - Intro (\u7b2c 1 \u9875))\n"background"',
            '[2] (\u6765\u6e90: Paper B - Method (\u7b2c 2 \u9875))\n"evidence"',
        ]

        tail = gen._build_reference_tail("The answer.", references)

        # 未解析时应显式标注“全部来源仅供参考”，而不是把全部来源伪装成已引用
        self.assertIn(CITATION_UNRESOLVED_NOTE, tail)
        self.assertIn("Paper A - Intro", tail)
        self.assertIn("Paper B - Method", tail)

    def test_reference_tail_prefers_answer_citation_markers_over_full_dump(self):
        rag = Rag.__new__(Rag)
        rag.chains = SimpleNamespace(reference_attribution=MagicMock())
        rag.chains.reference_attribution.invoke.return_value = "not sure"
        gen = RagGenerationService(rag)
        references = [
            '[1] (\u6765\u6e90: Paper A - Intro (\u7b2c 1 \u9875))\n"background"',
            '[2] (\u6765\u6e90: Paper B - Method (\u7b2c 2 \u9875))\n"evidence"',
        ]

        tail = gen._build_reference_tail("方法细节见 [2]。", references)

        self.assertIn("Paper B - Method", tail)
        self.assertNotIn("Paper A - Intro", tail)
        self.assertNotIn(CITATION_UNRESOLVED_NOTE, tail)

    def test_document_overview_without_selected_doc_prompts_without_retrieval(self):
        rag = Rag.__new__(Rag)
        rag.enable_history = True
        rag.use_ollama = True
        rag.logger = MagicMock()
        rag._retrieval_service = MagicMock()
        gen = RagGenerationService(rag)
        gen.stream_generate_answer = MagicMock(return_value=iter(["bad"]))

        chunks = list(
            gen.predict_stream(
                "summarize the whole paper",
                history=[],
                history_summary="",
                intent="document_overview",
                selected_doc_paths=[],
            )
        )

        self.assertEqual(chunks[0], DOCUMENT_SELECTION_REQUIRED_MESSAGE)
        self.assertEqual(
            chunks[-1]["history"],
            [["summarize the whole paper", DOCUMENT_SELECTION_REQUIRED_MESSAGE]],
        )
        rag._retrieval_service.build_prompt_and_references.assert_not_called()
        gen.stream_generate_answer.assert_not_called()

    def test_document_overview_with_multiple_selected_docs_prompts_without_retrieval(self):
        rag = Rag.__new__(Rag)
        rag.enable_history = True
        rag.use_ollama = True
        rag.logger = MagicMock()
        rag._retrieval_service = MagicMock()
        gen = RagGenerationService(rag)
        gen.stream_generate_answer = MagicMock(return_value=iter(["bad"]))

        chunks = list(
            gen.predict_stream(
                "summarize the whole paper",
                history=[],
                history_summary="",
                intent="document_overview",
                selected_doc_paths=["/tmp/a.pdf", "/tmp/b.pdf"],
            )
        )

        self.assertEqual(chunks[0], DocumentSelectionRequiredError.SINGLE_DOCUMENT_MESSAGE)
        rag._retrieval_service.build_prompt_and_references.assert_not_called()
        gen.stream_generate_answer.assert_not_called()

    def test_predict_uses_public_history_compression_method(self):
        rag = Rag.__new__(Rag)
        rag.enable_history = True
        rag.use_ollama = True
        rag.logger = MagicMock()
        rag.history = []
        rag.history_summary = ""
        rag._retrieval_service = MagicMock()
        rag._retrieval_service.build_prompt_and_references.return_value = ("prompt", ["ref"])
        rag.compress_history_if_needed = lambda history, history_summary: (
            history + [["summary", "done"]],
            "compressed",
        )
        gen = RagGenerationService(rag)
        gen.stream_generate_answer = lambda **kwargs: iter(["答", "案"])

        response, refs = gen.predict("问题")

        self.assertTrue(response.startswith("答案"))
        self.assertIn("回答引用内容", response)
        self.assertEqual(refs, ["ref"])
        self.assertEqual(rag.history_summary, "compressed")
        self.assertEqual(rag.history[-1], ["summary", "done"])

    @patch("app.services.rag_ingestion_service.file_md5_hex_32", return_value="doc-1")
    def test_add_corpus_skips_already_indexed_document(self, _hash_patch):
        rag = Rag.__new__(Rag)
        rag.chunk_metadata = {"0": {"doc_hash": "doc-1"}}
        rag.hierarchical_retriever = MagicMock()
        rag.hierarchical_retriever.get_index_counts.return_value = {
            "paper": 0,
            "section": 0,
            "element": 0,
        }
        rag._document_service = MagicMock()
        rag._index_service = MagicMock()
        rag._index_service.is_doc_indexed.return_value = True

        rag.add_corpus(["/tmp/demo.pdf"])

        rag._document_service.build_doc_chunks.assert_not_called()
        rag._index_service.merge_corpus_files.assert_called_once_with(["/tmp/demo.pdf"])
        rag._index_service.sync_runtime_indexes.assert_not_called()

    @patch("app.services.rag_ingestion_service.file_md5_hex_32", return_value="doc-1")
    def test_add_corpus_does_not_persist_temp_files_when_disabled(self, _hash_patch):
        rag = Rag.__new__(Rag)
        rag.chunk_metadata = {}
        rag.hierarchical_retriever = MagicMock()
        rag.hierarchical_retriever.get_index_counts.return_value = {
            "paper": 1,
            "section": 1,
            "element": 1,
        }
        rag._document_service = MagicMock()
        rag._document_service.build_doc_chunks.return_value = [
            {"text": "t", "metadata": {"doc_hash": "doc-1"}}
        ]
        rag._index_service = MagicMock()
        rag._index_service.is_doc_indexed.return_value = False

        rag.add_corpus(["/tmp/upload.pdf"], persist_files=False)

        rag._index_service.merge_corpus_files.assert_not_called()
        rag._index_service.sync_runtime_indexes.assert_called_once()

    def test_hash_uses_full_file_content(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            same_prefix = b"A" * (1024 * 1024)
            first_path = str(Path(temp_dir) / "a.bin")
            second_path = str(Path(temp_dir) / "b.bin")
            with open(first_path, "wb") as first:
                first.write(same_prefix + b"FIRST")
            with open(second_path, "wb") as second:
                second.write(same_prefix + b"SECOND")

            first_hash = file_md5_hex_32(first_path)
            second_hash = file_md5_hex_32(second_path)

        self.assertNotEqual(first_hash, second_hash)

    def test_save_and_load_embedding_state_keep_runtime_indexes_in_sync(self):
        rag = Rag.__new__(Rag)
        rag.hierarchical_retriever = MagicMock()
        rag.corpus_files = ["/tmp/demo.pdf"]
        rag.save_corpus_emb_dir = "/tmp/cache"
        rag.chroma_persist_directory = "/tmp/cache/chroma"
        rag._index_service = MagicMock()

        save_dir = rag.save_corpus_emb()

        self.assertEqual(save_dir, "/tmp/cache/chroma")
        rag.hierarchical_retriever.save_persist_directory.assert_called_once_with(
            "/tmp/cache/chroma"
        )
        rag._index_service.switch_persist_directory.assert_called_once_with("/tmp/cache/chroma")

        rag.hierarchical_retriever.load_persist_directory.reset_mock()
        rag._index_service.switch_persist_directory.reset_mock()

        rag.load_corpus_emb("/tmp/cache/chroma")

        rag.hierarchical_retriever.load_persist_directory.assert_called_once_with(
            "/tmp/cache/chroma"
        )
        rag._index_service.switch_persist_directory.assert_called_once_with("/tmp/cache/chroma")

        with self.assertRaises(ValueError):
            rag.load_corpus_emb("/tmp/cache/old-snapshot")

    def test_get_reference_results_uses_hierarchical_main_path(self):
        rag = Rag.__new__(Rag)
        rag._expand_query = lambda query: [query]
        rag.query_expander = SimpleNamespace(classify_intent=lambda _query: "fact_qa")
        rag.hierarchical_retriever = MagicMock()
        rag.hierarchical_retriever.retrieve_child_candidates.return_value = [
            FusedResult(
                result=RetrievalResult(
                    id="elem-a",
                    content="层级结果A",
                    score=1.0,
                    level="element",
                    metadata={"section_title": "Intro"},
                ),
                fused_score=1.0,
                source_scores={},
            )
        ]
        rag.hierarchical_retriever.build_context_from_fused_results.return_value = {
            "blocks": ["层级结果A"],
            "citations": [{"section_title": "Intro"}],
        }

        retrieval = RagRetrievalService(rag)

        refs = retrieval.get_reference_results("残差连接")

        self.assertEqual(refs, [{"text": "层级结果A", "metadata": {"section_title": "Intro"}}])

    def test_get_reference_results_requires_selected_doc_for_document_overview(self):
        rag = Rag.__new__(Rag)
        rag.query_expander = SimpleNamespace(classify_intent=lambda _query: "document_overview")
        rag.hierarchical_retriever = MagicMock()

        retrieval = RagRetrievalService(rag)

        with self.assertRaises(DocumentSelectionRequiredError):
            retrieval.get_reference_results("summarize the whole paper", intent="document_overview")

        rag.hierarchical_retriever.retrieve.assert_not_called()

    @patch("app.services.rag_retrieval_service.file_md5_hex_32", return_value="hash-a")
    def test_get_reference_results_uses_document_overview_packet_without_expansion(
        self, _hash_patch
    ):
        rag = Rag.__new__(Rag)
        rag._expand_query = MagicMock(side_effect=AssertionError("query expansion should not run"))
        rag.query_expander = SimpleNamespace(classify_intent=lambda _query: "document_overview")
        rag.hierarchical_retriever = MagicMock()
        rag.hierarchical_retriever.build_document_overview_context.return_value = {
            "blocks": ["document overview packet"],
            "citations": [{"paper_title": "Paper A", "section_title": "全文概述"}],
        }

        retrieval = RagRetrievalService(rag)

        refs = retrieval.get_reference_results(
            "summarize the whole paper",
            selected_doc_paths=["/tmp/a.pdf"],
            intent="document_overview",
        )

        self.assertEqual(refs[0]["text"], "document overview packet")
        rag.hierarchical_retriever.build_document_overview_context.assert_called_once_with(
            doc_hash="hash-a",
            query="summarize the whole paper",
        )
        rag.hierarchical_retriever.retrieve.assert_not_called()
        rag._expand_query.assert_not_called()

    @patch("app.services.rag_retrieval_service.file_md5_hex_32")
    def test_get_reference_results_requires_exactly_one_doc_for_document_overview(self, hash_patch):
        rag = Rag.__new__(Rag)
        rag.query_expander = SimpleNamespace(classify_intent=lambda _query: "document_overview")
        rag.hierarchical_retriever = MagicMock()
        hash_patch.side_effect = lambda path: {"a.pdf": "hash-a", "b.pdf": "hash-b"}[path]

        retrieval = RagRetrievalService(rag)

        with self.assertRaises(DocumentSelectionRequiredError) as ctx:
            retrieval.get_reference_results(
                "summarize the whole paper",
                selected_doc_paths=["a.pdf", "b.pdf"],
                intent="document_overview",
            )

        self.assertEqual(str(ctx.exception), DocumentSelectionRequiredError.SINGLE_DOCUMENT_MESSAGE)
        rag.hierarchical_retriever.build_document_overview_context.assert_not_called()

    @patch("app.services.rag_retrieval_service.file_md5_hex_32")
    def test_get_reference_results_passes_selected_doc_hashes(self, hash_patch):
        rag = Rag.__new__(Rag)
        rag._expand_query = lambda query: [query]
        rag.query_expander = SimpleNamespace(classify_intent=lambda _query: "fact_qa")
        rag.hierarchical_retriever = MagicMock()
        hash_patch.side_effect = lambda path: {
            "/tmp/a.pdf": "hash-a",
            "/tmp/b.pdf": "hash-b",
        }[path]

        retrieval = RagRetrievalService(rag)
        captured = {}

        def fake_retrieve_child_candidates(query, topn, allowed_doc_hashes=None, intent=None):
            captured["query"] = query
            captured["topn"] = topn
            captured["allowed_doc_hashes"] = allowed_doc_hashes
            captured["intent"] = intent
            return [
                FusedResult(
                    result=RetrievalResult(
                        id="elem-a",
                        content="命中A",
                        score=1.0,
                        level="element",
                        metadata={"section_title": "Intro"},
                    ),
                    fused_score=1.0,
                    source_scores={},
                )
            ]

        rag.hierarchical_retriever.retrieve_child_candidates.side_effect = (
            fake_retrieve_child_candidates
        )
        rag.hierarchical_retriever.build_context_from_fused_results.return_value = {
            "blocks": ["命中A"],
            "citations": [{"section_title": "Intro"}],
        }

        refs = retrieval.get_reference_results(
            "残差连接",
            selected_doc_paths=["/tmp/a.pdf", "/tmp/b.pdf"],
        )

        self.assertEqual(captured["query"], "残差连接")
        self.assertEqual(captured["allowed_doc_hashes"], {"hash-a", "hash-b"})
        self.assertEqual(captured["intent"], "fact_qa")
        self.assertEqual(refs, [{"text": "命中A", "metadata": {"section_title": "Intro"}}])

    def test_get_reference_results_uses_english_sub_queries_for_fact_qa(self):
        rag = Rag.__new__(Rag)
        rag._expand_query = MagicMock(
            side_effect=AssertionError("fact_qa should use English rewrite queries")
        )
        generate_summary = MagicMock(return_value="q1\nq2\nq3")

        rag.query_expander = SimpleNamespace(
            classify_intent=lambda _query: "fact_qa",
        )
        rag.chains = SimpleNamespace(generate_text=generate_summary)
        rag.hierarchical_retriever = MagicMock()

        retrieval = RagRetrievalService(rag)
        retrieval.strategy = {
            "dynamic_selection": {"fact_qa": {"keep_ratio": 0.0, "min_keep": 2, "max_keep": 6}}
        }
        captured_queries = []

        def make_item(item_id, score):
            return FusedResult(
                result=RetrievalResult(
                    id=item_id,
                    content=item_id,
                    score=score,
                    level="element",
                    metadata={"section_title": item_id},
                ),
                fused_score=score,
                source_scores={},
            )

        def fake_retrieve_child_candidates(query, topn, allowed_doc_hashes=None, intent=None):
            _ = topn, allowed_doc_hashes, intent
            captured_queries.append(query)
            if query == "q1":
                return [make_item("A", 0.9), make_item("B", 0.8), make_item("C", 0.7)]
            if query == "q2":
                return [make_item("A", 0.7), make_item("D", 0.6)]
            return [make_item("A", 0.5)]

        captured_final = {}

        def fake_build_context(final, query):
            captured_final["ids"] = [item.result.id for item in final]
            captured_final["scores"] = [item.fused_score for item in final]
            captured_final["source_scores"] = [item.source_scores for item in final]
            return {
                "blocks": [item.result.content for item in final],
                "citations": [item.result.metadata for item in final],
            }

        rag.hierarchical_retriever.retrieve_child_candidates.side_effect = (
            fake_retrieve_child_candidates
        )
        rag.hierarchical_retriever.build_context_from_fused_results.side_effect = fake_build_context

        refs = retrieval.get_reference_results("残差连接")

        self.assertEqual(captured_final["ids"][0], "A")
        self.assertEqual(captured_queries, ["q1", "q2", "q3"])
        generate_summary.assert_called_once()
        self.assertIn("Return at most 3 sub-queries", generate_summary.call_args.args[0])
        rag._expand_query.assert_not_called()
        self.assertIn("cross_query_rrf", captured_final["source_scores"][0])
        self.assertGreater(captured_final["scores"][0], captured_final["scores"][1])
        self.assertEqual(refs[0], {"text": "A", "metadata": {"section_title": "A"}})

    def test_fact_qa_english_sub_queries_keep_at_most_three_queries_by_default(self):
        rag = Rag.__new__(Rag)
        generate_summary = MagicMock(
            return_value="\n".join(
                f"{idx + 1}. English query: subquery {idx} rewritten" for idx in range(7)
            )
        )
        rag.query_expander = SimpleNamespace()
        rag.chains = SimpleNamespace(generate_text=generate_summary)
        retrieval = RagRetrievalService(rag)

        queries = retrieval._build_fact_english_queries("ignored")

        self.assertEqual(len(queries), 3)
        self.assertEqual(queries[0], "subquery 0 rewritten")
        self.assertTrue(all("English query" not in query for query in queries))
        generate_summary.assert_called_once()
        self.assertIn("Return at most 3 sub-queries", generate_summary.call_args.args[0])

    def test_fact_qa_variant_limit_is_configurable_via_retrieval_strategy(self):
        rag = Rag.__new__(Rag)
        generate_summary = MagicMock(
            return_value="\n".join(
                f"{idx + 1}. English query: subquery {idx} rewritten" for idx in range(7)
            )
        )
        rag.query_expander = SimpleNamespace()
        rag.chains = SimpleNamespace(generate_text=generate_summary)
        retrieval = RagRetrievalService(rag)
        retrieval.strategy = {"fact_query_max_variants": 5}

        queries = retrieval._build_fact_english_queries("ignored")

        self.assertEqual(len(queries), 5)
        self.assertIn("Return at most 5 sub-queries", generate_summary.call_args.args[0])

    def test_general_overview_english_rewrite_keeps_at_most_two_variants_by_default(self):
        rag = Rag.__new__(Rag)
        generate_summary = MagicMock(
            return_value="\n".join(
                f"{idx + 1}. English retrieval query: overview rewrite {idx}" for idx in range(6)
            )
        )
        rag.query_expander = SimpleNamespace()
        rag.chains = SimpleNamespace(generate_text=generate_summary)
        retrieval = RagRetrievalService(rag)

        queries = retrieval._build_general_overview_english_queries("ignored")

        self.assertEqual(len(queries), 2)
        self.assertEqual(queries[0], "overview rewrite 0")
        self.assertTrue(all("English retrieval query" not in query for query in queries))
        generate_summary.assert_called_once()
        self.assertIn("Return at most 2 rewritten queries", generate_summary.call_args.args[0])
        self.assertIn("not a separate sub-question", generate_summary.call_args.args[0])

    def test_general_overview_uses_english_rewrite_queries_for_parent_retrieval(self):
        rag = Rag.__new__(Rag)
        rag._expand_query = MagicMock(
            side_effect=AssertionError("general_overview should use English rewrite queries")
        )
        generate_summary = MagicMock(
            return_value="\n".join(f"overview rewrite {idx}" for idx in range(5))
        )

        rag.query_expander = SimpleNamespace(
            classify_intent=lambda _query: "general_overview",
        )
        rag.chains = SimpleNamespace(generate_text=generate_summary)
        rag.hierarchical_retriever = MagicMock()

        retrieval = RagRetrievalService(rag)
        captured_queries = []

        def make_item(query):
            return FusedResult(
                result=RetrievalResult(
                    id=query,
                    content=query,
                    score=1.0,
                    level="section",
                    metadata={"section_title": query},
                ),
                fused_score=1.0,
                source_scores={},
            )

        def fake_retrieve_parent_candidates(query, topn, allowed_doc_hashes=None, intent=None):
            _ = topn, allowed_doc_hashes, intent
            captured_queries.append(query)
            return [make_item(query)]

        rag.hierarchical_retriever.retrieve_parent_candidates.side_effect = (
            fake_retrieve_parent_candidates
        )
        rag.hierarchical_retriever.build_context_from_parents.return_value = {
            "blocks": ["overview topic 0"],
            "citations": [{"section_title": "overview topic 0"}],
        }

        refs = retrieval.get_reference_results("ignored", intent="general_overview")

        self.assertEqual(
            captured_queries,
            [
                "overview rewrite 0",
                "overview rewrite 1",
            ],
        )
        generate_summary.assert_called_once()
        self.assertIn("Return at most 2 rewritten queries", generate_summary.call_args.args[0])
        self.assertIn("not a separate sub-question", generate_summary.call_args.args[0])
        rag._expand_query.assert_not_called()
        self.assertEqual(
            refs, [{"text": "overview topic 0", "metadata": {"section_title": "overview topic 0"}}]
        )

    def test_get_reference_results_prefers_structured_blocks_over_display_context(self):
        rag = Rag.__new__(Rag)
        rag._expand_query = lambda query: [query]
        rag.query_expander = SimpleNamespace(classify_intent=lambda _query: "general_overview")
        rag.hierarchical_retriever = MagicMock()

        def make_item(item_id, score):
            return FusedResult(
                result=RetrievalResult(
                    id=item_id,
                    content=item_id,
                    score=score,
                    level="section",
                    metadata={"section_title": item_id},
                ),
                fused_score=score,
                source_scores={},
            )

        rag.hierarchical_retriever.retrieve_parent_candidates.return_value = [
            make_item("sec-a", 1.0)
        ]
        rag.hierarchical_retriever.build_context_from_parents.return_value = {
            "context": "用户问题: q\n\n相关文献内容:\n" + "=" * 50 + "\n包装文本",
            "blocks": ["块A", "块B"],
        }

        retrieval = RagRetrievalService(rag)

        refs = retrieval.get_reference_results("残差连接")

        self.assertEqual(refs, [{"text": "块A", "metadata": {}}, {"text": "块B", "metadata": {}}])


class HierarchicalRetrieverPersistenceTests(unittest.TestCase):
    @patch("app.core.hierarchical_ranking.ResultReranker._load_model", return_value=None)
    @patch(
        "app.core.hybrid_retriever.ProjectEmbeddingFunction",
        return_value=DummyEmbeddingFunction(),
    )
    def test_save_corpus_embeddings_preserves_hierarchical_collections(
        self, _embedding_patch, _reranker_patch
    ):
        # Windows 下 Chroma 的 sqlite 连接可能短暂占用临时目录文件，清理容错避免 WinError 32
        with (
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as source_dir,
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as target_dir,
        ):
            retriever = HierarchicalChromaRetriever(
                persist_directory=source_dir,
                embedding_model_name_or_path="dummy",
                device="cpu",
            )
            retriever.index_document(
                doc_hash="doc-1",
                doc_file="/tmp/demo.pdf",
                chunk_items=[
                    {
                        "text": "attention residual block",
                        "metadata": {"section_title": "Intro", "source_type": "text", "page": 2},
                    }
                ],
            )
            retriever.save_persist_directory(target_dir)

            reloaded = HierarchicalChromaRetriever(
                persist_directory=target_dir,
                embedding_model_name_or_path="dummy",
                device="cpu",
            )
            self.assertIn("doc-1_paper", reloaded.retriever.paper_collection.get().get("ids", []))
            self.assertIn(
                "doc-1_paper_sec_0", reloaded.retriever.section_collection.get().get("ids", [])
            )
            self.assertIn(
                "doc-1_paper_sec_0_elem_0",
                reloaded.retriever.element_collection.get().get("ids", []),
            )


class RagDocumentServiceRefactorTests(unittest.TestCase):
    @patch("app.core.docling_academic_chunker.load_hybrid_chunker")
    def test_docling_academic_chunker_counts_tokens_with_tokenizer(self, hybrid_chunker_patch):
        hybrid_chunker_patch.return_value = MagicMock()

        class FakeTokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": [101, 11, 22, 33, 102]}

        with patch(
            "app.core.docling_academic_chunker.DoclingAcademicChunker._load_tokenizer_local_first",
            return_value=FakeTokenizer(),
        ):
            chunker = DoclingAcademicChunker(config={"max_tokens": 256, "overlap_tokens": 32})

        self.assertEqual(chunker._count_tokens("任意文本"), 5)

    @patch(
        "app.core.docling_academic_chunker.DoclingAcademicChunker._load_tokenizer_local_first",
        return_value=None,
    )
    @patch("app.core.docling_academic_chunker.load_hybrid_chunker")
    def test_docling_academic_chunker_explicitly_enables_merge_peers(
        self, hybrid_chunker_patch, _tokenizer_patch
    ):
        hybrid_chunker_cls = MagicMock()
        hybrid_chunker_patch.return_value = hybrid_chunker_cls

        DoclingAcademicChunker(config={"max_tokens": 256, "overlap_tokens": 32})

        hybrid_chunker_cls.assert_called_once()
        self.assertTrue(hybrid_chunker_cls.call_args.kwargs["merge_peers"])

    @patch("app.services.rag_document_service.create_docling_academic_chunker")
    def test_docling_chunker_uses_embedding_tokenizer_configuration(self, create_chunker_patch):
        rag = MagicMock()
        rag.docling_academic_chunker = None
        rag.docling_extractor = object()
        rag.chunk_size = 256
        rag.chunk_overlap = 32
        rag.save_corpus_emb_dir = "/tmp/cache"
        rag.embedding_local_fallback_path = None
        rag.embedding_model_name = None

        service = RagDocumentService(rag)
        service.ensure_docling_academic_chunker()

        create_chunker_patch.assert_called_once()
        config = create_chunker_patch.call_args.args[0]
        bge_m3_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "bge-m3"
        )
        if os.path.isdir(bge_m3_dir):
            self.assertEqual(os.path.basename(config["tokenizer_local_dir"]), "bge-m3")
        else:
            self.assertEqual(config["tokenizer_model"], EMBEDDING_MODEL_NAME)
            self.assertEqual(config["tokenizer_model"], ACADEMIC_TOKENIZER_MODEL_NAME)
            self.assertEqual(
                config["tokenizer_local_dir"],
                os.path.join("/tmp/cache", "models", "all-MiniLM-L12-v2"),
            )
            self.assertEqual(
                os.path.basename(config["tokenizer_local_dir"]), ACADEMIC_TOKENIZER_LOCAL_DIRNAME
            )

    def test_build_doc_chunks_uses_hybrid_chunks_directly(self):
        rag = MagicMock()
        rag.chunk_size = 256
        rag.chunk_overlap = 32
        rag.save_corpus_emb_dir = "/tmp/cache"
        rag.docling_extractor = MagicMock()
        rag.docling_extractor.extract_document.return_value = object()
        rag.docling_academic_chunker = MagicMock()
        rag.docling_academic_chunker.chunk_document.return_value = [
            (
                "attention residual block",
                {
                    "section_title": "Intro",
                    "section_hierarchy": "Intro",
                    "source_type": "text",
                    "page": 2,
                },
            )
        ]

        service = RagDocumentService(rag)
        items = service.build_doc_chunks("/tmp/demo.pdf", "doc-1")

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["text"], "attention residual block")
        self.assertEqual(items[0]["metadata"]["doc_hash"], "doc-1")
        self.assertEqual(items[0]["metadata"]["doc_file"], "/tmp/demo.pdf")


class DoclingMetadataExtractionTests(unittest.TestCase):
    def test_normalize_ocr_language_maps_to_ppocr_codes(self):
        # RapidOCR 只认 PP-OCR 原生代码，BCP-47 写法会触发 OcrLanguageNotSupportedError
        self.assertEqual(normalize_ocr_language("zh-CN"), "ch")
        self.assertEqual(normalize_ocr_language("zh-Hans"), "ch")
        self.assertEqual(normalize_ocr_language("zh-Hant"), "chinese_cht")
        self.assertEqual(normalize_ocr_language("en-US"), "en")
        self.assertEqual(normalize_ocr_language("ja-JP"), "japan")

    def test_docling_extractor_safe_page_reads_prov_page_number(self):
        item = SimpleNamespace(prov=[{"page_no": 7}])

        self.assertEqual(DoclingExtractor._safe_page(item), 7)

    @patch(
        "app.core.docling_academic_chunker.DoclingAcademicChunker._load_tokenizer_local_first",
        return_value=None,
    )
    @patch("app.core.docling_academic_chunker.load_hybrid_chunker")
    def test_docling_academic_chunker_reads_section_and_page_from_docling_meta(
        self, hybrid_chunker_patch, _tokenizer_patch
    ):
        chunk = SimpleNamespace(
            text="Residual learning eases optimization.",
            meta=SimpleNamespace(
                headings=["1. Introduction"],
                doc_items=[{"prov": [{"page_no": 3}]}],
            ),
        )

        class FakeHybridChunker:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def chunk(self, _doc):
                return [chunk]

        hybrid_chunker_patch.return_value = FakeHybridChunker

        chunker = DoclingAcademicChunker(config={"max_tokens": 256, "overlap_tokens": 32})
        chunks = chunker.chunk_document(object())

        self.assertEqual(len(chunks), 1)
        text, metadata = chunks[0]
        self.assertEqual(text, "Residual learning eases optimization.")
        self.assertEqual(metadata["section_title"], "1. Introduction")
        self.assertEqual(metadata["section_hierarchy"], "1. Introduction")
        self.assertEqual(metadata["page"], 3)

    @patch(
        "app.core.docling_academic_chunker.DoclingAcademicChunker._load_tokenizer_local_first",
        return_value=None,
    )
    @patch("app.core.docling_academic_chunker.load_hybrid_chunker")
    def test_docling_academic_chunker_detects_table_from_doc_items_labels(
        self, hybrid_chunker_patch, _tokenizer_patch
    ):
        chunk = SimpleNamespace(
            text="table row",
            meta=SimpleNamespace(
                headings=["2. Results"],
                doc_items=[{"label": "table", "prov": [{"page_no": 4}]}],
            ),
        )

        class FakeHybridChunker:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def chunk(self, _doc):
                return [chunk]

        hybrid_chunker_patch.return_value = FakeHybridChunker
        chunker = DoclingAcademicChunker(config={"max_tokens": 256, "overlap_tokens": 32})
        chunks = chunker.chunk_document(object())

        self.assertEqual(len(chunks), 1)
        _, metadata = chunks[0]
        self.assertEqual(metadata["source_type"], "table")
        self.assertEqual(metadata["page"], 4)

    @patch(
        "app.core.docling_academic_chunker.DoclingAcademicChunker._load_tokenizer_local_first",
        return_value=None,
    )
    @patch("app.core.docling_academic_chunker.load_hybrid_chunker")
    def test_docling_academic_chunker_keeps_table_chunk_independent(
        self, hybrid_chunker_patch, _tokenizer_patch
    ):
        table_chunk = SimpleNamespace(
            text="r1 c1",
            meta=SimpleNamespace(
                headings=["2. Results"],
                doc_items=[{"label": "table"}],
            ),
        )
        text_chunk = SimpleNamespace(
            text="short explanation",
            meta=SimpleNamespace(
                headings=["2. Results"],
                doc_items=[{"label": "text"}],
            ),
        )

        class FakeHybridChunker:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def chunk(self, _doc):
                return [table_chunk, text_chunk]

        hybrid_chunker_patch.return_value = FakeHybridChunker
        chunker = DoclingAcademicChunker(config={"max_tokens": 256, "overlap_tokens": 32})
        chunks = chunker.chunk_document(object())

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0][1]["source_type"], "table")
        self.assertEqual(chunks[1][1]["source_type"], "text")


class RagServiceLocatorRefactorTests(unittest.TestCase):
    def test_document_service_is_initialized(self):
        rag = Rag.__new__(Rag)
        rag.logger = None

        from app.services.rag_document_service import RagDocumentService

        rag._document_service = RagDocumentService(rag)

        self.assertIsInstance(rag._document_service, RagDocumentService)


class SessionMemoryTests(unittest.TestCase):
    def test_turn_updates_structured_memory_and_prompt_block(self):
        from app.core.session_memory import (
            build_session_memory_block,
            update_session_memory,
        )

        memory = update_session_memory(
            None,
            question="Transformer 的多头注意力怎么计算？",
            answer="多头注意力把查询、键、值投影到多个子空间并行计算。\n\n回答引用内容：\n[1] Attention Is All You Need.pdf - 3.2.1 Scaled Dot-Product Attention (第 3 页)",
            sources=[
                {
                    "index": 1,
                    "source": "Attention Is All You Need.pdf - 3.2.1 Scaled Dot-Product Attention (第 3 页)",
                    "doc_title": "Attention Is All You Need.pdf",
                    "section_title": "3.2.1 Scaled Dot-Product Attention",
                    "page": 3,
                    "text": "quoted",
                }
            ],
            scope={
                "selected_doc_paths": [r"E:\papers\Attention Is All You Need.pdf"],
                "tags": ["Transformer"],
                "year_from": 2017,
                "year_to": 2017,
                "favorite_only": False,
            },
        )

        self.assertEqual(memory["topic"], "Transformer 的多头注意力怎么计算？")
        self.assertEqual(len(memory["answered_points"]), 1)
        self.assertEqual(
            memory["answered_points"][0]["question"],
            "Transformer 的多头注意力怎么计算？",
        )
        block = build_session_memory_block(memory)

        self.assertIn("研究主题：", block)
        self.assertIn("已确认结论（仅用于承接，不作事实依据）：", block)
        self.assertNotIn("检索范围：", block)
        self.assertNotIn("Attention Is All You Need.pdf", block)
        self.assertNotIn("回答引用内容：", block)
        self.assertNotIn("[1]", block)

    def test_insufficient_answer_is_recorded_as_open_question(self):
        from app.core.session_memory import update_session_memory

        memory = update_session_memory(
            None,
            question="这篇论文在 ImageNet 上的准确率是多少？",
            answer="当前背景知识不足，缺少 ImageNet 实验数据。",
            sources=[
                {
                    "index": 1,
                    "doc_title": "Paper.pdf",
                    "section_title": "Experiments",
                    "page": 5,
                    "text": "quoted",
                }
            ],
            abstained=False,
        )

        self.assertEqual(len(memory["open_questions"]), 1)
        self.assertEqual(
            memory["open_questions"][0]["question"], "这篇论文在 ImageNet 上的准确率是多少？"
        )
        self.assertEqual(memory["answered_points"], [])

    def test_duplicate_question_keeps_latest_answer_and_drops_open_question(self):
        from app.core.session_memory import update_session_memory

        def source(title: str):
            return {
                "doc_title": title,
                "section_title": "Method",
                "page": 2,
                "text": "quoted",
            }

        question = "这个方法的核心机制是什么？"
        memory = update_session_memory(
            None,
            question=question,
            answer="第一版结论。",
            sources=[source("Paper A")],
        )
        memory = update_session_memory(
            memory,
            question="这个方法的核心机制是什么",
            answer="第二版结论。",
            sources=[source("Paper B")],
        )

        self.assertEqual(len(memory["answered_points"]), 1)
        self.assertEqual(memory["answered_points"][0]["summary"], "第二版结论。")
        self.assertEqual(memory["open_questions"], [])

    def test_open_question_becomes_answered_without_leaving_stale_entry(self):
        from app.core.session_memory import update_session_memory

        question = "ImageNet 准确率是多少？"
        memory = update_session_memory(
            None,
            question=question,
            answer="当前背景知识不足，缺少实验数据。",
        )
        self.assertEqual(len(memory["open_questions"]), 1)

        memory = update_session_memory(
            memory,
            question=question,
            answer="准确率为 78.5%。",
            sources=[
                {
                    "doc_title": "Paper.pdf",
                    "section_title": "Experiments",
                    "page": 5,
                    "text": "quoted",
                }
            ],
        )

        self.assertEqual(len(memory["answered_points"]), 1)
        self.assertEqual(memory["open_questions"], [])

    def test_reabstain_does_not_overwrite_confirmed_answer(self):
        from app.core.session_memory import update_session_memory

        question = "模型有多少层？"
        memory = update_session_memory(
            None,
            question=question,
            answer="模型有 12 层。",
            sources=[
                {
                    "doc_title": "Paper.pdf",
                    "section_title": "Architecture",
                    "page": 3,
                    "text": "quoted",
                }
            ],
        )
        memory = update_session_memory(
            memory,
            question=question,
            answer="当前背景知识不足，无法确认层数。",
        )

        self.assertEqual(len(memory["answered_points"]), 1)
        self.assertEqual(memory["open_questions"], [])

    def test_memory_block_omits_citations_and_failure_reasons(self):
        from app.core.session_memory import build_session_memory_block, update_session_memory

        memory = update_session_memory(
            None,
            question="这个方法的效果如何？",
            answer="当前背景知识不足，缺少实验数据。",
        )
        block = build_session_memory_block(memory)

        self.assertIn("这个方法的效果如何？", block)
        self.assertNotIn("缺少实验数据", block)

    def test_session_store_returns_structured_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            sessions = {}
            session_id = "33333333-3333-3333-3333-333333333333"
            store.create_session(sessions, session_id)
            memory = {
                "schema": "chatsr.session_memory.v1",
                "topic": "测试主题",
                "scope": {
                    "selected_doc_paths": [],
                    "doc_titles": [],
                    "tags": [],
                    "year_from": None,
                    "year_to": None,
                    "favorite_only": False,
                },
                "answered_points": [],
                "open_questions": [],
                "updated_at": 1,
            }
            store.store_chat_turn(sessions, session_id, "问题", "答案", memory=memory)

            payload = store.get_session_payload(sessions, session_id)

            self.assertEqual(payload["memory"]["topic"], "测试主题")
            self.assertEqual(payload["memory"]["answered_points"], [])
            self.assertNotIn("key_terms", payload["memory"])
            self.assertNotIn("citations", payload["memory"])


class SessionStoreRefactorTests(unittest.TestCase):
    def test_session_store_centralizes_session_listing_and_payload_building(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            sessions = {}
            session_id = "11111111-1111-1111-1111-111111111111"
            store.create_session(sessions, session_id)
            store.store_chat_turn(sessions, session_id, "你好", "你好呀")
            store.rename_session(sessions, session_id, "测试会话")

            listing = store.list_sessions(sessions)
            payload = store.get_session_payload(sessions, session_id)

            self.assertEqual(listing[0]["title"], "测试会话")
            self.assertEqual(listing[0]["message_count"], 2)
            self.assertEqual(payload["messages"][0], {"role": "user", "content": "你好"})
            self.assertEqual(payload["messages"][1], {"role": "assistant", "content": "你好呀"})

    def test_session_store_persists_turn_sources_across_reload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "sessions.db")
            store = SessionStore(db_path)
            sessions = {}
            session_id = "22222222-2222-2222-2222-222222222222"
            store.create_session(sessions, session_id)
            sources = [
                {
                    "index": 1,
                    "source": "Paper A - Method (第 3 页)",
                    "doc_title": "Paper A",
                    "section_title": "Method",
                    "page": 3,
                    "text": "quoted passage",
                }
            ]
            images = [{"url": "/api/kb/figures/h3/p003_01.png", "caption": "Figure 1", "page": 3}]
            store.store_chat_turn(
                sessions,
                session_id,
                "问题",
                "答案",
                sources=sources,
                images=images,
            )

            reloaded_sessions = SessionStore(db_path).load()
            payload = store.get_session_payload(reloaded_sessions, session_id)

            self.assertEqual(payload["messages"][1]["sources"], sources)
            self.assertEqual(payload["messages"][1]["images"], images)

    def test_store_session_memory_updates_scope_without_adding_turn(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            sessions = {}
            session_id = "44444444-4444-4444-4444-444444444444"
            store.create_session(sessions, session_id)
            memory = store.get_session_payload(sessions, session_id)["memory"]
            memory["scope"] = {
                "selected_doc_paths": [r"E:\papers\paper.pdf"],
                "doc_titles": ["paper.pdf"],
                "tags": ["RAG"],
                "year_from": 2024,
                "year_to": None,
                "favorite_only": False,
            }
            store.store_session_memory(sessions, session_id, memory)

            payload = store.get_session_payload(sessions, session_id)

            self.assertEqual(payload["messages"], [])
            self.assertEqual(payload["memory"]["scope"]["tags"], ["RAG"])
            self.assertEqual(payload["memory"]["scope"]["doc_titles"], ["paper.pdf"])

    def test_session_store_deletes_turn_with_meta_and_memory_alignment(self):
        from app.core.session_memory import update_session_memory

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "sessions.db")
            store = SessionStore(db_path)
            sessions = {}
            session_id = "55555555-5555-5555-5555-555555555555"
            store.create_session(sessions, session_id)
            source_one = {
                "index": 1,
                "doc_title": "Paper One",
                "section_title": "Intro",
                "page": 1,
                "text": "first passage",
            }
            source_two = {
                "index": 1,
                "doc_title": "Paper Two",
                "section_title": "Method",
                "page": 4,
                "text": "second passage",
            }
            first_question = "第一轮问题是什么？"
            second_question = "第二轮问题是什么？"
            memory = update_session_memory(
                {},
                first_question,
                "第一轮回答。",
                sources=[source_one],
            )
            store.store_chat_turn(
                sessions,
                session_id,
                first_question,
                "第一轮回答。",
                sources=[source_one],
                memory=memory,
            )
            memory = update_session_memory(
                memory,
                second_question,
                "第二轮回答。",
                sources=[source_two],
            )
            store.store_chat_turn(
                sessions,
                session_id,
                second_question,
                "第二轮回答。",
                sources=[source_two],
                memory=memory,
            )

            payload = store.delete_turn(sessions, session_id, 0)

            self.assertIsNotNone(payload)
            self.assertEqual(len(payload["messages"]), 2)
            self.assertEqual(payload["messages"][0]["content"], second_question)
            self.assertEqual(payload["messages"][1]["content"], "第二轮回答。")
            self.assertEqual(payload["messages"][1]["sources"], [source_two])
            self.assertEqual(len(sessions[session_id]["meta"]["turns"]), 1)
            self.assertEqual(sessions[session_id]["meta"]["turns"][0]["sources"], [source_two])
            self.assertEqual(payload["memory"]["topic"], second_question)
            self.assertEqual(
                [point["question"] for point in payload["memory"]["answered_points"]],
                [second_question],
            )
            self.assertEqual(payload["memory"]["open_questions"], [])

            reloaded = SessionStore(db_path).load()
            self.assertEqual(len(reloaded[session_id]["history"]), 1)
            self.assertEqual(reloaded[session_id]["history"][0][0], second_question)

            self.assertIsNone(store.delete_turn(sessions, session_id, 1))
            self.assertIsNone(store.delete_turn(sessions, session_id, -1))
            self.assertEqual(len(sessions[session_id]["history"]), 1)

    def test_session_store_can_delete_first_middle_and_last_turn(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            questions = ["问题一", "问题二", "问题三"]
            for delete_index in (0, 1, 2):
                with self.subTest(delete_index=delete_index):
                    sessions = {}
                    session_id = f"{delete_index + 6}6666666-6666-6666-6666-666666666666"
                    store.create_session(sessions, session_id)
                    for question in questions:
                        store.store_chat_turn(sessions, session_id, question, f"{question}的回答")

                    payload = store.delete_turn(sessions, session_id, delete_index)

                    expected = [
                        question
                        for index, question in enumerate(questions)
                        if index != delete_index
                    ]
                    self.assertEqual(
                        [item["content"] for item in payload["messages"] if item["role"] == "user"],
                        expected,
                    )
                    self.assertEqual(len(sessions[session_id]["history"]), 2)
                    self.assertEqual(len(sessions[session_id]["meta"]["turns"]), 2)

    def test_session_store_batch_deletes_selected_sessions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = str(Path(temp_dir) / "sessions.db")
            store = SessionStore(db_path)
            sessions = {}
            session_ids = [
                "11111111-1111-1111-1111-111111111111",
                "22222222-2222-2222-2222-222222222222",
                "33333333-3333-3333-3333-333333333333",
            ]
            for session_id in session_ids:
                store.create_session(sessions, session_id)
                store.store_chat_turn(sessions, session_id, "问题", "回答")

            deleted = store.delete_sessions(
                sessions,
                [session_ids[0], session_ids[2], "44444444-4444-4444-4444-444444444444"],
            )

            self.assertEqual(deleted, [session_ids[0], session_ids[2]])
            self.assertEqual(list(sessions.keys()), [session_ids[1]])
            reloaded = SessionStore(db_path).load()
            self.assertEqual(list(reloaded.keys()), [session_ids[1]])

    def test_session_store_applies_background_compression_only_when_history_matches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            sessions = {}
            session_id = "11111111-1111-1111-1111-111111111111"
            store.create_session(sessions, session_id)
            original_history = store.store_chat_turn(sessions, session_id, "问题", "答案")

            applied = store.apply_compression_result(
                sessions=sessions,
                session_id=session_id,
                history_to_compress=original_history,
                updated_history=[["summary", "done"]],
                updated_summary="compressed",
            )

            self.assertTrue(applied)
            self.assertEqual(sessions[session_id]["history"], [["summary", "done"]])
            self.assertEqual(sessions[session_id]["summary"], "compressed")

    def test_session_store_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            session_path = Path(temp_dir) / "sessions.db"
            store_a = SessionStore(str(session_path))
            sessions = {}
            session_id = "11111111-1111-1111-1111-111111111111"
            store_a.create_session(sessions, session_id)
            store_a.store_chat_turn(sessions, session_id, "问题", "答案")
            store_a.rename_session(sessions, session_id, "测试")

            store_b = SessionStore(str(session_path))
            loaded = store_b.load()
            self.assertIn(session_id, loaded)
            self.assertEqual(loaded[session_id]["title"], "测试")
            self.assertEqual(loaded[session_id]["history"], [["问题", "答案"]])

    def test_session_store_normalize_invalid_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            sessions = {}
            session_id = "11111111-1111-1111-1111-111111111111"
            store.create_session(sessions, session_id)
            sessions[session_id]["history"] = [["问题", "回答"], ["only-question"], "bad"]

            payload = store.get_session_payload(sessions, session_id)
            self.assertGreater(len(payload["messages"]), 0)

    def test_session_store_rejects_legacy_payload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            sessions = {}
            session_id = "11111111-1111-1111-1111-111111111111"
            store.create_session(sessions, session_id)
            sessions[session_id] = [["旧问题", "旧回答"]]

            payload = store.get_session_payload(sessions, session_id)
            self.assertIn("messages", payload)

    def test_session_store_normalize_history_types(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            sessions = {}
            session_id = "11111111-1111-1111-1111-111111111111"
            store.create_session(sessions, session_id)
            sessions[session_id]["history"] = [[{"q": 1}, ["a"]]]

            payload = store.get_session_payload(sessions, session_id)
            self.assertGreater(len(payload["messages"]), 0)


class EmbeddingLifecycleServiceRefactorTests(unittest.TestCase):
    def test_resolve_local_embedding_state_uses_active_chroma_only(self):
        corpus_service = MagicMock()
        corpus_service.list_local_corpus_files.return_value = ["/tmp/a.pdf", "/tmp/b.pdf"]
        model = MagicMock()
        model.chroma_persist_directory = "/tmp/cache/chroma"
        model.hierarchical_retriever.get_index_counts.return_value = {"element": 2}

        service = EmbeddingLifecycleService(corpus_service)
        with patch.object(service, "_chroma_store_exists", return_value=True):
            state = service.resolve_local_embedding_state(model)

        self.assertEqual(state["corpus_files"], ["/tmp/a.pdf", "/tmp/b.pdf"])
        self.assertEqual(state["embedding_dir"], "/tmp/cache/chroma")
        self.assertTrue(state["embedding_exists"])
        self.assertFalse(state["snapshot_exists"])
        self.assertIsNone(state["snapshot_dir"])
        model.resolve_embedding_dir.assert_not_called()

    def test_resolve_local_embedding_state_accepts_persisted_chroma_store(self):
        corpus_service = MagicMock()
        corpus_service.list_local_corpus_files.return_value = ["/tmp/a.pdf"]
        model = MagicMock()
        model.hierarchical_retriever.get_index_counts.return_value = {"element": 0}

        # Windows 下 Chroma 的 sqlite 连接可能短暂占用临时目录文件，清理容错避免 WinError 32
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            chroma_dir = Path(tmp_dir) / "chroma"
            chroma_dir.mkdir()
            with sqlite3.connect(chroma_dir / "chroma.sqlite3") as conn:
                conn.execute("CREATE TABLE embeddings (id TEXT)")
                conn.execute("INSERT INTO embeddings VALUES ('chunk-1')")

            model.chroma_persist_directory = str(chroma_dir)
            service = EmbeddingLifecycleService(corpus_service)
            state = service.resolve_local_embedding_state(model)

        self.assertTrue(state["embedding_exists"])
        self.assertTrue(state["persisted_index_exists"])
        self.assertFalse(state["snapshot_exists"])
        self.assertEqual(state["embedding_dir"], str(chroma_dir))
        self.assertEqual(state["chunk_count"], 0)

    def test_bootstrap_local_corpus_prefers_existing_embedding_dir(self):
        corpus_service = MagicMock()
        corpus_service.list_local_corpus_files.return_value = ["/tmp/a.pdf"]
        model = MagicMock()
        model.chroma_persist_directory = "/tmp/cache/chroma"
        model.hierarchical_retriever.get_index_counts.return_value = {"element": 1}

        service = EmbeddingLifecycleService(corpus_service)
        with patch.object(service, "_chroma_store_exists", return_value=True):
            service.bootstrap_local_corpus(model, MagicMock())

        model.load_corpus_emb.assert_called_once_with("/tmp/cache/chroma")
        model.add_corpus.assert_not_called()

    def test_save_embeddings_runs_under_same_lock_guard(self):
        corpus_service = MagicMock()
        corpus_service.list_local_corpus_files.return_value = ["/tmp/a.pdf"]
        model = MagicMock()
        model.hierarchical_retriever.has_indexed_content.return_value = True
        model.hierarchical_retriever.get_index_counts.return_value = {"element": 1}
        model.save_corpus_emb.return_value = "/tmp/cache/chroma"
        rag_lock = MagicMock()

        service = EmbeddingLifecycleService(corpus_service)
        payload = service.save_embeddings(model, rag_lock)

        self.assertEqual(payload["embedding_dir"], "/tmp/cache/chroma")
        self.assertEqual(payload["chunk_count"], 1)
        model.save_corpus_emb.assert_called_once()
        self.assertEqual(model.corpus_files, ["/tmp/a.pdf"])
        rag_lock.__enter__.assert_called_once()
        rag_lock.__exit__.assert_called_once()


class RagIndexServiceRefactorTests(unittest.TestCase):
    def test_merge_corpus_files_deduplicates_and_updates_rag_state(self):
        rag = MagicMock()
        rag.corpus_files = ["/tmp/a.pdf"]

        service = RagIndexService(rag)
        merged = service.merge_corpus_files(["/tmp/a.pdf", "/tmp/b.pdf"])

        self.assertEqual(merged, ["/tmp/a.pdf", "/tmp/b.pdf"])
        self.assertEqual(rag.corpus_files, ["/tmp/a.pdf", "/tmp/b.pdf"])

    def test_switch_persist_directory_keeps_reload_hook_compatible(self):
        rag = MagicMock()
        rag.corpus_files = ["/tmp/a.pdf"]
        service = RagIndexService(rag)
        service.sync_runtime_indexes = MagicMock()

        service.switch_persist_directory("/tmp/cache")

        rag.hierarchical_retriever.switch_persist_directory.assert_called_once_with("/tmp/cache")
        service.sync_runtime_indexes.assert_called_once()

    def test_sync_runtime_indexes_reads_metadata_from_hierarchical_retriever(self):
        rag = MagicMock()
        rag.hierarchical_retriever.build_element_metadata_index.return_value = {
            "elem-1": {"doc_hash": "doc-1"}
        }

        service = RagIndexService(rag)
        service.sync_runtime_indexes()

        rag.hierarchical_retriever.refresh_indexes.assert_called_once()
        self.assertEqual(rag.chunk_metadata, {"elem-1": {"doc_hash": "doc-1"}})


class HierarchicalRetrieverRefactorTests(unittest.TestCase):
    def test_build_hierarchical_document_payloads_reuses_single_schema(self):
        payloads = build_hierarchical_document_payloads(
            doc_hash="doc-1",
            doc_file="/tmp/demo.pdf",
            chunk_items=[
                {
                    "text": "attention residual block",
                    "metadata": {
                        "section_title": "Intro",
                        "section_hierarchy": "Intro",
                        "source_type": "text",
                        "page": 2,
                    },
                }
            ],
        )

        self.assertEqual(set(payloads.keys()), {"paper", "section", "element"})
        self.assertEqual(payloads["paper"]["ids"], ["doc-1_paper"])
        self.assertNotIn("parent_id", payloads["paper"]["metadatas"][0])
        self.assertEqual(payloads["section"]["ids"], ["doc-1_paper_sec_0"])
        self.assertEqual(payloads["element"]["metadatas"][0]["section_id"], "doc-1_paper_sec_0")
        self.assertEqual(
            payloads["element"]["documents"], ["Paper: demo | Section: Intro\n\nattention residual block"]
        )
        self.assertEqual(
            payloads["element"]["metadatas"][0]["text_content"], "attention residual block"
        )
        self.assertFalse(payloads["section"]["metadatas"][0]["is_noise_section"])
        self.assertFalse(payloads["element"]["metadatas"][0]["is_noise_section"])
        self.assertEqual(payloads["element"]["ids"], ["doc-1_paper_sec_0_elem_0"])

    def test_build_hierarchical_document_payloads_use_leaf_section_title(self):
        payloads = build_hierarchical_document_payloads(
            doc_hash="doc-1",
            doc_file="/tmp/demo.pdf",
            chunk_items=[
                {
                    "text": "motivation details",
                    "metadata": {
                        "section_title": "Introduction",
                        "section_hierarchy": "Introduction > Motivation",
                        "source_type": "text",
                        "page": 2,
                    },
                }
            ],
        )

        self.assertEqual(payloads["section"]["metadatas"][0]["section_title"], "Motivation")
        self.assertEqual(
            payloads["section"]["metadatas"][0]["section_hierarchy"], "Introduction > Motivation"
        )
        self.assertEqual(payloads["element"]["metadatas"][0]["section_title"], "Motivation")

    def test_build_hierarchical_document_payloads_marks_noise_sections(self):
        payloads = build_hierarchical_document_payloads(
            doc_hash="doc-1",
            doc_file="/tmp/demo.pdf",
            chunk_items=[
                {
                    "text": "all authors contributed equally",
                    "metadata": {
                        "section_title": "Author Contributions",
                        "section_hierarchy": "Author Contributions",
                        "source_type": "text",
                        "page": 9,
                    },
                }
            ],
        )

        self.assertTrue(payloads["section"]["metadatas"][0]["is_noise_section"])
        self.assertTrue(payloads["element"]["metadatas"][0]["is_noise_section"])


@unittest.skipIf(TestClient is None or create_app is None, "fastapi not installed")
class FastApiArchitectureRefactorTests(unittest.TestCase):
    @staticmethod
    def _build_args(**overrides):
        base = {
            "gen_model_type": "ollama",
            "gen_model_name": "qwen2.5:3b",
            "lora_model": None,
            "rerank_model_name": "BAAI/bge-reranker-base",
            "device": None,
            "corpus_files": "",
            "int4": False,
            "int8": False,
            "chunk_size": 256,
            "chunk_overlap": 30,
            "history_max_turns": 6,
            "history_keep_last_turns": 2,
            "ollama_host": "http://127.0.0.1:11434",
            "docling_use_ocr": True,
            "docling_table_structure": True,
            "query_expansion": False,
            "chroma_persist_directory": os.path.join(tempfile.gettempdir(), "chatsr_test_chroma"),
        }
        base.update(overrides)
        return argparse.Namespace(**base)

    def test_build_runtime_config_centralizes_api_runtime_settings(self):
        config = build_runtime_config(self._build_args(corpus_files="a.pdf, b.pdf"))

        self.assertTrue(str(config.local_corpus_dir).endswith(os.path.join("data", "local_corpus")))
        self.assertTrue(
            str(config.session_store_path).endswith(os.path.join("data", "sessions", "sessions.db"))
        )
        self.assertEqual(config.model_init_kwargs["corpus_files"], ["a.pdf", "b.pdf"])
        self.assertTrue(config.model_init_kwargs["docling_table_structure"])
        self.assertEqual(config.cors_origins, ("http://localhost:8000", "http://127.0.0.1:8000"))

    def test_delete_turn_endpoint_returns_updated_session(self):
        config = build_runtime_config(self._build_args())
        fake_model = MagicMock()
        fake_model.hierarchical_retriever.get_index_counts.return_value = {"element": 0}

        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch(
                "app.api.fastapi_app.RagBootstrap.create_runtime",
                return_value=fake_model,
            ),
            tempfile.TemporaryDirectory() as temp_dir,
        ):
            app = create_app(config)
            context = app.state.context
            context.session_store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            context.sessions = {}
            context.embedding_service.bootstrap_local_corpus = MagicMock()
            session_id = "77777777-7777-7777-7777-777777777777"
            context.session_store.create_session(context.sessions, session_id)
            context.session_store.store_chat_turn(
                context.sessions, session_id, "第一轮问题", "第一轮回答"
            )
            context.session_store.store_chat_turn(
                context.sessions, session_id, "第二轮问题", "第二轮回答"
            )

            with TestClient(app) as client:
                response = client.delete(f"/api/sessions/{session_id}/turns/0")
                missing = client.delete(f"/api/sessions/{session_id}/turns/9")

        self.assertEqual(response.status_code, 200)
        payload = response.json()["session"]
        self.assertEqual(
            [message["content"] for message in payload["messages"]],
            ["第二轮问题", "第二轮回答"],
        )
        self.assertEqual(missing.status_code, 404)

    def test_batch_delete_sessions_endpoint_only_removes_selected(self):
        config = build_runtime_config(self._build_args())
        fake_model = MagicMock()
        fake_model.hierarchical_retriever.get_index_counts.return_value = {"element": 0}

        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch(
                "app.api.fastapi_app.RagBootstrap.create_runtime",
                return_value=fake_model,
            ),
            tempfile.TemporaryDirectory() as temp_dir,
        ):
            app = create_app(config)
            context = app.state.context
            context.session_store = SessionStore(str(Path(temp_dir) / "sessions.db"))
            context.sessions = {}
            context.embedding_service.bootstrap_local_corpus = MagicMock()
            session_ids = [
                "11111111-1111-1111-1111-111111111111",
                "22222222-2222-2222-2222-222222222222",
                "33333333-3333-3333-3333-333333333333",
            ]
            for session_id in session_ids:
                context.session_store.create_session(context.sessions, session_id)
                context.session_store.store_chat_turn(context.sessions, session_id, "问题", "回答")

            with TestClient(app) as client:
                response = client.post(
                    "/api/sessions/batch-delete",
                    json={"session_ids": [session_ids[0], session_ids[2]]},
                )
                empty = client.post("/api/sessions/batch-delete", json={"session_ids": []})
                invalid = client.post(
                    "/api/sessions/batch-delete",
                    json={"session_ids": ["not-a-uuid"]},
                )
                remaining = client.get("/api/sessions")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["deleted_count"], 2)
        self.assertEqual(response.json()["deleted_ids"], [session_ids[0], session_ids[2]])
        self.assertEqual(empty.status_code, 400)
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(
            [item["id"] for item in remaining.json()["sessions"]],
            [session_ids[1]],
        )

    def test_create_app_registers_routes_around_shared_context(self):
        config = build_runtime_config(self._build_args())
        fake_model = MagicMock()
        fake_model.hierarchical_retriever.get_index_counts.return_value = {"element": 0}

        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch(
                "app.api.fastapi_app.RagBootstrap.create_runtime",
                return_value=fake_model,
            ) as create_runtime,
        ):
            app = create_app(config)
            app.state.context.embedding_service.bootstrap_local_corpus = MagicMock()
            ctx = app.state.context
            seed_sid = "11111111-1111-1111-1111-111111111111"
            seed_now = int(time.time() * 1000)
            ctx.session_store.create_session(ctx.sessions, seed_sid)
            ctx.session_store.save_session(
                seed_sid,
                {
                    "title": "测试会话",
                    "created_at": seed_now,
                    "updated_at": seed_now,
                    "history": [["你好", "你好呀"]],
                    "summary": "",
                },
            )

            with TestClient(app) as client:
                health_response = client.get("/api/health")
                sessions_response = client.get("/api/sessions")

        self.assertEqual(health_response.status_code, 200)
        self.assertTrue(health_response.json()["ok"])
        self.assertEqual(sessions_response.status_code, 200)
        self.assertIn(
            "测试会话",
            [session["title"] for session in sessions_response.json()["sessions"]],
        )
        create_runtime.assert_called_once_with(config.model_init_kwargs)
        # 首建库放到后台线程，避免阻塞端口开放。
        app.state.context.embedding_service.bootstrap_local_corpus.assert_called_once_with(
            fake_model,
            app.state.context.rag_lock,
            background=True,
        )


class FigureMetadataTests(unittest.TestCase):
    def test_attach_picture_images_writes_file_and_tags_chunk(self):
        from PIL import Image

        class _FakePicture:
            prov = [SimpleNamespace(page_no=3)]

            @staticmethod
            def caption_text(doc):
                return "Figure 1: Transformer architecture"

            @staticmethod
            def get_image(doc):
                return Image.new("RGB", (320, 240), "white")

        with tempfile.TemporaryDirectory() as tmpdir:
            service = RagDocumentService(SimpleNamespace(save_corpus_emb_dir=tmpdir))
            items = [
                {"text": "page three text", "metadata": {"page": 3}},
                {"text": "page four text", "metadata": {"page": 4}},
            ]
            doc = SimpleNamespace(pictures=[_FakePicture()])
            saved = service._attach_picture_images(doc, "abc12345", items)

            self.assertEqual(saved, 1)
            figure_path = Path(tmpdir) / "figures" / "abc12345" / "p003_01.png"
            self.assertTrue(figure_path.is_file())
            images = json.loads(items[0]["metadata"]["images"])
            self.assertEqual(images[0]["url"], "/api/kb/figures/abc12345/p003_01.png")
            self.assertEqual(images[0]["page"], 3)
            self.assertIn("Transformer", images[0]["caption"])

    def test_reference_images_are_deduped_from_chunk_metadata(self):
        payload = json.dumps(
            [{"url": "/api/kb/figures/h1/p003_01.png", "page": 3, "caption": "Figure 1"}],
            ensure_ascii=False,
        )
        reference_data = [
            {"text": "a", "metadata": {"images": payload, "paper_title": "Paper A"}},
            {"text": "b", "metadata": {"images": payload, "paper_title": "Paper A"}},
        ]
        images = RagRetrievalService._collect_reference_images(reference_data)
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0]["doc_title"], "Paper A")

    def test_payload_builder_preserves_images_metadata(self):
        images_json = json.dumps([{"url": "/api/kb/figures/h2/p004_01.png", "page": 4}])
        payload = build_hierarchical_document_payloads(
            doc_hash="h2",
            doc_file="demo.pdf",
            chunk_items=[
                {
                    "text": "figure page text",
                    "metadata": {
                        "page": 4,
                        "section_title": "Method",
                        "section_hierarchy": "Method",
                        "source_type": "text",
                        "doc_hash": "h2",
                        "images": images_json,
                    },
                }
            ],
        )
        self.assertEqual(payload["element"]["metadatas"][0]["images"], images_json)

    def test_section_payload_aggregates_images_from_child_chunks(self):
        payload = json.dumps(
            [
                {"url": "/api/kb/figures/h3/p003_01.png", "page": 3, "caption": "Figure 1"},
                {"url": "/api/kb/figures/h3/p004_02.png", "page": 4, "caption": ""},
            ],
            ensure_ascii=False,
        )
        payloads = build_hierarchical_document_payloads(
            doc_hash="h3",
            doc_file="demo.pdf",
            chunk_items=[
                {
                    "text": "figure caption text",
                    "metadata": {
                        "page": 3,
                        "section_title": "Method",
                        "section_hierarchy": "Method",
                        "source_type": "text",
                        "doc_hash": "h3",
                        "images": payload,
                    },
                },
                {
                    "text": "more method text",
                    "metadata": {
                        "page": 4,
                        "section_title": "Method",
                        "section_hierarchy": "Method",
                        "source_type": "text",
                        "doc_hash": "h3",
                    },
                },
            ],
        )
        section_meta = payloads["section"]["metadatas"][0]
        self.assertEqual(len(json.loads(section_meta["images"])), 2)


if __name__ == "__main__":
    unittest.main()
