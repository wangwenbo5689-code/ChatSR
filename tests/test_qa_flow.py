"""问答链路新增能力测试：检索范围过滤、LangGraph 编排、拒答与 SSE 契约。

这些测试全部不依赖真实向量模型：向量库与生成模型都用轻量替身。
"""

import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from app.core.qa_graph import QaOrchestrator
from app.services.corpus_service import CorpusService
from app.services.kb_service import KbService
from app.services.rag_retrieval_service import (
    DocumentSelectionRequiredError,
    RagRetrievalService,
)
from app.services.session_store import SessionStore


# ----------------------------------------------------------------------
# 知识库范围过滤
# ----------------------------------------------------------------------
class _FakeRetriever:
    def __init__(self, papers):
        self._papers = list(papers)

    def list_paper_records(self):
        return [dict(item) for item in self._papers]


def _paper_record(doc_hash, file_name):
    return {
        "id": f"{doc_hash}_paper",
        "document": file_name,
        "metadata": {
            "level": "paper",
            "paper_id": f"{doc_hash}_paper",
            "title": file_name,
            "doc_hash": doc_hash,
            "section_count": 3,
            "chunk_count": 9,
            "page_count": 8,
            "abstract": "",
        },
    }


class KbScopeFilterTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(prefix="chatsr_scope_test_")
        root = Path(self._temp.name)
        self.corpus_dir = root / "local_corpus"
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_service = CorpusService(
            local_corpus_dir=self.corpus_dir, allowed_exts=(".pdf",)
        )

        for name, payload in (
            ("Attention.pdf", b"%PDF attention"),
            ("Diffusion.pdf", b"%PDF diffusion"),
            ("Pending.pdf", b"%PDF pending"),
        ):
            (self.corpus_dir / name).write_bytes(payload)

        self.hash_a = self.corpus_service.md5_file(str(self.corpus_dir / "Attention.pdf"))
        self.hash_b = self.corpus_service.md5_file(str(self.corpus_dir / "Diffusion.pdf"))

        retriever = _FakeRetriever(
            [
                _paper_record(self.hash_a, "Attention.pdf"),
                _paper_record(self.hash_b, "Diffusion.pdf"),
            ]
        )
        self.model = SimpleNamespace(
            hierarchical_retriever=retriever,
            chroma_persist_directory=str(root / "chroma"),
            corpus_files=[],
            chunk_metadata={},
        )
        self.kb = KbService(
            corpus_service=self.corpus_service,
            registry_path=root / "kb" / "library.json",
        )
        self.kb.update_document(self.model, self.hash_a, {"year": 2017, "tags": ["注意力机制"]})
        self.kb.update_document(
            self.model, self.hash_b, {"year": 2020, "tags": ["扩散模型"], "favorite": True}
        )

    def tearDown(self):
        self._temp.cleanup()

    def test_no_filter_means_unrestricted(self):
        self.assertIsNone(self.kb.resolve_scope_hashes(self.model))

    def test_tag_filter_matches_any_tag(self):
        result = self.kb.resolve_scope_hashes(self.model, tags=["扩散模型"])
        self.assertEqual(result, {self.hash_b})

        # 多个标签取并集
        result = self.kb.resolve_scope_hashes(self.model, tags=["扩散模型", "注意力机制"])
        self.assertEqual(result, {self.hash_a, self.hash_b})

    def test_tag_filter_without_match_returns_empty_set(self):
        result = self.kb.resolve_scope_hashes(self.model, tags=["不存在的标签"])
        self.assertEqual(result, set())

    def test_year_range_filter(self):
        self.assertEqual(
            self.kb.resolve_scope_hashes(self.model, year_from=2018),
            {self.hash_b},
        )
        self.assertEqual(
            self.kb.resolve_scope_hashes(self.model, year_to=2017),
            {self.hash_a},
        )
        self.assertEqual(
            self.kb.resolve_scope_hashes(self.model, year_from=2015, year_to=2021),
            {self.hash_a, self.hash_b},
        )

    def test_favorite_filter(self):
        self.assertEqual(
            self.kb.resolve_scope_hashes(self.model, favorite_only=True), {self.hash_b}
        )

    def test_invalid_year_range_is_rejected(self):
        with self.assertRaises(HTTPException):
            self.kb.resolve_scope_hashes(self.model, year_from=2021, year_to=2015)

    def test_pending_document_is_excluded_from_scope(self):
        # Pending.pdf 在磁盘上但未入库，不应出现在可检索范围里
        scope = self.kb.resolve_scope_hashes(self.model, year_from=2000)
        self.assertEqual(scope, {self.hash_a, self.hash_b})


# ----------------------------------------------------------------------
# 检索范围合并 + 编排图
# ----------------------------------------------------------------------
class _FakeRag:
    def __init__(self, intent="fact_qa"):
        self.retrieval_strategy = {}
        self.query_expander = SimpleNamespace(classify_intent=lambda query: intent)
        self.hierarchical_retriever = SimpleNamespace()


class RetrievalScopeTests(unittest.TestCase):
    def test_merge_scope_filter_combinations(self):
        merge = RagRetrievalService._merge_scope_filter
        self.assertIsNone(merge(None, None))
        self.assertEqual(merge({"a", "b"}, None), {"a", "b"})
        self.assertEqual(merge(None, {"a"}), {"a"})
        self.assertEqual(merge({"a", "b"}, {"b", "c"}), {"b"})
        self.assertEqual(merge({"a"}, set()), set())

    def test_empty_scope_short_circuits_to_no_evidence(self):
        service = RagRetrievalService(_FakeRag())
        service.build_expanded_queries = MagicMock(return_value=["q"])
        service.run_fact_qa_pipeline = MagicMock(return_value=["should not be used"])

        result = service.get_reference_results("问题", scope_doc_hashes=set())

        self.assertEqual(result, [])
        service.run_fact_qa_pipeline.assert_not_called()


class QaOrchestratorTests(unittest.TestCase):
    def _build_service(self, intent="fact_qa"):
        service = RagRetrievalService(_FakeRag(intent=intent))
        service.build_expanded_queries = MagicMock(return_value=["expanded-en"])
        return service

    def test_fact_pipeline_returns_references_in_one_pass(self):
        service = self._build_service()
        service.run_fact_qa_pipeline = MagicMock(return_value=["[1] ref"])

        result = service.get_reference_results("问题", intent="fact_qa")

        self.assertEqual(result, ["[1] ref"])
        self.assertEqual(service.run_fact_qa_pipeline.call_count, 1)
        kwargs = service.run_fact_qa_pipeline.call_args[0]
        self.assertEqual(kwargs[0], ["expanded-en"])

    def test_empty_result_retries_with_original_query(self):
        service = self._build_service()
        calls = []

        def fake_pipeline(queries, allowed):
            calls.append(list(queries))
            if queries == ["问题"]:
                return ["[1] ref-from-raw-query"]
            return []

        service.run_fact_qa_pipeline = fake_pipeline
        result = service.get_reference_results("问题", intent="fact_qa")

        self.assertEqual(calls, [["expanded-en"], ["问题"]])
        self.assertEqual(result, ["[1] ref-from-raw-query"])

    def test_empty_after_retry_returns_no_evidence(self):
        service = self._build_service()
        service.run_fact_qa_pipeline = MagicMock(return_value=[])

        result = service.get_reference_results("问题", intent="fact_qa")

        self.assertEqual(result, [])
        # 一次扩展查询 + 一次原始提问重试
        self.assertEqual(service.run_fact_qa_pipeline.call_count, 2)

    def test_document_overview_requires_single_selection(self):
        service = self._build_service(intent="document_overview")

        with self.assertRaises(DocumentSelectionRequiredError):
            service.get_reference_results(
                "总结整篇论文", intent="document_overview", selected_doc_paths=[]
            )

    def test_document_overview_pipeline_called_with_doc_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "a.pdf"
            pdf.write_bytes(b"%PDF-1.4 a")
            service = self._build_service(intent="document_overview")
            service.run_document_overview_pipeline = MagicMock(return_value=["[1] overview"])

            result = service.get_reference_results(
                "总结整篇论文",
                intent="document_overview",
                selected_doc_paths=[str(pdf)],
            )

        self.assertEqual(result, ["[1] overview"])
        service.run_document_overview_pipeline.assert_called_once()

    def test_graph_can_be_disabled_for_legacy_path(self):
        service = self._build_service()
        service.run_fact_qa_pipeline = MagicMock(return_value=["[1] ref"])

        with patch.dict(os.environ, {"CHATSR_QA_GRAPH": "0"}):
            result = service.get_reference_results("问题", intent="fact_qa")

        self.assertEqual(result, ["[1] ref"])

    def test_graph_failure_falls_back_to_legacy_pipeline(self):
        service = self._build_service()
        service.run_fact_qa_pipeline = MagicMock(return_value=["[1] legacy"])
        service._orchestrator = SimpleNamespace(
            run=MagicMock(side_effect=RuntimeError("graph boom"))
        )

        result = service.get_reference_results("问题", intent="fact_qa")

        self.assertEqual(result, ["[1] legacy"])

    def test_orchestrator_uses_provided_intent_without_classifying(self):
        rag = _FakeRag(intent="fact_qa")
        rag.query_expander.classify_intent = MagicMock(
            side_effect=AssertionError("provided intent should skip classification")
        )
        service = RagRetrievalService(rag)
        service.build_expanded_queries = MagicMock(return_value=["expanded-en"])
        service.run_fact_qa_pipeline = MagicMock(return_value=["[1] ref"])
        orchestrator = QaOrchestrator(service)

        result = orchestrator.run(query="问题", intent="fact_qa")

        self.assertEqual(result["references"], ["[1] ref"])
        rag.query_expander.classify_intent.assert_not_called()

    def test_orchestrator_classifies_only_when_intent_missing(self):
        rag = _FakeRag(intent="fact_qa")
        classify = MagicMock(return_value="fact_qa")
        rag.query_expander.classify_intent = classify
        service = RagRetrievalService(rag)
        service.build_expanded_queries = MagicMock(return_value=["expanded-en"])
        service.run_fact_qa_pipeline = MagicMock(return_value=["[1] ref"])
        orchestrator = QaOrchestrator(service)

        result = orchestrator.run(query="问题", intent=None)

        self.assertEqual(result["references"], ["[1] ref"])
        classify.assert_called_once_with("问题")

    def test_orchestrator_reports_abstain_state(self):
        service = self._build_service()
        orchestrator = QaOrchestrator(service)
        service.run_fact_qa_pipeline = MagicMock(return_value=[])

        result = orchestrator.run(query="问题", intent="fact_qa")

        self.assertTrue(result["abstained"])
        self.assertEqual(result["abstain_reason"], "no_evidence")
        self.assertEqual(result["retries"], 1)


# ----------------------------------------------------------------------
# SSE 契约：拒答标记透传
# ----------------------------------------------------------------------
class _FakeChatModel:
    def __init__(self, chunks):
        self._chunks = chunks
        self.query_expander = SimpleNamespace(classify_intent=lambda query: "fact_qa")

    def predict_stream(self, *args, **kwargs):
        yield from self._chunks

    def compress_history_if_needed(self, history, summary):
        return history, summary


class ChatServiceAbstainTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(prefix="chatsr_chat_test_")
        self.store = SessionStore(str(Path(self._temp.name) / "sessions.sqlite"))
        from app.services.chat_service import ChatService

        self.chat_service = ChatService(self.store)
        self.sessions = {}

    def tearDown(self):
        self._temp.cleanup()

    def _run(self, model, session_id="s1"):
        from fastapi import BackgroundTasks

        return list(
            self.chat_service.stream_events(
                model=model,
                sessions=self.sessions,
                session_lock=threading.Lock(),
                background_tasks=BackgroundTasks(),
                message="问题",
                session_id=session_id,
                max_length=256,
                context_len=2048,
                temperature=0.3,
            )
        )

    def test_abstained_flag_is_forwarded_to_done_event(self):
        model = _FakeChatModel(
            [
                "本次检索没有找到证据",
                {
                    "history": [],
                    "history_summary": "",
                    "abstained": True,
                    "abstain_reason": "no_evidence",
                },
            ]
        )

        events = self._run(model)
        done = [raw for raw in events if '"type": "done"' in raw][0]

        self.assertIn('"abstained": true', done)
        self.assertIn("no_evidence", done)

    def test_regular_answer_has_no_abstain_flag(self):
        model = _FakeChatModel(["答案", {"history": [], "history_summary": "", "abstained": False}])

        events = self._run(model)
        done = [raw for raw in events if '"type": "done"' in raw][0]

        self.assertNotIn("abstained", done)


if __name__ == "__main__":
    unittest.main()
