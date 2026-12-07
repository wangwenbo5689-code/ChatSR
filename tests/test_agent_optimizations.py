"""精读 Agent 与对比 Agent 优化逻辑的专项回归测试。"""

from __future__ import annotations

import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import BackgroundTasks

from app.services.chat_service import ChatService
from app.services.comparison_agent import ComparisonAgent
from app.services.comparison_chat import (
    build_comparison_followups,
    build_comparison_sources,
    detect_comparison_intent,
)
from app.services.reading_agent import DocumentReader, ReadingAgent
from app.services.reading_agent_agentic import AgenticReadingAgent, _is_fatal_llm_error
from app.services.reading_agent_session import _ReadingSession
from app.services.reading_cache import (
    ComparisonResultCache,
    comparison_result_cache,
    reading_result_cache,
)
from app.services.reading_chat import build_reading_answer
from app.services.session_store import SessionStore
from tests._agent_fixtures import DOC_A, DOC_B, FakeRetriever, build_documents


class ReadingAgentOptimizationTests(unittest.TestCase):
    def test_reading_agent_and_reading_chat_propagate_pdf_bboxes_and_exact_page(self):
        docs = copy.deepcopy(build_documents())
        bbox = [{"page": 4, "l": 72.0, "t": 540.0, "r": 320.0, "b": 490.0}]
        docs[DOC_A]["elements"].append(
            {
                "id": f"{DOC_A}_elem_method_1",
                "document": "Our encoder interleaves a linear-time scan with graph-aware gating over token adjacency.",
                "metadata": {
                    "element_id": f"{DOC_A}_elem_method_1",
                    "doc_hash": DOC_A,
                    "section_id": "s_method",
                    "section_title": "3 Method",
                    "element_type": "text",
                    "page": 4,
                    "bboxes": json.dumps(bbox),
                },
            }
        )
        retriever = FakeRetriever(docs)
        result = ReadingAgent(retriever, llm=None).run(DOC_A)
        method_notes = result["notes"]["method"]
        self.assertTrue(method_notes)
        self.assertEqual(method_notes[0]["page_start"], 4)
        self.assertEqual(method_notes[0]["bboxes"], bbox)

        _md, sources, _imgs = build_reading_answer(result)
        # 同一元素可能被多个模块引用并合并成一条来源：按 bbox 找那条，而不是按位置取第一条。
        bbox_sources = [s for s in sources if s.get("bboxes")]
        self.assertTrue(bbox_sources)
        self.assertEqual(bbox_sources[0]["page"], 4)
        self.assertEqual(bbox_sources[0]["bboxes"], bbox)
        self.assertIn("graph-aware gating over token adjacency", bbox_sources[0]["text"])

    def test_session_search_supports_non_adjacent_multi_token_overlap_and_tables(self):
        docs = copy.deepcopy(build_documents())
        docs[DOC_A]["elements"].append(
            {
                "id": f"{DOC_A}_elem_tbl_1",
                "document": "| Model | WMT14 EN-DE BLEU | Params |\n| Transformer Big | 28.4 | 213M |",
                "metadata": {
                    "element_id": f"{DOC_A}_elem_tbl_1",
                    "doc_hash": DOC_A,
                    "section_id": "s_exp",
                    "section_title": "4 Experiments",
                    "element_type": "table",
                    "page": 6,
                },
            }
        )
        reader = DocumentReader(FakeRetriever(docs), DOC_A)
        session = _ReadingSession(reader, char_budget=20000, max_steps=10)

        # 非相邻词元检索：原文是 "selective state-space encoder with a graph-aware gating module"
        prose_hit = session.search("selective gating module")
        self.assertIn("命中", prose_hit)
        self.assertIn("gating module", prose_hit)

        # 表格非相邻词元检索
        table_hit = session.search("Transformer 28.4")
        self.assertIn("表格", table_hit)
        self.assertIn("28.4", table_hit)

    def test_agentic_reading_fails_fast_on_fatal_llm_error_without_retry_sleep(self):
        class _FatalBalanceError(RuntimeError):
            status_code = 402

        class _BrokenLLM:
            def __init__(self):
                self.calls = 0

            def invoke(self, _messages):
                self.calls += 1
                raise _FatalBalanceError("Error code: 402 - Insufficient Balance")

        self.assertTrue(_is_fatal_llm_error(_FatalBalanceError("402")))
        self.assertFalse(_is_fatal_llm_error(TimeoutError("read timed out")))

        llm = _BrokenLLM()
        with patch("app.services.reading_agent_agentic.time.sleep") as sleep_mock:
            with self.assertRaises(ValueError):
                AgenticReadingAgent(FakeRetriever(), llm, max_steps=4, reuse_memory=False).run(
                    DOC_A, mode="tool"
                )
        self.assertEqual(llm.calls, 1)
        sleep_mock.assert_not_called()

    def test_agentic_reading_uses_verified_claims_as_fallback_when_summary_llm_fails(self):
        class _SummaryFailLLM:
            def __init__(self):
                self.step = 0

            def invoke(self, _messages):
                self.step += 1
                if self.step == 1:
                    return SimpleNamespace(
                        content=json.dumps(
                            {
                                "final": {
                                    "notes": [
                                        {
                                            "category": "method",
                                            "claim": "采用选择性状态空间编码器与图感知门控机制",
                                            "quotes": [
                                                {
                                                    "section_id": "s_method",
                                                    "text": "We use a selective state-space encoder with a graph-aware gating module.",
                                                }
                                            ],
                                        }
                                    ],
                                    "missing": ["contributions", "experiments", "limitations"],
                                    "review": "仅提取方法要点",
                                }
                            },
                            ensure_ascii=False,
                        )
                    )
                raise RuntimeError("summary timeout")

        result = AgenticReadingAgent(
            FakeRetriever(), _SummaryFailLLM(), max_steps=1, reuse_memory=False
        ).run(DOC_A, mode="tool")
        self.assertEqual(result["summary_status"], "fallback")
        self.assertIn("选择性状态空间编码器", result["summaries"]["method"]["text"])
        self.assertEqual(result["summaries"]["method"]["citations"], ["E1"])


class ComparisonAgentOptimizationTests(unittest.TestCase):
    def test_question_aware_boost_prioritizes_matching_sentences_in_aspect(self):
        docs = copy.deepcopy(build_documents())
        method_sec = next(
            s for s in docs[DOC_A]["sections"] if s["metadata"]["section_id"] == "s_method"
        )
        method_sec["document"] = (
            "Our method adopts a standard preprocessing method pipeline for graphs. "
            "Our approach also defines a secondary training routine for initialization. "
            "Our method introduces linear-complexity FlashAttention-style kernel fusion for fast training."
        )
        result = ComparisonAgent(FakeRetriever(docs)).run(
            [DOC_A, DOC_B],
            aspects=["method"],
            question="对比两篇论文的 kernel fusion 与 linear-complexity 设计差异",
        )
        cell_a = next(c for c in result["rows"][0]["cells"] if c["doc_hash"] == DOC_A)
        self.assertIn("kernel fusion", cell_a["evidence"][0]["text"])

    def test_comparison_cache_hit_and_invalidation_linked_with_reading_cache(self):
        cache = ComparisonResultCache(ttl_seconds=600, max_entries=8)
        sample = {"agent": "comparison", "evidence_count": 4, "synthesis_markdown": "ok"}
        cache.put([DOC_A, DOC_B], ["method", "result"], "方法对比？", 2400, sample)

        hit = cache.get([DOC_A, DOC_B], ["method", "result"], "方法对比", 2400)
        self.assertIsNotNone(hit)
        self.assertTrue(hit["cached"])

        # 任一文献失效时，包含该文献的对比缓存自动失效
        removed = cache.invalidate(DOC_B)
        self.assertEqual(removed, 1)
        self.assertIsNone(cache.get([DOC_A, DOC_B], ["method", "result"], "方法对比", 2400))

        # 全局 reading_result_cache.invalidate 同步清理 comparison_result_cache
        comparison_result_cache.put([DOC_A, DOC_B], None, "全局联动测试", 2400, sample)
        self.assertIsNotNone(comparison_result_cache.get([DOC_A, DOC_B], None, "全局联动测试", 2400))
        reading_result_cache.invalidate(DOC_A)
        self.assertIsNone(comparison_result_cache.get([DOC_A, DOC_B], None, "全局联动测试", 2400))

    def test_comparison_in_chat_streams_matrix_sources_followups_and_persists(self):
        self.assertTrue(detect_comparison_intent("对比这两篇论文的方法与实验差异"))
        self.assertFalse(detect_comparison_intent("请精读这篇论文的第三节"))

        agent = ComparisonAgent(FakeRetriever(), llm=None)
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "sessions.sqlite"))
            service = ChatService(store)
            sessions: dict = {}
            fake_model = SimpleNamespace(
                compress_history_if_needed=lambda h, s: (h, s),
            )
            raw_events = list(
                service.stream_events(
                    model=fake_model,
                    sessions=sessions,
                    session_lock=threading.Lock(),
                    background_tasks=BackgroundTasks(),
                    message="对比两篇论文的方法和结果",
                    session_id="cmp-s1",
                    max_length=512,
                    context_len=4096,
                    temperature=0.3,
                    comparison_target=lambda: agent.stream_run(
                        [DOC_A, DOC_B],
                        aspects=["method", "result"],
                        question="对比两篇论文的方法和结果",
                    ),
                )
            )
            parsed = [
                json.loads(line[6:].strip())
                for line in raw_events
                if line.startswith("data:")
            ]
            event_types = [ev["type"] for ev in parsed]
            self.assertIn("progress", event_types)
            self.assertIn("start", event_types)
            self.assertIn("comparison", event_types)
            self.assertIn("delta", event_types)
            self.assertEqual(event_types[-1], "done")

            done_ev = parsed[-1]
            self.assertEqual(done_ev["intent"], "comparison")
            self.assertTrue(done_ev["comparison"]["rows"])
            self.assertTrue(done_ev["sources"])
            self.assertTrue(done_ev["followups"])
            self.assertEqual(len(build_comparison_sources(done_ev["comparison"])), len(done_ev["sources"]))
            self.assertGreaterEqual(len(build_comparison_followups(done_ev["comparison"])), 2)

            # 持久化校验：重新从 SessionStore 读取会话消息仍完整保留 comparison 矩阵
            reloaded = SessionStore(str(Path(tmp) / "sessions.sqlite")).load()
            payload = store.get_session_payload(reloaded, "cmp-s1")
            assistant_msg = payload["messages"][-1]
            self.assertEqual(assistant_msg["role"], "assistant")
            self.assertIn("comparison", assistant_msg)
            self.assertEqual(len(assistant_msg["comparison"]["documents"]), 2)


if __name__ == "__main__":
    unittest.main()
