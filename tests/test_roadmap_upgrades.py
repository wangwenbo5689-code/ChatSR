"""P0 参数对齐、对比 Agent 2.0、CCF-A 科研技能系统、BibTeX 导出与 MCP Server 回归测试。"""

from __future__ import annotations

import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.rag_defaults import (
    DEFAULT_CONTEXT_LEN,
    DEFAULT_FACTUAL_TEMPERATURE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_RETRIEVAL_STRATEGY,
    DEFAULT_SUMMARY_MAX_NEW_TOKENS,
)
from app.core.rag_prompts import PROMPT_TEMPLATE, RAG_SYSTEM_INSTRUCTIONS
from app.core.skill_registry import default_skill_registry
from app.mcp.server import ChatSRMcpServer
from app.services.comparison_agent import ComparisonAgent
from app.services.rag_generation_service import RagGenerationService
from tests._agent_fixtures import DOC_A, DOC_B, FakeRetriever, build_documents


class ParameterAlignmentTests(unittest.TestCase):
    def test_rag_defaults_aligned_for_academic_reasoning(self):
        self.assertGreaterEqual(DEFAULT_MAX_NEW_TOKENS, 4096)
        self.assertGreaterEqual(DEFAULT_CONTEXT_LEN, 32768)
        self.assertGreaterEqual(DEFAULT_SUMMARY_MAX_NEW_TOKENS, 512)
        self.assertLessEqual(DEFAULT_FACTUAL_TEMPERATURE, 0.15)
        self.assertGreaterEqual(
            DEFAULT_RETRIEVAL_STRATEGY["dynamic_selection"]["general_overview"]["max_keep"], 10
        )


class ComparisonAgentV2Tests(unittest.TestCase):
    def test_gap_fill_recovers_evidence_from_non_standard_section_and_custom_aspects(self):
        docs = copy.deepcopy(build_documents())
        # 把 DOC_B 的实验数据写进非标准标题章节（role="other"），验证全篇缺口补读能找回
        docs[DOC_B]["sections"].append(
            {
                "id": "b_appendix",
                "document": "Ablation shows latency is 12ms and memory is 4GB on WMT14.",
                "metadata": {
                    "doc_hash": DOC_B,
                    "paper_id": f"{DOC_B}_paper",
                    "section_id": "s_appendix_b",
                    "section_title": "Appendix Notes",
                    "section_number": "A.1",
                    "page_start": 9,
                    "page_end": 9,
                    "is_noise_section": False,
                },
            }
        )
        agent = ComparisonAgent(FakeRetriever(docs))
        result = agent.run([DOC_A, DOC_B], question="对比这两篇论文的计算复杂度与延迟")
        self.assertIn("custom_efficiency", result["aspects"])
        rows = {row["aspect"]: row for row in result["rows"]}
        eff_cells = {c["doc_hash"]: c for c in rows["custom_efficiency"]["cells"]}
        self.assertEqual(eff_cells[DOC_B]["status"], "supported")
        self.assertIn("12ms", eff_cells[DOC_B]["summary"])

    def test_full_tables_included_in_llm_evidence_prompt_with_low_temp(self):
        captured: dict = {}

        class BoundLLM:
            def invoke(self, messages):
                captured["messages"] = messages
                return AIMessage(
                    content=json.dumps(
                        {"cell_summaries": {}, "synthesis_markdown": "综合对比"},
                        ensure_ascii=False,
                    )
                )

        class FakeLLM:
            def bind(self, **kwargs):
                captured["bind_kwargs"] = kwargs
                return BoundLLM()

        agent = ComparisonAgent(FakeRetriever(), llm=FakeLLM())
        res = agent.run([DOC_A, DOC_B])
        self.assertEqual(res["synthesis_mode"], "llm")
        self.assertEqual(captured["bind_kwargs"]["temperature"], 0.1)
        self.assertIn("完整实验表格补充", captured["messages"][1].content)


class SkillsAndBibtexTests(unittest.TestCase):
    def test_skill_registry_loads_all_ccfa_skills(self):
        skills = default_skill_registry.list_skills()
        ids = {s["id"] for s in skills}
        self.assertTrue(
            {"related-work-writer", "ccf-paper-reviewer", "academic-polish", "research-idea-gap"}.issubset(
                ids
            )
        )
        spec = default_skill_registry.get("ccf-paper-reviewer")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertIn("Weaknesses", spec.prompt)

    def test_skill_prompt_appended_to_static_system_message(self):
        captured_messages: list = []

        class FakeBoundLLM:
            def stream(self, messages):
                captured_messages.extend(messages)
                yield AIMessage(content="审稿意见 [1]")

        class FakeLLM:
            def bind(self, **kwargs):
                return FakeBoundLLM()

        fake_rag = SimpleNamespace(
            llm=FakeLLM(),
            prompt_template=PROMPT_TEMPLATE,
            enable_history=True,
            history=[],
            history_summary="",
            generation_limits={},
            compress_history_if_needed=lambda h, s: (h, s),
            _get_chat_input=lambda **kw: [HumanMessage(content="legacy")],
        )
        service = RagGenerationService(fake_rag)
        skill = default_skill_registry.get("ccf-paper-reviewer")
        assert skill is not None
        with (
            patch.object(
                service,
                "_prepare_generation",
                return_value=([["请评审", ""]], ["ref1"], []),
            ),
            patch.object(service, "_ensure_reference_tail_with_sources", return_value=("审稿意见 [1]", [])),
        ):
            list(service.predict_stream("请评审", skill_prompt=skill.prompt))

        self.assertIsInstance(captured_messages[0], SystemMessage)
        self.assertIn(RAG_SYSTEM_INSTRUCTIONS, captured_messages[0].content)
        self.assertIn("【当前激活科研技能】", captured_messages[0].content)
        self.assertIn("Weaknesses", captured_messages[0].content)


class McpServerTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()
        kb_service = MagicMock()
        kb_service.resolve_scope_hashes.return_value = None
        kb_service.list_documents.return_value = {
            "total": 1,
            "items": [
                {
                    # 真实 KbService 列表项用的是 doc_id（= doc_hash），没有 doc_hash 键
                    "doc_id": DOC_A,
                    "title": "GraphMamba: Linear Graph Reasoning",
                    "authors": "Alice Smith, Bob Lee",
                    "year": 2026,
                    "venue": "ICLR",
                    "tags": ["graph"],
                    "status": "indexed",
                }
            ],
        }
        kb_service.export_bibtex.return_value = ("@inproceedings{smith2026graphmamba,\n  title = {GraphMamba}\n}", 1)
        model = SimpleNamespace(hierarchical_retriever=self.retriever, llm=None)
        self.mcp = ChatSRMcpServer(SimpleNamespace(kb_service=kb_service, model=model))

    def test_mcp_initialize_tools_list_and_calls(self):
        init_res = self.mcp.handle_payload({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init_res is not None
        self.assertEqual(init_res["result"]["serverInfo"]["name"], "chatsr-mcp")

        tools_res = self.mcp.handle_payload({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert tools_res is not None
        tool_names = {t["name"] for t in tools_res["result"]["tools"]}
        self.assertIn("list_papers", tool_names)
        self.assertIn("deep_read_paper", tool_names)
        self.assertIn("compare_papers", tool_names)
        self.assertIn("export_bibtex", tool_names)

        outline_res = self.mcp.handle_payload(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_paper_outline", "arguments": {"doc_hash": DOC_A}},
            }
        )
        assert outline_res is not None
        self.assertFalse(outline_res["result"]["isError"])
        outline_data = json.loads(outline_res["result"]["content"][0]["text"])
        self.assertEqual(outline_data["doc_hash"], DOC_A)
        self.assertGreater(len(outline_data["sections"]), 0)

        bib_res = self.mcp.handle_payload(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "export_bibtex", "arguments": {"doc_hashes": [DOC_A]}},
            }
        )
        assert bib_res is not None
        self.assertIn("@inproceedings{smith2026graphmamba", bib_res["result"]["content"][0]["text"])

        res_list = self.mcp.handle_payload({"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
        assert res_list is not None
        uris = {r["uri"] for r in res_list["result"]["resources"]}
        self.assertEqual(uris, {"chatsr://papers", "chatsr://skills", "chatsr://personal-kb"})

    def test_mcp_list_papers_backfills_doc_hash_from_doc_id(self):
        # 回归：真实 KbService 列表项没有 doc_hash 键，只有 doc_id（= doc_hash）。
        # 早前直接读 item["doc_hash"] 会返回 null，导致后续 get_paper_outline 报"doc_hash 不能为空"。
        res = self.mcp.handle_payload(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "list_papers", "arguments": {}},
            }
        )
        assert res is not None
        self.assertFalse(res["result"]["isError"])
        papers = json.loads(res["result"]["content"][0]["text"])
        self.assertEqual(papers["total"], 1)
        self.assertEqual(papers["papers"][0]["doc_hash"], DOC_A)

    def test_mcp_list_papers_scope_filters_without_unsupported_kwargs(self):
        kb = self.mcp.context.kb_service
        kb.list_documents.return_value = {
            "total": 2,
            "items": [
                {"doc_id": DOC_A, "title": "A", "year": 2026, "status": "indexed"},
                {"doc_id": DOC_B, "title": "B", "year": 2024, "status": "indexed"},
            ],
        }
        kb.resolve_scope_hashes.return_value = {DOC_B}
        res = self.mcp.handle_payload(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "list_papers", "arguments": {"year_from": 2020, "limit": 10}},
            }
        )
        assert res is not None
        self.assertFalse(res["result"]["isError"])
        papers = json.loads(res["result"]["content"][0]["text"])
        self.assertEqual([p["doc_hash"] for p in papers["papers"]], [DOC_B])
        self.assertEqual(papers["total"], 1)
        self.assertEqual(kb.resolve_scope_hashes.call_args.kwargs["year_from"], 2020)
        # list_documents 不接受 year_from/favorite_only，必须仍在 MCP 层过滤
        self.assertNotIn("year_from", kb.list_documents.call_args.kwargs)


class FollowupOptimizationTests(unittest.TestCase):
    def test_plan_and_gate_single_call_and_explicit_scope_override(self):
        from app.core.rag_query_expander import RagQueryExpander

        calls = 0

        class FakeChains:
            def generate_text(self, prompt, **kwargs):
                nonlocal calls
                calls += 1
                return json.dumps({"use_kb": False, "intent": "fact_qa", "queries": ["hello"]})

        expander = RagQueryExpander(FakeChains())
        res_direct = expander.plan_and_gate("你好", has_explicit_scope=False)
        self.assertFalse(res_direct["use_kb"])
        self.assertEqual(calls, 1)

        res_scoped = expander.plan_and_gate("你好", has_explicit_scope=True)
        self.assertTrue(res_scoped["use_kb"])
        self.assertEqual(calls, 2)

    def test_reading_session_semantic_search_uses_retriever_and_falls_back(self):
        from app.services.reading_agent import DocumentReader
        from app.services.reading_agent_session import _ReadingSession

        retriever = FakeRetriever()
        reader = DocumentReader(retriever, DOC_A)
        session = _ReadingSession(reader, char_budget=10000, max_steps=10)
        # 无 retrieve_child_candidates 时回退字面 search
        fallback_out = session.semantic_search("Cora")
        self.assertIn("84.6", fallback_out)

        # 注入 retrieve_child_candidates 时走向量语义检索格式
        retriever.retrieve_child_candidates = lambda q, topn=6, allowed_doc_hashes=None: [
            SimpleNamespace(
                text="Memory footprint is reduced to 4GB.",
                metadata={
                    "section_id": "s_method",
                    "section_title": "3 Method",
                    "page": 4,
                    "element_type": "text",
                },
            )
        ]
        sem_out = session.semantic_search("显存瓶颈")
        self.assertIn("语义检索", sem_out)
        self.assertIn("Memory footprint is reduced", sem_out)

    def test_extract_native_tool_calls(self):
        from app.services.reading_agent_agentic import AgenticReadingAgent

        resp = SimpleNamespace(
            tool_calls=[
                {"name": "read_sections_batch", "args": {"section_ids": ["s1", "s3"]}},
                {"name": "semantic_search", "args": {"query": "loss"}},
            ]
        )
        calls = AgenticReadingAgent._extract_native_tool_calls(resp)
        assert calls is not None
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["tool"], "read_sections_batch")
        self.assertEqual(calls[1]["tool"], "semantic_search")

    def test_comparison_agent_injects_skill_prompt(self):
        captured: dict = {}

        class FakeLLM:
            def invoke(self, messages):
                captured["sys"] = messages[0].content
                return AIMessage(
                    content=json.dumps({"cell_summaries": {}, "synthesis_markdown": "ok"})
                )

        agent = ComparisonAgent(FakeRetriever(), llm=FakeLLM())
        agent.run([DOC_A, DOC_B], skill_prompt="STRICT_SKILL_MARKER")
        self.assertIn("STRICT_SKILL_MARKER", captured["sys"])

    def test_session_store_persists_and_restores_skill_id(self):
        import tempfile
        from pathlib import Path

        from app.services.session_store import SessionStore

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(str(Path(tmp) / "sessions.sqlite"))
            sessions: dict = {}
            store.store_chat_turn(
                sessions,
                "11111111-1111-1111-1111-111111111111",
                "请评审",
                "审稿意见",
                mode_id="kb_qa",
                skill_id="ccf-paper-reviewer",
            )
            reloaded = store.load()
            sess = reloaded["11111111-1111-1111-1111-111111111111"]
            msgs = SessionStore._history_to_messages(
                sess["history"], (sess.get("meta") or {}).get("turns")
            )
            self.assertEqual(msgs[1]["mode_id"], "kb_qa")
            self.assertEqual(msgs[1]["skill_id"], "ccf-paper-reviewer")

    def test_caches_isolate_by_skill_id(self):
        from app.services.reading_cache import ComparisonResultCache, ReadingResultCache

        r_cache = ReadingResultCache()
        r_cache.put(DOC_A, "summarize", "auto", {"evidence_count": 2, "tag": "default"})
        r_cache.put(
            DOC_A,
            "summarize",
            "auto",
            {"evidence_count": 2, "tag": "review"},
            skill_id="ccf-paper-reviewer",
        )
        self.assertEqual(r_cache.get(DOC_A, "summarize", "auto")["tag"], "default")
        self.assertEqual(
            r_cache.get(DOC_A, "summarize", "auto", skill_id="ccf-paper-reviewer")["tag"],
            "review",
        )

        c_cache = ComparisonResultCache()
        c_cache.put([DOC_A, DOC_B], None, "compare", 2400, {"evidence_count": 3, "tag": "plain"})
        c_cache.put(
            [DOC_A, DOC_B],
            None,
            "compare",
            2400,
            {"evidence_count": 3, "tag": "rw"},
            skill_id="related-work-writer",
        )
        self.assertEqual(c_cache.get([DOC_A, DOC_B], None, "compare", 2400)["tag"], "plain")
        self.assertEqual(
            c_cache.get(
                [DOC_A, DOC_B], None, "compare", 2400, skill_id="related-work-writer"
            )["tag"],
            "rw",
        )

    def test_comparison_boundary_footer_reports_missing_cells(self):
        footer = ComparisonAgent._build_boundary_footer(
            [{"aspect": "data", "doc_hash": DOC_A, "title": "Paper X"}]
        )
        self.assertIn("未报告维度核验边界", footer)
        self.assertIn("Paper X 未报告 数据", footer)

    def test_wide_recall_skill_promotes_fact_qa_to_general_overview(self):
        import threading

        from fastapi import BackgroundTasks

        from app.services.chat_service import ChatService

        store = MagicMock()
        store.ensure_session.return_value = {"history": [], "summary": "", "meta": {}}
        store.store_chat_turn.return_value = []
        service = ChatService(store)
        captured: dict = {}

        def fake_predict(*args, **kwargs):
            captured["intent"] = kwargs.get("intent")
            yield "ok"
            yield {"history": [], "history_summary": "", "sources": [], "images": []}

        model = SimpleNamespace(
            query_expander=SimpleNamespace(
                plan_and_gate=lambda *a, **kw: {"use_kb": True, "intent": "fact_qa", "queries": ["q"]}
            ),
            query_expansion=True,
            predict_stream=fake_predict,
        )
        list(
            service.stream_events(
                model=model,
                sessions={},
                session_lock=threading.Lock(),
                background_tasks=BackgroundTasks(),
                message="整理相关工作",
                session_id="s1",
                max_length=256,
                context_len=2048,
                temperature=0.2,
                skill_id="related-work-writer",
            )
        )
        self.assertEqual(captured["intent"], "general_overview")


if __name__ == "__main__":
    unittest.main()
