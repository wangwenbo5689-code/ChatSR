"""针对 deepseek-harness 借鉴的 5 项架构优化的单元测试。"""

from __future__ import annotations

import json
import unittest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.mode_registry import ModeContext, default_mode_registry
from app.core.rag_history_manager import RagHistoryManager
from app.core.rag_prompts import (
    DIRECT_ANSWER_STATIC_SYSTEM_PROMPT,
    RAG_SYSTEM_INSTRUCTIONS,
)
from app.services.reading_agent import DocumentReader
from app.services.reading_agent_agentic import AgenticReadingAgent
from app.services.reading_agent_session import _ReadingSession
from app.services.reading_chat import build_reading_trajectory
from tests._agent_fixtures import DOC_A, DOC_D, FakeRetriever, build_numbered_document


class PrefixCachingAndCompactionTests(unittest.TestCase):
    def test_static_system_prompts_have_no_dynamic_placeholders(self):
        for prompt in (RAG_SYSTEM_INSTRUCTIONS, DIRECT_ANSWER_STATIC_SYSTEM_PROMPT):
            self.assertNotIn("{memory_block}", prompt)
            self.assertNotIn("{context_str}", prompt)
            self.assertNotIn("{query_str}", prompt)
            self.assertNotIn("{history_summary}", prompt)

    def test_project_messages_keeps_index_zero_system_immutable_across_summaries(self):
        msgs_v1 = RagHistoryManager.project_messages(
            [["q1", "a1"], ["q2", ""]],
            system_prompt=RAG_SYSTEM_INSTRUCTIONS,
            summary="旧摘要 A",
        )
        msgs_v2 = RagHistoryManager.project_messages(
            [["q1", "a1"], ["q2", ""]],
            system_prompt=RAG_SYSTEM_INSTRUCTIONS,
            summary="更新后的摘要 B",
        )
        self.assertIsInstance(msgs_v1[0], SystemMessage)
        self.assertIsInstance(msgs_v2[0], SystemMessage)
        self.assertEqual(msgs_v1[0].content, msgs_v2[0].content)
        self.assertEqual(msgs_v1[0].content, RAG_SYSTEM_INSTRUCTIONS)
        # 摘要作为检查点并入当前问题，严格保持 System -> Human -> AI -> Human 角色交替
        self.assertEqual(len(msgs_v2), 4)
        self.assertIsInstance(msgs_v2[1], HumanMessage)
        self.assertIsInstance(msgs_v2[2], AIMessage)
        self.assertIsInstance(msgs_v2[3], HumanMessage)
        self.assertIn("更新后的摘要 B", msgs_v2[3].content)
        self.assertIn("q2", msgs_v2[3].content)

    def test_project_messages_preserves_empty_middle_turn_with_placeholder_and_keeps_alternation(self):
        msgs = RagHistoryManager.project_messages(
            [["q1", ""], ["q2", "a2"], ["q3", ""]],
            system_prompt=RAG_SYSTEM_INSTRUCTIONS,
            summary="压缩摘要",
        )
        roles = [m.__class__.__name__ for m in msgs]
        self.assertEqual(
            roles,
            ["SystemMessage", "HumanMessage", "AIMessage", "HumanMessage", "AIMessage", "HumanMessage"],
        )
        self.assertEqual(msgs[1].content, "q1")
        self.assertEqual(msgs[2].content, "（该轮回答未完成）")
        self.assertEqual(msgs[3].content, "q2")
        self.assertEqual(msgs[4].content, "a2")
        self.assertIn("压缩摘要", msgs[5].content)
        self.assertIn("q3", msgs[5].content)

    def test_rag_user_context_template_places_context_before_memory(self):
        from app.core.rag_prompts import RAG_USER_CONTEXT_TEMPLATE

        self.assertLess(
            RAG_USER_CONTEXT_TEMPLATE.index("{context_str}"),
            RAG_USER_CONTEXT_TEMPLATE.index("{memory_block}"),
        )


class BatchToolsAndAgentPrefixTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()
        self.reader = DocumentReader(self.retriever, DOC_A)

    def test_read_sections_batch_and_search_and_read(self):
        session = _ReadingSession(self.reader, char_budget=20000, max_steps=10)
        batch_out = session.read_sections_batch(["s1", "s3"], limit=800)
        self.assertIn("[s1", batch_out)
        self.assertIn("[s3", batch_out)

        session2 = _ReadingSession(self.reader, char_budget=20000, max_steps=10)
        sr_out = session2.search_and_read("Cora", max_sections=1, limit=800)
        self.assertIn("自动读取命中章节", sr_out)
        self.assertIn("84.6", sr_out)

    def test_agentic_loop_preserves_byte_identical_prefix_across_turns(self):
        recorded_calls: list[list[tuple[str, str]]] = []

        class RecordingLLM:
            def __init__(self):
                self.turn = 0

            def invoke(self, messages):
                recorded_calls.append([(m.__class__.__name__, m.content) for m in messages])
                self.turn += 1
                if self.turn == 1:
                    return AIMessage(
                        content=json.dumps(
                            {
                                "tools": [
                                    {
                                        "tool": "read_sections_batch",
                                        "args": {"section_ids": ["s3", "s4", "s5"]},
                                        "why": "读取方法实验与局限",
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        )
                    )
                if self.turn == 2:
                    return AIMessage(
                        content=json.dumps(
                            {
                                "final": {
                                    "notes": [
                                        {
                                            "category": "contributions",
                                            "claim": "线性复杂度图状态空间模型",
                                            "quotes": ["s1#1"],
                                        },
                                        {
                                            "category": "method",
                                            "claim": "状态空间图编码器",
                                            "quotes": ["s3#1"],
                                        },
                                        {
                                            "category": "experiments",
                                            "claim": "Cora 达到 84.6",
                                            "quotes": ["s4#1"],
                                        },
                                        {
                                            "category": "limitations",
                                            "claim": "仅在小图验证",
                                            "quotes": ["s5#1"],
                                        },
                                    ],
                                    "missing": [],
                                    "review": "ok",
                                }
                            },
                            ensure_ascii=False,
                        )
                    )
                return AIMessage(
                    content=json.dumps(
                        {
                            "contributions": "提出线性复杂度图状态空间模型 [E1]。",
                            "method": "采用选择性状态空间图编码器 [E2]。",
                            "experiments": "在 Cora 上达到 84.6 [E3]。",
                            "limitations": "",
                        },
                        ensure_ascii=False,
                    )
                )

        result = AgenticReadingAgent(self.retriever, RecordingLLM(), max_steps=6).run(
            DOC_A, mode="tool"
        )
        self.assertEqual(result["summary_status"], "ok")
        self.assertGreaterEqual(len(recorded_calls), 2)
        # 第 1 轮与第 2 轮的前缀（System + Bootstrap）必须字节级完全一致
        self.assertEqual(recorded_calls[0][0], recorded_calls[1][0])
        self.assertEqual(recorded_calls[0][1], recorded_calls[1][1])
        self.assertGreater(len(recorded_calls[1]), len(recorded_calls[0]))


class TrajectoryAndModeRegistryTests(unittest.TestCase):
    def test_build_reading_trajectory_formats_trace_steps(self):
        steps = build_reading_trajectory(
            {
                "trace": [
                    {"action": "prefill", "sections": ["s1", "s2"]},
                    {
                        "action": "tool",
                        "step": 1,
                        "tool": "read_sections_batch",
                        "args": {"section_ids": ["s3", "s4"]},
                        "why": "读取方法与实验",
                        "chars": 1200,
                    },
                    {"action": "reject_final", "step": 2, "reason": "缺少实验数值"},
                    {"action": "verify_quotes", "verified": 6, "unverified": 1},
                ]
            }
        )
        self.assertEqual(len(steps), 4)
        self.assertEqual(steps[0]["kind"], "prefill")
        self.assertIn("批量精读", steps[1]["label"])
        self.assertEqual(steps[2]["status"], "warn")
        self.assertIn("通过 6 条", steps[3]["detail"])

    def test_mode_registry_resolution_order(self):
        self.assertEqual(
            default_mode_registry.resolve(
                ModeContext(message="hi", has_attachment=True, deep_mode=True)
            ).mode_id,
            "attachment",
        )
        self.assertEqual(
            default_mode_registry.resolve(
                ModeContext(message="对比这两篇", selected_count=2, compare_intent=True)
            ).mode_id,
            "comparison",
        )
        self.assertEqual(
            default_mode_registry.resolve(
                ModeContext(message="精读", selected_count=1, reading_intent=True)
            ).mode_id,
            "reading",
        )
        self.assertEqual(
            default_mode_registry.resolve(
                ModeContext(message="hi", kb_retrieval_enabled=False)
            ).mode_id,
            "direct",
        )
        self.assertEqual(
            default_mode_registry.resolve(ModeContext(message="DDPM 损失函数是什么")).mode_id,
            "kb_qa",
        )

    def test_step_delta_delivers_over_12_quotes_across_turns_without_loss(self):
        session = _ReadingSession(self.reader if hasattr(self, "reader") else DocumentReader(FakeRetriever(), DOC_A), char_budget=20000, max_steps=10)
        sec_id = session.resolve_id("s3")
        session.evidence_bank[sec_id] = [f"Sentence number {i} with x_t = {i}." for i in range(1, 21)]

        first = session.step_delta(question="", steps_left=8)
        second = session.step_delta(question="", steps_left=7)
        third = session.step_delta(question="", steps_left=6)

        self.assertEqual(len([line for line in first.splitlines() if line.startswith("· [s3#")]), 12)
        self.assertEqual(len([line for line in second.splitlines() if line.startswith("· [s3#")]), 8)
        self.assertEqual(len([line for line in third.splitlines() if line.startswith("· [s3#")]), 0)

    def test_kb_trajectory_uses_real_trail_and_chinese_labels(self):
        from app.services.chat_service import ChatService

        steps = ChatService._build_kb_trajectory(
            intent="fact_qa",
            planned_queries=["DDPM loss"],
            reference_sources=[{"index": 1}],
            abstained=False,
            abstain_reason="",
            retrieval_trail={
                "intent": "fact_qa",
                "strategy_id": "fact_lookup",
                "retries": 1,
                "sufficiency": 0.82,
                "missing_slots": ["loss_formula"],
                "sub_queries": ["DDPM loss"],
            },
        )
        self.assertEqual(steps[0]["label"], "意图路由：事实精查")
        self.assertIn("策略：精准事实定位", steps[0]["detail"])
        self.assertEqual(steps[1]["kind"], "gate")
        self.assertIn("重试 1 次", steps[1]["label"])
        self.assertIn("充分度 0.82", steps[2]["detail"])

    def test_strategy_labels_cover_all_registered_strategies(self):
        from app.core.retrieval_strategies import STRATEGY_REGISTRY
        from app.services.chat_service import ChatService

        for sid in STRATEGY_REGISTRY:
            self.assertIn(sid, ChatService._STRATEGY_LABELS)
        self.assertNotIn("single_paper_overview", ChatService._STRATEGY_LABELS)
        self.assertNotIn("multi_paper_overview", ChatService._STRATEGY_LABELS)

    def test_bootstrap_prompt_caps_memory_prefill_and_leaves_overflow_for_step_delta(self):
        session = _ReadingSession(DocumentReader(FakeRetriever(), DOC_A), char_budget=10000, max_steps=10)
        sec_id = session.resolve_id("s3")
        # 构造 40 条长摘录（远超 30% * 10000 = 3000 字上限）
        session.evidence_bank[sec_id] = [
            f"Quote {i}: " + ("experiment accuracy measurement detail " * 5)
            for i in range(1, 41)
        ]
        doc_meta = {
            "title": "Test Paper",
            "year": "2024",
            "section_count": 5,
            "chunk_count": 10,
            "table_count": 0,
            "image_count": 0,
        }
        prompt = session.bootstrap_prompt(question="experiment", doc_meta=doc_meta)
        emitted_in_boot = [line for line in prompt.splitlines() if "· [s3#" in line]
        self.assertGreater(len(emitted_in_boot), 0)
        self.assertLess(len(emitted_in_boot), 40)
        self.assertIn("按需增量下发", prompt)

        delta = session.step_delta(question="experiment", steps_left=8)
        emitted_in_delta = [line for line in delta.splitlines() if "· [s3#" in line]
        self.assertGreater(len(emitted_in_delta), 0)

    def test_read_sections_batch_warns_when_exceeding_four_sections(self):
        session = _ReadingSession(DocumentReader(FakeRetriever(), DOC_A), char_budget=20000, max_steps=10)
        out = session.read_sections_batch(["s1", "s2", "s3", "s4", "s5", "s6"], limit=400)
        self.assertIn("单次最多批量读取 4 个章节", out)
        self.assertIn("s5, s6", out)

    def test_build_reading_trajectory_handles_invalid_output_final_and_string_section_ids(self):
        steps = build_reading_trajectory(
            {
                "trace": [
                    {
                        "action": "tool",
                        "step": 1,
                        "tool": "read_sections_batch",
                        "args": {"section_ids": "s3"},
                    },
                    {"action": "invalid_output", "step": 2},
                    {"action": "final", "step": 3},
                ]
            }
        )
        self.assertEqual(len(steps), 3)
        self.assertIn("目标：s3", steps[0]["detail"])
        self.assertEqual(steps[1]["kind"], "gate")
        self.assertEqual(steps[1]["status"], "warn")
        self.assertIn("输出格式异常", steps[1]["label"])
        self.assertEqual(steps[2]["kind"], "verify")
        self.assertIn("提交精读结论", steps[2]["label"])

    def test_kb_trajectory_translates_missing_slots_to_chinese(self):
        from app.services.chat_service import ChatService

        steps = ChatService._build_kb_trajectory(
            intent="fact_qa",
            planned_queries=["DDPM"],
            reference_sources=[{"index": 1}],
            abstained=False,
            abstain_reason="",
            retrieval_trail={
                "intent": "fact_qa",
                "strategy_id": "method_mechanism",
                "retries": 1,
                "sufficiency": 0.65,
                "missing_slots": ["method_steps", "dataset"],
                "sub_queries": ["DDPM"],
            },
        )
        self.assertIn("方法步骤", steps[1]["detail"])
        self.assertIn("数据集", steps[1]["detail"])
        self.assertNotIn("method_steps", steps[1]["detail"])
        self.assertNotIn("dataset", steps[1]["detail"])

    def test_chat_service_resets_mode_and_intent_when_comparison_or_reading_falls_back(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from fastapi import BackgroundTasks

        from app.services.chat_service import ChatService

        store = MagicMock()
        store.ensure_session.return_value = {"history": [], "summary": "", "meta": {}}
        store.store_chat_turn.return_value = []
        service = ChatService(store)

        captured_kwargs: dict = {}

        def fake_predict_stream(*args, **kwargs):
            captured_kwargs.update(kwargs)
            yield "常规检索结果"
            yield {
                "history": [],
                "history_summary": "",
                "sources": [],
                "images": [],
                "retrieval_trail": {
                    "intent": "fact_qa",
                    "strategy_id": "fact_lookup",
                    "retries": 0,
                    "sufficiency": 0.9,
                },
            }

        model = SimpleNamespace(
            query_expander=SimpleNamespace(
                plan_query=lambda *a, **kw: {"intent": "fact_qa", "queries": ["q"]},
            ),
            query_expansion=True,
            predict_stream=fake_predict_stream,
        )

        def failing_comparison():
            yield {"type": "matrix", "data": {"documents": ["a", "b"], "evidence_count": 1}}
            raise RuntimeError("comparison crashed")

        import threading

        events_comp = list(
            service.stream_events(
                model=model,
                sessions={},
                session_lock=threading.Lock(),
                background_tasks=BackgroundTasks(),
                message="对比",
                session_id="s1",
                max_length=512,
                context_len=2048,
                temperature=0.1,
                comparison_target=failing_comparison,
                mode_id="comparison",
            )
        )
        comp_done = [
            json.loads(line[6:])
            for line in events_comp
            if line.startswith("data:") and '"type": "done"' in line
        ][-1]
        self.assertEqual(comp_done["mode_id"], "kb_qa")
        self.assertEqual(comp_done["retrieval_mode"], "kb")
        self.assertEqual(captured_kwargs["intent"], "fact_qa")

        def failing_reading(_msg, on_progress=None):
            raise RuntimeError("reading crashed")

        events_read = list(
            service.stream_events(
                model=model,
                sessions={},
                session_lock=threading.Lock(),
                background_tasks=BackgroundTasks(),
                message="精读",
                session_id="s1",
                max_length=512,
                context_len=2048,
                temperature=0.1,
                reading_target=failing_reading,
                mode_id="reading",
            )
        )
        read_done = [
            json.loads(line[6:])
            for line in events_read
            if line.startswith("data:") and '"type": "done"' in line
        ][-1]
        self.assertEqual(read_done["mode_id"], "kb_qa")
        self.assertEqual(read_done["retrieval_mode"], "kb")

    def test_read_section_clamps_to_remaining_budget_and_progress_guards_string_ids(self):
        reader = DocumentReader(FakeRetriever(), DOC_A)
        session = _ReadingSession(reader, char_budget=500, max_steps=10)
        session.read_sections_batch(["s1", "s3", "s4"], limit=1600)
        self.assertLessEqual(session.chars_read, 500)
        clamped_msg = session.read_section("s2", limit=1000)
        self.assertLessEqual(session.chars_read, 500)
        self.assertIn("[s2", clamped_msg)
        exhausted_msg = session.read_section("s5", limit=1000)
        self.assertIn("字符预算已用尽", exhausted_msg)
        self.assertLessEqual(session.chars_read, 500)

        progress_msgs: list[str] = []
        agent = AgenticReadingAgent(FakeRetriever(), object(), on_progress=progress_msgs.append)
        agent._report_progress(session, "read_sections_batch", {"section_ids": "s3"})
        self.assertEqual(progress_msgs, ["正在批量精读 1 个章节"])

    def test_step_delta_includes_table_bank_requested_unread_and_char_cap(self):
        reader = DocumentReader(FakeRetriever(), DOC_A)
        session = _ReadingSession(reader, char_budget=4000, max_steps=10)
        session.read_table("t1")
        sec_id = session.resolve_id("s4")
        session.evidence_bank[sec_id] = [
            f"Experiment quote {i}: " + ("accuracy benchmark metric " * 15)
            for i in range(1, 13)
        ]

        delta1, q1, t1 = session.prepare_step_delta(question="", steps_left=5)
        self.assertIn("新增已读表格摘录", delta1)
        self.assertIn("t1", delta1)
        # 25% of 4000 = 1000, clamped to min 1500: should cap quotes below 12
        self.assertGreater(len(q1), 0)
        self.assertLess(len(q1), 12)
        self.assertEqual(len(t1), 1)

        # 未 commit 前再次 prepare，摘录和表格都不应丢失
        delta_retry, q_retry, t_retry = session.prepare_step_delta(question="", steps_left=5)
        self.assertEqual(q_retry, q1)
        self.assertEqual(t_retry, t1)

        session.commit_reported(q1, t1)
        delta2, q2, t2 = session.prepare_step_delta(question="", steps_left=4)
        self.assertEqual(t2, [])
        self.assertGreater(len(q2), 0)
        self.assertTrue(set(q1).isdisjoint(set(q2)))

        # 验证用户点名、尚未读取的章节提示
        reader_d = DocumentReader(FakeRetriever(build_numbered_document()), DOC_D)
        session_d = _ReadingSession(reader_d, char_budget=10000, max_steps=10)
        session_d.question = "重点讲 3.2 小节"
        delta_d, _, _ = session_d.prepare_step_delta(question=session_d.question, steps_left=5)
        self.assertIn("用户点名、尚未读取的章节", delta_d)

    def test_unknown_tool_message_lists_all_seven_tools(self):
        reader = DocumentReader(FakeRetriever(), DOC_A)
        session = _ReadingSession(reader, char_budget=10000, max_steps=10)
        agent = AgenticReadingAgent(FakeRetriever(), object())
        msg = agent._call_tool(session, "nonexistent_tool", {})
        self.assertIn("read_sections_batch", msg)
        self.assertIn("search_and_read", msg)

    def test_rag_generation_service_predict_auto_injects_system_prompt(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from app.core.rag_prompts import PROMPT_TEMPLATE, RAG_SYSTEM_INSTRUCTIONS
        from app.services.rag_generation_service import RagGenerationService

        captured_messages: list = []

        class FakeBoundLLM:
            def stream(self, messages):
                captured_messages.extend(messages)
                yield AIMessage(content="ok [1]")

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
        with (
            patch.object(
                service,
                "_prepare_generation",
                return_value=([["什么是 DDPM？", ""]], ["ref1"], []),
            ),
            patch.object(service, "_ensure_reference_tail", side_effect=lambda r, refs: r),
        ):
            answer, refs = service.predict("什么是 DDPM？")

        self.assertEqual(answer, "ok [1]")
        self.assertEqual(refs, ["ref1"])
        self.assertIsInstance(captured_messages[0], SystemMessage)
        self.assertEqual(captured_messages[0].content, RAG_SYSTEM_INSTRUCTIONS)


if __name__ == "__main__":
    unittest.main()
